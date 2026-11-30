"""CPU regressions for the pull validator's oracle and fault controls."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-23-replay"))

from pull_oracle import PullOracle
from validate_pull import OmitLastRow, check_observation, receipt_passes


def grid_paths(rank, m=257, k=32):
    weight = torch.zeros((3, k), dtype=torch.float16)
    weight[0, 0] = 1
    weight[1, 1] = -0.5
    weight[2, -2:] = torch.tensor([0.25, 2.0])
    send = torch.empty((8 * m, k), dtype=torch.float16)
    return SimpleNamespace(
        rank=rank, m=m, k=k, n=len(weight), device=send.device,
        send=send, recv=torch.empty_like(send), weight=weight,
        out=send.new_empty((8 * m, len(weight))),
    )


class OracleTests(unittest.TestCase):
    def test_grid_marker_identity_and_source_order(self):
        destination = 5
        paths = grid_paths(destination)
        for arm in ("PULLW_SLT", "PULLR_SLT"):
            with self.subTest(arm=arm):
                oracle = PullOracle(paths, arm, destination)
                source, expected, projection = oracle.input_and_reference(0)
                sources = [
                    PullOracle(grid_paths(rank), arm, rank).input_and_reference(0)[0]
                    for rank in range(8)
                ]
                begin = destination * paths.m
                gathered = torch.cat([s[begin:begin + paths.m] for s in sources])
                self.assertTrue(torch.equal(expected, gathered))
                self.assertEqual(projection.dtype, torch.float32)
                torch.testing.assert_close(projection, gathered.float() @ paths.weight.float().T)
                self.assertTrue(torch.equal(source, sources[destination]))

                # High token IDs catch fingerprints that collide when rounded to FP16.
                tokens = [0, 1, 127, 128, 255, 256, 1024, 2047, 2048]
                selected = torch.cat([s[tokens] for s in sources])
                self.assertEqual(torch.unique(selected, dim=0).shape[0], len(selected))
                self.assertGreater(source[127].unique().numel(), 1)
                changed, _, _ = oracle.input_and_reference(1)
                self.assertTrue(torch.all((changed != source).any(dim=1)).item())

    def test_captured_oracle_uses_original_ids_and_live_rows(self):
        # Rank 1 owns experts 3, 4 and 5. A token may legitimately appear at two
        # local experts. The last padded routing row at every source is excluded.
        ids = [
            [[5, 3], [0, 4], [1, 2], [5, 4]],
            [[4, 3], [2, 0], [3, 4]],
            [[1, 3], [5, 0], [5, 3], [3, 5]],
        ]
        live = [3, 2, 3]
        sizes = [len(rows) for rows in ids]
        k = 32
        hidden = [
            (torch.arange(size * k).reshape(size, k) / 32 + i * 4).bfloat16()
            for i, size in enumerate(sizes)
        ]
        weight = torch.zeros((3, 2, k), dtype=torch.bfloat16)
        for expert in range(3):
            weight[expert, 0, 0] = expert + 1
            weight[expert, 1, -1] = 1 - expert
        order = [
            (0, 0, 0), (1, 0, 0), (2, 0, 0), (2, 2, 0),
            (0, 1, 1), (1, 0, 1),
            (0, 0, 2), (2, 1, 2), (2, 2, 2),
        ]
        target = hidden[1].new_empty((len(order), k))

        def broadcast(buffer, src):
            buffer.copy_(hidden[src])

        def paths_for(rank):
            return SimpleNamespace(
                hidden=hidden[rank], live=live, sizes=sizes, weight=weight,
                resident=hidden[rank].new_empty((max(sizes), k)),
                blas_rows=target, blas_out=target.new_empty((len(order), 2)),
                dist=SimpleNamespace(broadcast=broadcast),
            )

        oracle = PullOracle(paths_for(1), "PULL_BLAS_R", 1, rank_ids=ids)
        source, expected, projection = oracle.input_and_reference(None)
        observed_rows = torch.stack([hidden[src][token] for src, token, _ in order])
        observed_projection = torch.stack([
            hidden[src][token].float() @ weight[expert].float().T for src, token, expert in order
        ])
        self.assertTrue(torch.equal(expected, observed_rows))
        torch.testing.assert_close(projection, observed_projection)
        self.assertEqual(projection.dtype, torch.float32)
        self.assertTrue(torch.equal(source[:live[1]], hidden[1][:live[1]]))

        previous = None
        for epoch in (0, 1):
            _, tagged, fp32 = oracle.input_and_reference(epoch)
            self.assertEqual(tagged.dtype, torch.bfloat16)
            self.assertEqual(fp32.dtype, torch.float32)
            # Repeated assignments must preserve the source row at both experts.
            self.assertEqual(len(tagged.unique(dim=0)), len({(s, t) for s, t, _ in order}))
            self.assertTrue(torch.equal(tagged[0], tagged[6]))
            self.assertTrue(torch.equal(tagged[1], tagged[5]))
            self.assertTrue(torch.equal(tagged[3], tagged[8]))
            self.assertGreater(tagged[0].unique().numel(), 1)
            if previous is not None:
                self.assertTrue((tagged != previous).any(dim=1).all().item())
            previous = tagged


class ObservationTests(unittest.TestCase):
    def test_clean_stale_wrong_partial_negative_and_restored(self):
        expected = torch.arange(15).reshape(3, 5).half()
        weights = torch.tensor([[1., 0., -1., 1., 0.], [0., 1., 0., 1., 1.]])
        fp32 = expected.float() @ weights.T

        def observe(rows, omitted_row=None, *, output=None):
            if output is None:
                output = (rows.float() @ weights.T).half()
            return check_observation(rows, expected, output, fp32, omitted_row=omitted_row)

        rows = torch.full_like(expected, torch.nan)
        full_skip = observe(rows)
        self.assertFalse(full_skip["passed"])
        self.assertEqual(full_skip["bad_rows"], 3)
        self.assertFalse(observe(rows, 2)["passed"])
        rows.copy_(expected)
        self.assertTrue(observe(rows)["passed"])
        self.assertFalse(observe(rows, output=fp32.half() + 100)["passed"])
        stale = rows.clone()
        stale[0] += 1
        self.assertFalse(observe(stale, output=fp32.half())["passed"])
        wrong = rows[[2, 1, 0]]
        wrong_result = observe(wrong)
        self.assertFalse(wrong_result["passed"])
        self.assertEqual(wrong_result["bad_rows"], 2)
        self.assertEqual(wrong_result["first_bad_row"], 0)
        rows[-1, -1] = torch.nan
        self.assertFalse(observe(rows, 2)["passed"])
        rows[-1].fill_(torch.nan)
        self.assertFalse(observe(rows)["passed"])
        missed = observe(rows, 2)
        self.assertTrue(missed["passed"])
        self.assertEqual(missed["bad_rows"], 1)
        self.assertEqual(missed["mismatched_elements"], rows.shape[1])
        self.assertEqual(missed["first_bad_row"], 2)
        self.assertFalse(missed["gemm_ok"])
        self.assertGreater(missed["nonfinite"], 0)
        with self.assertRaisesRegex(ValueError, "last valid row"):
            observe(rows, 1)
        self.assertFalse(observe(rows, 2, output=fp32.half())["passed"])
        extra_error = fp32.half()
        extra_error[-1].fill_(torch.nan)
        extra_error[0].fill_(torch.nan)
        self.assertFalse(observe(rows, 2, output=extra_error)["passed"])
        rows[-1].copy_(expected[-1])
        self.assertTrue(observe(rows)["passed"])


class FaultWrapperTests(unittest.TestCase):
    def test_row_copy_shrinks_only_the_final_row_and_can_be_restored(self):
        source = torch.arange(20).reshape(5, 4).half()
        target = torch.empty((3, 4), dtype=source.dtype)
        order = torch.tensor([4, 1, 3])
        calls = []

        def row_copy(base, offsets, out, unit=1):
            calls.append((len(out), unit))
            out.copy_(base[offsets[:len(out)]])

        wrapper = OmitLastRow(row_copy, None)
        wrapper.row(source, order, target, 16)
        self.assertTrue(torch.equal(target, source[order]))
        target.fill_(torch.nan)
        wrapper.destination = target
        wrapper.row(source, order, target, 16)
        self.assertTrue(torch.equal(target[:-1], source[order[:-1]]))
        self.assertTrue(target[-1].isnan().all().item())
        wrapper.destination = None
        wrapper.row(source, order, target, 16)
        self.assertTrue(torch.equal(target, source[order]))
        self.assertEqual(calls, [(3, 16), (2, 16), (3, 16)])
        single = torch.full_like(target[:1], torch.nan)
        wrapper.destination = single
        wrapper.row(source, order[:1], single, 16)
        self.assertTrue(single.isnan().all().item())
        wrapper.destination = None
        wrapper.row(source, order[:1], single, 16)
        self.assertTrue(torch.equal(single, source[order[:1]]))

    def test_block_copy_in_rotated_order_only_truncates_terminal_segment(self):
        for rows_per_block in (1, 3):
            with self.subTest(rows_per_block=rows_per_block):
                shape = (3 * rows_per_block, 4)
                source = torch.arange(shape[0] * shape[1]).reshape(shape).half()
                target = torch.full_like(source, torch.nan)
                blocks = target.split(rows_per_block)
                sources = source.split(rows_per_block)
                calls = []

                def block_copy(src, out, ctas=432):
                    calls.append((len(out), ctas))
                    out.copy_(src)

                wrapper = OmitLastRow(None, block_copy)
                wrapper.destination = target
                for idx in (2, 0, 1):
                    wrapper.block(sources[idx], blocks[idx], 123)
                self.assertTrue(torch.equal(target[:-1], source[:-1]))
                self.assertTrue(target[-1].isnan().all().item())
                self.assertEqual(sum(count for count, _ in calls), len(target) - 1)
                self.assertTrue(all(ctas == 123 for _, ctas in calls))
                wrapper.destination = None
                wrapper.block(sources[2], blocks[2], 123)
                self.assertTrue(torch.equal(target, source))


class ReceiptTests(unittest.TestCase):
    def test_requires_every_rank_arm_phase_and_graph(self):
        for snapshot, arms in [(False, ["PULLW_SLT", "PULLR_SLT"]),
                               (True, ["PULL_BLAS_R"])]:
            phases = ["fresh", "omit_one", "restored"] + (["captured"] if snapshot else [])
            reports = [
                {"rank": rank, "arms": {
                    arm: {"launch_mode": "graph", "checks": {p: {"passed": True} for p in phases}}
                    for arm in arms
                }} for rank in range(8)
            ]
            with self.subTest(snapshot=snapshot):
                self.assertTrue(receipt_passes(reports, arms, snapshot))
                self.assertFalse(receipt_passes(reports[:-1], arms, snapshot))
                self.assertFalse(receipt_passes(reports[:-1] + [reports[0]], arms, snapshot))
                report = reports[7]["arms"][arms[-1]]
                for p in phases:
                    report["checks"][p]["passed"] = False
                    self.assertFalse(receipt_passes(reports, arms, snapshot))
                    report["checks"][p]["passed"] = True
                report["launch_mode"] = "eager"
                self.assertFalse(receipt_passes(reports, arms, snapshot))


if __name__ == "__main__":
    unittest.main()
