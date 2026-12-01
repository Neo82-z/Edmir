from contextlib import nullcontext
from pathlib import Path
import sys
from unittest.mock import patch


def build_paths(workers, unit, layer, rank, device, group, gate):
    """Load the archived Variants class verbatim inside an already initialized eight-rank session.

    The caller has verified the v4 ready manifest. load_receipts and load_rank independently
    recheck the linked base capture. All physical IDs (including dummy tokens) go through
    dispatch, compute and combine, matching native. Scientific output admission only takes
    the original live prefix. The old driver's reference-arm admission precedes our callback.
    """
    import replay
    import snapshot_variants
    import snapshots
    from tempfile import TemporaryDirectory

    workers = Path(workers)
    paths = []
    original_layout = snapshots.layout

    def physical(ids, live_counts, local):
        return original_layout(ids, [len(r) for r in ids], local)

    class Ready(Exception):
        pass

    def collect(path, _policy, _arm, _group):
        paths.append(path)
        raise Ready()

    def existing_group(_ids):
        return nullcontext((rank, device, group))

    with TemporaryDirectory() as tmp:
        argv = [snapshot_variants.__file__, "--unit", unit, "--layer", str(layer), "--gate", str(gate),
                "--snapshots", str(workers/"snapshots"), "--arms", "D_Q1_G2_R", "--orientation", "forward",
                "--out", str(Path(tmp)/"unused.json")]
        # --layer changes snapshots.snapshot_spec inside the historical driver; restore it on exit.
        with (patch.object(sys, "argv", argv), patch.object(replay, "gpu_session", existing_group),
              patch.object(snapshots, "layout", physical), patch.object(replay, "timed", collect),
              patch.object(snapshots, "snapshot_spec", snapshots.snapshot_spec)):
            try:
                snapshot_variants.main()
            except Ready:
                pass
    if len(paths) != 1:
        raise RuntimeError(f"v4 capture did not pass the legacy preparation arm on rank {rank}")
    p = paths[0]
    if sum(p.send) != p.sizes[rank] * p.top_k:
        raise ValueError("gate/up lost padded source slots")
    return p
