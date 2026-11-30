"""Independent source rows and FP32 projections for functional replay of the archived pulls."""


def _marked_rows(source, owners, tokens, epoch, world, capacity):
    """Encode (epoch, owner, token) in base 128, followed by signed column-varying data."""
    import torch

    if type(epoch) is not int or epoch < 0:
        raise ValueError("a marked epoch must be a nonnegative integer")
    width = source.shape[1]
    tag_columns = min(9, width - 1)
    largest_id = ((epoch + 1) * world) * capacity - 1
    if tag_columns < 1 or largest_id.bit_length() > min(63, 7 * tag_columns):
        raise ValueError("source width or integer range cannot encode this marked epoch")

    values = source.new_empty((len(tokens), width))
    columns = torch.arange(width, device=source.device, dtype=torch.int64)
    identity = (epoch * world + owners) * capacity + tokens
    # Bound temporary int64 tensors on large prefills. Both FP16 and BF16 can
    # exactly represent every signed code below, including the power-of-two scale.
    for start in range(0, len(tokens), 256):
        row_ids = identity[start:start + 256, None]
        mixed = (row_ids ^ (row_ids >> 32)) & 0xffffffff
        mixed = ((mixed * 0x45d9f3b) ^ columns) & 0xffffffff
        mixed = ((mixed ^ (mixed >> 16)) * 0x45d9f3b) & 0xffffffff
        mixed = ((mixed ^ (mixed >> 16)) * 0x45d9f3b) & 0xffffffff
        codes = ((mixed ^ (mixed >> 16)) % 251) - 125
        for digit in range(tag_columns):
            codes[:, digit] = ((row_ids[:, 0] >> (7 * digit)) & 127) - 64
        values[start:start + len(row_ids)] = codes.to(source.dtype).mul_(1 / 1024)
    return values


class PullOracle:
    """Inspect a prepared path. For snapshots, supply the gathered original per-rank expert IDs."""

    def __init__(self, paths, arm, rank, *, rank_ids=None):
        import torch

        self.paths = paths
        self.rank = rank
        self.snapshot = arm == "PULL_BLAS_R"
        self.weight = paths.weight

        if self.snapshot:
            if rank_ids is None or len(rank_ids) != len(paths.sizes):
                raise ValueError("snapshot oracle requires original expert IDs for every rank")
            self.source = paths.resident[:len(paths.hidden)]
            self.destination = paths.blas_rows
            self.output = paths.blas_out
            self.world = len(paths.sizes)
            self.capacity = max(paths.sizes)
            local_experts = self.weight.shape[0]
            first_expert = rank * local_experts
            buckets = [[] for _ in range(local_experts)]
            # Visit the original router decisions in source, token, top-k order.
            # Bucketing by actual expert ID gives the library GEMM's expert order
            # independently of the replay's route layout, pointer table and slices.
            for owner, (ids, live, size) in enumerate(zip(rank_ids, paths.live, paths.sizes, strict=True)):
                if not 0 <= live <= size or len(ids) != size:
                    raise ValueError(f"rank {owner} has inconsistent captured token counts")
                for token, choices in enumerate(ids[:live]):
                    for expert in choices:
                        if first_expert <= expert < first_expert + local_experts:
                            buckets[expert - first_expert].append((owner, token))
            self.counts = [len(bucket) for bucket in buckets]
            order = torch.tensor([row for bucket in buckets for row in bucket],
                                 dtype=torch.int64, device=self.source.device).reshape(-1, 2)
            self.owners, self.tokens = order.unbind(dim=1)
        elif arm in ("PULLW_SLT", "PULLR_SLT"):
            self.source, self.destination, self.output = paths.send, paths.recv, paths.out
            self.capacity = len(self.source)
            if paths.m <= 0 or self.capacity % paths.m:
                raise ValueError("grid send buffer does not contain equal per-destination blocks")
            self.world = self.capacity // paths.m
            positions = torch.arange(self.capacity, device=self.source.device, dtype=torch.int64)
            self.owners = positions // paths.m
            self.tokens = rank * paths.m + positions % paths.m
            self.counts = [self.capacity]
        else:
            raise ValueError(f"unknown archived pull arm {arm}")

        if not 0 <= rank < self.world or self.capacity < 1:
            raise ValueError("invalid source rank or empty workload")
        if self.destination.shape != (sum(self.counts), self.source.shape[1]):
            raise ValueError("GEMM input shape disagrees with the independent route")
        if self.output.shape != (sum(self.counts), self.weight.shape[-2]):
            raise ValueError("GEMM output shape disagrees with the independent route")

    def _captured_rows(self):
        # The source for the reference is the original hidden state, separate
        # from the symmetric resident buffer overwritten by the validation run.
        values = self.paths.hidden.clone()
        expected = self.destination.new_empty(self.destination.shape)
        for owner, count in enumerate(self.paths.sizes):
            if count:
                buf = values if owner == self.rank else values.new_empty((count, values.shape[1]))
                self.paths.dist.broadcast(buf, src=owner)
                mask = self.owners == owner
                expected[mask] = buf.index_select(0, self.tokens[mask])
        return values, expected

    def input_and_reference(self, epoch):
        """Return new local source, expected expert/source-ordered input, and direct FP32 output.

        Pass None on all ranks for the original captured activation round (snapshots only).
        No writes to the tested source, copy destination, or output occur here.
        """
        import torch

        if epoch is None:
            if not self.snapshot:
                raise ValueError("only snapshots have a captured activation round")
            values, expected = self._captured_rows()
        else:
            local = torch.arange(len(self.source), device=self.source.device, dtype=torch.int64)
            values = _marked_rows(self.source, torch.full_like(local, self.rank), local,
                                  epoch, self.world, self.capacity)
            expected = _marked_rows(self.source, self.owners, self.tokens, epoch, self.world, self.capacity)

        projection = torch.empty(self.output.shape, dtype=torch.float32, device=self.source.device)
        weights = self.weight if self.snapshot else self.weight.unsqueeze(0)
        precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            with torch.autocast(self.source.device.type, enabled=False):
                for rows, out, weight in zip(expected.split(self.counts), projection.split(self.counts),
                                             weights, strict=True):
                    if len(rows):
                        torch.mm(rows.float(), weight.float().T, out=out)
        finally:
            torch.set_float32_matmul_precision(precision)
        return values, expected, projection
