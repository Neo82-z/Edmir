"""Whole-layer candidate execution. Each returned callable issues one complete distributed layer."""
import torch

ARMS = ("STAGED", "PULL", "INPLACE_SMALL_A", "INPLACE_SMALL_B", "INPLACE_LARGE_A", "INPLACE_LARGE_B")
FIRST = {
    "STAGED":"BNEW_BLAS_R", "PULL":"PULL_BLAS_R",
    "INPLACE_SMALL_A":"D_GATHER16_Q8_G2_K64_W_R", "INPLACE_SMALL_B":"D_GATHER16_Q8_G2_K64_W_R",
    "INPLACE_LARGE_A":"D_GATHER64_Q1_G4_K64_W_R", "INPLACE_LARGE_B":"D_GATHER64_Q1_G4_K64_W_R",
}


def _activate(out, gate_up):
    if out.device.type == "cuda":
        from vllm import _custom_ops  # register the locked extension's BF16 fused activation
        torch.ops._C.silu_and_mul(out, gate_up)
    else:
        gate, up = gate_up.float().chunk(2, dim=1)
        out.copy_(torch.nn.functional.silu(gate) * up)


class Shared:
    def __init__(self, ctx):
        self.path = p = ctx.paths
        self.group = ctx.group
        p.blas_setup()
        # Allocate/publish one symmetric resident buffer during setup. Both the staged
        # input and the peer view subsequently refer to this same per-rank allocation.
        p.source("D_GATHER")
        p.hidden = p.resident[:p.sizes[p.rank]]
        self.down = ctx.extra["down_weights"].to(p.device).contiguous()
        self.down_t = self.down.transpose(1,2).contiguous()
        self.weights = ctx.source["router_weights"].to(p.device).contiguous()
        local, self.k, self.mid = self.down.shape
        if (self.weights.shape != (p.sizes[p.rank],p.top_k) or local != len(p.expert_counts)
                or self.weights.dtype != torch.float32 or self.down.dtype != torch.bfloat16
                or self.mid*2 != p.output.shape[1] or self.k != p.hidden.shape[1]):
            raise ValueError("v4 input, expert weights and physical-slot contract disagree")
        rows = len(p.output)
        self.active = p.hidden.new_empty((rows,self.mid))
        self.active_expert = torch.empty_like(self.active)
        self.down_expert = p.hidden.new_empty((rows,self.k))
        self.down_by_source = torch.empty_like(self.down_expert)
        self.returned = p.hidden.new_empty((sum(p.send),self.k))
        self.y = torch.empty_like(p.hidden)
        # Destination-side per-expert position -> source-major output row. This map
        # supplies an indexed input AND output to the B down projection.
        self.expert_to_source = p.blas_index
        self.out_idx = self.expert_to_source.to(torch.int32)
        from variant_kernels import WIDE
        if self.mid % WIDE or self.mid % 32:
            raise ValueError("down projection requires captured widths divisible by WIDE and BK")
        self.held = self.expert_to_source * (self.mid//WIDE)
        work = []
        for start, count, e in p.blas_slices:
            work.extend((i, start+count, e) for i in range(start, start+count, 64))
        self.work = torch.tensor(work,device=p.device,dtype=torch.int32).reshape(-1,3)
        # Return all-to-all receives one owner block in the same order as that owner
        # originally received this source's (expert, token, top-k slot) assignments.
        src_slots = [t*p.top_k+s for owner in p.routes[p.rank] for expert in owner for t,s in expert]
        if sorted(src_slots) != list(range(len(p.hidden)*p.top_k)):
            raise ValueError("combine table must cover each physical token and slot once")
        ids = ctx.source["ids"].reshape(-1).tolist()
        # Independently enumerate physical source slots by destination owner and expert;
        # Python's stable sort retains original token/slot order within an expert.
        if src_slots != sorted(range(len(ids)),key=ids.__getitem__):
            raise ValueError("return permutation disagrees with captured source top-k IDs")
        inverse = [0]*len(src_slots)
        for row, slot in enumerate(src_slots):
            inverse[slot] = row
        self.inverse = torch.tensor(inverse,device=p.device,dtype=torch.long)
        self.slots = p.hidden.new_empty((len(src_slots),self.k))
        self.weighted = torch.empty((*self.weights.shape,self.k),device=p.device,dtype=torch.float32)
        self.accum = torch.empty_like(self.y,dtype=torch.float32)
        from balanced import ConsumerGraphs
        from replay import spread
        post = ConsumerGraphs(torch, lambda issue: spread(issue, ctx.group))
        post.prepare({"combine":self.weighted_sum}, group="combine")
        if post.launch_mode("combine") != "graph":
            raise RuntimeError(f"local combine graph capture failed: {post.errors}")
        self.combine_graph = post.graphs["combine"]
        self.local_graphs = {}
        self.expected_rows = None

    def weighted_sum(self):
        # Every path receives the same owner-major exchange layout. Restore physical
        # token/slot order, multiply by the captured FP32 gate weights, accumulate in
        # FP32 and round once on writeback to the original BF16 source interface.
        torch.index_select(self.returned,0,self.inverse,out=self.slots)
        torch.mul(self.slots.view(*self.weights.shape,self.k),self.weights[:,:,None],out=self.weighted)
        torch.sum(self.weighted,dim=1,out=self.accum)
        self.y.copy_(self.accum)

    def ready_inputs(self):
        """Independent construction for admission only: source activations in expert-major order."""
        if self.expected_rows is None:
            p = self.path
            sources = []
            for i, size in enumerate(p.sizes):
                hidden = p.hidden if i==p.rank else p.hidden.new_empty((size,self.k))
                if size:
                    p.dist.broadcast(hidden, src=i)
                sources.append(hidden)
            pieces = []
            for expert in range(len(p.expert_counts)):
                for src, source_routes in enumerate(p.routes):
                    tokens = [t for t,_ in source_routes[p.rank][expert]]
                    if tokens:
                        pieces.append(sources[src].index_select(0,torch.tensor(tokens,device=p.device)))
            self.expected_rows = torch.cat(pieces) if pieces else p.hidden.new_empty((0,self.k))
        return self.expected_rows


class Candidate:
    def __init__(self, arm, common):
        from balanced import ConsumerGraphs
        from replay import spread
        self.arm, self.base, self.c = arm, FIRST[arm], common
        p = common.path
        p.prepare_graphs([self.base])
        if p.graphs.launch_mode(self.base) != "graph":
            raise RuntimeError(f"gate/up graph capture failed for {self.base}: {p.graphs.errors}")
        # The tail graph contains activation, any explicitly required regrouping,
        # all down projections and, if necessary, scatter back to source order.
        # The outbound collective must remain outside this local graph.
        kind = "B" if arm.endswith("_B") else "A" if arm.endswith("_A") else "expert"
        if kind not in common.local_graphs:
            g = ConsumerGraphs(torch, lambda issue: spread(issue, common.group))
            g.prepare({kind: self._local}, group=kind)
            if g.launch_mode(kind) != "graph":
                raise RuntimeError(f"local {kind} graph capture failed: {g.errors}")
            common.local_graphs[kind] = g.graphs[kind]
        self.graph = common.local_graphs[kind]

    def _local(self):
        from variant_kernels import WIDE, launch_rows
        c = self.c
        p = c.path
        if not len(p.output):
            return
        primary = p.output if self.arm.startswith("INPLACE") else p.blas_out
        _activate(c.active,primary)
        if self.arm.endswith("_B"):
            launch_rows(c.active, c.held, c.out_idx, c.down, c.down_by_source, None,
                        c.work,c.mid,1,64,2,32,WIDE)
            return
        active = c.active
        if self.arm.endswith("_A"):
            torch.index_select(active,0,c.expert_to_source,out=c.active_expert)
            active = c.active_expert
        for start,count,e in p.blas_slices:
            torch.mm(active[start:start+count],c.down_t[e],out=c.down_expert[start:start+count])
        c.down_by_source.index_copy_(0,c.expert_to_source,c.down_expert)

    def __call__(self):
        c = self.c
        p = c.path
        p.run(self.base)
        self.graph.replay()
        p.dist.all_to_all_single(c.returned, c.down_by_source, p.send, p.receive)
        c.combine_graph.replay()
        return c.y

    def poison(self):
        """Outside the timed region, before functional admission for this arm."""
        c = self.c
        p = c.path
        for t in (p.output,p.blas_rows,p.blas_out,p.staged,c.active,c.active_expert,c.down_expert,
                  c.down_by_source,c.returned,c.slots,c.weighted,c.accum,c.y):
            t.fill_(float("nan"))

    def check_rows(self):
        """Outside timing, after __call__. All ranks enter, including empty sources."""
        c = self.c
        p = c.path
        expected_rows = c.ready_inputs()
        same = lambda a,b: bool(torch.equal(a.view(torch.int16),b.view(torch.int16)))
        detail = {"return_token_slot_rows": same(c.slots,c.returned.index_select(0,c.inverse))}
        if self.arm in ("STAGED","PULL"):
            detail["expert_ordered_input"] = same(p.blas_rows,expected_rows)
        if self.arm.endswith("_A"):
            detail["activation_regroup"] = same(c.active_expert,c.active.index_select(0,c.expert_to_source))
        if not self.arm.endswith("_B"):
            detail["down_return_order"] = same(c.down_by_source.index_select(0,c.expert_to_source),c.down_expert)
        # Independent inverse of each destination's expert-major ordering.
        offset = 0
        positions = [[] for _ in p.expert_counts]
        for source in p.routes:
            for e, tokens in enumerate(source[p.rank]):
                for _token,_slot in tokens:
                    positions[e].append(offset)
                    offset += 1
        expected = [v for expert in positions for v in expert]
        detail["expert_row_indices"] = (c.expert_to_source.tolist() == expected)
        if self.arm.endswith("_B"):
            from variant_kernels import WIDE
            detail["indexed_down_addresses"] = (c.held.tolist() == [v*(c.mid//WIDE) for v in expected]
                                                  and c.out_idx.tolist()==expected)
        detail["passed"] = all(detail.values())
        return detail


def build(arm, ctx):
    if arm not in ARMS:
        raise ValueError(f"unknown whole-layer candidate {arm}")
    p = ctx.paths
    if not hasattr(p,"_full_layer_candidates"):
        p._full_layer_candidates = Shared(ctx)
    return Candidate(arm,p._full_layer_candidates)
