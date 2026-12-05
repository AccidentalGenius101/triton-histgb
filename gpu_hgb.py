"""GPU judge: histogram gradient boosting classifier in PyTorch + Triton.

Mirrors sklearn.ensemble.HistGradientBoostingClassifier with the hyperparameters
main's AccelGPT probes use (max_iter=300, learning_rate=0.1, max_depth=6,
max_leaf_nodes=31, min_samples_leaf=20, l2=0.0, max_bins=255, multinomial
log-loss), with histogram construction in a Triton kernel (atomic adds) and
split search vectorized in torch. See SPEC_GPU_JUDGE.md.

Known differences from sklearn (inert at current data sizes, see spec):
no early stopping, no missing-value bin (NaN input is rejected).

v3 opt 1 (sync hunt, no growth restructure): histograms carried as one
stacked (3, F, W) tensor (one clone per graph build instead of three,
one stacked copy into the search graph), g/h staged into graph statics
once per tree instead of per build, leaf valuation batched via a
leaf-id index_add_ (one host sync per tree instead of two per leaf).
Math unchanged; see PROFILE_V3.md for why.

v3 opt 2 (range-based growth): one global sample permutation; each
node owns a contiguous range of it. Split search returns device-side
(flat, gain) scalars with NO host sync; candidate gains for all live
leaves are read in ONE stacked .tolist() per selection round.
Partitioning is one stable argsort on the binary split key (no
nonzero, no hidden syncs) executed once per chosen split instead of
speculatively per candidate. Total host syncs per tree drop from ~83
(profile) to ~2 per split + 1 for leaf valuation. Node sample sets and
their internal order are identical to the v2 growth (stable partitions
of arange), so split choices differ only by the usual float-order
noise.

v3 opt 3 (fused prediction): tree walks are Triton kernels — one
launch per tree in fit (was a ~56-launch Python loop with a host sync
per tree), and one stacked-forest kernel scores all trees in a single
launch at predict time (was 1,800 sequential walks; 1,437 ms for 330
rows in the profile). Walk results are the same leaf values; the
forest kernel accumulates each (row, class) cell in the same ascending
tree order as the loop it replaces.

v3 opt 4 (feature-major layout + reduction histogram): Xb is stored
feature-major (F, n) everywhere — node index sets are always sorted,
so histogram row reads are near-coalesced, and the walk kernels index
by row. When the bin count is small (maxb <= 32; the wide token
matrix sits at 8), histogram building switches to a reduction kernel:
per (feature, chunk) program, masked tl.sum partials per bin in
registers and one atomic add per bin instead of one per sample
(microbenchmark, bench_hist2.py: 4.4x the atomic kernel on root
builds, 3.3x on 600-sample children; the atomic kernel stays for
large maxb, where the bin loop would dominate). Dispatch is per build
on node size (>= 512 samples): the captured reduction graph replays a
static full-capacity grid whose dead lanes tax small nodes, while the
atomic graph's cost scales with the node (measured: pure opt 4 lost
3.4 s on wide to exactly that effect; 4b keeps both graphs and picks
per build).
"""
import numpy as np
import torch
import triton
import triton.language as tl

MAXB_CONST = 256  # histogram buffer width; n_bins per feature <= 255 (+guard)


@triton.jit
def _hist_kernel(Xb_ptr, idx_ptr, g_ptr, h_ptr,
                 hg_ptr, hh_ptr, hc_ptr,
                 n_node, NROW,
                 MAXB: tl.constexpr, BLOCK: tl.constexpr):
    # Atomic histogram, feature-major Xb (v3 opt 4): program f owns row f;
    # node index sets are sorted, so row reads are near-coalesced.
    f = tl.program_id(0)
    bg = hg_ptr + f * MAXB
    bh = hh_ptr + f * MAXB
    bc = hc_ptr + f * MAXB
    row = Xb_ptr + f * NROW
    for start in range(0, n_node, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_node
        idx = tl.load(idx_ptr + offs, mask=mask, other=0)
        b = tl.load(row + idx, mask=mask, other=0).to(tl.int32)
        gv = tl.load(g_ptr + idx, mask=mask, other=0.0)
        hv = tl.load(h_ptr + idx, mask=mask, other=0.0)
        tl.atomic_add(bg + b, gv, mask=mask)
        tl.atomic_add(bh + b, hv, mask=mask)
        tl.atomic_add(bc + b, 1.0, mask=mask)


@triton.jit
def _hist_kernel_cap(Xb_ptr, idx_ptr, g_ptr, h_ptr,
                     hg_ptr, hh_ptr, hc_ptr, cnt_ptr,
                     NROW, MAXB: tl.constexpr, BLOCK: tl.constexpr, NCAP: tl.constexpr):
    # CUDA-graph variant: loop bound is the static capacity NCAP; the live
    # sample count is read from device memory so one captured graph serves
    # every node size. Padded lanes are masked out of the atomic adds.
    f = tl.program_id(0)
    cnt = tl.load(cnt_ptr)
    bg = hg_ptr + f * MAXB
    bh = hh_ptr + f * MAXB
    bc = hc_ptr + f * MAXB
    row = Xb_ptr + f * NROW
    for start in range(0, NCAP, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < cnt
        idx = tl.load(idx_ptr + offs, mask=mask, other=0)
        b = tl.load(row + idx, mask=mask, other=0).to(tl.int32)
        gv = tl.load(g_ptr + idx, mask=mask, other=0.0)
        hv = tl.load(h_ptr + idx, mask=mask, other=0.0)
        tl.atomic_add(bg + b, gv, mask=mask)
        tl.atomic_add(bh + b, hv, mask=mask)
        tl.atomic_add(bc + b, 1.0, mask=mask)


@triton.jit
def _hist_red_kernel(Xb_ptr, idx_ptr, g_ptr, h_ptr,
                     hg_ptr, hh_ptr, hc_ptr,
                     n_node, NROW,
                     MAXB: tl.constexpr, BLOCK: tl.constexpr):
    # v3 opt 4 reduction histogram (small MAXB only): program (f, chunk)
    # computes masked tl.sum partials per bin in registers and pays ONE
    # atomic add per bin, instead of one per sample. Microbenchmark on
    # the wide token matrix (MAXB=8): 4.4x the atomic kernel on root
    # builds, 3.3x on 600-sample children (bench_hist2.py).
    f = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < n_node
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    b = tl.load(Xb_ptr + f * NROW + idx, mask=mask, other=0).to(tl.int32)
    gv = tl.load(g_ptr + idx, mask=mask, other=0.0)
    hv = tl.load(h_ptr + idx, mask=mask, other=0.0)
    bg = hg_ptr + f * MAXB
    bh = hh_ptr + f * MAXB
    bc = hc_ptr + f * MAXB
    for bin in range(MAXB):
        m = mask & (b == bin)
        tl.atomic_add(bg + bin, tl.sum(tl.where(m, gv, 0.0)))
        tl.atomic_add(bh + bin, tl.sum(tl.where(m, hv, 0.0)))
        tl.atomic_add(bc + bin, tl.sum(m.to(tl.float32)))


@triton.jit
def _hist_red_kernel_cap(Xb_ptr, idx_ptr, g_ptr, h_ptr,
                         hg_ptr, hh_ptr, hc_ptr, cnt_ptr,
                         NROW, MAXB: tl.constexpr, BLOCK: tl.constexpr):
    # CUDA-graph variant of the reduction kernel: static grid
    # (F, NCAP chunks); the live count is read from device memory.
    f = tl.program_id(0)
    cnt = tl.load(cnt_ptr)
    start = tl.program_id(1) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < cnt
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    b = tl.load(Xb_ptr + f * NROW + idx, mask=mask, other=0).to(tl.int32)
    gv = tl.load(g_ptr + idx, mask=mask, other=0.0)
    hv = tl.load(h_ptr + idx, mask=mask, other=0.0)
    bg = hg_ptr + f * MAXB
    bh = hh_ptr + f * MAXB
    bc = hc_ptr + f * MAXB
    for bin in range(MAXB):
        m = mask & (b == bin)
        tl.atomic_add(bg + bin, tl.sum(tl.where(m, gv, 0.0)))
        tl.atomic_add(bh + bin, tl.sum(tl.where(m, hv, 0.0)))
        tl.atomic_add(bc + bin, tl.sum(m.to(tl.float32)))


@triton.jit
def _walk_kernel(Xb_ptr, feat_ptr, thr_ptr, left_ptr, right_ptr, val_ptr, leaf_ptr,
                 out_ptr, n, NROW, STEPS: tl.constexpr, BLOCK: tl.constexpr):
    # v3 opt 3: one launch walks every sample down one tree (replaces the
    # ~56-launch Python loop). Leaf samples freeze at their leaf; the walk
    # length is bounded by max_depth, passed as STEPS.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    node = tl.zeros([BLOCK], dtype=tl.int32)
    for _ in range(STEPS):
        is_leaf = tl.load(leaf_ptr + node, mask=mask, other=1)
        f = tl.load(feat_ptr + node, mask=mask, other=0)
        f = tl.maximum(f, 0)
        b = tl.load(Xb_ptr + f * NROW + offs, mask=mask, other=0)
        t = tl.load(thr_ptr + node, mask=mask, other=0)
        l = tl.load(left_ptr + node, mask=mask, other=0)
        r = tl.load(right_ptr + node, mask=mask, other=0)
        nxt = tl.where(b <= t, l, r)
        node = tl.where(is_leaf == 1, node, nxt)
    v = tl.load(val_ptr + node, mask=mask, other=0.0)
    tl.store(out_ptr + offs, v, mask=mask)


@triton.jit
def _forest_kernel(Xb_ptr, feat_ptr, thr_ptr, left_ptr, right_ptr, val_ptr, leaf_ptr,
                   out_ptr, n, NROW, T, NMAX, K, LR,
                   STEPS: tl.constexpr, BLOCK: tl.constexpr):
    # v3 opt 3: one launch scores every sample against the whole stacked
    # forest. Trees are stored iter-major, class-minor (class = t % K),
    # and each (row, class) cell is accumulated in ascending tree order,
    # the same order the old per-tree loop used.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    for tt in range(T):
        base = tt * NMAX
        node = tl.zeros([BLOCK], dtype=tl.int32)
        for _ in range(STEPS):
            is_leaf = tl.load(leaf_ptr + base + node, mask=mask, other=1)
            f = tl.load(feat_ptr + base + node, mask=mask, other=0)
            f = tl.maximum(f, 0)
            b = tl.load(Xb_ptr + f * NROW + offs, mask=mask, other=0)
            t = tl.load(thr_ptr + base + node, mask=mask, other=0)
            l = tl.load(left_ptr + base + node, mask=mask, other=0)
            r = tl.load(right_ptr + base + node, mask=mask, other=0)
            nxt = tl.where(b <= t, l, r)
            node = tl.where(is_leaf == 1, node, nxt)
        v = tl.load(val_ptr + base + node, mask=mask, other=0.0)
        out_idx = offs * K + (tt % K)
        cur = tl.load(out_ptr + out_idx, mask=mask, other=0.0)
        tl.store(out_ptr + out_idx, cur + LR * v, mask=mask)


class _Tree:
    __slots__ = ('feat', 'thr', 'left', 'right', 'value', 'is_leaf')

    def __init__(self, feat, thr, left, right, value, is_leaf):
        self.feat, self.thr, self.left, self.right = feat, thr, left, right
        self.value, self.is_leaf = value, is_leaf


class GPUHistGB:
    def __init__(self, max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                 max_depth=6, min_samples_leaf=20, l2_regularization=0.0,
                 max_bins=255, device='cuda:0', use_cuda_graphs=True):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.max_bins = max_bins
        self.device = device
        self.use_cuda_graphs = use_cuda_graphs
        self._graphs_ready = False
        self._gh_staged = False
        self._use_red = False

    # ---------------- binning (v2 opt 1: batched) ----------------
    def _bin(self, X):
        dev = self.device
        n, F = X.shape
        Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
        qs = torch.linspace(0, 1, self.max_bins + 1, device=dev)[1:-1]
        Xs, _ = torch.sort(Xt, dim=0)
        pos = qs * (n - 1)
        lo = pos.floor().long()
        hi = torch.clamp(pos.ceil().long(), max=n - 1)
        frac = (pos - lo.float()).to(Xt.dtype)
        thr_all = Xs[lo] + (Xs[hi] - Xs[lo]) * frac[:, None]  # (Q, F); a+(b-a)f is exact on flat runs, matching torch.quantile
        T = thr_all.t().contiguous()  # (F, Q)
        ne = torch.ones_like(T, dtype=torch.bool)
        ne[:, 1:] = T[:, 1:] != T[:, :-1]
        dest = torch.cumsum(ne.int(), dim=1) - 1
        n_distinct = dest[:, -1] + 1
        Qmax = int(n_distinct.max().item())
        pad = torch.full((F, Qmax), float('inf'), device=dev, dtype=T.dtype)
        pad.scatter_(1, dest, T)
        self.thresholds_padded_ = pad
        self.n_bins_ = (n_distinct + 1).to(torch.int64)
        self.maxb_ = int(self.n_bins_.max().item())  # histogram width adapts (token counts: ~13)
        # v3 opt 4: kernel dispatch — the reduction histogram pays only
        # when the bin loop is short; wide token matrices sit at ~8.
        self._use_red = self.maxb_ <= 32
        Xb = torch.searchsorted(pad, Xt.t().contiguous(), right=True)
        return Xb.to(torch.uint8)  # feature-major (F, n) since v3 opt 4

    def _bin_apply(self, X):
        Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        Xb = torch.searchsorted(self.thresholds_padded_, Xt.t().contiguous(), right=True)
        return Xb.to(torch.uint8)

    # ---------------- histogram + split search (v2 opt 2: subtraction; v3: stacked) ----------------
    def _build_hist(self, Xb, idx, g, h):
        if self._graphs_ready:
            self._sidx[:len(idx)].copy_(idx)
            self._scount.fill_(len(idx))
            if not self._gh_staged:
                self._sg.copy_(g); self._sh.copy_(h)
            # v3 opt 4b: the captured reduction graph replays a static
            # full-capacity grid, which taxes small nodes with dead
            # lanes; the atomic graph's cost scales with node size.
            # Host dispatches per build on the size it already knows.
            if self._use_red and len(idx) >= 512:
                self._graphAred.replay()
            else:
                self._graphA.replay()
            return self._shist.clone()
        dev = self.device
        F = Xb.shape[0]
        W = self.maxb_
        hist = torch.zeros((3, F, W), dtype=torch.float32, device=dev)
        if len(idx) == 0:
            return hist
        if self._use_red and len(idx) >= 512:
            _hist_red_kernel[(F, triton.cdiv(len(idx), 1024))](
                Xb, idx, g, h, hist[0], hist[1], hist[2],
                len(idx), Xb.shape[1], MAXB=W, BLOCK=1024)
        else:
            _hist_kernel[(F,)](Xb, idx, g, h, hist[0], hist[1], hist[2],
                               len(idx), Xb.shape[1], MAXB=W, BLOCK=1024)
        return hist

    def _search(self, hist):
        W = hist.shape[2]
        if W < 2:
            return None
        if self._graphs_ready:
            self._ssearch.copy_(hist)
            self._graphB.replay()
            flat, gv = self._sout.tolist()
            if not np.isfinite(gv) or gv <= 1e-12:
                return None
            flat = int(flat)
            f, t = flat // (W - 1), flat % (W - 1)
            return gv, f, t
        hg, hh, hc = hist[0], hist[1], hist[2]
        dev = self.device
        cG = torch.cumsum(hg, dim=1); cH = torch.cumsum(hh, dim=1); cC = torch.cumsum(hc, dim=1)
        Gt = cG[:, -1:]; Ht = cH[:, -1:]; Ct = cC[:, -1:]
        GL, HL, CL = cG[:, :-1], cH[:, :-1], cC[:, :-1]
        GR, HR, CR = Gt - GL, Ht - HL, Ct - CL
        lam = self.l2_regularization
        gain = (GL * GL / (HL + lam + 1e-10) + GR * GR / (HR + lam + 1e-10)
                - (Gt * Gt / (Ht + lam + 1e-10)).expand_as(GL))
        valid = (CL >= self.min_samples_leaf) & (CR >= self.min_samples_leaf)
        thr_idx = torch.arange(W - 1, device=dev)[None, :]
        valid &= thr_idx < (self.n_bins_ - 1)[:, None]
        gain = torch.where(valid, gain, torch.full_like(gain, -float('inf')))
        flat = int(torch.argmax(gain).item())
        f, t = flat // (W - 1), flat % (W - 1)
        gv = float(gain[f, t].item())
        if not np.isfinite(gv) or gv <= 1e-12:
            return None
        return gv, f, t

    # ---------------- CUDA graphs (v2 opt 3) ----------------
    def _build_body_atomic(self):
        self._shist.zero_()
        _hist_kernel_cap[(self._gF,)](self._sXb, self._sidx, self._sg, self._sh,
                                      self._shist[0], self._shist[1], self._shist[2],
                                      self._scount,
                                      self._gn, MAXB=self._gW, BLOCK=1024, NCAP=self._gn)

    def _build_body_red(self):
        self._shist.zero_()
        _hist_red_kernel_cap[(self._gF, self._gNCHUNKS)](
            self._sXb, self._sidx, self._sg, self._sh,
            self._shist[0], self._shist[1], self._shist[2],
            self._scount, self._gn, MAXB=self._gW, BLOCK=1024)

    def _search_body(self):
        hg, hh, hc = self._ssearch[0], self._ssearch[1], self._ssearch[2]
        cG = torch.cumsum(hg, dim=1); cH = torch.cumsum(hh, dim=1); cC = torch.cumsum(hc, dim=1)
        Gt = cG[:, -1:]; Ht = cH[:, -1:]; Ct = cC[:, -1:]
        GL, HL, CL = cG[:, :-1], cH[:, :-1], cC[:, :-1]
        GR, HR, CR = Gt - GL, Ht - HL, Ct - CL
        lam = self.l2_regularization
        gain = (GL * GL / (HL + lam + 1e-10) + GR * GR / (HR + lam + 1e-10)
                - (Gt * Gt / (Ht + lam + 1e-10)).expand_as(GL))
        valid = (CL >= self.min_samples_leaf) & (CR >= self.min_samples_leaf)
        thr_idx = torch.arange(gain.shape[1], device=self.device)[None, :]
        valid = valid & (thr_idx < (self.n_bins_ - 1)[:, None])
        gain = torch.where(valid, gain, torch.full_like(gain, -float('inf')))
        self._sout[0].copy_(torch.argmax(gain).float())
        self._sout[1].copy_(torch.max(gain))

    def _graphs_setup(self, Xb):
        dev = self.device
        F, n = Xb.shape  # feature-major since v3 opt 4
        W = self.maxb_
        self._gn, self._gF, self._gW = n, F, W
        self._gNCHUNKS = int(triton.cdiv(n, 1024))
        self._sXb = Xb.clone()
        self._sidx = torch.zeros(n, dtype=torch.int64, device=dev)
        self._scount = torch.zeros(1, dtype=torch.int32, device=dev)
        self._sg = torch.zeros(n, dtype=torch.float32, device=dev)
        self._sh = torch.zeros(n, dtype=torch.float32, device=dev)
        self._shist = torch.zeros((3, F, W), dtype=torch.float32, device=dev)
        self._ssearch = torch.zeros((3, F, W), dtype=torch.float32, device=dev)
        self._sout = torch.zeros(2, dtype=torch.float32, device=dev)
        self._sidx.copy_(torch.arange(n, device=dev))
        self._scount.fill_(n)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._build_body_atomic(); self._search_body()
                if self._use_red:
                    self._build_body_red()
        torch.cuda.current_stream().wait_stream(s)
        self._graphA = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graphA):
            self._build_body_atomic()
        if self._use_red:
            self._graphAred = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graphAred):
                self._build_body_red()
        self._graphB = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graphB):
            self._search_body()

    # ---------------- v3 opt 2: device-side search + range partition ----------------
    def _search_dev(self, hist):
        """Best split as a device (2,) tensor [flat, gain]; NO host sync.
        Invalid/no-split is encoded as gain <= 1e-12 or non-finite and is
        filtered by the caller at the batched selection read."""
        W = hist.shape[2]
        if W < 2:
            return None
        if self._graphs_ready:
            self._ssearch.copy_(hist)
            self._graphB.replay()
            return self._sout.clone()
        hg, hh, hc = hist[0], hist[1], hist[2]
        dev = self.device
        cG = torch.cumsum(hg, dim=1); cH = torch.cumsum(hh, dim=1); cC = torch.cumsum(hc, dim=1)
        Gt = cG[:, -1:]; Ht = cH[:, -1:]; Ct = cC[:, -1:]
        GL, HL, CL = cG[:, :-1], cH[:, :-1], cC[:, :-1]
        GR, HR, CR = Gt - GL, Ht - HL, Ct - CL
        lam = self.l2_regularization
        gain = (GL * GL / (HL + lam + 1e-10) + GR * GR / (HR + lam + 1e-10)
                - (Gt * Gt / (Ht + lam + 1e-10)).expand_as(GL))
        valid = (CL >= self.min_samples_leaf) & (CR >= self.min_samples_leaf)
        thr_idx = torch.arange(W - 1, device=dev)[None, :]
        valid &= thr_idx < (self.n_bins_ - 1)[:, None]
        gain = torch.where(valid, gain, torch.full_like(gain, -float('inf')))
        flat_t = torch.argmax(gain)
        return torch.stack([flat_t.float(), gain.view(-1)[flat_t]])

    def _partition(self, Xb, perm, s, e, f, t):
        """Stable-partition perm[s:e] in place by Xb[:, f] <= t (left first).
        One stable argsort on the binary key (radix, ~6 dispatches vs ~14
        for the cumsum scatter of the first opt-2 cut): no nonzero, and
        the only host sync is the caller's read of the returned left size."""
        seg = perm[s:e]
        ki = (Xb[f, seg] > t).to(torch.int32)
        order = torch.argsort(ki, stable=True)
        perm[s:e] = seg[order]
        return (e - s) - ki.sum()

    # ---------------- tree growth (best-first, v3 opt 2: range-based) ----------------
    def _grow_tree(self, Xb, g, h):
        dev = self.device
        n = Xb.shape[1]
        self._gh_staged = False
        if self._graphs_ready:
            self._sg.copy_(g); self._sh.copy_(h)
            self._gh_staged = True
        perm = torch.arange(n, device=dev, dtype=torch.int64)
        # node records: [feat, thr, left, right, value, is_leaf]
        feat = [-1]; thr = [-1]; left = [-1]; right = [-1]
        value = [0.0]; is_leaf = [True]
        ranges = {0: (0, n)}
        hists = {0: self._build_hist(Xb, perm, g, h)}
        depth = {0: 0}
        leaves = {0}
        cands = {}  # nid -> device (2,) [flat, gain]

        def add_cand(nid):
            o = self._search_dev(hists[nid])
            if o is not None:
                cands[nid] = o

        if self.max_depth > 0:
            add_cand(0)
        W = self.maxb_
        while len(leaves) < self.max_leaf_nodes and cands:
            order = list(cands.keys())
            packed = torch.stack([cands[nid] for nid in order])
            vals = packed.tolist()  # ONE sync: every live candidate's gain+flat
            best = None
            for row, nid in zip(vals, order):
                gv = row[1]
                if not np.isfinite(gv) or gv <= 1e-12:
                    cands.pop(nid)  # dead candidate; the leaf stays a leaf
                    continue
                if best is None or gv > best[0]:
                    best = (gv, nid, int(row[0]))
            if best is None:
                break
            _, nid, flat = best
            cands.pop(nid)
            f, t = flat // (W - 1), flat % (W - 1)
            s, e = ranges.pop(nid)
            parent_hist = hists.pop(nid)
            cnt = int(self._partition(Xb, perm, s, e, f, t).item())  # ONE sync
            lid, rid = len(feat), len(feat) + 1
            for _ in range(2):
                feat.append(-1); thr.append(-1); left.append(-1); right.append(-1)
                value.append(0.0); is_leaf.append(True)
            feat[nid] = f; thr[nid] = t; left[nid] = lid; right[nid] = rid
            is_leaf[nid] = False
            leaves.discard(nid); leaves.add(lid); leaves.add(rid)
            ranges[lid] = (s, s + cnt); ranges[rid] = (s + cnt, e)
            depth[lid] = depth[rid] = depth[nid] + 1
            # build the smaller child's histogram; derive the larger by subtraction
            if cnt <= (e - s - cnt):
                hs = self._build_hist(Xb, perm[s:s + cnt], g, h)
                hists[lid] = hs; hists[rid] = parent_hist - hs
            else:
                hs = self._build_hist(Xb, perm[s + cnt:e], g, h)
                hists[rid] = hs; hists[lid] = parent_hist - hs
            for cid, csize in ((lid, cnt), (rid, e - s - cnt)):
                if depth[cid] < self.max_depth and csize >= 2 * self.min_samples_leaf:
                    add_cand(cid)
        # v3 opt 1: batched leaf valuation — one index_add_ + one sync per tree
        lam = self.l2_regularization
        leaf_nids = sorted(leaves)
        leaf_id = torch.empty(n, dtype=torch.int64, device=dev)
        for pos, nid in enumerate(leaf_nids):
            ss, ee = ranges[nid]
            leaf_id[perm[ss:ee]] = pos
        Gv = torch.zeros(len(leaf_nids), dtype=torch.float32, device=dev)
        Hv = torch.zeros_like(Gv)
        Gv.index_add_(0, leaf_id, g); Hv.index_add_(0, leaf_id, h)
        vals = (-Gv / (Hv + lam + 1e-10)).tolist()
        for pos, nid in enumerate(leaf_nids):
            value[nid] = vals[pos]
        t = _Tree(torch.tensor(feat, dtype=torch.int32, device=dev),
                  torch.tensor(thr, dtype=torch.int32, device=dev),
                  torch.tensor(left, dtype=torch.int32, device=dev),
                  torch.tensor(right, dtype=torch.int32, device=dev),
                  torch.tensor(value, dtype=torch.float32, device=dev),
                  torch.tensor(is_leaf, dtype=torch.int8, device=dev))
        return t

    def _walk_steps(self):
        return (self.max_depth + 1) if self.max_depth else 64

    def _tree_predict(self, tree, Xb):
        n = Xb.shape[1]
        out = torch.empty(n, dtype=torch.float32, device=self.device)
        BLOCK = 1024
        _walk_kernel[(triton.cdiv(n, BLOCK),)](
            Xb, tree.feat, tree.thr, tree.left, tree.right, tree.value,
            tree.is_leaf, out, n, Xb.shape[1],
            STEPS=self._walk_steps(), BLOCK=BLOCK)
        return out

    def _build_forest(self):
        dev = self.device
        flat = [t for it in self.trees_ for t in it]
        T = len(flat)
        Nmax = max(int(t.feat.numel()) for t in flat)
        feat = torch.zeros((T, Nmax), dtype=torch.int32, device=dev)
        thr = torch.zeros_like(feat); left = torch.zeros_like(feat)
        right = torch.zeros_like(feat)
        val = torch.zeros((T, Nmax), dtype=torch.float32, device=dev)
        leaf = torch.zeros((T, Nmax), dtype=torch.int8, device=dev)
        for i, t in enumerate(flat):
            m = int(t.feat.numel())
            feat[i, :m] = t.feat; thr[i, :m] = t.thr
            left[i, :m] = t.left; right[i, :m] = t.right
            val[i, :m] = t.value; leaf[i, :m] = t.is_leaf
        self._forest = (feat, thr, left, right, val, leaf)
        self._forest_T = T
        self._forest_Nmax = Nmax

    # ---------------- sklearn-like API ----------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        assert not np.isnan(X).any(), 'GPUHistGB: NaN in X (missing-value bin not implemented)'
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        n = len(X)
        dev = self.device
        Xb = self._bin(X)
        self.Xb_ = Xb
        self._graphs_ready = False
        self._gh_staged = False
        if hasattr(self, '_forest'):
            del self._forest
        if self.use_cuda_graphs and self.maxb_ >= 2:
            try:
                self._graphs_setup(Xb)
                self._graphs_ready = True
                print('GPUHistGB: CUDA graphs ACTIVE', flush=True)
            except Exception as e:
                print(f'GPUHistGB: CUDA graph capture failed ({type(e).__name__}: {e}); eager path', flush=True)
        yt = torch.as_tensor(y_enc, dtype=torch.int64, device=dev)
        counts = torch.bincount(yt, minlength=K).float()
        self.init_scores_ = torch.log(counts / counts.sum())
        scores = self.init_scores_[None, :].expand(n, K).clone()
        self.trees_ = []
        for _ in range(self.max_iter):
            iter_trees = []
            for k in range(K):
                p = torch.softmax(scores, dim=1)[:, k]
                g = p - (yt == k).float()
                h = p * (1.0 - p)
                tree = self._grow_tree(Xb, g.contiguous(), h.contiguous())
                scores[:, k] += self.learning_rate * self._tree_predict(tree, Xb)
                iter_trees.append(tree)
            self.trees_.append(iter_trees)
        return self

    def _raw_scores(self, X):
        Xb = self._bin_apply(X)
        n = Xb.shape[1]
        K = len(self.classes_)
        scores = self.init_scores_[None, :].expand(n, K).clone()
        if not hasattr(self, '_forest'):
            self._build_forest()
        feat, thr, left, right, val, leaf = self._forest
        BLOCK = 256
        _forest_kernel[(triton.cdiv(n, BLOCK),)](
            Xb, feat, thr, left, right, val, leaf, scores,
            n, Xb.shape[1], self._forest_T, self._forest_Nmax, K,
            float(self.learning_rate), STEPS=self._walk_steps(), BLOCK=BLOCK)
        return scores

    def predict_proba(self, X):
        return torch.softmax(self._raw_scores(X), dim=1).cpu().numpy()

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
