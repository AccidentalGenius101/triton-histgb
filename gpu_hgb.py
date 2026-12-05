"""GPU judge: histogram gradient boosting classifier in PyTorch + Triton.

Mirrors sklearn.ensemble.HistGradientBoostingClassifier with the hyperparameters
main's AccelGPT probes use (max_iter=300, learning_rate=0.1, max_depth=6,
max_leaf_nodes=31, min_samples_leaf=20, l2=0.0, max_bins=255, multinomial
log-loss), with histogram construction in a Triton kernel (atomic adds) and
split search vectorized in torch. See SPEC_GPU_JUDGE.md.

Known differences from sklearn (inert at current data sizes, see spec):
no early stopping, no missing-value bin (NaN input is rejected).
"""
import numpy as np
import torch
import triton
import triton.language as tl

MAXB_CONST = 256  # histogram buffer width; n_bins per feature <= 255 (+guard)


@triton.jit
def _hist_kernel(Xb_ptr, idx_ptr, g_ptr, h_ptr,
                 hg_ptr, hh_ptr, hc_ptr,
                 n_node, F,
                 MAXB: tl.constexpr, BLOCK: tl.constexpr):
    f = tl.program_id(0)
    bg = hg_ptr + f * MAXB
    bh = hh_ptr + f * MAXB
    bc = hc_ptr + f * MAXB
    for start in range(0, n_node, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_node
        idx = tl.load(idx_ptr + offs, mask=mask, other=0)
        b = tl.load(Xb_ptr + idx * F + f, mask=mask, other=0).to(tl.int32)
        gv = tl.load(g_ptr + idx, mask=mask, other=0.0)
        hv = tl.load(h_ptr + idx, mask=mask, other=0.0)
        tl.atomic_add(bg + b, gv, mask=mask)
        tl.atomic_add(bh + b, hv, mask=mask)
        tl.atomic_add(bc + b, 1.0, mask=mask)


@triton.jit
def _hist_kernel_cap(Xb_ptr, idx_ptr, g_ptr, h_ptr,
                     hg_ptr, hh_ptr, hc_ptr, cnt_ptr,
                     F, MAXB: tl.constexpr, BLOCK: tl.constexpr, NCAP: tl.constexpr):
    # CUDA-graph variant: loop bound is the static capacity NCAP; the live
    # sample count is read from device memory so one captured graph serves
    # every node size. Padded lanes are masked out of the atomic adds.
    f = tl.program_id(0)
    cnt = tl.load(cnt_ptr)
    bg = hg_ptr + f * MAXB
    bh = hh_ptr + f * MAXB
    bc = hc_ptr + f * MAXB
    for start in range(0, NCAP, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < cnt
        idx = tl.load(idx_ptr + offs, mask=mask, other=0)
        b = tl.load(Xb_ptr + idx * F + f, mask=mask, other=0).to(tl.int32)
        gv = tl.load(g_ptr + idx, mask=mask, other=0.0)
        hv = tl.load(h_ptr + idx, mask=mask, other=0.0)
        tl.atomic_add(bg + b, gv, mask=mask)
        tl.atomic_add(bh + b, hv, mask=mask)
        tl.atomic_add(bc + b, 1.0, mask=mask)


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
        Xb = torch.searchsorted(pad, Xt.t().contiguous(), right=True)
        return Xb.t().contiguous().to(torch.uint8)

    def _bin_apply(self, X):
        Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        Xb = torch.searchsorted(self.thresholds_padded_, Xt.t().contiguous(), right=True)
        return Xb.t().contiguous().to(torch.uint8)

    # ---------------- histogram + split search (v2 opt 2: subtraction) ----------------
    def _build_hist(self, Xb, idx, g, h):
        if self._graphs_ready:
            self._sidx[:len(idx)].copy_(idx)
            self._scount.fill_(len(idx))
            self._sg.copy_(g); self._sh.copy_(h)
            self._graphA.replay()
            return self._shg.clone(), self._shh.clone(), self._shc.clone()
        dev = self.device
        F = Xb.shape[1]
        W = self.maxb_
        hg = torch.zeros((F, W), dtype=torch.float32, device=dev)
        hh = torch.zeros_like(hg); hc = torch.zeros_like(hg)
        _hist_kernel[(F,)](Xb, idx, g, h, hg, hh, hc,
                           len(idx), F, MAXB=W, BLOCK=1024)
        return hg, hh, hc

    def _search(self, hg, hh, hc):
        W = hg.shape[1]
        if W < 2:
            return None
        if self._graphs_ready:
            self._shg.copy_(hg); self._shh.copy_(hh); self._shc.copy_(hc)
            self._graphB.replay()
            flat, gv = self._sout.tolist()
            if not np.isfinite(gv) or gv <= 1e-12:
                return None
            flat = int(flat)
            f, t = flat // (W - 1), flat % (W - 1)
            return gv, f, t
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
    def _build_body(self):
        self._shg.zero_(); self._shh.zero_(); self._shc.zero_()
        _hist_kernel_cap[(self._gF,)](self._sXb, self._sidx, self._sg, self._sh,
                                      self._shg, self._shh, self._shc, self._scount,
                                      self._gF, MAXB=self._gW, BLOCK=1024, NCAP=self._gn)

    def _search_body(self):
        hg, hh, hc = self._shg, self._shh, self._shc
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
        n, F = Xb.shape
        W = self.maxb_
        self._gn, self._gF, self._gW = n, F, W
        self._sXb = Xb.clone()
        self._sidx = torch.zeros(n, dtype=torch.int64, device=dev)
        self._scount = torch.zeros(1, dtype=torch.int32, device=dev)
        self._sg = torch.zeros(n, dtype=torch.float32, device=dev)
        self._sh = torch.zeros(n, dtype=torch.float32, device=dev)
        self._shg = torch.zeros((F, W), dtype=torch.float32, device=dev)
        self._shh = torch.zeros_like(self._shg); self._shc = torch.zeros_like(self._shg)
        self._sout = torch.zeros(2, dtype=torch.float32, device=dev)
        self._sidx.copy_(torch.arange(n, device=dev))
        self._scount.fill_(n)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._build_body(); self._search_body()
        torch.cuda.current_stream().wait_stream(s)
        self._graphA = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graphA):
            self._build_body()
        self._graphB = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graphB):
            self._search_body()

    def _candidate(self, Xb, idx, hist):
        s = self._search(*hist)
        if s is None:
            return None
        gv, f, t = s
        col = Xb[idx, f]
        left_mask = col <= t
        return gv, f, t, idx[left_mask], idx[~left_mask], hist

    # ---------------- tree growth (best-first) ----------------
    def _grow_tree(self, Xb, g, h):
        dev = self.device
        n = Xb.shape[0]
        all_idx = torch.arange(n, device=dev, dtype=torch.int64)
        # node records: [feat, thr, left, right, value, is_leaf]
        feat = [-1]; thr = [-1]; left = [-1]; right = [-1]
        value = [0.0]; is_leaf = [True]
        leaves = {0: all_idx}
        splits = {}
        c = self._candidate(Xb, all_idx, self._build_hist(Xb, all_idx, g, h))
        if c is not None:
            splits[0] = c
        depth = {0: 0}
        while len(leaves) < self.max_leaf_nodes:
            cand = [(s[0], nid) for nid, s in splits.items() if depth[nid] < self.max_depth]
            if not cand:
                break
            _, nid = max(cand)
            gv, f, t, li, ri, parent_hist = splits.pop(nid)
            lid, rid = len(feat), len(feat) + 1
            for _ in range(2):
                feat.append(-1); thr.append(-1); left.append(-1); right.append(-1)
                value.append(0.0); is_leaf.append(True)
            feat[nid] = f; thr[nid] = t; left[nid] = lid; right[nid] = rid
            is_leaf[nid] = False
            leaves.pop(nid)
            leaves[lid] = li; leaves[rid] = ri
            depth[lid] = depth[rid] = depth[nid] + 1
            elig = {cid: depth[cid] < self.max_depth and len(cidx) >= 2 * self.min_samples_leaf
                    for cid, cidx in ((lid, li), (rid, ri))}
            if elig[lid] and elig[rid]:
                # build the smaller child's histogram; derive the larger by subtraction
                if len(li) <= len(ri):
                    hs = self._build_hist(Xb, li, g, h)
                    hists = {lid: hs, rid: tuple(P - S for P, S in zip(parent_hist, hs))}
                else:
                    hs = self._build_hist(Xb, ri, g, h)
                    hists = {rid: hs, lid: tuple(P - S for P, S in zip(parent_hist, hs))}
                for cid, cidx in ((lid, li), (rid, ri)):
                    c = self._candidate(Xb, cidx, hists[cid])
                    if c is not None:
                        splits[cid] = c
            else:
                for cid, cidx in ((lid, li), (rid, ri)):
                    if elig[cid]:
                        c = self._candidate(Xb, cidx, self._build_hist(Xb, cidx, g, h))
                        if c is not None:
                            splits[cid] = c
        lam = self.l2_regularization
        for nid, idx in leaves.items():
            G = float(g[idx].sum().item()); H = float(h[idx].sum().item())
            value[nid] = -G / (H + lam + 1e-10)
        t = _Tree(torch.tensor(feat, dtype=torch.int64, device=dev),
                  torch.tensor(thr, dtype=torch.int64, device=dev),
                  torch.tensor(left, dtype=torch.int64, device=dev),
                  torch.tensor(right, dtype=torch.int64, device=dev),
                  torch.tensor(value, dtype=torch.float32, device=dev),
                  torch.tensor(is_leaf, dtype=torch.bool, device=dev))
        return t

    def _tree_predict(self, tree, Xb):
        dev = self.device
        n = Xb.shape[0]
        node = torch.zeros(n, dtype=torch.int64, device=dev)
        rows = torch.arange(n, device=dev)
        for _ in range(64):
            leaf_here = tree.is_leaf[node]
            if bool(leaf_here.all()):
                break
            f = torch.clamp(tree.feat[node], min=0)
            go_left = Xb[rows, f] <= tree.thr[node]
            nxt = torch.where(go_left, tree.left[node], tree.right[node])
            node = torch.where(leaf_here, node, nxt)
        return tree.value[node]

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
        n = Xb.shape[0]
        K = len(self.classes_)
        scores = torch.zeros((n, K), dtype=torch.float32, device=self.device)
        scores += self.init_scores_[None, :]
        for iter_trees in self.trees_:
            for k, tree in enumerate(iter_trees):
                scores[:, k] += self.learning_rate * self._tree_predict(tree, Xb)
        return scores

    def predict_proba(self, X):
        return torch.softmax(self._raw_scores(X), dim=1).cpu().numpy()

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
