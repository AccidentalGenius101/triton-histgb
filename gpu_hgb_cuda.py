"""Compiled-CUDA HistGradientBoosting judge (see SPEC_CUDA.md).

Same sklearn-like surface as gpu_hgb.GPUHistGB, but fit() is ONE call
into a CUDA C++ extension (hgb_cuda.cu) that runs the whole boosting
loop natively -- no Python orchestration, no per-node host syncs.

Two modes, one codebase (Gabriel's two-branch decision, 2026-12-05):
  mode='faithful'  (default) sklearn semantics exactly: best-first
                   growth, sklearn gain/leaf formulas, lambda=0,
                   min_samples_leaf count floor (default 20), dense
                   histograms. Judged by the parity gate.
  mode='optimized' semantics free: leaf regularization lambda>0
                   (default 1.0), min_child_weight hessian floor
                   (default 1.0) as the binding split constraint
                   (count floor defaults to 1), sparse nonzero-list
                   histograms with bin-0-by-subtraction when the
                   binned matrix is < 50% dense. v2 adds exact EFB
                   feature bundling (conflict budget 0) on top of the
                   sparse path. Judged by the BENCH_RIVALS table, not
                   by parity.

v5 adds, inside optimized mode only, multiclass='softmax': all K
classes' gradients are computed ONCE per iteration from the shared
iteration-start scores and one tree per class is grown from them
(Jacobi updates -- the LightGBM / XGBoost multiclass structure),
vs multiclass='sequential', which recomputes each
class's gradients from the current scores after the previous
class's tree of the same iteration has been applied.

Binning is gpu_hgb v3's exact torch implementation (quantile
thresholds with torch.quantile-compatible interpolation), shared by
both modes.
"""
import numpy as np
import torch

try:  # installed library: the build loader ships inside the package
    from triton_histgb import _cuda_build as build_ext
except Exception:  # running from a source tree next to build_ext.py
    import build_ext

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        _EXT = build_ext.load_ext()
    return _EXT


def _greedy_bundles(active, nnz, n_bins):
    """Greedy EFB bundling at conflict budget 0 (exact): features are
    processed in descending activity and join the first bundle whose
    active-row union they do not intersect. Returns (bundle_of,
    bundle_off, bundle_start, total_width) or (None, None, None, 0)
    when bundling gains nothing. Bundle offsets pack each feature's
    kept bins (all bins except its skip bin) contiguously, with bin 0
    of the bundle reserved for 'no member active'."""
    F, n = active.shape
    order = np.argsort(-nnz, kind='stable')
    unions = []
    members = []
    bundle_of = np.full(F, -1, dtype=np.int64)
    for f in order:
        a = active[f]
        placed = -1
        for b in range(len(unions)):
            if not np.any(a & unions[b]):
                placed = b
                break
        if placed < 0:
            unions.append(a.copy())
            members.append([])
            placed = len(unions) - 1
        else:
            unions[placed] |= a
        bundle_of[f] = placed
        members[placed].append(int(f))
    B = len(members)
    if B >= F:
        return None, None, None, 0
    bundle_off = np.zeros(F, dtype=np.int64)
    bundle_start = np.zeros(B, dtype=np.int64)
    pos = 0
    for b, mem in enumerate(members):
        bundle_start[b] = pos
        off = 1
        for f in mem:
            bundle_off[f] = off
            off += int(n_bins[f]) - 1
        pos += off
    return bundle_of, bundle_off, bundle_start, int(pos)


class GPUHistGBCuda:
    def __init__(self, max_iter=300, learning_rate=0.1, max_leaf_nodes=31,
                 max_depth=6, min_samples_leaf=None, l2_regularization=None,
                 min_child_weight=1.0, max_bins=255, mode='faithful',
                 use_bundling=True, device='cuda:0', device_binning=True,
                 device_growth=False, shard_devices=None,
                 deterministic=True, multiclass=None):
        assert mode in ('faithful', 'optimized'), mode
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.max_depth = max_depth
        self.max_bins = max_bins
        self.mode = mode
        self.device = device
        self.use_bundling = use_bundling
        # v3 levers: on-device binning (lever 1), device-side growth
        # for the faithful path (lever 3), two-GPU class sharding for
        # optimized mode (lever 2, opt-in device list).
        self.device_binning = device_binning
        self.device_growth = device_growth
        self.shard_devices = shard_devices
        # v4: deterministic mode — fixed-point (int64) histogram
        # accumulation makes fits bit-identical across runs.
        # LIBRARY DEFAULT (0.2.0): deterministic=True. A judge that
        # cannot repeat itself is not a judge; the filed price is
        # +4-10% fit time (RESULTS_CUDA_V4). The research copy in
        # cuda/ keeps the historical default False.
        self.deterministic = deterministic
        # v5: multiclass construction (only optimized mode has the
        # choice; faithful keeps the sequential sklearn order).
        # Default (None) resolves to 'sequential' for faithful and
        # 'softmax' for optimized: the v5 enlarged exam (RESULTS_
        # CUDA_V5.md) put softmax first on the tuning floor and the
        # confirmation split did not contradict it, so softmax is
        # the shipped optimized construction; lambda / mcw defaults
        # are unchanged from v4 (1.0 / 1.0).
        assert multiclass in (None, 'sequential', 'softmax'), multiclass
        if multiclass is None:
            multiclass = 'sequential' if mode == 'faithful' else 'softmax'
        if mode == 'faithful':
            assert multiclass == 'sequential', \
                'faithful is sequential by definition'
        self.multiclass = multiclass
        if mode == 'faithful':
            self.min_samples_leaf = 20 if min_samples_leaf is None else min_samples_leaf
            self.l2_regularization = 0.0
            self.min_child_weight = 0.0
            self._use_mcw = False
            self._use_sparse = False
        else:
            self.min_samples_leaf = 1 if min_samples_leaf is None else min_samples_leaf
            self.l2_regularization = 1.0 if l2_regularization is None else l2_regularization
            self.min_child_weight = min_child_weight
            self._use_mcw = True
            self._use_sparse = True

    # ---------------- binning ----------------
    def _bin(self, X):
        # v3 lever 1: on-device binning in the extension (bitwise
        # identical thresholds/bins to the torch path below; the
        # shared-memory sort caps n at 8192, above which we fall back).
        n = X.shape[0]
        if self.device_binning and n <= 8192:
            Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
            qs = torch.linspace(0, 1, self.max_bins + 1,
                                device=self.device)[1:-1].contiguous()
            Xb, pad, nb = _ext().bin_matrix(Xt.contiguous(), qs)
            self.thresholds_padded_ = pad
            self.n_bins_ = nb.to(torch.int64)
            self.maxb_ = int(self.n_bins_.max().item())
            return Xb
        return self._bin_torch(X)

    # binning (verbatim from gpu_hgb v3) -- legacy/fallback path
    def _bin_torch(self, X):
        dev = self.device
        n, F = X.shape
        Xt = torch.as_tensor(X, dtype=torch.float32, device=dev)
        qs = torch.linspace(0, 1, self.max_bins + 1, device=dev)[1:-1]
        Xs, _ = torch.sort(Xt, dim=0)
        pos = qs * (n - 1)
        lo = pos.floor().long()
        hi = torch.clamp(pos.ceil().long(), max=n - 1)
        frac = (pos - lo.float()).to(Xt.dtype)
        thr_all = Xs[lo] + (Xs[hi] - Xs[lo]) * frac[:, None]
        T = thr_all.t().contiguous()
        ne = torch.ones_like(T, dtype=torch.bool)
        ne[:, 1:] = T[:, 1:] != T[:, :-1]
        dest = torch.cumsum(ne.int(), dim=1) - 1
        n_distinct = dest[:, -1] + 1
        Qmax = int(n_distinct.max().item())
        pad = torch.full((F, Qmax), float('inf'), device=dev, dtype=T.dtype)
        pad.scatter_(1, dest, T)
        self.thresholds_padded_ = pad
        self.n_bins_ = (n_distinct + 1).to(torch.int64)
        self.maxb_ = int(self.n_bins_.max().item())
        Xb = torch.searchsorted(pad, Xt.t().contiguous(), right=True)
        return Xb.to(torch.uint8)  # feature-major (F, n)

    def _bin_apply(self, X):
        Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        Xb = torch.searchsorted(self.thresholds_padded_, Xt.t().contiguous(), right=True)
        return Xb.to(torch.uint8)

    def _walk_steps(self):
        return (self.max_depth + 1) if self.max_depth else 64

    # ---------------- sklearn-like API ----------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        assert not np.isnan(X).any(), 'GPUHistGBCuda: NaN in X (missing-value bin not implemented)'
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        K = len(self.classes_)
        Xb = self._bin(X)
        self.Xb_ = Xb
        yt = torch.as_tensor(y_enc, dtype=torch.int32, device=self.device)
        # per-feature skip bin for the sparse path: the bin holding raw
        # value 0 (the modal bin of a count feature; quantile dedup can
        # push it above bin 0), clamped to the feature's real bins.
        zeros = torch.zeros((X.shape[1], 1), dtype=torch.float32, device=self.device)
        skip = torch.searchsorted(self.thresholds_padded_, zeros, right=True).flatten()
        skip = torch.minimum(skip, self.n_bins_ - 1).to(torch.int32)
        self.skip_bins_ = skip
        # EFB bundling (optimized mode only): engages only when the
        # same density gate the extension applies says sparse.
        use_bundled = False
        total_width = 0
        if self.mode == 'optimized' and self._use_sparse and self.use_bundling:
            Xb_np = Xb.cpu().numpy()
            skip_np = skip.cpu().numpy()
            nb_np = self.n_bins_.cpu().numpy().astype(np.int64)
            active = (Xb_np != skip_np[:, None])
            nnz = active.sum(axis=1)
            if 0 < int(nnz.sum()) * 2 < Xb_np.shape[0] * Xb_np.shape[1]:
                b_of, b_off, b_start, total_width = _greedy_bundles(
                    active, nnz, nb_np)
                use_bundled = b_of is not None
        if use_bundled:
            b_of_t = torch.as_tensor(b_of, dtype=torch.int32, device=self.device)
            b_off_t = torch.as_tensor(b_off, dtype=torch.int32, device=self.device)
            b_start_t = torch.as_tensor(b_start, dtype=torch.int32,
                                        device=self.device)
            self.bundle_count_ = int(len(b_start))
        else:
            b_of_t = torch.zeros(1, dtype=torch.int32, device=self.device)
            b_off_t = torch.zeros(1, dtype=torch.int32, device=self.device)
            b_start_t = torch.zeros(1, dtype=torch.int32, device=self.device)
            self.bundle_count_ = 0
        if (self.shard_devices and self.mode == 'optimized' and K > 1
                and len(self.shard_devices) > 1):
            return self._fit_sharded(
                X, y_enc, K, Xb, skip, yt, use_bundled, total_width,
                b_of_t, b_off_t, b_start_t)
        if self.multiclass == 'softmax' and K > 1:
            return self._fit_softmax(
                X, y_enc, K, Xb, skip, yt, use_bundled, total_width,
                b_of_t, b_off_t, b_start_t)
        out = _ext().fit_forest(
            Xb.contiguous(), self.n_bins_.to(torch.int32).contiguous(),
            skip.contiguous(), yt,
            K, self.max_iter, float(self.learning_rate),
            self.max_leaf_nodes, self.max_depth, self.min_samples_leaf,
            float(self.l2_regularization), float(self.min_child_weight),
            self._use_mcw, self._use_sparse,
            b_of_t, b_off_t, b_start_t, int(total_width), bool(use_bundled),
            int(self.device_growth), bool(self.deterministic))
        (self._feat, self._thr, self._left, self._right, self._val,
         self._leaf, self.init_scores_) = out
        return self

    def _fit_softmax(self, X, y_enc, K, Xb, skip, yt, use_bundled,
                     total_width, b_of_t, b_off_t, b_start_t):
        """v5: true softmax multiclass (optimized mode only).

        Per boosting iteration, ALL classes' gradients/hessians are
        computed once from the frozen iteration-start scores and one
        tree per class is grown from those shared gradients (Jacobi
        updates), via the same grow_class_trees frozen-score path the
        two-GPU sharded mode uses, here on a single device with the
        full class list. The forest is assembled in canonical
        (iter, class) order, so predict is unchanged.
        """
        ext = _ext()
        dev = self.device
        n = X.shape[0]
        NMAX = max(2, 2 * self.max_leaf_nodes)
        T = self.max_iter * K
        nb32 = self.n_bins_.to(torch.int32).contiguous()
        with torch.cuda.device(dev):
            if self.maxb_ >= 2:
                nz = ext.build_nz(Xb.contiguous(), skip, b_of_t,
                                  bool(use_bundled))
                nz = tuple(t.contiguous() for t in nz)
                pre = 1 if nz[0].numel() > 0 else 0
            else:
                empty = torch.empty(0, dtype=torch.int32, device=dev)
                emptyu = torch.empty(0, dtype=torch.uint8, device=dev)
                nz, pre = (empty, emptyu, empty, empty), 0
        cnt = np.bincount(y_enc, minlength=K).astype(np.float64)
        init = np.log(cnt / cnt.sum()).astype(np.float32)
        scores = np.repeat(init[None, :], n, axis=0)
        feat = np.zeros((T, NMAX), np.int32)
        thr = np.zeros((T, NMAX), np.int32)
        left = np.zeros((T, NMAX), np.int32)
        right = np.zeros((T, NMAX), np.int32)
        val = np.zeros((T, NMAX), np.float32)
        leaf = np.zeros((T, NMAX), np.int32)
        classes = list(range(K))
        for it in range(self.max_iter):
            with torch.cuda.device(dev):
                frozen = torch.as_tensor(scores, dtype=torch.float32,
                                         device=dev)
                out = ext.grow_class_trees(
                    Xb.contiguous(), nb32.contiguous(), skip.contiguous(),
                    yt, frozen, classes, K,
                    self.max_leaf_nodes, self.max_depth,
                    self.min_samples_leaf,
                    float(self.learning_rate), float(self.l2_regularization),
                    float(self.min_child_weight), self._use_mcw,
                    self._use_sparse, b_of_t, b_off_t, b_start_t,
                    int(total_width), bool(use_bundled),
                    nz[0], nz[1], nz[2], nz[3], pre,
                    bool(self.deterministic))
            ft, tt, lt, rt, vt, lf = [t.cpu().numpy() for t in out[:6]]
            delta = out[6].cpu().numpy()
            for j, k in enumerate(classes):
                base = it * K + k
                feat[base] = ft[j]; thr[base] = tt[j]
                left[base] = lt[j]; right[base] = rt[j]
                val[base] = vt[j]; leaf[base] = lf[j]
            scores += delta
        self._feat = torch.as_tensor(feat, device=dev)
        self._thr = torch.as_tensor(thr, device=dev)
        self._left = torch.as_tensor(left, device=dev)
        self._right = torch.as_tensor(right, device=dev)
        self._val = torch.as_tensor(val, device=dev)
        self._leaf = torch.as_tensor(leaf, device=dev)
        self.init_scores_ = torch.as_tensor(init, device=dev)
        return self

    def _fit_sharded(self, X, y_enc, K, Xb, skip, yt, use_bundled,
                     total_width, b_of_t, b_off_t, b_start_t):
        """v3 lever 2: two-GPU class sharding (optimized mode only).

        Per boosting iteration, each GPU grows the trees for its
        subset of classes with gradients computed from the FROZEN
        iteration-start scores (class-parallel semantics), and the
        per-class score deltas are merged on the host. Classes are
        dealt round-robin across devices. The forest is assembled in
        the canonical (iter, class) order on the primary device, so
        predict is unchanged.
        """
        from concurrent.futures import ThreadPoolExecutor
        ext = _ext()
        devs = list(self.shard_devices)
        n = X.shape[0]
        NMAX = max(2, 2 * self.max_leaf_nodes)
        T = self.max_iter * K
        nb32 = self.n_bins_.to(torch.int32).contiguous()
        per_dev = {}
        for d in devs:
            with torch.cuda.device(d):
                Xb_d = Xb.to(d)
                bo_d = b_of_t.to(d)
                # sparse structures built ONCE per fit per device (the
                # per-iteration rebuild inside the growth call scanned
                # the whole matrix every iteration). The build must run
                # under d's device context: the extension launches on
                # the current device's stream.
                if self.maxb_ >= 2:
                    nz = ext.build_nz(Xb_d.contiguous(), skip.to(d), bo_d,
                                      bool(use_bundled))
                    nz = tuple(t.contiguous() for t in nz)
                    pre = 1 if nz[0].numel() > 0 else 0
                else:
                    empty = torch.empty(0, dtype=torch.int32, device=d)
                    emptyu = torch.empty(0, dtype=torch.uint8, device=d)
                    nz, pre = (empty, emptyu, empty, empty), 0
                per_dev[d] = (
                    Xb_d, nb32.to(d), skip.to(d), yt.to(d),
                    bo_d, b_off_t.to(d), b_start_t.to(d), nz, pre)
        cnt = np.bincount(y_enc, minlength=K).astype(np.float64)
        init = np.log(cnt / cnt.sum()).astype(np.float32)
        scores = np.repeat(init[None, :], n, axis=0)
        feat = np.zeros((T, NMAX), np.int32)
        thr = np.zeros((T, NMAX), np.int32)
        left = np.zeros((T, NMAX), np.int32)
        right = np.zeros((T, NMAX), np.int32)
        val = np.zeros((T, NMAX), np.float32)
        leaf = np.zeros((T, NMAX), np.int32)
        parts = [list(range(i, K, len(devs))) for i in range(len(devs))]

        def work(d, classes, frozen_np):
            Xb_d, nb_d, skip_d, y_d, bo_d, bf_d, bs_d, nz, pre = per_dev[d]
            with torch.cuda.device(d):
                frozen = torch.as_tensor(frozen_np, dtype=torch.float32,
                                         device=d)
                out = ext.grow_class_trees(
                    Xb_d.contiguous(), nb_d.contiguous(), skip_d.contiguous(),
                    y_d, frozen, classes, K,
                    self.max_leaf_nodes, self.max_depth, self.min_samples_leaf,
                    float(self.learning_rate), float(self.l2_regularization),
                    float(self.min_child_weight), self._use_mcw,
                    self._use_sparse, bo_d, bf_d, bs_d, int(total_width),
                    bool(use_bundled),
                    nz[0], nz[1], nz[2], nz[3], pre,
                    bool(self.deterministic))
                return ([t.cpu().numpy() for t in out[:6]],
                        out[6].cpu().numpy())

        with ThreadPoolExecutor(max_workers=len(devs)) as pool:
            for it in range(self.max_iter):
                futs = [pool.submit(work, d, parts[i], scores)
                        for i, d in enumerate(devs)]
                for i, fut in enumerate(futs):
                    (ft, tt, lt, rt, vt, lf), delta = fut.result()
                    for j, k in enumerate(parts[i]):
                        base = it * K + k
                        feat[base] = ft[j]; thr[base] = tt[j]
                        left[base] = lt[j]; right[base] = rt[j]
                        val[base] = vt[j]; leaf[base] = lf[j]
                    scores += delta
        dev = self.device
        self._feat = torch.as_tensor(feat, device=dev)
        self._thr = torch.as_tensor(thr, device=dev)
        self._left = torch.as_tensor(left, device=dev)
        self._right = torch.as_tensor(right, device=dev)
        self._val = torch.as_tensor(val, device=dev)
        self._leaf = torch.as_tensor(leaf, device=dev)
        self.init_scores_ = torch.as_tensor(init, device=dev)
        return self

    def _raw_scores(self, X):
        Xb = self._bin_apply(X)
        return _ext().predict_forest(
            Xb.contiguous(), self._feat, self._thr, self._left, self._right,
            self._val, self._leaf, self.init_scores_,
            float(self.learning_rate), len(self.classes_), self._walk_steps())

    def predict_proba(self, X):
        return torch.softmax(self._raw_scores(X), dim=1).cpu().numpy()

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
