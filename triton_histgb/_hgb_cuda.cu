// hgb_cuda.cu -- compiled-CUDA HistGradientBoosting judge (see SPEC_CUDA.md).
//
// One extension call (fit_forest) runs the ENTIRE boosting loop: the
// C++ host code below launches kernels and reads back only a few bytes
// per split (the partition's left size and the new candidates' packed
// argmax keys). Python sees one call per fit, exactly like the rivals'
// native fit(). Two modes share every kernel:
//   faithful  -- sklearn semantics verbatim (lambda=0, count floor,
//                dense histograms), the parity instrument.
//   optimized -- lambda>0, min_child_weight validity, sparse nonzero
//                histograms with bin-0-by-subtraction on sparse Xb.
// Float32 throughout, atomic histogram adds: same nondeterminism class
// as the Triton judge (filed wobble band +-0.6 pt).
#include <torch/extension.h>
#include <pybind11/gil.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>

namespace {

constexpr float EPS = 1e-10f;

__device__ __forceinline__ uint32_t float_to_ordered(float x) {
    uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// ---------------- small utility kernels ----------------

__global__ void iota_kernel(int* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = i;
}

__global__ void fill_scores_kernel(float* scores, const float* init, int n, int K) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * K) scores[i] = init[i % K];
}

// ---------------- gradients (multinomial log-loss, one class) ----------------
// g = p_k - 1[y==k], h = p_k (1 - p_k), p from softmax over current
// scores; recomputed per class from the CURRENT scores, v3's order.
// If totGH != nullptr, also accumulates (sum g, sum h) for sparse mode.
__global__ void grad_kernel(const float* scores, const int* y,
                            float* g, float* h, float* totGH,
                            int n, int K, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* s = scores + (long)i * K;
    float m = s[0];
    for (int j = 1; j < K; j++) m = fmaxf(m, s[j]);
    float sum = 0.f;
    for (int j = 0; j < K; j++) sum += expf(s[j] - m);
    float p = expf(s[k] - m) / sum;
    float gv = p - (y[i] == k ? 1.f : 0.f);
    float hv = p * (1.f - p);
    g[i] = gv;
    h[i] = hv;
    if (totGH != nullptr) {
        atomicAdd(totGH, gv);
        atomicAdd(totGH + 1, hv);
    }
}

// ---------------- histogram builds ----------------
// hist slot layout: [3][F][W] float32 (g, h, count rows per feature).

__global__ void hist_dense_kernel(const uint8_t* Xb, const int* perm,
                                  const float* g, const float* h,
                                  float* hist, int s, int e,
                                  int F, int W, int n) {
    const int CHUNK = 2048;
    int f = blockIdx.y;
    int base = s + blockIdx.x * CHUNK;
    int cnt = min(CHUNK, e - base);
    if (cnt <= 0) return;
    float* hg = hist + f * W;
    float* hh = hist + (long)F * W + f * W;
    float* hc = hist + 2L * F * W + f * W;
    const uint8_t* row = Xb + (long)f * n;
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) {
        int sample = perm[base + j];
        int bin = row[sample];
        atomicAdd(hg + bin, g[sample]);
        atomicAdd(hh + bin, h[sample]);
        atomicAdd(hc + bin, 1.0f);
    }
}

// Sparse build: scan feature f's nonzero list, keep entries whose
// sample's current perm rank lies in [s, e). Bins >= 1 only; bin 0 is
// filled afterwards by fixup_bin0_kernel from the node totals.
__global__ void hist_sparse_kernel(const int* nzSamp, const uint8_t* nzBin,
                                   const int* nzOff, const int* rank,
                                   const float* g, const float* h,
                                   float* hist, int s, int e, int F, int W) {
    int f = blockIdx.x;
    float* hg = hist + f * W;
    float* hh = hist + (long)F * W + f * W;
    float* hc = hist + 2L * F * W + f * W;
    for (int j = nzOff[f] + threadIdx.x; j < nzOff[f + 1]; j += blockDim.x) {
        int sample = nzSamp[j];
        int r = rank[sample];
        if (r >= s && r < e) {
            int bin = nzBin[j];
            atomicAdd(hg + bin, g[sample]);
            atomicAdd(hh + bin, h[sample]);
            atomicAdd(hc + bin, 1.0f);
        }
    }
}

// The skipped bin (per feature: the bin holding raw value 0, i.e. the
// modal bin of a count feature) is filled from the node totals minus
// every other bin -- the sparse-histogram identity.
__global__ void fixup_bin0_kernel(float* hist, const float* totGH,
                                  const int* skipBins,
                                  int nodeCount, int F, int W) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    float* hg = hist + f * W;
    float* hh = hist + (long)F * W + f * W;
    float* hc = hist + 2L * F * W + f * W;
    int sk = skipBins[f];
    float sG = 0.f, sH = 0.f, sC = 0.f;
    for (int b = 0; b < W; b++) {
        if (b == sk) continue;
        sG += hg[b]; sH += hh[b]; sC += hc[b];
    }
    hg[sk] = totGH[0] - sG;
    hh[sk] = totGH[1] - sH;
    hc[sk] = (float)nodeCount - sC;
}

// (sum g, sum h) over perm[s:e); one block.
__global__ void range_totals_kernel(const int* perm, const float* g,
                                    const float* h, float* out2, int s, int e) {
    __shared__ float shG[1024], shH[1024];
    float lG = 0.f, lH = 0.f;
    for (int j = s + threadIdx.x; j < e; j += blockDim.x) {
        int sample = perm[j];
        lG += g[sample];
        lH += h[sample];
    }
    shG[threadIdx.x] = lG;
    shH[threadIdx.x] = lH;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shG[threadIdx.x] += shG[threadIdx.x + stride];
            shH[threadIdx.x] += shH[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out2[0] = shG[0]; out2[1] = shH[0]; }
}

// ---------------- deterministic mode (v4) ----------------
// The judge's run-to-run wobble comes from float atomic adds in the
// histogram builds (landing order varies; near-tie gains flip).
// Deterministic mode quantizes gradients/hessians to fixed point
// (scale 2^30, int64) BEFORE accumulation: integer atomic adds are
// order-independent, so every histogram is bit-identical across
// runs. Counts keep their float plane (atomic adds of 1.0f are
// exact integers in float32 at these sizes, already deterministic).
// After each build, the int64 planes are converted back to float
// (x 2^-30, via double so the conversion itself is a single
// rounding) into the usual float slot and the existing search /
// subtract / walk machinery runs unchanged on deterministic
// inputs. Overflow: |g| <= 1, h <= 0.25, so |sum| <= n * 2^30;
// at n = 4010 that is ~4.3e12, and int64 headroom covers n to
// ~8.6e9. The scale matters beyond overflow: at 2^20, per-sample
// hessians below ~2.4e-7 rounded to zero once boosting saturated
// (p near 0/1), leaf hessian sums collapsed while gradient sums
// (driven by hard samples with |g| ~ 1) did not, and leaf values
// exploded (measured: mean |val| ~1e10 by iteration ~130 on
// narrow Main, test pooled 0.7212 vs 0.8515 non-det). At 2^30 the
// zeroing threshold is ~4.7e-10, below the float32 softmax's own
// granularity near saturation, so det tracks the float path.
// Tie-breaking needs no change: split selection already compares
// gains through the packed (ordered-gain, -flat) key with an exact
// integer max — deterministic given deterministic histograms.

constexpr float DET_S = 1073741824.0f;   // 2^30 (see header note:
                                         // 2^20 zeroed small hessians
                                         // once boosting saturated and
                                         // leaf values exploded)
constexpr float DET_INVS = 1.0f / 1073741824.0f;
constexpr double DET_INVS_D = 1.0 / 1073741824.0;

__device__ __forceinline__ long long q_i64(float v) {
    return llroundf(v * DET_S);
}

// CUDA has no signed-long-long atomicAdd; the unsigned overload is
// bit-identical for addition (two's complement modular arithmetic).
__device__ __forceinline__ void atomicAddI64(long long* addr, long long v) {
    atomicAdd((unsigned long long*)addr, (unsigned long long)v);
}

__global__ void grad_kernel_i64(const float* scores, const int* y,
                                float* g, float* h, long long* totGH,
                                int n, int K, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* s = scores + (long)i * K;
    float m = s[0];
    for (int j = 1; j < K; j++) m = fmaxf(m, s[j]);
    float sum = 0.f;
    for (int j = 0; j < K; j++) sum += expf(s[j] - m);
    float p = expf(s[k] - m) / sum;
    float gv = p - (y[i] == k ? 1.f : 0.f);
    float hv = p * (1.f - p);
    g[i] = gv;
    h[i] = hv;
    if (totGH != nullptr) {
        atomicAddI64(totGH, q_i64(gv));
        atomicAddI64(totGH + 1, q_i64(hv));
    }
}

// (sum q(g), sum q(h)) over perm[s:e); one block, int64 tree
// reduction in a fixed order.
__global__ void range_totals_i64_kernel(const int* perm, const float* g,
                                        const float* h, long long* out2,
                                        int s, int e) {
    __shared__ long long shG[1024], shH[1024];
    long long lG = 0, lH = 0;
    for (int j = s + threadIdx.x; j < e; j += blockDim.x) {
        int sample = perm[j];
        lG += q_i64(g[sample]);
        lH += q_i64(h[sample]);
    }
    shG[threadIdx.x] = lG;
    shH[threadIdx.x] = lH;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shG[threadIdx.x] += shG[threadIdx.x + stride];
            shH[threadIdx.x] += shH[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out2[0] = shG[0]; out2[1] = shH[0]; }
}

__global__ void tot_convert_kernel(const long long* in2, float* out2) {
    if (threadIdx.x == 0) {
        out2[0] = (float)((double)in2[0] * DET_INVS_D);
        out2[1] = (float)((double)in2[1] * DET_INVS_D);
    }
}

// Dense build, deterministic: g/h accumulate as int64 into the
// 2-plane int64 slot; counts accumulate as float into the float
// slot's count plane (exact, see header note).
__global__ void hist_dense_i64_kernel(const uint8_t* Xb, const int* perm,
                                      const float* g, const float* h,
                                      long long* histI, float* histCnt,
                                      int s, int e, int F, int W, int n) {
    const int CHUNK = 2048;
    int f = blockIdx.y;
    int base = s + blockIdx.x * CHUNK;
    int cnt = min(CHUNK, e - base);
    if (cnt <= 0) return;
    long long* hg = histI + f * W;
    long long* hh = histI + (long)F * W + f * W;
    float* hc = histCnt + f * W;
    const uint8_t* row = Xb + (long)f * n;
    for (int j = threadIdx.x; j < cnt; j += blockDim.x) {
        int sample = perm[base + j];
        int bin = row[sample];
        atomicAddI64(hg + bin, q_i64(g[sample]));
        atomicAddI64(hh + bin, q_i64(h[sample]));
        atomicAdd(hc + bin, 1.0f);
    }
}

__global__ void hist_sparse_i64_kernel(const int* nzSamp,
                                       const uint8_t* nzBin,
                                       const int* nzOff, const int* rank,
                                       const float* g, const float* h,
                                       long long* histI, float* histCnt,
                                       int s, int e, int F, int W) {
    int f = blockIdx.x;
    long long* hg = histI + f * W;
    long long* hh = histI + (long)F * W + f * W;
    float* hc = histCnt + f * W;
    for (int j = nzOff[f] + threadIdx.x; j < nzOff[f + 1]; j += blockDim.x) {
        int sample = nzSamp[j];
        int r = rank[sample];
        if (r >= s && r < e) {
            int bin = nzBin[j];
            atomicAddI64(hg + bin, q_i64(g[sample]));
            atomicAddI64(hh + bin, q_i64(h[sample]));
            atomicAdd(hc + bin, 1.0f);
        }
    }
}

__global__ void build_bundled_i64_kernel(const int* nzSamp,
                                         const uint8_t* nzBin,
                                         const int* nzFeat,
                                         const int* rankA,
                                         const float* g, const float* h,
                                         long long* histI, float* histCnt,
                                         const int* bundleOf,
                                         const int* bundleOff,
                                         const int* bundleStart,
                                         const int* skipBins, int s, int e,
                                         long totalNz, int TW) {
    long j = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (j >= totalNz) return;
    int samp = nzSamp[j];
    int r = rankA[samp];
    if (r < s || r >= e) return;
    int f = nzFeat[j];
    int b = (int)nzBin[j];
    int sk = skipBins[f];
    int local = b - (b > sk ? 1 : 0);
    long dst = (long)bundleStart[bundleOf[f]] + bundleOff[f] + local;
    atomicAddI64(histI + dst, q_i64(g[samp]));
    atomicAddI64(histI + TW + dst, q_i64(h[samp]));
    atomicAdd(histCnt + dst, 1.0f);
}

// Skip-bin fixup for the deterministic layout: int64 g/h from the
// int64 node totals; the float count plane is fixed up exactly as
// in fixup_bin0_kernel.
__global__ void fixup_i64_kernel(long long* histI, float* histCnt,
                                 const long long* totI,
                                 const int* skipBins, int nodeCount,
                                 int F, int W) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    long long* hg = histI + f * W;
    long long* hh = histI + (long)F * W + f * W;
    float* hc = histCnt + f * W;
    int sk = skipBins[f];
    long long sG = 0, sH = 0;
    float sC = 0.f;
    for (int b = 0; b < W; b++) {
        if (b == sk) continue;
        sG += hg[b]; sH += hh[b]; sC += hc[b];
    }
    hg[sk] = totI[0] - sG;
    hh[sk] = totI[1] - sH;
    hc[sk] = (float)nodeCount - sC;
}

// Convert one slot's int64 planes (2 x planeElems) into the float
// slot's g/h planes (float slot layout: [g][h][count], plane size
// planeElems; the count plane is not touched).
__global__ void convert_hist_kernel(const long long* src, float* dst,
                                    long planeElems) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < 2 * planeElems) dst[i] = (float)((double)src[i] * DET_INVS_D);
}

__global__ void leaf_accum_i64_kernel(const int* perm,
                                      const int* leafInfo,
                                      const float* g, const float* h,
                                      long long* leafG, long long* leafH,
                                      int n, int L) {
    __shared__ int shS[64], shE[64], shP[64];
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        shS[j] = leafInfo[j * 3];
        shE[j] = leafInfo[j * 3 + 1];
        shP[j] = leafInfo[j * 3 + 2];
    }
    __syncthreads();
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int pos = -1;
    for (int q = 0; q < L; q++) {
        if (j >= shS[q] && j < shE[q]) { pos = shP[q]; break; }
    }
    int sample = perm[j];
    atomicAddI64(leafG + pos, q_i64(g[sample]));
    atomicAddI64(leafH + pos, q_i64(h[sample]));
}

__global__ void leaf_convert_kernel(const long long* inG,
                                    const long long* inH, float* outG,
                                    float* outH, int L) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < L) {
        outG[i] = (float)((double)inG[i] * DET_INVS_D);
        outH[i] = (float)((double)inH[i] * DET_INVS_D);
    }
}

// ---------------- split search ----------------
// One thread per feature: sequential bin scan (W <= 255), tracks the
// best valid gain with first-threshold tie-break, then merges into
// candKey[candIdx] with an atomicMax on a key packing
// (ordered gain bits, -flat) so the global winner is the max gain and,
// on exact ties, the lowest flat index f*(W-1)+t -- torch.argmax
// semantics. Invalid-everything leaves candKey[candIdx] == 0.
__global__ void search_kernel(const float* hist, const int* n_bins,
                              unsigned long long* candKey, int candIdx,
                              int F, int W, float lam, float msl,
                              float mcw, int use_mcw) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    const float* hg = hist + f * W;
    const float* hh = hist + (long)F * W + f * W;
    const float* hc = hist + 2L * F * W + f * W;
    float GT = 0.f, HT = 0.f, CT = 0.f;
    for (int b = 0; b < W; b++) { GT += hg[b]; HT += hh[b]; CT += hc[b]; }
    float cG = 0.f, cH = 0.f, cC = 0.f;
    float bestGain = -INFINITY;
    int bestT = 0;
    int tlim = n_bins[f] - 1;
    for (int t = 0; t < W - 1; t++) {
        cG += hg[t]; cH += hh[t]; cC += hc[t];
        bool valid;
        if (use_mcw) {
            valid = (cH >= mcw) && (HT - cH >= mcw) &&
                    (cC >= msl) && (CT - cC >= msl) && (t < tlim);
        } else {
            valid = (cC >= msl) && (CT - cC >= msl) && (t < tlim);
        }
        if (valid) {
            float gain = cG * cG / (cH + lam + EPS)
                       + (GT - cG) * (GT - cG) / ((HT - cH) + lam + EPS)
                       - GT * GT / (HT + lam + EPS);
            if (gain > bestGain) { bestGain = gain; bestT = t; }
        }
    }
    if (bestGain == -INFINITY) return;
    unsigned long long key =
        ((unsigned long long)float_to_ordered(bestGain) << 32) |
        (unsigned long long)(0xFFFFFFFFu - (uint32_t)(f * (W - 1) + bestT));
    atomicMax(candKey + candIdx, key);
}

// larger child's histogram = parent - smaller, in place into parent's slot.
__global__ void subtract_kernel(float* parentSlot, const float* smallerSlot,
                                long total) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < total) parentSlot[i] = parentSlot[i] - smallerSlot[i];
}

// ---------------- stable partition of perm[s:e) ----------------
// key = (Xb[f, sample] > t). Single block, tiled shared-memory scan;
// result identical to a stable argsort on the key (v3 opt 2): left
// (key 0) first, original order preserved inside each side. Writes
// the left count to *leftOut.
__global__ void partition_kernel(const uint8_t* Xb, const int* perm,
                                 int* permTmp, int* keyBuf, int* posBuf,
                                 int* leftOut, int s, int e, int f, int t,
                                 int n) {
    __shared__ int sh[1024];
    __shared__ int tileTotal;
    const int m = e - s;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        int sample = perm[s + j];
        keyBuf[j] = (Xb[(long)f * n + sample] > t) ? 1 : 0;
    }
    __syncthreads();
    int running = 0;
    for (int base = 0; base < m; base += (int)blockDim.x) {
        int len = min((int)blockDim.x, m - base);
        int v = (threadIdx.x < len) ? keyBuf[base + threadIdx.x] : 0;
        sh[threadIdx.x] = v;
        __syncthreads();
        // Hillis-Steele exclusive scan in shared memory
        for (int stride = 1; stride < (int)blockDim.x; stride <<= 1) {
            int add = 0;
            if (threadIdx.x >= (unsigned)stride) add = sh[threadIdx.x - stride];
            __syncthreads();
            sh[threadIdx.x] += add;
            __syncthreads();
        }
        // sh[i] is now the inclusive scan; exclusive = inclusive - v
        if (threadIdx.x < len) posBuf[base + threadIdx.x] = running + sh[threadIdx.x] - v;
        if (threadIdx.x == 0) tileTotal = sh[len - 1];
        __syncthreads();
        running += tileTotal;
        __syncthreads();
    }
    int leftCount = m - running;
    if (threadIdx.x == 0) *leftOut = leftCount;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        int sample = perm[s + j];
        int dest;
        if (keyBuf[j] == 0) dest = s + (j - posBuf[j]);
        else dest = s + leftCount + posBuf[j];
        permTmp[dest] = sample;
    }
}

// Copy the partitioned range back; in sparse mode also refresh ranks.
__global__ void restore_kernel(int* perm, const int* permTmp, int* rank,
                               int s, int e, int useRank) {
    int j = s + blockIdx.x * blockDim.x + threadIdx.x;
    if (j < e) {
        int v = permTmp[j];
        perm[j] = v;
        if (useRank) rank[v] = j;
    }
}

// ---------------- leaf valuation ----------------
// leafInfo packs, per leaf sorted by range start: (start, end, pos)
// where pos is the leaf's index in ascending node-id order (v3's
// sorted-leaves order). leafG/leafH are indexed by pos.
__global__ void leaf_accum_kernel(const int* perm, const int* leafInfo,
                                  const float* g, const float* h,
                                  float* leafG, float* leafH, int n, int L) {
    __shared__ int shS[64], shE[64], shP[64];
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        shS[j] = leafInfo[j * 3];
        shE[j] = leafInfo[j * 3 + 1];
        shP[j] = leafInfo[j * 3 + 2];
    }
    __syncthreads();
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int pos = -1;
    for (int q = 0; q < L; q++) {
        if (j >= shS[q] && j < shE[q]) { pos = shP[q]; break; }
    }
    int sample = perm[j];
    atomicAdd(leafG + pos, g[sample]);
    atomicAdd(leafH + pos, h[sample]);
}

__global__ void leaf_val_kernel(const int* leafNodeIds, const float* leafG,
                                const float* leafH, float* forestVal,
                                int treeBase, int L, float lam) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < L) {
        forestVal[treeBase + leafNodeIds[p]] =
            -leafG[p] / (leafH[p] + lam + EPS);
    }
}

// ---------------- tree walk (score update during fit) ----------------
__global__ void walk_kernel(const uint8_t* Xb,
                            const int* feat, const int* thr,
                            const int* left, const int* right,
                            const float* val, const int* isleaf,
                            float* scores, int n, int K, int k,
                            float lr, int steps, int treeBase) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int node = 0;
    for (int st = 0; st < steps; st++) {
        int lf = isleaf[treeBase + node];
        int f = feat[treeBase + node];
        f = f < 0 ? 0 : f;
        int b = Xb[(long)f * n + i];
        int nx = (b <= thr[treeBase + node]) ? left[treeBase + node]
                                             : right[treeBase + node];
        node = lf ? node : nx;
    }
    scores[(long)i * K + k] += lr * val[treeBase + node];
}

// ---------------- forest prediction ----------------
__global__ void predict_kernel(const uint8_t* Xb,
                               const int* feat, const int* thr,
                               const int* left, const int* right,
                               const float* val, const int* isleaf,
                               const float* init, float* out,
                               int n, int K, int T, int NMAX,
                               float lr, int steps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc[64];
    for (int kk = 0; kk < K; kk++) acc[kk] = init[kk];
    for (int tt = 0; tt < T; tt++) {
        int base = tt * NMAX;
        int node = 0;
        for (int st = 0; st < steps; st++) {
            int lf = isleaf[base + node];
            int f = feat[base + node];
            f = f < 0 ? 0 : f;
            int b = Xb[(long)f * n + i];
            int nx = (b <= thr[base + node]) ? left[base + node]
                                             : right[base + node];
            node = lf ? node : nx;
        }
        acc[tt % K] += lr * val[base + node];
    }
    for (int kk = 0; kk < K; kk++) out[(long)i * K + kk] = acc[kk];
}

// ---------------- nonzero-list build (optimized/sparse mode) ----------------
__global__ void nz_count_kernel(const uint8_t* Xb, const int* skipBins,
                                int* counts, int F, int n) {
    int f = blockIdx.x;
    __shared__ int sh[256];
    int local = 0;
    const uint8_t* row = Xb + (long)f * n;
    int sk = skipBins[f];
    for (int j = threadIdx.x; j < n; j += blockDim.x) local += (row[j] != sk) ? 1 : 0;
    sh[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sh[threadIdx.x] += sh[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) counts[f] = sh[0];
}

__global__ void nz_fill_kernel(const uint8_t* Xb, const int* skipBins,
                               const int* nzOff, int* ticket, int* nzSamp,
                               uint8_t* nzBin, int F, int n) {
    int f = blockIdx.x;
    const uint8_t* row = Xb + (long)f * n;
    int sk = skipBins[f];
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        uint8_t b = row[j];
        if (b != sk) {
            int pos = nzOff[f] + atomicAdd(ticket + f, 1);
            nzSamp[pos] = j;
            nzBin[pos] = b;
        }
    }
}


// ---------------- EFB bundling (optimized mode) ----------------
// Exact bundling at conflict budget 0: features sharing a bundle are
// never active in the same row, so their kept bins (all bins except
// the per-feature skip bin) share one packed histogram row range
// without collisions. Bundle bin 0 (all members inactive) is never
// written; each feature's skip bin is reconstructed by the search
// from the node totals, staged per candidate.

__global__ void nz_feat_fill_kernel(const int* nzOff, int* nzFeat, int F) {
    int f = blockIdx.x;
    for (int j = nzOff[f] + threadIdx.x; j < nzOff[f + 1]; j += blockDim.x)
        nzFeat[j] = f;
}

// Flat sparse build over ALL nonzero entries at once (no per-feature
// blocks): entry -> feature -> packed bundle position.
__global__ void build_bundled_kernel(const int* nzSamp, const uint8_t* nzBin,
                                     const int* nzFeat, const int* rankA,
                                     const float* g, const float* h,
                                     float* hist, const int* bundleOf,
                                     const int* bundleOff,
                                     const int* bundleStart,
                                     const int* skipBins, int s, int e,
                                     long totalNz, int TW) {
    long j = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (j >= totalNz) return;
    int samp = nzSamp[j];
    int r = rankA[samp];
    if (r < s || r >= e) return;
    int f = nzFeat[j];
    int b = (int)nzBin[j];
    int sk = skipBins[f];
    int local = b - (b > sk ? 1 : 0);
    long dst = (long)bundleStart[bundleOf[f]] + bundleOff[f] + local;
    float gv = g[samp];
    float hv = h[samp];
    atomicAdd(hist + dst, gv);
    atomicAdd(hist + TW + dst, hv);
    atomicAdd(hist + 2L * TW + dst, 1.0f);
}

// Bundled split search: one thread per ORIGINAL feature; reads its
// kept bins from the packed bundle row and inserts the reconstructed
// skip bin at its position in the scan. Node totals arrive via the
// staged arrays (totStage[2*candIdx..], cntStage[candIdx]).
__global__ void search_bundled_kernel(const float* hist, const int* n_bins,
                                      const int* skipBins,
                                      const int* bundleOf,
                                      const int* bundleOff,
                                      const int* bundleStart,
                                      const float* totStage,
                                      const int* cntStage,
                                      unsigned long long* candKey,
                                      int candIdx, int F, int TW, int W,
                                      float lam, float msl, float mcw,
                                      int use_mcw) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    long base = (long)bundleStart[bundleOf[f]] + bundleOff[f];
    const float* hg = hist + base;
    const float* hh = hist + TW + base;
    const float* hc = hist + 2L * TW + base;
    const float GT = totStage[candIdx * 2];
    const float HT = totStage[candIdx * 2 + 1];
    const float CT = (float)cntStage[candIdx];
    const int Wf = n_bins[f];
    const int sk = skipBins[f];
    float sG = 0.f, sH = 0.f, sC = 0.f;
    for (int l = 0; l < Wf - 1; l++) { sG += hg[l]; sH += hh[l]; sC += hc[l]; }
    const float skG = GT - sG, skH = HT - sH, skC = CT - sC;
    float cG = 0.f, cH = 0.f, cC = 0.f;
    float bestGain = -INFINITY;
    int bestT = 0;
    for (int t = 0; t < Wf - 1; t++) {
        float vG, vH, vC;
        if (t == sk) { vG = skG; vH = skH; vC = skC; }
        else {
            int l = t - (t > sk ? 1 : 0);
            vG = hg[l]; vH = hh[l]; vC = hc[l];
        }
        cG += vG; cH += vH; cC += vC;
        bool valid;
        if (use_mcw) {
            valid = (cH >= mcw) && (HT - cH >= mcw) &&
                    (cC >= msl) && (CT - cC >= msl);
        } else {
            valid = (cC >= msl) && (CT - cC >= msl);
        }
        if (valid) {
            float gain = cG * cG / (cH + lam + EPS)
                       + (GT - cG) * (GT - cG) / ((HT - cH) + lam + EPS)
                       - GT * GT / (HT + lam + EPS);
            if (gain > bestGain) { bestGain = gain; bestT = t; }
        }
    }
    if (bestGain == -INFINITY) return;
    unsigned long long key =
        ((unsigned long long)float_to_ordered(bestGain) << 32) |
        (unsigned long long)(0xFFFFFFFFu - (uint32_t)(f * (W - 1) + bestT));
    atomicMax(candKey + candIdx, key);
}

// ---------------- on-device binning (v3 lever 1) ----------------
// Mirrors gpu_hgb v3's torch binning bit-for-bit: quantile thresholds
// from the sorted column with linear interpolation (separately
// rounded mul/add via __f*_rn intrinsics, so no FMA contraction can
// shift a threshold by an ulp), consecutive-duplicate removal, bins
// by upper_bound over the +inf-padded threshold row (searchsorted
// right=True semantics). qs values are computed by torch.linspace on
// the Python side and passed in, so the quantile grid is identical.

__global__ void transpose_kernel(const float* X, float* Xt, int n, int F) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long total = (long)n * F;
    if (i >= total) return;
    int r = (int)(i / F), c = (int)(i % F);
    Xt[(long)c * n + r] = X[i];
}

// One block per feature: bitonic sort of the column (padded with
// +inf to the next power of two, P <= 8192 in shared memory).
__global__ void sort_col_kernel(float* Xt, int n, int P) {
    extern __shared__ float sh[];
    int f = blockIdx.x;
    float* col = Xt + (long)f * n;
    for (int i = threadIdx.x; i < P; i += blockDim.x)
        sh[i] = (i < n) ? col[i] : INFINITY;
    __syncthreads();
    for (int kk = 2; kk <= P; kk <<= 1) {
        for (int jj = kk >> 1; jj > 0; jj >>= 1) {
            for (int i = threadIdx.x; i < P; i += blockDim.x) {
                int ix = i ^ jj;
                if (ix > i) {
                    bool up = ((i & kk) == 0);
                    float a = sh[i], b = sh[ix];
                    if ((a > b) == up) { sh[i] = b; sh[ix] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) col[i] = sh[i];
}

// One block per feature: thresholds from the sorted column, dedup by
// consecutive inequality, compact into the padded row (+inf tail).
__global__ void thr_kernel(const float* Xs, const float* qs, float* pad,
                           int* nBins, int n, int Q) {
    __shared__ float thr[256];
    __shared__ int ne[256];
    int f = blockIdx.x;
    const float* col = Xs + (long)f * n;
    int q = threadIdx.x;
    if (q < Q) {
        float pos = __fmul_rn(qs[q], (float)(n - 1));
        int lo = (int)floorf(pos);
        int hi = (int)ceilf(pos);
        if (hi > n - 1) hi = n - 1;
        float frac = __fsub_rn(pos, (float)lo);
        float d = __fsub_rn(col[hi], col[lo]);
        thr[q] = __fadd_rn(col[lo], __fmul_rn(d, frac));
    }
    __syncthreads();
    if (q < Q) ne[q] = (q == 0 || thr[q] != thr[q - 1]) ? 1 : 0;
    __syncthreads();
    if (q == 0) {
        float* row = pad + (long)f * Q;
        int run = 0;
        for (int j = 0; j < Q; j++)
            if (ne[j]) row[run++] = thr[j];
        for (int j = run; j < Q; j++) row[j] = INFINITY;
        nBins[f] = run + 1;
    }
}

__global__ void bin_apply_kernel(const float* Xt, const float* pad,
                                 uint8_t* Xb, int n, int F, int Q) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    long total = (long)n * F;
    if (i >= total) return;
    int f = (int)(i / n);
    float x = Xt[i];
    const float* row = pad + (long)f * Q;
    int lo = 0, hi = Q;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (row[mid] <= x) lo = mid + 1; else hi = mid;
    }
    Xb[i] = (uint8_t)lo;
}

// ---------------- device-side growth (v3 lever 3) ----------------
// ONE single-block kernel grows a whole tree AND walks it into the
// scores: node/candidate tables live in shared memory, histograms in
// the global pool. Zero host syncs per tree (vs ~2 per split plus a
// candidate-batch sync in the host loop). Semantics replicate the
// host growth exactly: same gain formula, same packed-key argmax
// (max gain, ties -> lowest flat), same insertion-order candidate
// selection (strictly-greater scan, invalid candidates killed during
// the scan), same stable partition, same smaller-child build +
// parent-minus-smaller subtraction, same leaf valuation.
// Dispatched only for the dense count-floor path (faithful) with
// F <= 1024 (the per-candidate search assigns features to threads).

__device__ __forceinline__ float ordered_to_float_dev(uint32_t ord) {
    uint32_t bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

__global__ void __launch_bounds__(512) grow_tree_device_kernel(
    const uint8_t* Xb, const int* n_bins, int F, int W, int n,
    const float* g, const float* h, float* histPool, long slotFloats,
    int* perm, int* permTmp, int* keyBuf, int* posBuf,
    int* featA, int* thrA, int* leftA, int* rightA, int* leafA,
    float* valA, float* scores, int K, int k, float lr, int steps,
    int treeBase, int maxLeaf, int maxDepth, float msl, float lam) {
    const int tid = threadIdx.x;
    const int BD = blockDim.x;
    __shared__ int nd_s[62], nd_e[62], nd_dep[62], nd_slot[62];
    __shared__ int nd_feat[62], nd_thr[62], nd_lft[62], nd_rgt[62], nd_isf[62];
    __shared__ float nd_val[62];
    __shared__ int cd_node[62], cd_flat[62], cd_alive[62];
    __shared__ float cd_gain[62];
    __shared__ int S_nnodes, S_ncands, S_leaves, S_slotctr, S_best, S_leftcnt;
    __shared__ unsigned long long S_red[1024];
    __shared__ int S_sh[1024];
    __shared__ int S_tileTotal;
    __shared__ float S_lg[62], S_lh[62];
    __shared__ int S_lid[62], S_ls[62], S_le[62], S_lpos[62];

    auto zero_slot = [&](int slot) {
        float* base = histPool + (long)slot * slotFloats;
        for (long i = tid; i < slotFloats; i += BD) base[i] = 0.f;
        __syncthreads();
    };
    auto build_hist = [&](int slot, int s, int e) {
        zero_slot(slot);
        float* base = histPool + (long)slot * slotFloats;
        for (int f = 0; f < F; f++) {
            float* hg = base + f * W;
            float* hh = base + (long)F * W + f * W;
            float* hc = base + 2L * F * W + f * W;
            const uint8_t* row = Xb + (long)f * n;
            for (int j = s + tid; j < e; j += BD) {
                int smp = perm[j];
                int b = row[smp];
                atomicAdd(hg + b, g[smp]);
                atomicAdd(hh + b, h[smp]);
                atomicAdd(hc + b, 1.0f);
            }
        }
        __syncthreads();
    };
    // Packed-key argmax search over one node's histogram; appends the
    // candidate (host add_cand_batch equivalent for a single node).
    auto search_node = [&](int nodeIdx) {
        const float* base = histPool + (long)nd_slot[nodeIdx] * slotFloats;
        unsigned long long mykey = 0;
        for (int f = tid; f < F; f += BD) {
            const float* hg = base + f * W;
            const float* hh = base + (long)F * W + f * W;
            const float* hc = base + 2L * F * W + f * W;
            float GT = 0.f, HT = 0.f, CT = 0.f;
            for (int b = 0; b < W; b++) { GT += hg[b]; HT += hh[b]; CT += hc[b]; }
            float cG = 0.f, cH = 0.f, cC = 0.f;
            float bestGain = -INFINITY;
            int bestT = 0;
            int tlim = n_bins[f] - 1;
            for (int t = 0; t < W - 1; t++) {
                cG += hg[t]; cH += hh[t]; cC += hc[t];
                bool valid = (cC >= msl) && (CT - cC >= msl) && (t < tlim);
                if (valid) {
                    float gain = cG * cG / (cH + lam + EPS)
                               + (GT - cG) * (GT - cG) / ((HT - cH) + lam + EPS)
                               - GT * GT / (HT + lam + EPS);
                    if (gain > bestGain) { bestGain = gain; bestT = t; }
                }
            }
            if (bestGain != -INFINITY) {
                unsigned long long key =
                    ((unsigned long long)float_to_ordered(bestGain) << 32) |
                    (unsigned long long)(0xFFFFFFFFu - (uint32_t)(f * (W - 1) + bestT));
                if (key > mykey) mykey = key;
            }
        }
        S_red[tid] = mykey;
        __syncthreads();
        for (int stride = BD / 2; stride > 0; stride >>= 1) {
            if (tid < stride) S_red[tid] = max(S_red[tid], S_red[tid + stride]);
            __syncthreads();
        }
        if (tid == 0) {
            unsigned long long key = S_red[0];
            int ci = S_ncands++;
            cd_node[ci] = nodeIdx;
            if (key == 0) {
                cd_flat[ci] = -1;
                cd_gain[ci] = -INFINITY;
            } else {
                cd_gain[ci] = ordered_to_float_dev((uint32_t)(key >> 32));
                cd_flat[ci] = (int)(0xFFFFFFFFull - (key & 0xFFFFFFFFull));
            }
            cd_alive[ci] = 1;
        }
        __syncthreads();
    };
    // Stable partition of perm[s:e) on (Xb[f, .] > t); S_leftcnt set.
    auto partition_range = [&](int s, int e, int f, int t) {
        const int m = e - s;
        for (int j = tid; j < m; j += BD) {
            int smp = perm[s + j];
            keyBuf[j] = (Xb[(long)f * n + smp] > t) ? 1 : 0;
        }
        __syncthreads();
        int running = 0;
        for (int baseI = 0; baseI < m; baseI += BD) {
            int len = min(BD, m - baseI);
            int v = (tid < len) ? keyBuf[baseI + tid] : 0;
            S_sh[tid] = v;
            __syncthreads();
            for (int stride = 1; stride < BD; stride <<= 1) {
                int add = 0;
                if (tid >= (unsigned)stride) add = S_sh[tid - stride];
                __syncthreads();
                S_sh[tid] += add;
                __syncthreads();
            }
            if (tid < len) posBuf[baseI + tid] = running + S_sh[tid] - v;
            if (tid == 0) S_tileTotal = S_sh[len - 1];
            __syncthreads();
            running += S_tileTotal;
            __syncthreads();
        }
        if (tid == 0) S_leftcnt = m - running;
        __syncthreads();
        int lc = S_leftcnt;
        for (int j = tid; j < m; j += BD) {
            int smp = perm[s + j];
            int dest = (keyBuf[j] == 0) ? (s + (j - posBuf[j]))
                                        : (s + lc + posBuf[j]);
            permTmp[dest] = smp;
        }
        __syncthreads();
        for (int j = s + tid; j < e; j += BD) perm[j] = permTmp[j];
        __syncthreads();
    };

    if (tid == 0) {
        nd_s[0] = 0; nd_e[0] = n; nd_dep[0] = 0; nd_slot[0] = 0;
        nd_feat[0] = -1; nd_thr[0] = -1; nd_lft[0] = -1; nd_rgt[0] = -1;
        nd_isf[0] = 1; nd_val[0] = 0.f;
        S_nnodes = 1; S_ncands = 0; S_leaves = 1; S_slotctr = 1;
    }
    __syncthreads();
    build_hist(0, 0, n);
    if (maxDepth > 0 && W >= 2) search_node(0);
    while (true) {
        if (tid == 0) {
            int bestIdx = -1;
            float bestGain = 0.f;
            for (int i = 0; i < S_ncands; i++) {
                if (!cd_alive[i]) continue;
                if (!isfinite(cd_gain[i]) || cd_gain[i] <= 1e-12f) {
                    cd_alive[i] = 0;
                    continue;
                }
                if (bestIdx < 0 || cd_gain[i] > bestGain) {
                    bestIdx = i;
                    bestGain = cd_gain[i];
                }
            }
            S_best = (S_leaves < maxLeaf) ? bestIdx : -1;
        }
        __syncthreads();
        if (S_best < 0) break;
        const int ci = S_best;
        const int nid = cd_node[ci];
        const int flat = cd_flat[ci];
        const int f = flat / (W - 1);
        const int t = flat % (W - 1);
        const int s = nd_s[nid], e = nd_e[nid];
        const int pslot = nd_slot[nid], pdep = nd_dep[nid];
        if (tid == 0) cd_alive[ci] = 0;
        partition_range(s, e, f, t);
        const int lc = S_leftcnt;
        int lid, rid, smallSlot;
        if (tid == 0) {
            lid = S_nnodes; rid = S_nnodes + 1;
            nd_feat[nid] = f; nd_thr[nid] = t;
            nd_lft[nid] = lid; nd_rgt[nid] = rid; nd_isf[nid] = 0;
            nd_s[lid] = s; nd_e[lid] = s + lc; nd_dep[lid] = pdep + 1;
            nd_s[rid] = s + lc; nd_e[rid] = e; nd_dep[rid] = pdep + 1;
            for (int c : {lid, rid}) {
                nd_feat[c] = -1; nd_thr[c] = -1; nd_lft[c] = -1;
                nd_rgt[c] = -1; nd_isf[c] = 1; nd_val[c] = 0.f;
            }
            int smaller = (lc <= (e - s - lc)) ? lid : rid;
            int larger = (smaller == lid) ? rid : lid;
            smallSlot = S_slotctr++;
            nd_slot[smaller] = smallSlot;
            nd_slot[larger] = pslot;
            S_nnodes += 2;
            S_leaves += 1;
        }
        __syncthreads();
        lid = nd_lft[nid]; rid = nd_rgt[nid];
        int smaller = (nd_e[lid] - nd_s[lid] <= nd_e[rid] - nd_s[rid]) ? lid : rid;
        smallSlot = nd_slot[smaller];
        build_hist(smallSlot, nd_s[smaller], nd_e[smaller]);
        {
            float* pb = histPool + (long)pslot * slotFloats;
            float* sb = histPool + (long)smallSlot * slotFloats;
            for (long i = tid; i < slotFloats; i += BD) pb[i] -= sb[i];
            __syncthreads();
        }
        for (int c : {lid, rid}) {
            if (nd_dep[c] < maxDepth && (nd_e[c] - nd_s[c]) >= 2 * (int)msl)
                search_node(c);
        }
    }
    // ---- leaf valuation ----
    if (tid == 0) {
        int L = 0;
        for (int i = 0; i < S_nnodes; i++)
            if (nd_isf[i]) S_lid[L++] = i;
        // sort leaves by range start (insertion sort, L <= 31)
        for (int a = 0; a < L; a++) {
            S_ls[a] = nd_s[S_lid[a]];
            S_le[a] = nd_e[S_lid[a]];
            S_lpos[a] = a;
        }
        for (int a = 1; a < L; a++) {
            int ks = S_ls[a], ke = S_le[a], kp = S_lpos[a];
            int b = a - 1;
            while (b >= 0 && S_ls[b] > ks) {
                S_ls[b + 1] = S_ls[b]; S_le[b + 1] = S_le[b];
                S_lpos[b + 1] = S_lpos[b]; b--;
            }
            S_ls[b + 1] = ks; S_le[b + 1] = ke; S_lpos[b + 1] = kp;
        }
        for (int q = 0; q < L; q++) { S_lg[q] = 0.f; S_lh[q] = 0.f; }
        S_ncands = L;  // reuse as L carrier
    }
    __syncthreads();
    const int L = S_ncands;
    for (int j = tid; j < n; j += BD) {
        int pos = -1;
        for (int q = 0; q < L; q++)
            if (j >= S_ls[q] && j < S_le[q]) { pos = S_lpos[q]; break; }
        int smp = perm[j];
        atomicAdd(&S_lg[pos], g[smp]);
        atomicAdd(&S_lh[pos], h[smp]);
    }
    __syncthreads();
    if (tid < L) {
        int nodeId = S_lid[tid];
        nd_val[nodeId] = -S_lg[tid] / (S_lh[tid] + lam + EPS);
    }
    __syncthreads();
    for (int i = tid; i < S_nnodes; i += BD) {
        featA[treeBase + i] = nd_feat[i];
        thrA[treeBase + i] = nd_thr[i];
        leftA[treeBase + i] = nd_lft[i];
        rightA[treeBase + i] = nd_rgt[i];
        leafA[treeBase + i] = nd_isf[i];
        valA[treeBase + i] = nd_val[i];
    }
    // ---- walk (score update), shared-table version of walk_kernel ----
    for (int i = tid; i < n; i += BD) {
        int node = 0;
        for (int st = 0; st < steps; st++) {
            int lf = nd_isf[node];
            int ff = nd_feat[node];
            ff = ff < 0 ? 0 : ff;
            int b = Xb[(long)ff * n + i];
            int nx = (b <= nd_thr[node]) ? nd_lft[node] : nd_rgt[node];
            node = lf ? node : nx;
        }
        scores[(long)i * K + k] += lr * nd_val[node];
    }
}

// ---------------- host-side fit ----------------

struct HNode {
    int feat = -1, thr = -1, left = -1, right = -1;
    bool is_leaf = true;
    int s = 0, e = 0, depth = 0;
    int slot = -1;
    float totG = 0.f, totH = 0.f;
};
struct HCand { int node; int flat; float gain; bool alive = true; };

float ordered_to_float(uint32_t ord) {
    uint32_t bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

}  // namespace

std::vector<torch::Tensor> fit_forest(
    torch::Tensor Xb, torch::Tensor n_bins, torch::Tensor skip_bins,
    torch::Tensor y,
    int64_t K, int64_t max_iter, double lr_d, int64_t max_leaf_nodes,
    int64_t max_depth, int64_t min_samples_leaf, double l2_d,
    double min_child_weight_d, bool use_mcw, bool use_sparse_in,
    torch::Tensor bundle_of, torch::Tensor bundle_off,
    torch::Tensor bundle_start, int64_t total_width_in,
    bool use_bundled_in, int64_t use_device_growth_in, bool det_in) {
    TORCH_CHECK(Xb.is_cuda() && Xb.dtype() == torch::kUInt8 && Xb.dim() == 2,
                "Xb must be a CUDA uint8 (F, n) tensor");
    TORCH_CHECK(n_bins.is_cuda() && n_bins.dtype() == torch::kInt32,
                "n_bins must be CUDA int32");
    TORCH_CHECK(y.is_cuda() && y.dtype() == torch::kInt32, "y must be CUDA int32");
    TORCH_CHECK(K >= 2 && K <= 64, "K out of supported range");
    TORCH_CHECK(max_leaf_nodes >= 1 && max_leaf_nodes <= 64,
                "max_leaf_nodes out of supported range");
    auto stream = at::cuda::getCurrentCUDAStream();
    cudaStream_t cs = stream.stream();

    const int F = (int)Xb.size(0);
    const int n = (int)Xb.size(1);
    const float lr = (float)lr_d;
    const float lam = (float)l2_d;
    const float msl = (float)min_samples_leaf;
    const float mcw = (float)min_child_weight_d;
    const int maxLeaf = (int)max_leaf_nodes;

    auto nbHost = n_bins.cpu().contiguous();
    const int* nbH = nbHost.data_ptr<int>();
    int W = 0;
    for (int f = 0; f < F; f++) W = std::max(W, (int)nbH[f]);

    const uint8_t* XbP = (const uint8_t*)Xb.data_ptr();
    const int* nbP = n_bins.data_ptr<int>();
    const int* skipP = skip_bins.data_ptr<int>();
    const int* bundleOfP = use_bundled_in ? bundle_of.data_ptr<int>() : nullptr;
    const int* bundleOffP = use_bundled_in ? bundle_off.data_ptr<int>() : nullptr;
    const int* bundleStartP = use_bundled_in ? bundle_start.data_ptr<int>() : nullptr;
    const int TW = (int)total_width_in;
    const int* yP = y.data_ptr<int>();

    // ---- forest outputs ----
    const int T = (int)(max_iter * K);
    const int NMAX = std::max(2, 2 * maxLeaf);
    auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(Xb.device());
    auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(Xb.device());
    auto featT = torch::zeros({T, NMAX}, iopt);
    auto thrT = torch::zeros({T, NMAX}, iopt);
    auto leftT = torch::zeros({T, NMAX}, iopt);
    auto rightT = torch::zeros({T, NMAX}, iopt);
    auto leafT = torch::zeros({T, NMAX}, iopt);
    auto valT = torch::zeros({T, NMAX}, fopt);
    int* featP = featT.data_ptr<int>();
    int* thrP = thrT.data_ptr<int>();
    int* leftP = leftT.data_ptr<int>();
    int* rightP = rightT.data_ptr<int>();
    int* leafP = leafT.data_ptr<int>();
    float* valP = valT.data_ptr<float>();

    // ---- init scores from class priors (host counts, one sync) ----
    auto yHost = y.cpu().contiguous();
    const int* yH = yHost.data_ptr<int>();
    std::vector<double> cnt(K, 0.0);
    for (int i = 0; i < n; i++) cnt[yH[i]] += 1.0;
    std::vector<float> initH(K);
    for (int k = 0; k < K; k++) initH[k] = (float)std::log(cnt[k] / (double)n);
    auto initT = torch::tensor(initH, fopt);
    const float* initP = initT.data_ptr<float>();

    // ---- scratch ----
    auto scores = torch::empty({(long)n * K}, fopt);
    auto g = torch::empty({n}, fopt);
    auto h = torch::empty({n}, fopt);
    auto perm = torch::empty({n}, iopt);
    auto permTmp = torch::empty({n}, iopt);
    auto rankA = torch::empty({n}, iopt);
    auto keyBuf = torch::empty({n}, iopt);
    auto posBuf = torch::empty({n}, iopt);
    const long slotFloats = 3L * F * W;
    auto histPool = torch::empty({(long)(maxLeaf + 2) * slotFloats}, fopt);
    auto candKey = torch::zeros({2}, torch::TensorOptions().dtype(torch::kInt64).device(Xb.device()));
    auto leftOut = torch::empty({1}, iopt);
    auto totGH = torch::zeros({2}, fopt);
    auto devTotals = torch::empty({2}, fopt);
    auto totStage = torch::empty({4}, fopt);
    auto cntStage = torch::empty({2}, iopt);
    auto leafG = torch::empty({maxLeaf}, fopt);
    auto leafH = torch::empty({maxLeaf}, fopt);
    auto leafInfo = torch::empty({3 * 64}, iopt);
    auto leafNodeIds = torch::empty({64}, iopt);
    float* scoresP = scores.data_ptr<float>();
    float* gP = g.data_ptr<float>();
    float* hP = h.data_ptr<float>();
    int* permP = perm.data_ptr<int>();
    int* permTmpP = permTmp.data_ptr<int>();
    int* rankP = rankA.data_ptr<int>();
    int* keyBufP = keyBuf.data_ptr<int>();
    int* posBufP = posBuf.data_ptr<int>();
    float* histP = histPool.data_ptr<float>();
    unsigned long long* candKeyP = (unsigned long long*)candKey.data_ptr();
    int* leftOutP = leftOut.data_ptr<int>();
    float* totGHP = totGH.data_ptr<float>();
    float* devTotalsP = devTotals.data_ptr<float>();
    float* totStageP = totStage.data_ptr<float>();
    int* cntStageP = cntStage.data_ptr<int>();
    float* leafGP = leafG.data_ptr<float>();
    float* leafHP = leafH.data_ptr<float>();
    int* leafInfoP = leafInfo.data_ptr<int>();
    int* leafNodeIdsP = leafNodeIds.data_ptr<int>();

    fill_scores_kernel<<<(n * K + 255) / 256, 256, 0, cs>>>(
        scoresP, initP, n, (int)K);

    // ---- sparse structures (optimized mode, density-gated) ----
    bool use_sparse = false;
    torch::Tensor nzSampT, nzBinT, nzOffT;
    const int* nzSampP = nullptr;
    const uint8_t* nzBinP = nullptr;
    const int* nzOffP = nullptr;
    if (use_sparse_in && W >= 2) {
        auto counts = torch::empty({F}, iopt);
        nz_count_kernel<<<F, 256, 0, cs>>>(XbP, skipP, counts.data_ptr<int>(), F, n);
        auto cntHost = counts.cpu().contiguous();
        const int* cH = cntHost.data_ptr<int>();
        std::vector<int> offs(F + 1, 0);
        long total = 0;
        for (int f = 0; f < F; f++) { offs[f] = (int)total; total += cH[f]; }
        offs[F] = (int)total;
        double density = (double)total / ((double)n * (double)F);
        if (total > 0 && density < 0.5) {
            use_sparse = true;
            nzOffT = torch::tensor(offs, iopt);
            nzSampT = torch::empty({total}, iopt);
            nzBinT = torch::empty({total}, torch::TensorOptions().dtype(torch::kUInt8).device(Xb.device()));
            auto ticket = torch::zeros({F}, iopt);
            nzOffP = nzOffT.data_ptr<int>();
            nzSampP = nzSampT.data_ptr<int>();
            nzBinP = (const uint8_t*)nzBinT.data_ptr();
            nz_fill_kernel<<<F, 256, 0, cs>>>(XbP, skipP, nzOffP, ticket.data_ptr<int>(),
                                              (int*)nzSampP, (uint8_t*)nzBinP, F, n);
        }
    }

    // ---- EFB bundling state (packed layout: plane size = TW) ----
    const bool bundled = use_sparse && use_bundled_in;
    const long slotStride = bundled ? 3L * (long)TW : slotFloats;
    const long totalNz = use_sparse ? (long)nzSampT.size(0) : 0;
    torch::Tensor nzFeatT;
    const int* nzFeatP = nullptr;
    if (bundled) {
        nzFeatT = torch::empty({totalNz}, iopt);
        nzFeatP = nzFeatT.data_ptr<int>();
        nz_feat_fill_kernel<<<F, 256, 0, cs>>>(nzOffP, (int*)nzFeatP, F);
    }

    auto slotPtr = [&](int slot) { return histP + (long)slot * slotStride; };

    // ---- deterministic-mode state (v4; allocated only when on) ----
    const long slotI64 = bundled ? 2L * (long)TW : 2L * F * W;
    auto i64opt = torch::TensorOptions().dtype(torch::kInt64).device(Xb.device());
    auto histPoolI = det_in ? torch::empty({(long)(maxLeaf + 2) * slotI64}, i64opt)
                            : torch::empty({0}, i64opt);
    auto totGHiT = torch::zeros({2}, i64opt);
    auto rngTotIT = torch::empty({2}, i64opt);
    auto leafGiT = torch::empty({maxLeaf}, i64opt);
    auto leafHiT = torch::empty({maxLeaf}, i64opt);
    long long* histIP = det_in ? (long long*)histPoolI.data_ptr<int64_t>() : nullptr;
    long long* totGHiP = (long long*)totGHiT.data_ptr<int64_t>();
    long long* rngTotIP = (long long*)rngTotIT.data_ptr<int64_t>();
    long long* leafGiP = (long long*)leafGiT.data_ptr<int64_t>();
    long long* leafHiP = (long long*)leafHiT.data_ptr<int64_t>();
    auto slotPtrI = [&](int slot) { return histIP + (long)slot * slotI64; };

    auto build_dense = [&](int slot, int s, int e) {
        if (det_in) {
            cudaMemsetAsync(slotPtr(slot), 0, slotFloats * 4, cs);
            cudaMemsetAsync(slotPtrI(slot), 0, slotI64 * 8, cs);
            int m = e - s;
            int chunks = std::max(1, (m + 2047) / 2048);
            dim3 grid(chunks, F);
            hist_dense_i64_kernel<<<grid, 256, 0, cs>>>(
                XbP, permP, gP, hP, slotPtrI(slot),
                slotPtr(slot) + 2L * F * W, s, e, F, W, n);
            convert_hist_kernel<<<(unsigned)((2L * F * W + 255) / 256),
                                  256, 0, cs>>>(
                slotPtrI(slot), slotPtr(slot), (long)F * W);
            return;
        }
        cudaMemsetAsync(slotPtr(slot), 0, slotFloats * 4, cs);
        int m = e - s;
        int chunks = std::max(1, (m + 2047) / 2048);
        dim3 grid(chunks, F);
        hist_dense_kernel<<<grid, 256, 0, cs>>>(XbP, permP, gP, hP,
                                                slotPtr(slot), s, e, F, W, n);
    };

    // Sparse build; totals come from totPtr (device) if given, else a
    // range reduction into devTotals. If hostTot != nullptr the totals
    // are also copied to host (one sync).
    auto build_sparse = [&](int slot, int s, int e, const float* totPtr,
                            float* hostTot) {
        if (det_in) {
            cudaMemsetAsync(slotPtr(slot), 0, slotFloats * 4, cs);
            cudaMemsetAsync(slotPtrI(slot), 0, slotI64 * 8, cs);
            hist_sparse_i64_kernel<<<F, 256, 0, cs>>>(
                nzSampP, nzBinP, nzOffP, rankP, gP, hP, slotPtrI(slot),
                slotPtr(slot) + 2L * F * W, s, e, F, W);
            const long long* tpI;
            if (totPtr != nullptr) {
                tpI = totGHiP;  // root: totals from the grad kernel
            } else {
                range_totals_i64_kernel<<<1, 1024, 0, cs>>>(
                    permP, gP, hP, rngTotIP, s, e);
                tpI = rngTotIP;
            }
            fixup_i64_kernel<<<(F + 255) / 256, 256, 0, cs>>>(
                slotPtrI(slot), slotPtr(slot) + 2L * F * W, tpI, skipP,
                e - s, F, W);
            convert_hist_kernel<<<(unsigned)((2L * F * W + 255) / 256),
                                  256, 0, cs>>>(
                slotPtrI(slot), slotPtr(slot), (long)F * W);
            if (hostTot != nullptr) {
                tot_convert_kernel<<<1, 1, 0, cs>>>(tpI, devTotalsP);
                cudaMemcpyAsync(hostTot, devTotalsP, 8,
                                cudaMemcpyDeviceToHost, cs);
                cudaStreamSynchronize(cs);
            }
            return;
        }
        cudaMemsetAsync(slotPtr(slot), 0, slotFloats * 4, cs);
        hist_sparse_kernel<<<F, 256, 0, cs>>>(nzSampP, nzBinP, nzOffP, rankP,
                                              gP, hP, slotPtr(slot), s, e, F, W);
        const float* tp = totPtr;
        if (tp == nullptr) {
            range_totals_kernel<<<1, 1024, 0, cs>>>(permP, gP, hP, devTotalsP, s, e);
            tp = devTotalsP;
        }
        fixup_bin0_kernel<<<(F + 255) / 256, 256, 0, cs>>>(
            slotPtr(slot), tp, skipP, e - s, F, W);
        if (hostTot != nullptr) {
            cudaMemcpyAsync(hostTot, tp, 8, cudaMemcpyDeviceToHost, cs);
            cudaStreamSynchronize(cs);
        }
    };

    // Bundled sparse build: one flat pass over every nonzero entry;
    // totals handling mirrors build_sparse (minus the fixup -- the
    // bundled search reconstructs the skip bin from staged totals).
    auto build_bundled = [&](int slot, int s, int e, const float* totPtr,
                             float* hostTot) {
        if (det_in) {
            cudaMemsetAsync(slotPtr(slot), 0, slotStride * 4, cs);
            cudaMemsetAsync(slotPtrI(slot), 0, slotI64 * 8, cs);
            build_bundled_i64_kernel<<<(int)((totalNz + 255) / 256), 256,
                                       0, cs>>>(
                nzSampP, nzBinP, nzFeatP, rankP, gP, hP, slotPtrI(slot),
                slotPtr(slot) + 2L * TW, bundleOfP, bundleOffP,
                bundleStartP, skipP, s, e, totalNz, TW);
            convert_hist_kernel<<<(unsigned)((2L * TW + 255) / 256), 256,
                                  0, cs>>>(
                slotPtrI(slot), slotPtr(slot), (long)TW);
            if (hostTot != nullptr) {
                const float* tp = totPtr;
                if (tp == nullptr) {
                    range_totals_kernel<<<1, 1024, 0, cs>>>(
                        permP, gP, hP, devTotalsP, s, e);
                    tp = devTotalsP;
                }
                cudaMemcpyAsync(hostTot, tp, 8, cudaMemcpyDeviceToHost, cs);
                cudaStreamSynchronize(cs);
            }
            return;
        }
        cudaMemsetAsync(slotPtr(slot), 0, slotStride * 4, cs);
        build_bundled_kernel<<<(int)((totalNz + 255) / 256), 256, 0, cs>>>(
            nzSampP, nzBinP, nzFeatP, rankP, gP, hP, slotPtr(slot),
            bundleOfP, bundleOffP, bundleStartP, skipP, s, e, totalNz, TW);
        if (hostTot != nullptr) {
            const float* tp = totPtr;
            if (tp == nullptr) {
                range_totals_kernel<<<1, 1024, 0, cs>>>(permP, gP, hP, devTotalsP, s, e);
                tp = devTotalsP;
            }
            cudaMemcpyAsync(hostTot, tp, 8, cudaMemcpyDeviceToHost, cs);
            cudaStreamSynchronize(cs);
        }
    };

    // Batched candidate search: run search for each node in `nids`
    // (their hist slots), read all packed keys back with ONE sync, and
    // append HCands in the given (insertion) order.
    std::vector<HNode>* nodesPtr = nullptr;
    auto add_cand_batch = [&](std::vector<HCand>& cands,
                              const std::vector<int>& nids) {
        if (W < 2 || nids.empty()) return;
        int m = (int)nids.size();
        TORCH_CHECK(m <= 2, "add_cand_batch: at most 2 nodes per batch");
        cudaMemsetAsync(candKeyP, 0, m * 8, cs);
        if (bundled) {
            for (int j = 0; j < m; j++) {
                float th[2] = {(*nodesPtr)[nids[j]].totG,
                               (*nodesPtr)[nids[j]].totH};
                int tc[1] = {(*nodesPtr)[nids[j]].e - (*nodesPtr)[nids[j]].s};
                cudaMemcpyAsync(totStageP + 2 * j, th, 8,
                                cudaMemcpyHostToDevice, cs);
                cudaMemcpyAsync(cntStageP + j, tc, 4,
                                cudaMemcpyHostToDevice, cs);
            }
        }
        for (int j = 0; j < m; j++) {
            if (bundled) {
                search_bundled_kernel<<<(F + 255) / 256, 256, 0, cs>>>(
                    slotPtr((*nodesPtr)[nids[j]].slot), nbP, skipP,
                    bundleOfP, bundleOffP, bundleStartP, totStageP, cntStageP,
                    candKeyP, j, F, TW, W, lam, msl, mcw, use_mcw ? 1 : 0);
            } else {
                search_kernel<<<(F + 255) / 256, 256, 0, cs>>>(
                    slotPtr((*nodesPtr)[nids[j]].slot), nbP, candKeyP, j,
                    F, W, lam, msl, mcw, use_mcw ? 1 : 0);
            }
        }
        unsigned long long keys[2] = {0, 0};
        cudaMemcpyAsync(keys, candKeyP, m * 8, cudaMemcpyDeviceToHost, cs);
        cudaStreamSynchronize(cs);
        for (int j = 0; j < m; j++) {
            HCand c;
            c.node = nids[j];
            if (keys[j] == 0) {
                c.flat = -1;
                c.gain = -INFINITY;
            } else {
                c.gain = ordered_to_float((uint32_t)(keys[j] >> 32));
                c.flat = (int)(0xFFFFFFFFull - (keys[j] & 0xFFFFFFFFull));
            }
            cands.push_back(c);
        }
    };

    const int steps = (max_depth > 0) ? (int)max_depth + 1 : 64;

    // ---------------- main boosting loop ----------------
    for (int iter = 0; iter < max_iter; iter++) {
        for (int k = 0; k < K; k++) {
            const int tt = iter * (int)K + k;
            const int treeBase = tt * NMAX;
            iota_kernel<<<(n + 255) / 256, 256, 0, cs>>>(permP, n);
            if (use_sparse) iota_kernel<<<(n + 255) / 256, 256, 0, cs>>>(rankP, n);
            cudaMemsetAsync(totGHP, 0, 8, cs);
            if (det_in) {
                cudaMemsetAsync(totGHiP, 0, 16, cs);
                grad_kernel_i64<<<(n + 255) / 256, 256, 0, cs>>>(
                    scoresP, yP, gP, hP, use_sparse ? totGHiP : nullptr,
                    n, (int)K, k);
                if (use_sparse)
                    tot_convert_kernel<<<1, 1, 0, cs>>>(totGHiP, devTotalsP);
            } else {
                grad_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
                    scoresP, yP, gP, hP, use_sparse ? totGHP : nullptr,
                    n, (int)K, k);
            }

            // ---- grow one tree ----
            // v3 lever 3 dispatch: device-side growth (single kernel,
            // zero syncs) for the dense count-floor path at F <= 1024;
            // the host loop below is the general path.
            const bool devGrowth = use_device_growth_in && !use_mcw &&
                                   !use_sparse && !bundled && !det_in &&
                                   F <= 1024;
            if (devGrowth) {
                grow_tree_device_kernel<<<1, 512, 0, cs>>>(
                    XbP, nbP, F, W, n, gP, hP, histP, slotFloats,
                    permP, permTmpP, keyBufP, posBufP,
                    featP, thrP, leftP, rightP, leafP, valP,
                    scoresP, (int)K, k, lr, steps, treeBase,
                    maxLeaf, (int)max_depth, msl, lam);
                continue;
            }
            std::vector<HNode> nodes;
            nodes.reserve(2 * maxLeaf);
            std::vector<int> freeSlots;
            for (int sIdx = maxLeaf + 1; sIdx >= 0; sIdx--) freeSlots.push_back(sIdx);
            auto takeSlot = [&]() {
                int v = freeSlots.back();
                freeSlots.pop_back();
                return v;
            };
            nodesPtr = &nodes;
            HNode root;
            root.s = 0; root.e = n; root.depth = 0; root.slot = takeSlot();
            nodes.push_back(root);
            if (bundled) {
                float tot[2];
                build_bundled(nodes[0].slot, 0, n,
                              det_in ? devTotalsP : totGHP, tot);
                nodes[0].totG = tot[0];
                nodes[0].totH = tot[1];
            } else if (use_sparse) {
                float tot[2];
                build_sparse(nodes[0].slot, 0, n, totGHP, tot);
                nodes[0].totG = tot[0];
                nodes[0].totH = tot[1];
            } else {
                build_dense(nodes[0].slot, 0, n);
            }
            std::vector<HCand> cands;
            if (max_depth > 0) add_cand_batch(cands, {0});
            int leaves = 1;
            while (leaves < maxLeaf) {
                int bestIdx = -1;
                float bestGain = 0.f;
                for (int i = 0; i < (int)cands.size(); i++) {
                    HCand& c = cands[i];
                    if (!c.alive) continue;
                    if (!std::isfinite(c.gain) || c.gain <= 1e-12f) {
                        c.alive = false;
                        continue;
                    }
                    if (bestIdx < 0 || c.gain > bestGain) {
                        bestIdx = i;
                        bestGain = c.gain;
                    }
                }
                if (bestIdx < 0) break;
                const int nid = cands[bestIdx].node;
                const int flat = cands[bestIdx].flat;
                cands[bestIdx].alive = false;
                const int f = flat / (W - 1);
                const int t = flat % (W - 1);
                const int s = nodes[nid].s;
                const int e = nodes[nid].e;
                const int parentSlot = nodes[nid].slot;
                const int parentDepth = nodes[nid].depth;
                partition_kernel<<<1, 1024, 0, cs>>>(
                    XbP, permP, permTmpP, keyBufP, posBufP, leftOutP,
                    s, e, f, t, n);
                int cnt = 0;
                cudaMemcpyAsync(&cnt, leftOutP, 4, cudaMemcpyDeviceToHost, cs);
                cudaStreamSynchronize(cs);
                int m = e - s;
                restore_kernel<<<(m + 255) / 256, 256, 0, cs>>>(
                    permP, permTmpP, rankP, s, e, use_sparse ? 1 : 0);
                const int lid = (int)nodes.size();
                const int rid = lid + 1;
                nodes[nid].feat = f;
                nodes[nid].thr = t;
                nodes[nid].left = lid;
                nodes[nid].right = rid;
                nodes[nid].is_leaf = false;
                nodes[nid].slot = -1;
                HNode ln, rn;
                ln.s = s; ln.e = s + cnt; ln.depth = parentDepth + 1;
                rn.s = s + cnt; rn.e = e; rn.depth = parentDepth + 1;
                nodes.push_back(ln);
                nodes.push_back(rn);
                const bool leftSmaller = cnt <= (e - s - cnt);
                const int smallNode = leftSmaller ? lid : rid;
                const int largeNode = leftSmaller ? rid : lid;
                const int smallSlot = takeSlot();
                if (bundled) {
                    float tot[2];
                    build_bundled(smallSlot, nodes[smallNode].s,
                                  nodes[smallNode].e, nullptr, tot);
                    nodes[smallNode].totG = tot[0];
                    nodes[smallNode].totH = tot[1];
                    nodes[largeNode].totG = nodes[nid].totG - tot[0];
                    nodes[largeNode].totH = nodes[nid].totH - tot[1];
                } else if (use_sparse) {
                    float tot[2];
                    build_sparse(smallSlot, nodes[smallNode].s,
                                 nodes[smallNode].e, nullptr, tot);
                    nodes[smallNode].totG = tot[0];
                    nodes[smallNode].totH = tot[1];
                    nodes[largeNode].totG = nodes[nid].totG - tot[0];
                    nodes[largeNode].totH = nodes[nid].totH - tot[1];
                } else {
                    build_dense(smallSlot, nodes[smallNode].s, nodes[smallNode].e);
                }
                long total = slotStride;
                subtract_kernel<<<(int)((total + 255) / 256), 256, 0, cs>>>(
                    slotPtr(parentSlot), slotPtr(smallSlot), total);
                nodes[smallNode].slot = smallSlot;
                nodes[largeNode].slot = parentSlot;
                leaves++;
                std::vector<int> toCand;
                for (int cid : {lid, rid}) {
                    if (nodes[cid].depth < max_depth &&
                        (nodes[cid].e - nodes[cid].s) >= 2 * (int)msl) {
                        toCand.push_back(cid);
                    }
                }
                add_cand_batch(cands, toCand);
            }

            // ---- leaf valuation + forest write ----
            std::vector<int> leafIds;
            for (int i = 0; i < (int)nodes.size(); i++)
                if (nodes[i].is_leaf) leafIds.push_back(i);
            const int L = (int)leafIds.size();
            std::vector<int> byStart = leafIds;
            std::sort(byStart.begin(), byStart.end(),
                      [&](int a, int b) { return nodes[a].s < nodes[b].s; });
            std::vector<int> infoH(3 * L), idsH(L);
            for (int q = 0; q < L; q++) {
                int nid = byStart[q];
                int pos = (int)(std::find(leafIds.begin(), leafIds.end(), nid) -
                                leafIds.begin());
                infoH[3 * q] = nodes[nid].s;
                infoH[3 * q + 1] = nodes[nid].e;
                infoH[3 * q + 2] = pos;
            }
            for (int q = 0; q < L; q++) idsH[q] = leafIds[q];
            cudaMemcpyAsync(leafInfoP, infoH.data(), 3L * L * 4,
                            cudaMemcpyHostToDevice, cs);
            cudaMemcpyAsync(leafNodeIdsP, idsH.data(), (long)L * 4,
                            cudaMemcpyHostToDevice, cs);
            if (det_in) {
                cudaMemsetAsync(leafGiP, 0, L * 8, cs);
                cudaMemsetAsync(leafHiP, 0, L * 8, cs);
                leaf_accum_i64_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
                    permP, leafInfoP, gP, hP, leafGiP, leafHiP, n, L);
                leaf_convert_kernel<<<1, 64, 0, cs>>>(
                    leafGiP, leafHiP, leafGP, leafHP, L);
            } else {
                cudaMemsetAsync(leafGP, 0, L * 4, cs);
                cudaMemsetAsync(leafHP, 0, L * 4, cs);
                leaf_accum_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
                    permP, leafInfoP, gP, hP, leafGP, leafHP, n, L);
            }
            leaf_val_kernel<<<1, 32, 0, cs>>>(
                leafNodeIdsP, leafGP, leafHP, valP, treeBase, L, lam);
            const int nodeCount = (int)nodes.size();
            std::vector<int> fH(nodeCount), tH(nodeCount), lH(nodeCount),
                rH(nodeCount), lfH(nodeCount);
            for (int i = 0; i < nodeCount; i++) {
                fH[i] = nodes[i].feat;
                tH[i] = nodes[i].thr;
                lH[i] = nodes[i].left;
                rH[i] = nodes[i].right;
                lfH[i] = nodes[i].is_leaf ? 1 : 0;
            }
            cudaMemcpyAsync(featP + treeBase, fH.data(), nodeCount * 4,
                            cudaMemcpyHostToDevice, cs);
            cudaMemcpyAsync(thrP + treeBase, tH.data(), nodeCount * 4,
                            cudaMemcpyHostToDevice, cs);
            cudaMemcpyAsync(leftP + treeBase, lH.data(), nodeCount * 4,
                            cudaMemcpyHostToDevice, cs);
            cudaMemcpyAsync(rightP + treeBase, rH.data(), nodeCount * 4,
                            cudaMemcpyHostToDevice, cs);
            cudaMemcpyAsync(leafP + treeBase, lfH.data(), nodeCount * 4,
                            cudaMemcpyHostToDevice, cs);

            walk_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
                XbP, featP, thrP, leftP, rightP, valP, leafP,
                scoresP, n, (int)K, k, lr, steps, treeBase);
        }
    }
    cudaStreamSynchronize(cs);
    return {featT, thrT, leftT, rightT, valT, leafT, initT};
}

// On-device binning (v3 lever 1): X (n, F) float32 -> Xb (F, n)
// uint8, thresholds pad (F, Q) float32 (+inf tail), n_bins (F,) int32.
// Bit-identical to the Python/torch path it replaces (see kernel
// notes); n is capped at 8192 by the shared-memory sort, the Python
// side falls back to the legacy torch binning above that.
std::vector<torch::Tensor> bin_matrix(torch::Tensor X, torch::Tensor qs) {
    TORCH_CHECK(X.is_cuda() && X.dtype() == torch::kFloat32 && X.dim() == 2,
                "bin_matrix: X must be CUDA float32 (n, F)");
    TORCH_CHECK(qs.is_cuda() && qs.dtype() == torch::kFloat32 && qs.dim() == 1,
                "bin_matrix: qs must be CUDA float32 (Q,)");
    const int n = (int)X.size(0);
    const int F = (int)X.size(1);
    const int Q = (int)qs.size(0);
    int P = 1;
    while (P < n) P <<= 1;
    TORCH_CHECK(P <= 8192, "bin_matrix: n too large for shared-memory sort");
    auto stream = at::cuda::getCurrentCUDAStream();
    cudaStream_t cs = stream.stream();
    auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
    auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(X.device());
    auto uopt = torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
    auto Xt = torch::empty({(long)F * n}, fopt);
    auto Xs = torch::empty({(long)F * n}, fopt);
    auto pad = torch::empty({(long)F * Q}, fopt);
    auto nBins = torch::empty({F}, iopt);
    auto Xb = torch::empty({(long)F * n}, uopt);
    const float* XP = X.data_ptr<float>();
    float* XtP = Xt.data_ptr<float>();
    float* XsP = Xs.data_ptr<float>();
    const long total = (long)n * F;
    transpose_kernel<<<(unsigned)((total + 255) / 256), 256, 0, cs>>>(
        XP, XtP, n, F);
    cudaMemcpyAsync(XsP, XtP, total * 4, cudaMemcpyDeviceToDevice, cs);
    sort_col_kernel<<<F, 256, (size_t)P * 4, cs>>>(XsP, n, P);
    thr_kernel<<<F, 256, 0, cs>>>(XsP, qs.data_ptr<float>(),
                                  pad.data_ptr<float>(),
                                  nBins.data_ptr<int>(), n, Q);
    bin_apply_kernel<<<(unsigned)((total + 255) / 256), 256, 0, cs>>>(
        XtP, pad.data_ptr<float>(), (uint8_t*)Xb.data_ptr(), n, F, Q);
    return {Xb.view({F, n}), pad.view({F, Q}), nBins};
}

// Sparse-structure build, factored out so the sharded path can build
// the nonzero lists ONCE per fit instead of once per iteration.
// Returns (nzSamp, nzBin, nzOff, nzFeat); all four are empty when the
// density gate keeps the matrix dense. nzFeat is filled only when
// bundling is requested.
std::vector<torch::Tensor> build_nz(torch::Tensor Xb,
                                    torch::Tensor skip_bins,
                                    torch::Tensor bundle_of,
                                    bool use_bundled_in) {
    auto stream = at::cuda::getCurrentCUDAStream();
    cudaStream_t cs = stream.stream();
    const int F = (int)Xb.size(0);
    const int n = (int)Xb.size(1);
    auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(Xb.device());
    auto uopt = torch::TensorOptions().dtype(torch::kUInt8).device(Xb.device());
    auto emptyI = torch::empty({0}, iopt);
    auto emptyU = torch::empty({0}, uopt);
    const uint8_t* XbP = (const uint8_t*)Xb.data_ptr();
    const int* skipP = skip_bins.data_ptr<int>();
    auto counts = torch::empty({F}, iopt);
    nz_count_kernel<<<F, 256, 0, cs>>>(XbP, skipP, counts.data_ptr<int>(), F, n);
    auto cntHost = counts.cpu().contiguous();
    const int* cH = cntHost.data_ptr<int>();
    std::vector<int> offs(F + 1, 0);
    long total = 0;
    for (int f = 0; f < F; f++) { offs[f] = (int)total; total += cH[f]; }
    offs[F] = (int)total;
    double density = (double)total / ((double)n * (double)F);
    if (!(total > 0 && density < 0.5))
        return {emptyI, emptyU, emptyI, emptyI};
    auto nzOffT = torch::tensor(offs, iopt);
    auto nzSampT = torch::empty({total}, iopt);
    auto nzBinT = torch::empty({total}, uopt);
    auto ticket = torch::zeros({F}, iopt);
    nz_fill_kernel<<<F, 256, 0, cs>>>(XbP, skipP, nzOffT.data_ptr<int>(),
                                      ticket.data_ptr<int>(),
                                      nzSampT.data_ptr<int>(),
                                      (uint8_t*)nzBinT.data_ptr(), F, n);
    auto nzFeatT = emptyI;
    if (use_bundled_in) {
        nzFeatT = torch::empty({total}, iopt);
        nz_feat_fill_kernel<<<F, 256, 0, cs>>>(nzOffT.data_ptr<int>(),
                                              nzFeatT.data_ptr<int>(), F);
    }
    return {nzSampT, nzBinT, nzOffT, nzFeatT};
}

// Two-GPU forest sharding support (v3 lever 2, optimized mode):
// grows ONE boosting iteration's trees for a subset of classes on
// this device, with gradients computed from the FROZEN iteration-
// start scores for every class in the subset (class-parallel
// semantics -- the standard XGBoost iteration structure, and a
// deliberate optimized-mode semantics change vs the sequential
// per-class recomputation in fit_forest). Score deltas accumulate
// into a zeroed (n, K) buffer the caller merges. Host orchestration
// duplicates fit_forest's growth block (the kernels are all shared);
// the two orchestrations differ in score ownership, which is exactly
// the semantics boundary between the modes.
std::vector<torch::Tensor> grow_class_trees(
    torch::Tensor Xb, torch::Tensor n_bins, torch::Tensor skip_bins,
    torch::Tensor y, torch::Tensor scores_frozen,
    std::vector<int64_t> class_list,
    int64_t K, int64_t max_leaf_nodes, int64_t max_depth,
    int64_t min_samples_leaf, double lr_d, double l2_d,
    double min_child_weight_d, bool use_mcw, bool use_sparse_in,
    torch::Tensor bundle_of, torch::Tensor bundle_off,
    torch::Tensor bundle_start, int64_t total_width_in,
    bool use_bundled_in,
    torch::Tensor nz_samp_in, torch::Tensor nz_bin_in,
    torch::Tensor nz_off_in, torch::Tensor nz_feat_in,
    int64_t prebuilt_sparse, bool det_in) {
    pybind11::gil_scoped_release gil_release;
    TORCH_CHECK(Xb.is_cuda() && Xb.dtype() == torch::kUInt8 && Xb.dim() == 2,
                "Xb must be a CUDA uint8 (F, n) tensor");
    TORCH_CHECK(scores_frozen.is_cuda() &&
                scores_frozen.dtype() == torch::kFloat32,
                "scores_frozen must be CUDA float32 (n, K)");
    auto stream = at::cuda::getCurrentCUDAStream();
    cudaStream_t cs = stream.stream();

    const int F = (int)Xb.size(0);
    const int n = (int)Xb.size(1);
    const float lr = (float)lr_d;
    const float lam = (float)l2_d;
    const float msl = (float)min_samples_leaf;
    const float mcw = (float)min_child_weight_d;
    const int maxLeaf = (int)max_leaf_nodes;
    const int C = (int)class_list.size();

    auto nbHost = n_bins.cpu().contiguous();
    const int* nbH = nbHost.data_ptr<int>();
    int W = 0;
    for (int f = 0; f < F; f++) W = std::max(W, (int)nbH[f]);

    const uint8_t* XbP = (const uint8_t*)Xb.data_ptr();
    const int* nbP = n_bins.data_ptr<int>();
    const int* skipP = skip_bins.data_ptr<int>();
    const int* bundleOfP = use_bundled_in ? bundle_of.data_ptr<int>() : nullptr;
    const int* bundleOffP = use_bundled_in ? bundle_off.data_ptr<int>() : nullptr;
    const int* bundleStartP = use_bundled_in ? bundle_start.data_ptr<int>() : nullptr;
    const int TW = (int)total_width_in;
    const int* yP = y.data_ptr<int>();
    const float* frozenP = scores_frozen.data_ptr<float>();

    const int NMAX = std::max(2, 2 * maxLeaf);
    auto iopt = torch::TensorOptions().dtype(torch::kInt32).device(Xb.device());
    auto fopt = torch::TensorOptions().dtype(torch::kFloat32).device(Xb.device());
    auto featT = torch::zeros({C, NMAX}, iopt);
    auto thrT = torch::zeros({C, NMAX}, iopt);
    auto leftT = torch::zeros({C, NMAX}, iopt);
    auto rightT = torch::zeros({C, NMAX}, iopt);
    auto leafT = torch::zeros({C, NMAX}, iopt);
    auto valT = torch::zeros({C, NMAX}, fopt);
    auto delta = torch::zeros({(long)n, K}, fopt);
    int* featP = featT.data_ptr<int>();
    int* thrP = thrT.data_ptr<int>();
    int* leftP = leftT.data_ptr<int>();
    int* rightP = rightT.data_ptr<int>();
    int* leafP = leafT.data_ptr<int>();
    float* valP = valT.data_ptr<float>();
    float* deltaP = delta.data_ptr<float>();

    auto g = torch::empty({n}, fopt);
    auto h = torch::empty({n}, fopt);
    auto perm = torch::empty({n}, iopt);
    auto permTmp = torch::empty({n}, iopt);
    auto rankA = torch::empty({n}, iopt);
    auto keyBuf = torch::empty({n}, iopt);
    auto posBuf = torch::empty({n}, iopt);
    const long slotFloats = 3L * F * W;
    auto histPool = torch::empty({(long)(maxLeaf + 2) * slotFloats}, fopt);
    auto candKey = torch::zeros({2}, torch::TensorOptions().dtype(torch::kInt64).device(Xb.device()));
    auto leftOut = torch::empty({1}, iopt);
    auto totGH = torch::zeros({2}, fopt);
    auto devTotals = torch::empty({2}, fopt);
    auto totStage = torch::empty({4}, fopt);
    auto cntStage = torch::empty({2}, iopt);
    auto leafG = torch::empty({maxLeaf}, fopt);
    auto leafH = torch::empty({maxLeaf}, fopt);
    auto leafInfo = torch::empty({3 * 64}, iopt);
    auto leafNodeIds = torch::empty({64}, iopt);
    float* gP = g.data_ptr<float>();
    float* hP = h.data_ptr<float>();
    int* permP = perm.data_ptr<int>();
    int* permTmpP = permTmp.data_ptr<int>();
    int* rankP = rankA.data_ptr<int>();
    int* keyBufP = keyBuf.data_ptr<int>();
    int* posBufP = posBuf.data_ptr<int>();
    float* histP = histPool.data_ptr<float>();
    unsigned long long* candKeyP = (unsigned long long*)candKey.data_ptr();
    int* leftOutP = leftOut.data_ptr<int>();
    float* totGHP = totGH.data_ptr<float>();
    float* devTotalsP = devTotals.data_ptr<float>();
    float* totStageP = totStage.data_ptr<float>();
    int* cntStageP = cntStage.data_ptr<int>();
    float* leafGP = leafG.data_ptr<float>();
    float* leafHP = leafH.data_ptr<float>();
    int* leafInfoP = leafInfo.data_ptr<int>();
    int* leafNodeIdsP = leafNodeIds.data_ptr<int>();

    // ---- sparse structures (same density gate as fit_forest) ----
    bool use_sparse = false;
    torch::Tensor nzSampT, nzBinT, nzOffT;
    const int* nzSampP = nullptr;
    const uint8_t* nzBinP = nullptr;
    const int* nzOffP = nullptr;
    if (prebuilt_sparse >= 0) {
        // Sharded path: structures built once per fit by build_nz and
        // passed in (per-iteration rebuilds scan the whole matrix).
        use_sparse = (prebuilt_sparse == 1);
        if (use_sparse) {
            nzSampT = nz_samp_in;
            nzBinT = nz_bin_in;
            nzOffT = nz_off_in;
            nzSampP = nzSampT.data_ptr<int>();
            nzBinP = (const uint8_t*)nzBinT.data_ptr();
            nzOffP = nzOffT.data_ptr<int>();
        }
    } else if (use_sparse_in && W >= 2) {
        auto counts = torch::empty({F}, iopt);
        nz_count_kernel<<<F, 256, 0, cs>>>(XbP, skipP, counts.data_ptr<int>(), F, n);
        auto cntHost = counts.cpu().contiguous();
        const int* cH = cntHost.data_ptr<int>();
        std::vector<int> offs(F + 1, 0);
        long total = 0;
        for (int f = 0; f < F; f++) { offs[f] = (int)total; total += cH[f]; }
        offs[F] = (int)total;
        double density = (double)total / ((double)n * (double)F);
        if (total > 0 && density < 0.5) {
            use_sparse = true;
            nzOffT = torch::tensor(offs, iopt);
            nzSampT = torch::empty({total}, iopt);
            nzBinT = torch::empty({total}, torch::TensorOptions().dtype(torch::kUInt8).device(Xb.device()));
            auto ticket = torch::zeros({F}, iopt);
            nzOffP = nzOffT.data_ptr<int>();
            nzSampP = nzSampT.data_ptr<int>();
            nzBinP = (const uint8_t*)nzBinT.data_ptr();
            nz_fill_kernel<<<F, 256, 0, cs>>>(XbP, skipP, nzOffP, ticket.data_ptr<int>(),
                                              (int*)nzSampP, (uint8_t*)nzBinP, F, n);
        }
    }
    const bool bundled = use_sparse && use_bundled_in;
    const long slotStride = bundled ? 3L * (long)TW : slotFloats;
    const long totalNz = use_sparse ? (long)nzSampT.size(0) : 0;
    torch::Tensor nzFeatT;
    const int* nzFeatP = nullptr;
    if (bundled && prebuilt_sparse >= 0 && nz_feat_in.numel() > 0) {
        nzFeatT = nz_feat_in;
        nzFeatP = nzFeatT.data_ptr<int>();
    } else if (bundled) {
        nzFeatT = torch::empty({totalNz}, iopt);
        nzFeatP = nzFeatT.data_ptr<int>();
        nz_feat_fill_kernel<<<F, 256, 0, cs>>>(nzOffP, (int*)nzFeatP, F);
    }
    auto slotPtr = [&](int slot) { return histP + (long)slot * slotStride; };

    // ---- deterministic-mode state (v4; allocated only when on) ----
    const long slotI64 = bundled ? 2L * (long)TW : 2L * F * W;
    auto i64opt = torch::TensorOptions().dtype(torch::kInt64).device(Xb.device());
    auto histPoolI = det_in ? torch::empty({(long)(maxLeaf + 2) * slotI64}, i64opt)
                            : torch::empty({0}, i64opt);
    auto totGHiT = torch::zeros({2}, i64opt);
    auto rngTotIT = torch::empty({2}, i64opt);
    auto leafGiT = torch::empty({maxLeaf}, i64opt);
    auto leafHiT = torch::empty({maxLeaf}, i64opt);
    long long* histIP = det_in ? (long long*)histPoolI.data_ptr<int64_t>() : nullptr;
    long long* totGHiP = (long long*)totGHiT.data_ptr<int64_t>();
    long long* rngTotIP = (long long*)rngTotIT.data_ptr<int64_t>();
    long long* leafGiP = (long long*)leafGiT.data_ptr<int64_t>();
    long long* leafHiP = (long long*)leafHiT.data_ptr<int64_t>();
    auto slotPtrI = [&](int slot) { return histIP + (long)slot * slotI64; };
    auto build_dense = [&](int slot, int s, int e) {
        if (det_in) {
            cudaMemsetAsync(slotPtr(slot), 0, slotFloats * 4, cs);
            cudaMemsetAsync(slotPtrI(slot), 0, slotI64 * 8, cs);
            int m = e - s;
            int chunks = std::max(1, (m + 2047) / 2048);
            dim3 grid(chunks, F);
            hist_dense_i64_kernel<<<grid, 256, 0, cs>>>(
                XbP, permP, gP, hP, slotPtrI(slot),
                slotPtr(slot) + 2L * F * W, s, e, F, W, n);
            convert_hist_kernel<<<(unsigned)((2L * F * W + 255) / 256),
                                  256, 0, cs>>>(
                slotPtrI(slot), slotPtr(slot), (long)F * W);
            return;
        }
        cudaMemsetAsync(slotPtr(slot), 0, slotFloats * 4, cs);
        int m = e - s;
        int chunks = std::max(1, (m + 2047) / 2048);
        dim3 grid(chunks, F);
        hist_dense_kernel<<<grid, 256, 0, cs>>>(XbP, permP, gP, hP,
                                                slotPtr(slot), s, e, F, W, n);
    };
    auto build_sparse = [&](int slot, int s, int e, const float* totPtr,
                            float* hostTot) {
        if (det_in) {
            cudaMemsetAsync(slotPtr(slot), 0, slotFloats * 4, cs);
            cudaMemsetAsync(slotPtrI(slot), 0, slotI64 * 8, cs);
            hist_sparse_i64_kernel<<<F, 256, 0, cs>>>(
                nzSampP, nzBinP, nzOffP, rankP, gP, hP, slotPtrI(slot),
                slotPtr(slot) + 2L * F * W, s, e, F, W);
            const long long* tpI;
            if (totPtr != nullptr) {
                tpI = totGHiP;  // root: totals from the grad kernel
            } else {
                range_totals_i64_kernel<<<1, 1024, 0, cs>>>(
                    permP, gP, hP, rngTotIP, s, e);
                tpI = rngTotIP;
            }
            fixup_i64_kernel<<<(F + 255) / 256, 256, 0, cs>>>(
                slotPtrI(slot), slotPtr(slot) + 2L * F * W, tpI, skipP,
                e - s, F, W);
            convert_hist_kernel<<<(unsigned)((2L * F * W + 255) / 256),
                                  256, 0, cs>>>(
                slotPtrI(slot), slotPtr(slot), (long)F * W);
            if (hostTot != nullptr) {
                tot_convert_kernel<<<1, 1, 0, cs>>>(tpI, devTotalsP);
                cudaMemcpyAsync(hostTot, devTotalsP, 8,
                                cudaMemcpyDeviceToHost, cs);
                cudaStreamSynchronize(cs);
            }
            return;
        }
        cudaMemsetAsync(slotPtr(slot), 0, slotFloats * 4, cs);
        hist_sparse_kernel<<<F, 256, 0, cs>>>(nzSampP, nzBinP, nzOffP, rankP,
                                              gP, hP, slotPtr(slot), s, e, F, W);
        const float* tp = totPtr;
        if (tp == nullptr) {
            range_totals_kernel<<<1, 1024, 0, cs>>>(permP, gP, hP, devTotalsP, s, e);
            tp = devTotalsP;
        }
        fixup_bin0_kernel<<<(F + 255) / 256, 256, 0, cs>>>(
            slotPtr(slot), tp, skipP, e - s, F, W);
        if (hostTot != nullptr) {
            cudaMemcpyAsync(hostTot, tp, 8, cudaMemcpyDeviceToHost, cs);
            cudaStreamSynchronize(cs);
        }
    };
    auto build_bundled = [&](int slot, int s, int e, const float* totPtr,
                             float* hostTot) {
        if (det_in) {
            cudaMemsetAsync(slotPtr(slot), 0, slotStride * 4, cs);
            cudaMemsetAsync(slotPtrI(slot), 0, slotI64 * 8, cs);
            build_bundled_i64_kernel<<<(int)((totalNz + 255) / 256), 256,
                                       0, cs>>>(
                nzSampP, nzBinP, nzFeatP, rankP, gP, hP, slotPtrI(slot),
                slotPtr(slot) + 2L * TW, bundleOfP, bundleOffP,
                bundleStartP, skipP, s, e, totalNz, TW);
            convert_hist_kernel<<<(unsigned)((2L * TW + 255) / 256), 256,
                                  0, cs>>>(
                slotPtrI(slot), slotPtr(slot), (long)TW);
            if (hostTot != nullptr) {
                const float* tp = totPtr;
                if (tp == nullptr) {
                    range_totals_kernel<<<1, 1024, 0, cs>>>(
                        permP, gP, hP, devTotalsP, s, e);
                    tp = devTotalsP;
                }
                cudaMemcpyAsync(hostTot, tp, 8, cudaMemcpyDeviceToHost, cs);
                cudaStreamSynchronize(cs);
            }
            return;
        }
        cudaMemsetAsync(slotPtr(slot), 0, slotStride * 4, cs);
        build_bundled_kernel<<<(int)((totalNz + 255) / 256), 256, 0, cs>>>(
            nzSampP, nzBinP, nzFeatP, rankP, gP, hP, slotPtr(slot),
            bundleOfP, bundleOffP, bundleStartP, skipP, s, e, totalNz, TW);
        if (hostTot != nullptr) {
            const float* tp = totPtr;
            if (tp == nullptr) {
                range_totals_kernel<<<1, 1024, 0, cs>>>(permP, gP, hP, devTotalsP, s, e);
                tp = devTotalsP;
            }
            cudaMemcpyAsync(hostTot, tp, 8, cudaMemcpyDeviceToHost, cs);
            cudaStreamSynchronize(cs);
        }
    };
    std::vector<HNode>* nodesPtr = nullptr;
    auto add_cand_batch = [&](std::vector<HCand>& cands,
                              const std::vector<int>& nids) {
        if (W < 2 || nids.empty()) return;
        int m = (int)nids.size();
        TORCH_CHECK(m <= 2, "add_cand_batch: at most 2 nodes per batch");
        cudaMemsetAsync(candKeyP, 0, m * 8, cs);
        if (bundled) {
            for (int j = 0; j < m; j++) {
                float th[2] = {(*nodesPtr)[nids[j]].totG,
                               (*nodesPtr)[nids[j]].totH};
                int tc[1] = {(*nodesPtr)[nids[j]].e - (*nodesPtr)[nids[j]].s};
                cudaMemcpyAsync(totStageP + 2 * j, th, 8,
                                cudaMemcpyHostToDevice, cs);
                cudaMemcpyAsync(cntStageP + j, tc, 4,
                                cudaMemcpyHostToDevice, cs);
            }
        }
        for (int j = 0; j < m; j++) {
            if (bundled) {
                search_bundled_kernel<<<(F + 255) / 256, 256, 0, cs>>>(
                    slotPtr((*nodesPtr)[nids[j]].slot), nbP, skipP,
                    bundleOfP, bundleOffP, bundleStartP, totStageP, cntStageP,
                    candKeyP, j, F, TW, W, lam, msl, mcw, use_mcw ? 1 : 0);
            } else {
                search_kernel<<<(F + 255) / 256, 256, 0, cs>>>(
                    slotPtr((*nodesPtr)[nids[j]].slot), nbP, candKeyP, j,
                    F, W, lam, msl, mcw, use_mcw ? 1 : 0);
            }
        }
        unsigned long long keys[2] = {0, 0};
        cudaMemcpyAsync(keys, candKeyP, m * 8, cudaMemcpyDeviceToHost, cs);
        cudaStreamSynchronize(cs);
        for (int j = 0; j < m; j++) {
            HCand c;
            c.node = nids[j];
            if (keys[j] == 0) {
                c.flat = -1;
                c.gain = -INFINITY;
            } else {
                c.gain = ordered_to_float((uint32_t)(keys[j] >> 32));
                c.flat = (int)(0xFFFFFFFFull - (keys[j] & 0xFFFFFFFFull));
            }
            cands.push_back(c);
        }
    };

    const int steps = (max_depth > 0) ? (int)max_depth + 1 : 64;

    for (int idx = 0; idx < C; idx++) {
        const int k = (int)class_list[idx];
        const int treeBase = idx * NMAX;
        iota_kernel<<<(n + 255) / 256, 256, 0, cs>>>(permP, n);
        if (use_sparse) iota_kernel<<<(n + 255) / 256, 256, 0, cs>>>(rankP, n);
        cudaMemsetAsync(totGHP, 0, 8, cs);
        if (det_in) {
            cudaMemsetAsync(totGHiP, 0, 16, cs);
            grad_kernel_i64<<<(n + 255) / 256, 256, 0, cs>>>(
                frozenP, yP, gP, hP, use_sparse ? totGHiP : nullptr,
                n, (int)K, k);
            if (use_sparse)
                tot_convert_kernel<<<1, 1, 0, cs>>>(totGHiP, devTotalsP);
        } else {
            grad_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
                frozenP, yP, gP, hP, use_sparse ? totGHP : nullptr,
                n, (int)K, k);
        }

        std::vector<HNode> nodes;
        nodes.reserve(2 * maxLeaf);
        std::vector<int> freeSlots;
        for (int sIdx = maxLeaf + 1; sIdx >= 0; sIdx--) freeSlots.push_back(sIdx);
        auto takeSlot = [&]() {
            int v = freeSlots.back();
            freeSlots.pop_back();
            return v;
        };
        nodesPtr = &nodes;
        HNode root;
        root.s = 0; root.e = n; root.depth = 0; root.slot = takeSlot();
        nodes.push_back(root);
        if (bundled) {
            float tot[2];
            build_bundled(nodes[0].slot, 0, n,
                          det_in ? devTotalsP : totGHP, tot);
            nodes[0].totG = tot[0];
            nodes[0].totH = tot[1];
        } else if (use_sparse) {
            float tot[2];
            build_sparse(nodes[0].slot, 0, n, totGHP, tot);
            nodes[0].totG = tot[0];
            nodes[0].totH = tot[1];
        } else {
            build_dense(nodes[0].slot, 0, n);
        }
        std::vector<HCand> cands;
        if (max_depth > 0) add_cand_batch(cands, {0});
        int leaves = 1;
        while (leaves < maxLeaf) {
            int bestIdx = -1;
            float bestGain = 0.f;
            for (int i = 0; i < (int)cands.size(); i++) {
                HCand& c = cands[i];
                if (!c.alive) continue;
                if (!std::isfinite(c.gain) || c.gain <= 1e-12f) {
                    c.alive = false;
                    continue;
                }
                if (bestIdx < 0 || c.gain > bestGain) {
                    bestIdx = i;
                    bestGain = c.gain;
                }
            }
            if (bestIdx < 0) break;
            const int nid = cands[bestIdx].node;
            const int flat = cands[bestIdx].flat;
            cands[bestIdx].alive = false;
            const int f = flat / (W - 1);
            const int t = flat % (W - 1);
            const int s = nodes[nid].s;
            const int e = nodes[nid].e;
            const int parentSlot = nodes[nid].slot;
            const int parentDepth = nodes[nid].depth;
            partition_kernel<<<1, 1024, 0, cs>>>(
                XbP, permP, permTmpP, keyBufP, posBufP, leftOutP,
                s, e, f, t, n);
            int cnt = 0;
            cudaMemcpyAsync(&cnt, leftOutP, 4, cudaMemcpyDeviceToHost, cs);
            cudaStreamSynchronize(cs);
            int m = e - s;
            restore_kernel<<<(m + 255) / 256, 256, 0, cs>>>(
                permP, permTmpP, rankP, s, e, use_sparse ? 1 : 0);
            const int lid = (int)nodes.size();
            const int rid = lid + 1;
            nodes[nid].feat = f;
            nodes[nid].thr = t;
            nodes[nid].left = lid;
            nodes[nid].right = rid;
            nodes[nid].is_leaf = false;
            nodes[nid].slot = -1;
            HNode ln, rn;
            ln.s = s; ln.e = s + cnt; ln.depth = parentDepth + 1;
            rn.s = s + cnt; rn.e = e; rn.depth = parentDepth + 1;
            nodes.push_back(ln);
            nodes.push_back(rn);
            const bool leftSmaller = cnt <= (e - s - cnt);
            const int smallNode = leftSmaller ? lid : rid;
            const int largeNode = leftSmaller ? rid : lid;
            const int smallSlot = takeSlot();
            if (bundled) {
                float tot[2];
                build_bundled(smallSlot, nodes[smallNode].s,
                              nodes[smallNode].e, nullptr, tot);
                nodes[smallNode].totG = tot[0];
                nodes[smallNode].totH = tot[1];
                nodes[largeNode].totG = nodes[nid].totG - tot[0];
                nodes[largeNode].totH = nodes[nid].totH - tot[1];
            } else if (use_sparse) {
                float tot[2];
                build_sparse(smallSlot, nodes[smallNode].s,
                             nodes[smallNode].e, nullptr, tot);
                nodes[smallNode].totG = tot[0];
                nodes[smallNode].totH = tot[1];
                nodes[largeNode].totG = nodes[nid].totG - tot[0];
                nodes[largeNode].totH = nodes[nid].totH - tot[1];
            } else {
                build_dense(smallSlot, nodes[smallNode].s, nodes[smallNode].e);
            }
            long total = slotStride;
            subtract_kernel<<<(int)((total + 255) / 256), 256, 0, cs>>>(
                slotPtr(parentSlot), slotPtr(smallSlot), total);
            nodes[smallNode].slot = smallSlot;
            nodes[largeNode].slot = parentSlot;
            leaves++;
            std::vector<int> toCand;
            for (int cid : {lid, rid}) {
                if (nodes[cid].depth < max_depth &&
                    (nodes[cid].e - nodes[cid].s) >= 2 * (int)msl) {
                    toCand.push_back(cid);
                }
            }
            add_cand_batch(cands, toCand);
        }

        std::vector<int> leafIds;
        for (int i = 0; i < (int)nodes.size(); i++)
            if (nodes[i].is_leaf) leafIds.push_back(i);
        const int L = (int)leafIds.size();
        std::vector<int> byStart = leafIds;
        std::sort(byStart.begin(), byStart.end(),
                  [&](int a, int b) { return nodes[a].s < nodes[b].s; });
        std::vector<int> infoH(3 * L), idsH(L);
        for (int q = 0; q < L; q++) {
            int nid = byStart[q];
            int pos = (int)(std::find(leafIds.begin(), leafIds.end(), nid) -
                            leafIds.begin());
            infoH[3 * q] = nodes[nid].s;
            infoH[3 * q + 1] = nodes[nid].e;
            infoH[3 * q + 2] = pos;
        }
        for (int q = 0; q < L; q++) idsH[q] = leafIds[q];
        cudaMemcpyAsync(leafInfoP, infoH.data(), 3L * L * 4,
                        cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(leafNodeIdsP, idsH.data(), (long)L * 4,
                        cudaMemcpyHostToDevice, cs);
        if (det_in) {
            cudaMemsetAsync(leafGiP, 0, L * 8, cs);
            cudaMemsetAsync(leafHiP, 0, L * 8, cs);
            leaf_accum_i64_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
                permP, leafInfoP, gP, hP, leafGiP, leafHiP, n, L);
            leaf_convert_kernel<<<1, 64, 0, cs>>>(
                leafGiP, leafHiP, leafGP, leafHP, L);
        } else {
            cudaMemsetAsync(leafGP, 0, L * 4, cs);
            cudaMemsetAsync(leafHP, 0, L * 4, cs);
            leaf_accum_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
                permP, leafInfoP, gP, hP, leafGP, leafHP, n, L);
        }
        leaf_val_kernel<<<1, 32, 0, cs>>>(
            leafNodeIdsP, leafGP, leafHP, valP, treeBase, L, lam);
        const int nodeCount = (int)nodes.size();
        std::vector<int> fH(nodeCount), tH(nodeCount), lH(nodeCount),
            rH(nodeCount), lfH(nodeCount);
        for (int i = 0; i < nodeCount; i++) {
            fH[i] = nodes[i].feat;
            tH[i] = nodes[i].thr;
            lH[i] = nodes[i].left;
            rH[i] = nodes[i].right;
            lfH[i] = nodes[i].is_leaf ? 1 : 0;
        }
        cudaMemcpyAsync(featP + treeBase, fH.data(), nodeCount * 4,
                        cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(thrP + treeBase, tH.data(), nodeCount * 4,
                        cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(leftP + treeBase, lH.data(), nodeCount * 4,
                        cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(rightP + treeBase, rH.data(), nodeCount * 4,
                        cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(leafP + treeBase, lfH.data(), nodeCount * 4,
                        cudaMemcpyHostToDevice, cs);

        walk_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
            XbP, featP, thrP, leftP, rightP, valP, leafP,
            deltaP, n, (int)K, k, lr, steps, treeBase);
    }
    cudaStreamSynchronize(cs);
    return {featT, thrT, leftT, rightT, valT, leafT, delta};
}

torch::Tensor predict_forest(
    torch::Tensor Xb, torch::Tensor featT, torch::Tensor thrT,
    torch::Tensor leftT, torch::Tensor rightT, torch::Tensor valT,
    torch::Tensor leafT, torch::Tensor initT, double lr_d, int64_t K,
    int64_t steps) {
    TORCH_CHECK(Xb.is_cuda() && Xb.dtype() == torch::kUInt8 && Xb.dim() == 2,
                "Xb must be a CUDA uint8 (F, n) tensor");
    TORCH_CHECK(K >= 2 && K <= 64, "K out of supported range");
    auto stream = at::cuda::getCurrentCUDAStream();
    const int n = (int)Xb.size(1);
    const int T = (int)featT.size(0);
    const int NMAX = (int)featT.size(1);
    auto out = torch::empty({n, K}, torch::TensorOptions().dtype(torch::kFloat32).device(Xb.device()));
    predict_kernel<<<(n + 255) / 256, 256, 0, stream.stream()>>>(
        (const uint8_t*)Xb.data_ptr(), featT.data_ptr<int>(),
        thrT.data_ptr<int>(), leftT.data_ptr<int>(), rightT.data_ptr<int>(),
        valT.data_ptr<float>(), leafT.data_ptr<int>(),
        initT.data_ptr<float>(), out.data_ptr<float>(),
        n, (int)K, T, NMAX, (float)lr_d, (int)steps);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fit_forest", &fit_forest, "fit_forest");
    m.def("bin_matrix", &bin_matrix, "bin_matrix");
    m.def("grow_class_trees", &grow_class_trees, "grow_class_trees");
    m.def("build_nz", &build_nz, "build_nz");
    m.def("predict_forest", &predict_forest, "predict_forest");
}
