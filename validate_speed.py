"""Speed gate: sklearn HGB vs GPU judge on a ladder-shaped bigram token matrix.

Rebuilds the ladder's sequence-probe features (run_ladder.py receipts()):
unigram token counts (K=512) + bigrams hashed to 8192 buckets = 8704 features,
patch 8 samples (0.25 s), MalWear windows from malwear_windows.npz.
Substitution (disclosed in SPEC): tokens come from a numpy k-means tokenizer
(K=512) fitted on standardized patches (pilot B mean/std from pilot_B.npz),
because the ladder does not persist token features and its VQ checkpoints are
torch pickle files (gate). Fit timing comparison on the identical matrix,
Main_Principale subset, frozen split, identical hyperparameters.
Writes gpu-judge/speed_results.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from gpu_hgb import GPUHistGB
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score

import os
DATA = Path(os.environ.get('GPU_JUDGE_DATA', Path(__file__).resolve().parent / 'data'))
WINDOWS_NPZ = Path(os.environ.get('MALWEAR_WINDOWS_NPZ', DATA / 'malwear_windows.npz'))
PILOT_NPZ = Path(os.environ.get('PILOT_B_NPZ', DATA / 'pilot_B.npz'))
OUT = Path(__file__).resolve().parent / 'speed_results.json'
L, K, HB = 8, 512, 8192


def log(m):
    print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


t0 = time.time()
z = np.load(WINDOWS_NPZ, allow_pickle=True)
Xw, yw, pw, cw = z['X'], z['y'], z['part'], z['code']
zp = np.load(PILOT_NPZ)
mean, std = zp['mean'], zp['std']
magw = np.linalg.norm(Xw, axis=2)
X4 = np.concatenate([Xw, magw[..., None]], axis=2)
X4 = ((X4 - mean) / std).astype(np.float32)
npat = 90 // L
WP = X4[:, :npat * L].reshape(len(X4) * npat, L, 4).reshape(len(X4) * npat, L * 4)
log(f'patches {WP.shape} built in {time.time()-t0:.1f}s')

t0 = time.time()
km = KMeans(n_clusters=K, n_init=1, max_iter=100, random_state=0).fit(WP)
widx = km.labels_.reshape(len(X4), npat)
log(f'kmeans tokenization in {time.time()-t0:.1f}s')

counts_w = np.zeros((len(X4), K), dtype=np.float32)
for r in range(len(X4)):
    counts_w[r] = np.bincount(widx[r], minlength=K)
big = np.zeros((len(X4), HB), dtype=np.float32)
a = widx[:, :-1].astype(np.int64); b = widx[:, 1:].astype(np.int64)
hsh = (a * 1000003 + b) % HB
for r in range(len(X4)):
    big[r] = np.bincount(hsh[r], minlength=HB)
F = np.concatenate([counts_w, big], axis=1)
log(f'feature matrix {F.shape}')

yf = pd.factorize(yw)[0]
test_parts = {'P07', 'P14', 'P16'}
te_mask = np.isin(pw, list(test_parts)); tr_mask = ~te_mask
mask = np.isin(cw, ['DP', 'GP'])
Xtr, ytr = F[tr_mask & mask], yf[tr_mask & mask]
Xte, yte = F[te_mask & mask], yf[te_mask & mask]
log(f'fit rows train {Xtr.shape} test {Xte.shape}')

res = {'matrix': {'shape': list(F.shape), 'fit_shape': list(Xtr.shape),
                  'tokenizer': 'numpy kmeans K=512 on pilot-B-standardized patches (substitution, see SPEC)'}}
t0 = time.time()
sk = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_depth=6, random_state=42)
sk.fit(Xtr, ytr)
res['sklearn'] = {'fit_s': round(time.time() - t0, 1),
                  'acc': round(float(accuracy_score(yte, sk.predict(Xte))), 4)}
log(f"sklearn fit {res['sklearn']['fit_s']}s acc {res['sklearn']['acc']}")

t0 = time.time()
gj = GPUHistGB(max_iter=300, learning_rate=0.1, max_depth=6)
gj.fit(Xtr, ytr)
import torch; torch.cuda.synchronize()
res['gpu'] = {'fit_s': round(time.time() - t0, 1),
              'acc': round(float(accuracy_score(yte, gj.predict(Xte))), 4),
              'gpu_mem_mb': int(torch.cuda.max_memory_allocated() // 2**20)}
log(f"gpu fit {res['gpu']['fit_s']}s acc {res['gpu']['acc']}")
res['speedup'] = round(res['sklearn']['fit_s'] / res['gpu']['fit_s'], 2)
OUT.write_text(json.dumps(res, indent=2))
log(f'wrote {OUT}: speedup x{res["speedup"]}')
