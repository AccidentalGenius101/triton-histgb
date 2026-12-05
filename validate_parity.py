"""Parity gate: GPU judge vs sklearn HGB on MalWear raw ACC features, frozen split.

Mirrors raw_baseline_frozen() in scripts/run_tournament.py exactly for the
sklearn arm, then runs the identical computation with GPUHistGB.
Writes gpu-judge/parity_results.json.
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from gpu_hgb import GPUHistGB
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

import os
FEATURES_CSV = Path(os.environ.get('PETRA25_FEATURES_CSV',
                                   Path(__file__).resolve().parent / 'data' / 'petra25_features.csv'))
OUT = Path(__file__).resolve().parent / 'parity_results.json'


def log(m):
    print(f'[{time.strftime("%H:%M:%S")}] {m}', flush=True)


def run(make_clf, name):
    D = pd.read_csv(FEATURES_CSV)
    acc_cols = [c for c in D.columns if c.startswith('ACC_')]
    D['part'] = D['participant'].map(lambda p: f'P{int(p):02d}')
    test = {'P07', 'P14', 'P16'}
    out = {}
    for sub_name, sub in [('Main_Principale', D[D['code'].isin(['DP', 'GP'])]), ('Deux_Mains', D)]:
        X = sub[acc_cols].to_numpy(); y = pd.factorize(sub['label'])[0]
        tr = ~sub['part'].isin(test).to_numpy(); te = ~tr
        sc = StandardScaler().fit(X[tr])
        t0 = time.time()
        clf = make_clf()
        clf.fit(sc.transform(X[tr]), y[tr])
        fit_s = time.time() - t0
        pred = clf.predict(sc.transform(X[te]))
        per = {}
        for p in sorted(test):
            m = te & (sub['part'].to_numpy() == p)
            if m.sum():
                per[p] = round(float(accuracy_score(y[m], clf.predict(sc.transform(X[m])))), 4)
        vals = np.array(list(per.values()))
        out[sub_name] = {'pooled': round(float(accuracy_score(y[te], pred)), 4),
                         'per_participant': per,
                         'floor': {'worst': round(float(vals.min()), 4),
                                   'q1': round(float(np.percentile(vals, 25)), 4),
                                   'median': round(float(np.median(vals)), 4)},
                         'fit_s': round(fit_s, 1)}
        log(f'{name} {sub_name}: pooled {out[sub_name]["pooled"]} fit {fit_s:.1f}s')
    return out


res = {}
res['sklearn'] = run(lambda: HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.1, max_depth=6, random_state=42), 'sklearn')
res['gpu'] = run(lambda: GPUHistGB(max_iter=300, learning_rate=0.1, max_depth=6), 'gpu')
for sub in ['Main_Principale', 'Deux_Mains']:
    d = res['gpu'][sub]['pooled'] - res['sklearn'][sub]['pooled']
    res.setdefault('delta', {})[sub] = round(d, 4)
    log(f'DELTA {sub}: gpu {res["gpu"][sub]["pooled"]} vs sklearn {res["sklearn"][sub]["pooled"]} -> {d:+.4f}')
OUT.write_text(json.dumps(res, indent=2))
log(f'wrote {OUT}')
