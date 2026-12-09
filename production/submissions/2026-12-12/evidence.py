"""Per-state growth of every flu signal in the newest week, as reported by 9 December 2026 (reference date 12 Dec).

Same table as production/submissions/2026-12-05/amendment-not-submitted/evidence.py, one week later: growth of the
newest week (ending 5 Dec) over the week before (28 Nov, Thanksgiving week). Columns *_2wk give the growth over two weeks
(5 Dec over 21 Nov), which skips the holiday week. Run from the Longleaf checkout: python evidence.py OUT.csv
"""
import sys
import numpy as np, pandas as pd
from chromantis.dataset.build import load
p = load('data/operational-20261209/processed/panel.npz')
d = list(pd.to_datetime(p['dates']).strftime('%Y-%m-%d')); L = list(p['locations'])
tn, cn = list(p['target_names']), list(p['covariate_names'])
T, C = p['asof_targets'][-1], p['asof_covariates'][-1]
A, E = T[..., tn.index('nhsn_flu_admissions')], T[..., tn.index('nssp_flu_proportion')]
Hr = C[..., cn.index('hosprep_flu')]
sig = {'wastewater': C[..., cn.index('nwss_flu_wval_like')], 'ilinet': C[..., cn.index('ilinet_ili')],
       'lab_pos': C[..., cn.index('clinical_lab_flu_pct_positive')]}
iN, iP, i2 = d.index('2026-12-05'), d.index('2026-11-28'), d.index('2026-11-21')
def growth(x, lag=1):
    """Latest finite week over the week `lag` before; NaN if the latest week is before 21 Nov."""
    f = np.where(np.isfinite(x))[0]
    if len(f) < 2 or f[-1] < iP - 1 or not np.isfinite(x[f[-1] - lag]) or x[f[-1] - lag] <= 0: return np.nan, ''
    return x[f[-1]] / x[f[-1] - lag], d[f[-1]][5:]
rows = []
for j, s in enumerate(L):
    r = {'state': s, 'ed': E[iN, j] / E[iP, j], 'ed_2wk': E[iN, j] / E[i2, j],
         'adm_per_hospital': (A[iN, j] / Hr[iN, j]) / (A[iP, j] / Hr[iP, j]),
         'adm_raw': A[iN, j] / A[iP, j], 'adm_raw_2wk': A[iN, j] / A[i2, j], 'reporting': Hr[iN, j] / Hr[iP, j]}
    for k, x in sig.items():
        r[k], r[k + '_week'] = growth(x[:, j])
        r[k + '_2wk'] = growth(x[:, j], 2)[0]
    rows.append(r)
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
print(len(rows))
