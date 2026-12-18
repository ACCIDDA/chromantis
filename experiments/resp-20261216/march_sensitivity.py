"""Sensitivity to the common admission decline ending March 28, 2026.

The date was selected after viewing the revised panel. No dates are removed
from primary scores. This check does not attribute a cause to the decline.
"""
import numpy as np
import pandas as pd

from chromantis.dataset.build import load
from chromantis.problem import Problem
from fall import OUT, scores
from flu_release import forecasts
from shortlist import candidates, FRESH

DAY = np.datetime64('2026-03-28')
SEASON = '2025-2026'


def main():
    p = Problem.load('problems/us-rsv-short-term-coverage.json')
    panel = load(p.panel)
    assert panel['locations'][-1]=='US'
    us = pd.DataFrame(panel['targets'][:,-1],index=panel['dates'].astype('datetime64[D]'),
                      columns=panel['target_names'])
    pct = 100*us.pct_change(fill_method=None).dropna()
    assert pct.filter(like='admissions').max(axis=1).idxmin()==pd.Timestamp(DAY)
    pct.to_csv(OUT/'national-weekly-change.csv',index_label='week')
    rows = []
    for disease,study in FRESH.items():
        f,models = candidates(disease,SEASON,'archived',study)
        if disease=='flu':
            models['current_ed'] = forecasts(SEASON,'archived','base',study)[1]['current_ed']
        i,h,l = np.nonzero(f['mask'][:,:,0,:-1])
        target,ref = f['dates'][i,h],f['dates'][i,0]
        current = f['age'][i,0,l]==0
        assert (target==DAY).sum()==204
        # One flu issue has neither admission history for Louisiana nor Mississippi.
        assert (current & (target==DAY)).sum()==(202 if disease=='flu' else 204)
        for name,q in models.items():
            data = scores(q[:,i,h,0,l].T,f['truth'][i,h,0,l],True)
            subsets = dict(current=current,week=current&(target==DAY),omit_week=current&(target!=DAY),
                           omit_windows=current&~((ref<=DAY)&(ref>=DAY-21)))
            for group,use in subsets.items():
                rows.append(dict(disease=disease,model=name,group=group,n=use.sum(),
                                 **data[use].mean().to_dict()))
    pd.DataFrame(rows).to_csv(OUT/'march-sensitivity.csv',index=False)


if __name__=='__main__':
    main()
