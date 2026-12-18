"""Test whether the flu trajectory partner should depend on which report is late.

Selected retrospectively on the gap experiment. Use the original availability
in both replay views. One decision per issue and state for all four weeks.
"""
from itertools import product

import numpy as np
import pandas as pd

from fall import OUT
from issue_uncertainty import compare
from refit import weekly, wider_rises
from seasons import PROBLEM
from shortlist import ROOT, FRESH, candidates


def recipes(f,tree,base,donor,rare):
    """Donor transfers reporting masks and hides ED. Rare simulates 8% common outages."""
    a,e = (f['age']==0).transpose(1,0,2)
    def mix(network,weight):
        q = (1-weight)*network+weight*tree
        q[:,:,:,0] = np.floor(q[:,:,:,0]+.5)
        return q
    def split(w):
        q = base.copy()
        # Keep B7 and the holiday network if both reports are current.
        late = np.where(a[None,:,None,:],mix(donor,.5)[:,:,:,0],mix(rare,w)[:,:,:,0])
        q[:,:,:,0] = np.where((a&e)[None,:,None,:],base[:,:,:,0],late)
        q[:,:,:,1] = .5*tree[:,:,:,1]+.25*(f['b7'][:,:,:,1]+donor[:,:,:,1])
        return q
    selected = split(.25)
    no_b7_ed = selected.copy()
    no_b7_ed[:,:,:,1] = np.where(e[None,:,None,:],mix(donor,.5)[:,:,:,1],selected[:,:,:,1])
    simple = mix(donor,.5)
    simple[:,:,:,0] = mix(rare,.25)[:,:,:,0]
    for q in (selected,no_b7_ed,simple):
        assert np.isfinite(q).all() and (np.diff(q,axis=0)>=0).all()
    return dict(split=selected,split_half=split(.5),current_ed=no_b7_ed,
                split_wide=wider_rises(selected,f['past']),simple=simple)


STUDY = 'rp16-flu-release'


def forecasts(s,v,r,study=STUDY):
    f,m = candidates('flu',s,v,study)
    def network(label):
        with np.load(ROOT/study/'paired'/f'{r}.weekly.{label}'/f'flu-{s}-{v}.npz') as z:
            for k in ('dates','locations','targets'):
                np.testing.assert_array_equal(z[k],f[k])
            return z['q']
    prior = m['gap_blend' if r=='base' else 'gap_blend_slow']
    rare = network('rare')
    choices = recipes(f,m['tree'],prior,network('donor_ed'),rare)
    choices.update(prior=prior,prior_wide=wider_rises(prior,f['past']),tree=m['tree'],half=m['half'])
    if study==STUDY:
        combined = network('donor_rare')
        choices['combined'] = recipes(f,m['tree'],prior,combined,combined)['current_ed']
        for label in ('donor_light','donor_heavy'):
            choices[label] = recipes(f,m['tree'],prior,network(label),rare)['current_ed']
    return f,choices


def evaluate(study=FRESH['flu']):
    from compact_paths import compact
    from refit import flu_outage, path_scores
    pilot = study==FRESH['flu']
    tag = 'pilot' if pilot else 'confirmation'
    rows,tests,paths = [],[],[]
    if pilot:
        native = pd.read_csv(OUT/f'{study}-draws-issues.csv',parse_dates=['ref'])
    for s,v in product(PROBLEM.folds,('archived','reported')):
        weeks = []
        for r in ('base','slow'):
            info = dict(season=s,inputs=v,rate=r)
            f,choices = forecasts(s,v,r,study)
            if pilot:
                # Route the original 4096-member banks as a whole. Issue-level
                # scores suffice since the choice is the same for every state.
                late = f['dates'][flu_outage(f),0]
                g = native[(native.season==s)&(native.inputs==v)]
                for label in ('ed','rare'):
                    arm = g[g.model==r+'.weekly.'+label]
                    weeks.append(arm.assign(model='native_'+label,rate=r))
                    take = arm.ref.isin(late)==(label=='rare')
                    weeks.append(arm[take].assign(model='native_switch',rate=r))
            if pilot and v=='archived':
                with np.load(ROOT/study/'rises'/f'{s}-{v}-{r}'/'examples.npz') as z:
                    for k in ('dates','truth','mask','age','locations','targets','past'):
                        np.testing.assert_array_equal(z[k],f[k])
                    draws = z['ed_paths']
            for name,q in choices.items():
                d,w = weekly(q,f,dict(model=name,**info))
                rows.extend(d)
                weeks.extend(w)
                if pilot and v=='archived' and name in ('split','prior','split_wide','prior_wide','current_ed','simple'):
                    x = compact(draws,q)
                    scores = path_scores(x,f,dict(model=name,**info))
                    paths.append(scores[scores.location!='US'])
        for target,g in pd.concat(weeks).groupby('target'):
            by = g.groupby(['ref','model'])
            assert by.rate.nunique().eq(2).all() and by.n.nunique().eq(1).all()
            means = by[['wis','logwis','n']].mean().reset_index()
            pairs = [(k,'prior') for k in choices if k!='prior']
            pairs.extend([('split_wide','prior_wide'),('split','tree'),('split','simple'),('split','split_half')])
            pairs.extend(('current_ed',k) for k in choices if k not in ('current_ed','prior'))
            if pilot:
                pairs.extend(('native_switch',k) for k in ('native_ed','native_rare','tree','current_ed'))
            for metric in ('wis','logwis'):
                if means[metric].notna().all():
                    tests.extend(compare(means,pairs,metric,target=target,season=s,inputs=v))
    d = pd.DataFrame(rows)
    d.to_csv(OUT/f'flu-release-{tag}.csv',index=False)
    pd.DataFrame(tests).to_csv(OUT/f'flu-release-{tag}-uncertainty.csv',index=False)
    if pilot:
        keys = ['season','rate','target','rising','model']
        by = pd.concat(paths).groupby(keys)
        by.mean(numeric_only=True).assign(n=by.size()).to_csv(OUT/'flu-release-pilot-paths.csv')
    print(d.query("inputs=='archived' and group=='states'").groupby(
        ['target','model','season'])[['wis','logwis','c90']].mean().unstack().round(4).to_string())


def native_scores(issues):
    tests = []
    for (s,v,t),g in issues.groupby(['season','inputs','target']):
        by = g.groupby(['ref','model'])
        assert by.rate.nunique().eq(2).all() and by.n.nunique().eq(1).all()
        means = by[['wis','logwis','n']].mean().reset_index()
        pairs = [(m,k) for m in ('native_pair','native_switch') for k in ('tree','current_ed','prior','simple')]
        pairs.append(('native_switch','native_pair'))
        for metric in ('wis','logwis'):
            if means[metric].notna().all():
                tests.extend(compare(means,pairs,metric,target=t,season=s,inputs=v))
    pd.DataFrame(tests).to_csv(OUT/'flu-release-native-uncertainty.csv',index=False)


if __name__=='__main__':
    evaluate()
