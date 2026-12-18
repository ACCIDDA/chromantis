"""Distinguish a simulated freeze from the seven real COVID issues in fall 2025."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from chromantis.dataset.build import load, for_hub
from fall import OUT

ROOT = Path('data/experiments/rp16-covid-carry')
FOLDS = ['2024-2025','2025-2026']


def audit(f):
    panel = for_hub(load('data/processed/panel-coverage.npz'),'covid')
    np.testing.assert_array_equal(f['locations'],panel['locations'])
    days = panel['dates'].astype('datetime64[D]')
    issued = panel['issuance_dates'].astype('datetime64[D]')
    channels = [list(panel['target_names']).index(t) for t in f['targets']]
    def visible(ref):
        i = np.searchsorted(issued,ref-3)
        assert issued[i]==ref-3
        return panel['asof_targets'][i][:,:,channels]
    original = f['source'][0]
    assert (f['source']==original).all() and str(original-3)=='2025-09-24'
    before = visible(original)
    rows = []
    for j,day in enumerate(f['dates'][:,0]):
        y = visible(day)
        assert day==original+(j+1)*7
        assert not np.isfinite(y[days>=original]).any()
        recent = (days>=day-84)&(days<original)
        delta = np.nan_to_num(before[recent],nan=-1)!=np.nan_to_num(y[recent],nan=-1)
        assert not delta[:,:,1].any()
        rows.append(dict(issue=day-3,last_week=original-7,source=original-3,
                         changed_admission_cells_in_context=delta[:,:,0].sum(),
                         initial_US=before[days==original-7,-1,0].item(),
                         revised_US=y[days==original-7,-1,0].item()))
    pd.DataFrame(rows).to_csv(OUT/'covid-carry-real-revisions.csv',index=False)


def plot():
    a = pd.read_csv(OUT/'covid-carry-comparisons.csv')
    a = a.query("model=='equal' and baseline=='tree' and metric=='wis'").set_index(['target','season','delay'])
    assert len(a)==12 and (a.omit1_max<0).all()
    with np.load(ROOT/'2025-2026-base-observed.npz') as z:
        f = dict(z)
    audit(f)
    ink,teal,blue,rust = '#183348','#087368','#33689b','#a55228'
    fig,axs = plt.subplots(2,2,figsize=(12.3,10))
    fig.subplots_adjust(left=.10,right=.96,top=.835,bottom=.295,hspace=.59,wspace=.21)
    def note(y,s,sz=10,bold=False):
        fig.text(.045,y,s,fontsize=sz,weight='bold' if bold else 'normal',color=ink)
    note(.945,'COVID forecasts when reports stop arriving',19,True)
    note(.906,'Simulated gaps   /   Reduction in state and DC weighted interval score (WIS) from adding earlier paths to trees. Higher bars are better.',11)
    note(.549,'Actual gap   /   The US forecast on October 15, 2025 still missed the speed of the decline.',13,True)
    for ax in axs.flat:
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#dce4e7',lw=.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,labelsize=9,pad=6,colors=ink)
    for c,(t,title) in enumerate(zip(f['targets'],['Hospital admissions','Share of ED visits'])):
        ax = axs[0,c]
        ax.set_title(title,fontsize=13,color=ink,weight='bold',pad=10)
        for j,s in enumerate(FOLDS):
            y = [-a.loc[t,s,k].change_pct for k in [1,3,6]]
            bars = ax.bar(np.arange(3)+(j-.5)*.36,y,width=.33,color=[blue,teal][j])
            ax.bar_label(bars,labels=[f'{v:.1f}%' for v in y],padding=3,fontsize=10,color=ink)
        ax.set_ylim(0,29)
        ax.set_xticks(range(3),['1 week late','3 weeks late','6 weeks late'])
        ax.set_yticks([0,10,20],['0','10%','20%'])
        ax = axs[1,c]
        ax.set_title(['US admissions (thousands)','US share of ED visits (%)'][c],fontsize=11,color=ink,pad=8)
        k = 2
        scale = [.001,100.][c]
        days = f['dates'][k]
        assert str(days[0]-3)=='2025-10-15' and f['mask'][k,:,c,-1].all()
        for key,color,style in [('tree',rust,'--'),('equal',teal,'-'),('four_joint',blue,':')]:
            z = f[key][k,:,:,c,-1]*scale
            if key=='equal':
                for idx in np.random.default_rng(968).choice(128,24,replace=False):
                    ax.plot(days,z[idx],lw=.85,color=teal,alpha=.17)
            ax.plot(days,np.median(z,axis=0),lw=2.3,color=color,ls=style)
        ax.plot(days,f['truth'][k,:,c,-1]*scale,color=ink,lw=2.4,marker='o',ms=4)
        ax.set_xticks(days,pd.DatetimeIndex(days).strftime('%b %-d'))
        ax.set_ylim(bottom=0)
    legend = [Line2D([],[],color=k,lw=7,label=l) for k,l in [(blue,'2024–25'),(teal,'2025–26')]]
    fig.legend(handles=legend,loc='center',bbox_to_anchor=(.5,.587),ncol=2,frameon=False)
    legend = [Line2D([],[],color=k,lw=2.5,label=l,ls=style) for k,l,style in
              [(ink,'Revised outcome','-'),(rust,'Trees','--'),(blue,'Earlier paths',':'),(teal,'Equal blend','-')]]
    fig.legend(handles=legend,loc='center',bbox_to_anchor=(.5,.235),ncol=4,frameon=False)
    note(.189,'Simulations froze both feeds and all revisions on 23 and 33 matched Wednesdays. Each season was held out from 2022–23 through 2025–26.')
    note(.162,'The national growth GRU learned four recent and four future revised weeks from simulated preliminary histories, including smaller waves.')
    note(.135,'Each draw kept one historical continuation from training across all locations and both targets. Seven-leaf trees learned revised future changes')
    note(.108,'from simulated reports with gaps and, for admissions, scaled histories and labels. Each draw moved halfway toward the tree value at its rank.')
    note(.081,'Bars average scores at two learning rates with 4,096 paths each. The example shows 24 paths and medians from 128 draws at rate 0.0005.')
    note(.054,'No new outcome week arrived for seven issues. Earlier paths used September 24 reports. The trees saw later revisions to past admissions.')
    fig.savefig(OUT/'covid-carry.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    plot()
