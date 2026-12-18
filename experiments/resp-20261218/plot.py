"""Show the fixed December 16 draw comparison before any new training."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd

out = Path('output/resp-20261218')
metrics = ['wis','week0_wis','late_wis','peak_wis','peak_week_rps','reversal_brier']
columns = ['All weeks\nWIS','Week 0\nWIS','Weeks 2–3\nWIS','Peak size\nWIS','Peak week\nRPS','Reversal\nBrier score']
data = pd.concat(pd.read_csv(out/f'rp16-{d}-pulse-comparison.csv') for d in ['flu','rsv','covid'])
colors = LinearSegmentedColormap.from_list('difference',['#248277','#eaf5f1','#f7f8fa','#fcecdc','#d6703b'])
names = ['Flu','RSV','COVID']
order = [f'nhsn_{d}_admissions' for d in ('flu','rsv','covid')]+[f'nssp_{d}_proportion' for d in ('flu','rsv','covid')]
for season, frame in data.groupby('season'):
    avg = frame.groupby(['target','model'])[metrics].mean()
    change = 100*(avg.xs('matched',level=1)/avg.xs('native',level=1)-1)
    z = change.loc[order].to_numpy()
    assert z.shape == (6,6) and frame.shape[0] == 24
    fig = plt.figure(figsize=(12,8.8), facecolor='white')
    ax = fig.add_axes([.216,.36,.75,.405])
    ax.imshow(z, aspect='auto', cmap=colors, vmin=-20, vmax=20)
    ax.set_xticks(range(6), columns, fontsize=11)
    ax.xaxis.tick_top()
    ax.set_yticks(range(6), [s+' admissions' for s in names]+[s+' ED share' for s in names],fontsize=12)
    ax.tick_params(length=0,pad=10,labelcolor='#23394a')
    for spine in ax.spines.values():
        spine.set_visible(False)
    for k in range(5):
        ax.axvline(k+.5,color='white',lw=4 if k==2 else 1.5)
        ax.axhline(k+.5,color='white',lw=4 if k==2 else 1.5)
    for i,row in enumerate(z):
        for j,v in enumerate(row):
            ax.text(j,i,f'{v:+.1f}%',ha='center',va='center',fontsize=12,fontweight='bold',
                    color='white' if v < -16 else '#172e3d')
    def line(y, text, size=10, bold=False, color='#2e4859'):
        fig.text(.045,y,text,fontsize=size,fontweight='bold' if bold else 'normal',color=color)
    forward = season=='2025-2026'
    line(.944,'Matching four-week paths to weekly benchmarks',21,True,'#132e40')
    line(.900,('2025–26 forward replay' if forward else '2024–25 retrospective replay')+
         '   /   States and DC   /   Percent change from the original draws',13,True)
    line(.867,'Negative changes indicate improvement. Orange indicates a loss. Color intensity stops at ±20%.',11)
    line(.310,'What changed',12,True)
    line(.280,'We kept each draw’s ranks across locations, weeks and targets. Flu weekly quantiles came from equal shares of B7 and the holiday network.')
    line(.255,'RSV and COVID used the four- and six-model neural ensembles for admissions. ED shares averaged each ensemble with seven-leaf trees.')
    line(.230,'Original draws came from the flu holiday MLP, the RSV GRU with nearby and national trends, and the COVID GRU with historical continuations.')
    line(.185,'Training and evaluation',12,True)
    years = '2022–23 through 2024–25' if forward else '2022–23, 2023–24 and 2025–26'
    line(.155,f'Fits used {years}, simulated preliminary histories and revised admission and ED labels. RSV counts start in November 2024.')
    line(.130,'Path networks also reconstructed four recent weeks. Evaluation used Wednesday T−0 reports with revised fills. No model was retrained here.')
    line(.105,'We averaged scores over two learning rates, each with eight seeds. The two winters informed earlier choices. These are development results.')
    line(.065,'WIS measures weekly and peak-size errors. Ranked probability score (RPS) measures peak timing. Brier score measures a decline after a rise.')
    line(.040,'A rise or decline requires a change between two-week averages of at least 10% and at least 5 admissions or 0.05 percentage points of ED visits.')
    fig.savefig(out/f'weekly-and-paths-{season}.png', dpi=160)
    plt.close(fig)
