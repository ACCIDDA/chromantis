"""Compare the staged COVID ED blend with the same neural forecast by lead."""
import matplotlib.pyplot as plt
import pandas as pd
from fall import OUT


def main():
    data = pd.read_csv(OUT/'covid-ed-age.csv')
    data = data.query("training=='repeat' and period=='all' and measure in ['h0','h1','h2','h3','weekly']")
    labels = [('2024-2025','archived','2024–25'),('2025-2026','archived','2025–26'),
              ('2026-2027','thursday','Fall 2026')]
    models = [('half','#48596d','Equal neural blend'),('outage','#bd6518','Trees trained with gaps'),
              ('later_equal','#007b71','Blend by report age and lead')]
    fig,axes = plt.subplots(1,3,figsize=(12,7.6),sharey=True)
    fig.subplots_adjust(left=.078,right=.97,bottom=.36,top=.72,wspace=.21)
    fig.text(.05,.925,'COVID emergency visits  /  When to use the trees',fontsize=19,weight='bold',color='#162f48')
    fig.text(.05,.868,'State and DC weighted interval score in percentage points of ED visits. Lower is better.',fontsize=11)
    for ax,(season,view,title) in zip(axes,labels):
        sub = data[(data.season==season)&(data.view==view)]
        table = sub.pivot(index='measure',columns='model',values='wis')
        n = sub.query("measure=='weekly'").n.unique().item()
        print(season,n,table[['half','outage','later_equal']].round(5))
        for name,color,label in models:
            ax.plot(range(4),table.loc[['h0','h1','h2','h3'],name],marker='o',ms=6,lw=2.35,
                    ls='--' if name=='outage' else '-',color=color,label=label)
        ax.set_title(f'{title}    /    {n:,} forecasts',fontsize=11,pad=14,weight='bold')
        ax.set_xticks(range(4),['Now','+1 wk','+2 wk','+3 wk'])
        ax.set_xlim(-.15,3.15)
        ax.set_ylim(.045,.265)
        ax.grid(axis='y',alpha=.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelsize=10)
    axes[0].legend(ncol=3,bbox_to_anchor=(-.02,1.26),loc='center left',frameon=False,fontsize=11)
    fig.text(.055,.265,
        'With a current local ED report, the green forecast gives ordinary trees 0%, 50%, 100% and 100% weight at successive leads. With a delay it uses\n'
        'half the orange forecast and half the blue at all leads. Blue equally weights the six-model ensemble and national growth GRU. Orange hides\n'
        'recent reports nationwide in 25% of training examples. Both tree models use seven-leaf pooled quantile trees predicting changes.\n\n'
        'Models learned revised admissions and ED shares from simulated preliminary histories, with one ensemble member using revised inputs. Each\n'
        'earlier season was held out of 2022–23 through 2025–26 in turn. Fall fits used all four seasons. Archived Wednesday inputs kept gaps, except\n'
        'for the November 12 holiday update. Fall covers six issues through December 9 with outcomes through December 12. These weeks influenced selection.',
        fontsize=9.5,va='top',linespacing=1.43)
    fig.savefig(OUT/'covid-ed-age.png',dpi=165)


if __name__=='__main__':
    main()
