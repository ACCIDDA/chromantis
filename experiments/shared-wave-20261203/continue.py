"""Serial Slurm refinement and confirmation, bounded by actual aggregate GPU time."""
import argparse,json,subprocess,math
from pathlib import Path
from dataclasses import replace
import pandas as pd
from chromantis.model.scenario import Scenario
D=Path('experiments/shared-wave-20261203')
ROOT=Path('data/experiments')
LEDGER=ROOT/'flu-wave-continuation.json'
def run(*cmd):
    return subprocess.check_output(cmd,text=True).strip()
def remaining(state):
    used=0
    for job in state['gpu_jobs']:
        rows=run('sacct','-n','-P','-j',str(job),'--format=JobIDRaw,State,ElapsedRaw,AllocTRES').splitlines()
        rows=[r.split('|') for r in rows if r and '.' not in r.split('|')[0]]
        if len(rows)!=1: raise RuntimeError(f'Uncertain accounting {job}: {rows}')
        _,status,seconds,tres,*_=rows[0]
        if status.split()[0] not in ('COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY'): raise RuntimeError(f'Job {job} not terminal: {status}')
        if 'gres/gpu=1' not in tres.split(','): raise RuntimeError(f'Expected exactly one GPU: {tres}')
        used+=int(seconds)
    return math.floor((14*3600-used-120)/60) # two minute safety reserve
p=argparse.ArgumentParser();p.add_argument('stage',choices=['refine','confirm']);args=p.parse_args()
state=json.loads(LEDGER.read_text()) if LEDGER.exists() else {'gpu_jobs':['11799573','11799660'],'stages':{}}
if args.stage in state['stages']: raise RuntimeError('Already submitted; inspect ledger before any retry')
minutes=remaining(state)
if minutes<15: print('GPU budget exhausted');raise SystemExit()
original=json.loads((D/'study.json').read_text())['candidates']
if args.stage=='refine':
    parent=Scenario.from_string(original['shared_lag_0_2'])
    candidates={'sampled_separate':original['sampled_separate'],'shared_lag_parent':parent.scenario_string}
    for name,changes in {'smaller':{'width':64},'lower_lr':{'lr':.001},'local_noise':{'noise':'local'},'shallower':{'decoder_blocks':2},'peak_loss':{'peak_loss_weight':.25},'more_log_weight':{'log_loss_weight':1.}}.items():
        candidates['shared_lag_'+name]=replace(parent,**changes).scenario_string
    seeds=list(range(52,58));limit=min(minutes,360)
else:
    source='flu-wave-refine-20261204'
    audit=json.loads((Path('output')/source/'audit.json').read_text())
    if not audit['complete']: raise RuntimeError('Refinement incomplete; do not select a winner')
    table=pd.read_csv(Path('output')/source/'summary.csv')
    table=table[(table.target=='nhsn_flu_admissions')&(table.scale=='log')&(table.geography=='states_dc')&(table.period=='all_oct_may')&(table.weeks=='1_4')&table.model.str.startswith('shared_')]
    winner=table.sort_values('wis').iloc[0]['model']
    prior=json.loads((ROOT/source/'continuation-study.json').read_text())['candidates']
    candidates={'sampled_separate':original['sampled_separate'],'shared_lag_parent':original['shared_lag_0_2'],'shared_refinement_winner':prior[winner]}
    # A finite confirmation queue; Slurm caps total allocation even if unfinished.
    seeds=list(range(58,90));limit=minutes
    state['selected_refinement']=winner
name='flu-wave-'+args.stage+'-20261204'
folder=ROOT/name;folder.mkdir(parents=True,exist_ok=True)
study={'description':'Exploratory shared-wave refinement selected using 2025-26 scores; same 2022-25 training histories and finalized labels, same archive-only 2025-26 evaluation. Fresh seeds assess fitting variation, not independent epidemic replication.','candidates':candidates,'seeds':seeds}
path=folder/'continuation-study.json';path.write_text(json.dumps(study,indent=2)+'\n')
print(run('.venv/bin/python','-m','chromantis.experiment.planner','plan','-e',name,'--problem','problems/us-flu-forward-2025-26-archived-coverage.json','--study',str(path),'--device','cuda'),flush=True)
job=run('sbatch','--parsable',f'--job-name={name}','--array=0-0',f'--time={limit}', '--export=ALL,NTFY=0,LANES=4,GPUS=1','scripts/jlessler.sbatch',name)
state['gpu_jobs'].append(job);state['stages'][args.stage]={'experiment':name,'job':job,'limit_minutes':limit,'available_minutes':minutes}
LEDGER.write_text(json.dumps(state,indent=2)+'\n')
score=run('sbatch','--parsable',f'--job-name={name}-score',f'--dependency=afterany:{job}',str(D/'score.sbatch'),name)
state['stages'][args.stage]['score_job']=score
if args.stage=='refine':
    controller=run('sbatch','--parsable','--job-name=flu-wave-confirm-plan',f'--dependency=afterok:{score}',str(D/'continue.sbatch'),'confirm')
    state['stages'][args.stage]['next_controller']=controller
LEDGER.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(state,indent=2),flush=True)
