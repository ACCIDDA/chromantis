"""Finish only missing archived views after every original replay worker exits."""
import csv
import json
from pathlib import Path
import sys

root = Path('data/experiments') / sys.argv[1]
with (root/'runs.csv').open() as stream:
    rows = list(csv.DictReader(stream))
assert len(rows)==256 and all(r['status']=='complete' for r in rows)
runs = [Path(r['attempt']) for r in rows]
assert len(set(runs))==len(runs)
archive = root/'replay-archived'
if len(sys.argv)==2:
    done = sum((archive/r/'manifest.json').is_file() for r in runs)
    print(f'{done}/{len(runs)} replays complete. Check again after the original array exits.')
    sys.exit()

# Partition the full plan first so other workers finishing cannot shift assignments.
i,n = map(int,sys.argv[2:])
dataset = json.loads((root/'experiment.json').read_text())['dataset']
for r in runs[i::n]:
    run, target = root/r, archive/r
    if (target/'manifest.json').is_file():
        continue
    from chromantis.experiment.fit import replay
    from chromantis.experiment.provenance import save
    manifest = json.loads((run/'manifest.json').read_text())
    for season in manifest['folds']:
        fold = f'eval_{season}'
        if not (target/fold/'manifest.json').is_file():
            print('Resuming', run, fold, flush=True)
            replay(run/fold, target/fold, 'archived', dataset, resume=True)
    save(target/'manifest.json', dict(manifest, replay_of=str(run), inputs='archived', refit=False))
