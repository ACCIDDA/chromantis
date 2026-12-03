#!/bin/bash
#SBATCH --job-name=flu-1202k
#SBATCH --partition=jlessler
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=150G
#SBATCH --time=02:00:00
#SBATCH --output=output/slurm/%x-%j.log
# 2 Dec issuance (reference date 5 Dec): masked A refit without calendar inputs (annual_calendar=0), coverage panel of the 2 Dec reports.
cd /hickory/proj/jlessler/projects/tapestry-all/tapestry
PC=data/operational-20261202/processed/panel-coverage.npz
O=production/output/2026-12-02
.venv/bin/python production/scripts/make_release_from_experiment.py flu-s-cal0-release masked-a-cal0-20261202 problems/us-flu-production-coverage.json \
  "Masked candidate A without calendar inputs (user, 2 December 2026): Bq.smp.ll1.nm10, ref.B.nm10, Ar.peak.nokinsa.nm10 each with annual_calendar=0 (no annual sine/cosine or weeks-from-Christmas inputs), equal mixture, refit on all of 2022-23 through 2025-26 with finalized future flu admissions and ED share as labels; deployment uses tree-corrected Wednesday reports." \
  > production/releases/masked-a-cal0-20261202.json || { echo "FAILED release"; exit 1; }
for cs in 1.0 0.5; do
  n=masked-a-cal0-20261202; [ $cs = 0.5 ] && { python3 -c "import json;r=json.load(open('production/releases/$n.json'));r['name']='$n-cs050';r['correction_strength']=0.5;json.dump(r,open('$O/candidates/releases/$n-cs050.json','w'),indent=1)"; R=$O/candidates/releases/$n-cs050.json; n=$n-cs050; } || R=production/releases/$n.json
  .venv/bin/python -m chromantis.production run --release $R --dataset $PC --issuance 2026-12-02 --jobs 16 --no-plots --out $O/$n > $O/$n.log 2>&1 && echo "DONE $n" || echo "FAILED $n" &
done
wait; echo ALL DONE
