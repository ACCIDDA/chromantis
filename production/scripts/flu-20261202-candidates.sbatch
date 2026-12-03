#!/bin/bash
#SBATCH --job-name=flu-1202c
#SBATCH --partition=jlessler
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=output/slurm/%x-%j.log
# 2 Dec issuance: every trained flu recipe alone (and mixtures A unmasked, B) on the 2 Dec reports, for the sanity check.
cd /hickory/proj/jlessler/projects/tapestry-all/tapestry
D=data/operational-20261202/processed
C=production/output/2026-12-02/candidates
.venv/bin/python production/submissions/2026-12-05/candidates/make_candidates.py || exit 1
run() {  # release json
  n=$(basename $1 .json); p=$D/panel-coverage.npz
  grep -q '"problems/us-flu-production.json"' $1 && p=$D/panel.npz
  .venv/bin/python -m chromantis.production run --release $1 --dataset $p --issuance 2026-12-02 --jobs 10 --no-plots \
    --out $C/$n > $C/$n.log 2>&1 && echo "DONE $n" || echo "FAILED $n"
}
export -f run; export D C
ls $C/releases/*.json | xargs -P 4 -I{} bash -c 'run {}'
echo ALL DONE
