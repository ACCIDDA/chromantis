#!/bin/bash
#SBATCH --job-name=resp-peers
#SBATCH --partition=general
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=output/slurm/%x-%A_%a.log
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
day=${1:?Wednesday issuance}
case "$SLURM_ARRAY_TASK_ID" in
  0) hub=flusight; peers=(NAU-ABERT UMass-flusion UMass-axial_r2 Google_SAI-FluEns NU-EMBERS Gatech-ensemble_prob);;
  1) hub=covid; peers=(CMU-TimeSeries Emory-EpiRSI Google_SAI-Ensemble UMass-gbqr YHatLabs-Chakra);;
  2) hub=rsv; peers=(NAU-Copycat NAU-epymorph Emory-EpiRSI Google_SAI-RSVEns YHatLabs-Chakra);;
esac
O=production/output/live-${day//-/}
.venv/bin/python -m chromantis.production peers "$O"/review/"$hub"/*Chromantis.csv "$O/$hub-previous.csv" \
  --labels "Draft" "Previous method" --peer-models "${peers[@]}" --locations US NC CA TX NY FL --out "$O/peers/$hub"
cp "$O/peers/$hub/"*.pdf "$O/review/$hub/"

