#!/bin/bash
# Post-selection check of 2 Dec 2026 (user request): replay the drafts and the submitted fits on every 2026-27
# Wednesday report from 14 Oct to 25 Nov (25 Nov operational panels), then rank them among the Hub models.
# Run in the Longleaf checkout /hickory/proj/jlessler/projects/tapestry-all/tapestry.
D=experiments/covid-rsv-search-20261124
OP=data/operational-20261125/processed
ISS="2026-10-14 2026-10-21 2026-10-28 2026-11-04 2026-11-11 2026-11-18 2026-11-25"
run() {  # name release campaign panel hub strength recipes...
  local name=$1 rel=$2 camp=$3 panel=$4 hub=$5 s=$6; shift 6
  sbatch --job-name=$name scripts/replay_release.sbatch --release $rel --campaign $camp --panel $panel --hub $hub \
    --name $name --strength $s --issuances $ISS --recipes "$@"
}
for s in 1.0 0.5; do
  t=$([ $s = 1.0 ] && echo full || echo half)
  for r in Ah.neighbors pN.enc_gru N.multiscale Bh.wd T S; do
    run crs-live-covid-blend-$t-$r $D/draft-release-covid-blend.json nowcast-20261113 $OP/panel-coverage.npz covid $s $r
  done
  for r in Ball_c0w512 Bw Bw.nat.smp A4c0 A4i A4i.nat; do
    run crs-live-rsv-blend-$t-$r $D/draft-release-rsv-blend-smp.json nowcast-20261113 $OP/panel-coverage-rsv.npz rsv $s $r
  done
  run crs-live-covid-submitted-$t production/releases/covid-gru-four-cs050.json covid-20261030 $OP/panel.npz covid $s Ah.neighbors pN.enc_gru N.multiscale Bh.wd
  run crs-live-rsv-submitted-$t production/releases/rsv-four-cs050.json tapestry $OP/panel-rsv.npz rsv $s Ball_c0w512 Bw A4c0 A4i
done
run crs-live-rsv-blend-full-Bw.nat $D/draft-release-rsv-blend.json nowcast-20261113 $OP/panel-coverage-rsv.npz rsv 1.0 Bw.nat
