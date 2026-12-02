#!/bin/bash
# Run in the Longleaf checkout after live-replay.sh finishes.
# Ranking (after the replays finish), admissions then ED share:
#   covid-blend-*: draft-release-covid-blend (6 recipes x 80 seeds, refit on 2022-23..2025-26), trees full / half strength
#   covid-four80-full: its four submitted recipes alone (same 80-seed refits), full trees
#   covid-tns-full: draft-release-covid-tns (T, N.multiscale, S), full trees
#   covid-sub-*: the submitted fits (covid-gru-four-cs050, 4 recipes x 10 seeds), trees full / half strength
#   rsv-*: the same for draft-release-rsv-blend-smp, its four submitted recipes, draft-release-rsv-nat, rsv-four-cs050
P=crs-live
CB="Ah.neighbors pN.enc_gru N.multiscale Bh.wd T S"; RB="Ball_c0w512 Bw Bw.nat.smp A4c0 A4i A4i.nat"
exps() { local pre=$1; shift; local out=""; for r in "$@"; do out="$out+$pre-$r"; done; echo ${out#+}; }
csv() { echo "$*" | tr ' ' ','; }
for tg in hosp ed; do
PYTHONPATH=src .venv/bin/python scripts/crs_live_rank.py --pathogen covid --target $tg \
  --candidate "covid-blend-full=$(exps $P-covid-blend-full $CB):$(csv $CB)" \
  --candidate "covid-blend-half=$(exps $P-covid-blend-half $CB):$(csv $CB)" \
  --candidate "covid-four80-full=$(exps $P-covid-blend-full Ah.neighbors pN.enc_gru N.multiscale Bh.wd):Ah.neighbors,pN.enc_gru,N.multiscale,Bh.wd" \
  --candidate "covid-tns-full=$(exps $P-covid-blend-full T N.multiscale S):T,N.multiscale,S" \
  --candidate "covid-sub-full=$P-covid-submitted-full:Ah.neighbors,pN.enc_gru,N.multiscale,Bh.wd" \
  --candidate "covid-sub-half=$P-covid-submitted-half:Ah.neighbors,pN.enc_gru,N.multiscale,Bh.wd" | tee output/crs-live-rank-covid-$tg.txt
PYTHONPATH=src .venv/bin/python scripts/crs_live_rank.py --pathogen rsv --target $tg \
  --candidate "rsv-blend-full=$(exps $P-rsv-blend-full $RB):$(csv $RB)" \
  --candidate "rsv-blend-half=$(exps $P-rsv-blend-half $RB):$(csv $RB)" \
  --candidate "rsv-four80-full=$(exps $P-rsv-blend-full Ball_c0w512 Bw A4c0 A4i):Ball_c0w512,Bw,A4c0,A4i" \
  --candidate "rsv-nat-full=$(exps $P-rsv-blend-full Ball_c0w512 Bw.nat A4c0 A4i.nat):Ball_c0w512,Bw.nat,A4c0,A4i.nat" \
  --candidate "rsv-sub-full=$P-rsv-submitted-full:Ball_c0w512,Bw,A4c0,A4i" \
  --candidate "rsv-sub-half=$P-rsv-submitted-half:Ball_c0w512,Bw,A4c0,A4i" | tee output/crs-live-rank-rsv-$tg.txt
done
