#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python research/check_inputs.py
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cp -R research/observer_v4_study/data "$scratch/linear-1"
cp -R research/observer_v4_study/data_rep2 "$scratch/linear-2"
cp -R research/branch_study/data "$scratch/branching"
cp -R research/branch_study/data_swapped "$scratch/branching-swapped"

python research/observer_v3_study/score3.py --data "$scratch/linear-1" --arms CLK,OBS,DEC,D35,GFL > "$scratch/linear-1.txt"
python research/observer_v3_study/score3.py --data "$scratch/linear-2" --arms CLK,OBS,DEC > "$scratch/linear-2.txt"
python research/observer_v4_study/score_reps.py --rep1 "$scratch/linear-1" --rep2 "$scratch/linear-2"
python research/observer_v4_study/timer_curve.py score --rep1 "$scratch/linear-1" --rep2 "$scratch/linear-2" --out "$scratch/linear-1/timer_curve"
awk '/^== / { show = /majority/ } show && /^[[:space:]]+(DEC|D35|GFL) /' "$scratch/linear-1.txt"
python research/branch_study/fork_score.py --data "$scratch/branching" --arms OBS,HED,DEC --keep-unknown > "$scratch/branching.txt"
sed -n '1,4p' "$scratch/branching.txt"
python research/branch_study/fork_score.py --data "$scratch/branching-swapped" --arms OBS --keep-unknown > "$scratch/branching-swapped.txt"
printf '\nReversed edge order\n'
sed -n '1,2p' "$scratch/branching-swapped.txt"
python research/landmark_director_study/compare.py \
  --chain research/landmark_director_study/data/chain \
  --fork research/landmark_director_study/data/fork \
  --chain-history "$scratch/linear-1" --fork-history "$scratch/branching" \
  --out "$scratch/landmark.json" > "$scratch/landmark.txt"
awk '/^== / { show = /majority/ } show' "$scratch/landmark.txt"
