#!/bin/bash
# #1958: decode steps with and without the dual FP8 tail split (SHARPLIGHT_FP8_DUAL_TAIL_SPLIT=0), alternated cell by cell, ROUNDS rounds,
# ROWS sequences DEPTH tokens deep (BatchBench of sharplight-server built against this checkout: dotnet build bench/BatchBench -c Release
# -p:SharplightSource=local there). usage: ab.sh <name> <checkpoint>   (repository root, GPU idle); env ROWS ("24 32 48 64"), DEPTH (1792),
# ROUNDS (3), BB (BatchBench binary), OUT (bench/results/s1958/ab); PROFILE=1 adds a --profile run per cell (per-kernel times).
N=$1; M=$2; O=${OUT:-bench/results/s1958/ab}; mkdir -p $O; D=${DEPTH:-1792}
BB=${BB:-../sharplight-server/bench/BatchBench/bin/Release/net11.0/BatchBench}
export PATH=$HOME/.dotnet:$PATH DOTNET_ROOT=$HOME/.dotnet
for round in $(seq ${ROUNDS:-3}); do
  for r in ${ROWS:-24 32 48 64}; do
    for split in 0 1; do
      SHARPLIGHT_FP8_DUAL_TAIL_SPLIT=$split $BB "$M" --provider cuda --slots $r --ctx $((D + 256)) --depth $D --sizes $r --modes greedy --reps 30 --text \
        > $O/${N}_r${r}_split${split}_round${round}.txt 2>&1
      if [ "${PROFILE:-0}" = 1 ] && [ $round = 1 ]; then
        SHARPLIGHT_FP8_DUAL_TAIL_SPLIT=$split $BB "$M" --provider cuda --slots $r --ctx $((D + 256)) --depth $D --sizes $r --modes greedy --reps 30 --text \
          --profile $r --profile-mode greedy --profile-top 80 > $O/${N}_r${r}_split${split}_profile.txt 2>&1
      fi
    done
  done
done
grep -H "^| [0-9]" $O/${N}_*round*.txt | sed 's/.*\/\(.*\)\.txt:/\1 /'
