#!/bin/zsh
# usage: [QUIET_LOAD=n] ab.sh <model> <rounds> <outdir> <sizes> name=ENV [name=ENV ...]  (#949: rotated A/B/... of matvec_mma forms; ENV is a space-separated
# list of VAR=value for that arm, "-" for none, BB=<dll> another BatchBench build. Each arm's BatchBench rows go to <outdir>/<name>.txt; the M6 drifts, §297, so the arms rotate.)
M=$1; R=$2; O=$3; S=$4; shift 4; mkdir -p $O
B=${BATCHBENCH:-bench/BatchBench/bin/Release/net11.0/BatchBench.dll}   # run from the repository root
names=(); typeset -A E
for a in "$@"; do n=${a%%=*}; names+=($n); E[$n]="${a#*=}"; done
k=${#names}
for r in $(seq 1 $R); do
  for i in $(seq 0 $((k - 1))); do
    n=${names[$(( (i + r) % k + 1 ))]}
    # QUIET_LOAD=n: wait until the 1-minute load average is below n (other slots' CPU suites share the memory bus with the GPU)
    if [[ -n $QUIET_LOAD ]]; then while (( $(sysctl -n vm.loadavg | awk '{print $2}') > QUIET_LOAD )); do sleep 10; done; fi
    echo "== round $r $n" >> $O/$n.txt
    e=${E[$n]}; [[ $e == "-" ]] && e=""
    b=$B; for kv in ${=e}; do [[ $kv == BB=* ]] && b=${kv#BB=}; done   # BB=<BatchBench.dll>: that arm's build (e.g. main's)
    env ${=e} dotnet $b $M --provider metal --slots 16 --ctx 1024 --depth 256 --sizes $S --reps 30 --modes greedy --feedback 2>&1 | grep '^| [0-9]' >> $O/$n.txt
  done
done
