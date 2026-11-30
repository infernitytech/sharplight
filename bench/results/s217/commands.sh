#!/bin/sh
# Benchmarks §217 (#56): decode micro-batches in one serving engine (InferenceEngine lanes) over segment workers.
# 68a2a82ba96a (EPYC 7663, shared host), Qwen3-0.6B Q8_0 (unsloth/Qwen3-0.6B-GGUF). CPU stages pinned to disjoint cores.
M=~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf
CLI=samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli
PB=bench/PipelineBench/bin/Release/net11.0/PipelineBench.dll
taskset -c 80-95 $CLI segment-worker $M --listen 127.0.0.1:7191 --cpu &
taskset -c 96-111 $CLI segment-worker $M --listen 127.0.0.1:7192 --cpu &
# two CPU workers, coordinator on 4 cores of its own (cpu-two-workers-alternated.txt)
taskset -c 60-63 dotnet $PB $M --workers 127.0.0.1:7191,127.0.0.1:7192 --remote-only --split 3,2 --provider cpu --slots 8 --sizes 0 \
  --groups 1,2,4,1,2,4 --engine 8 --gen 128 --reps 15 --prefill 128 --chunks 128 --tokens 8
# one process on 16 / 32 cores (cpu-one-process-*.txt)
taskset -c 64-79 dotnet $PB $M --provider cpu --slots 8 --sizes 0 --groups 1,2,1,2 --engine 8 --gen 128 --reps 15 --prefill 128 --chunks 128 --tokens 8
taskset -c 64-95 dotnet $PB $M --provider cpu --slots 8 --sizes 0 --groups 1,2,1,2 --engine 8 --gen 128 --reps 15 --prefill 128 --chunks 128 --tokens 8
# one GPU: a local CUDA stage plus a CUDA worker on the same GPU (time-sliced; functional check only, cuda-one-gpu-local-plus-worker.txt)
$CLI segment-worker $M --provider cuda --listen 127.0.0.1:7193 &
dotnet $PB $M --workers 127.0.0.1:7193 --provider cuda --slots 16 --sizes 16 --groups 1,2,1,2 --engine 16 --gen 128 --reps 50 --prefill 128 --chunks 128 --tokens 8
# cpu-pipeline*.txt / cpu-two-workers*.txt (not -alternated): earlier runs with the first stage in the coordinator, with MinTokens (host
# sampling: 4.7 MB of logits per step) or before the routing fix (a lane took 5 of 8 requests); kept for the record, not in the tables.
