#!/bin/bash
# The #627 runs (RTX 4090, Vulkan): arms against MV+MQ, the Ada default before #627.
M=$HOME/models
O=bench/results/s627/ab
ARMS="MV+MQ MV+MQ+SK MV+MQ+CV MQ NEW" bench/results/s627/run.sh $O "goss20b:$M/hfsnap/gpt-oss-20b:16:1,4,16:"
ARMS="MV+MQ MV+MQ+CV MQ NEW" bench/results/s627/run.sh $O "q30b-q4km:$M/gguf/Qwen3-30B-A3B/Qwen3-30B-A3B-Q4_K_M.gguf:16:1,4,16:"
ARMS="MV+MQ MV+MQ+CV MV+MQ+CH NEW" bench/results/s627/run.sh $O "granite-tiny-q8:$M/gguf/granite-4.0-h-tiny/granite-4.0-h-tiny-Q8_0.gguf:16:1,16:"
ARMS="MV+MQ MV+MQ+CV NEW" bench/results/s627/run.sh $O "q8b-q4km:$M/gguf/Qwen3-8B/Qwen3-8B-Q4_K_M.gguf:4:-:"
