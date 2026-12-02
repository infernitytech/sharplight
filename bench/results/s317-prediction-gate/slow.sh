#!/usr/bin/env bash
# slow.sh <out dir>: as series.sh with an emulated slow drive on io_uring (MBPS, default 1500)
export SHARPLIGHT_EXPERT_READER=io_uring SHARPLIGHT_EXPERT_READ_LIMIT_MBPS=${MBPS:-1500}
exec "$(dirname "$0")/series.sh" "$@"
