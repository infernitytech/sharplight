#!/bin/bash
# #556: everything on the RTX PRO 6000 (run from this directory)
cd "$(dirname "$0")"; export SHARPLIGHT_VK_DEVICES=${SHARPLIGHT_VK_DEVICES:-0}
./sweep.sh > sweep.txt; ./sweep2.sh > sweep2.txt
