#!/bin/bash
# usage: runcmp.sh "variants" [rounds] [T]; prints shape variant hash sustained best
V=$1; R=${2:-3}; T=${3:-8192}
for r in $(seq $R); do for k in o dn qkv gu; do for c in $V; do [ -x ./${k}_$c ] || continue
 out=$(NOCHECK=1 SUSN=${SUSN:-200} ./${k}_$c $T 5); h=$(echo "$out" | grep yhash | cut -c7-14); su=$(echo "$out" | grep -oE "sustained [0-9.]+" | cut -d' ' -f2); be=$(echo "$out" | grep -oE "best [0-9.]+" | cut -d' ' -f2)
 echo "$r $k $c $h $su $be"; done; done; done
