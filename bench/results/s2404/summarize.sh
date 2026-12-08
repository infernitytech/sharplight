#!/bin/bash
# summarize.sh harness output: per shape / rows and configuration, the sustained µs of every round (and whether all checks passed, the hashes agreed)
awk '/^==/{s=substr($0,4)} /sustained/{c=$0; sub(/\].*/,"",c); sub(/.*-DMQN_BM=64 /,"",c); match($0,/sustained [0-9.]+/); v=substr($0,RSTART+10,RLENGTH-10); match($0,/hash [0-9a-f]+/); h=substr($0,RSTART+5,RLENGTH-5); ok=($0 ~ / OK /)?"":" CHECK-FAIL"; k=s" | "c; if(!(k in a)) o[++n]=k; a[k]=a[k]" "v; hs[s]=hs[s]" "h; f[k]=f[k] ok}
END{for(i=1;i<=n;i++) print o[i]":"a[o[i]] f[o[i]]}' "$@"
