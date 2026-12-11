#!/bin/zsh
# Whisper on Metal (#1260): per-stage time of sharplight-transcribe (SHARPLIGHT_SPEECH_TIMING=1: features, encoder, decoder first pass,
# single-token steps, host time per step) for the encoder / decoder switch variants below, interleaved per round, against transcribe.cpp
# on the same files. Written for the customer's M1 Pro (Apple7, simdgroup path); runs on any Apple GPU (on M5 / M6 add
# SHARPLIGHT_MTL_TENSOR_OPS=0 to every variant via BASE to see the M1-M4 kernels).
#
# usage: whisper-ab.sh <model.gguf> <audio.wav>... (16 kHz mono or anything sharplight-transcribe resamples)
#   env ROUNDS (2), REPEAT (4: runs 2..REPEAT are warm), VARIANTS="base sgm16 ..." (default: all below), LANG_CODE (en; "" = detect),
#   TRANSCRIBE_CPP=<transcribe-cli, may start with env settings> adds transcribe.cpp rows (its timings line + realtime line), BASE="<extra env for every variant>",
#   PROFILE=1 adds one SHARPLIGHT_MTL_PROFILE run of the base variant per file (encoder / decoder GPU ms per launch kind; profiled
#   kernels are ~2x slower, only shares within one profile compare), DLL=<sharplight-transcribe.dll>.
# Build first: dotnet build samples/Sharplight.Transcribe -c Release
# Output: per run "<round> <variant> <file> warm_median_s=<s> encoder_ms=<per window> step_ms=<per token> step_device_ms=<..>
# step_host_ms=<..> windows=<n> steps=<n>", then the best round per cell; send the whole output.
model=$1; shift; files=("$@")
dll=${DLL:-$(dirname $0)/../../../samples/Sharplight.Transcribe/bin/Release/net11.0/sharplight-transcribe.dll}
rounds=${ROUNDS:-2}; repeat=${REPEAT:-4}; lang=${LANG_CODE-en}
typeset -A V
V[base]=""                                                                        # the device's defaults
V[sgm16]="SHARPLIGHT_GEMM_SG_MACROS=SG_TBM=32,SG_TBN=64,SG_SGM=16"                 # ggml's mul_mm block: 64 weight rows x 32 tokens, 4 SIMD-groups of 32 x 16 (8 accumulators)
V[sgm16w]="SHARPLIGHT_GEMM_SG_MACROS=SG_TBM=64,SG_TBN=64,SG_SGM=16"                # 64 x 64 tiles on 8 SIMD-groups of 16 tokens x 32 rows
V[sgn16]="SHARPLIGHT_GEMM_SG_MACROS=SG_TBM=64,SG_TBN=32,SG_SGN=16"                 # 64 tokens x 32 rows on 4 SIMD-groups of 32 tokens x 16 rows
V[t6464]="SHARPLIGHT_GEMM_SG_MACROS=SG_TBM=64,SG_TBN=64"                           # 64 x 64 tiles, 32 x 32 per SIMD-group
V[db1]="SHARPLIGHT_GEMM_SG_MACROS=SG_DB=1"                                         # double-buffered staging (the M6's simdgroup default; #915 turned it off for M1)
V[oldsg]="SHARPLIGHT_GEMM_SG_MACROS=SG_TBM=64,SG_TBN=128,SG_LAYOUT=0,SG_DB=0"      # gemm_sg before #788
V[nosplit]="SHARPLIGHT_ATTN_SPLIT_FULL=0"                                          # decoder cross attention without the key split (#939)
V[mvfam10]="SHARPLIGHT_MTL_MV_FAMILY=10"                                           # decoder matvecs on the M6's layout instead of Apple7's matvec_nr (#1104)
V[hostmel]="SHARPLIGHT_AUDIO_FEATURES=host"                                        # log-mel on the CPU instead of the GPU graph (#1170)
V[fafrag8]="SHARPLIGHT_ATTN_FM_FULL=0"                                             # encoder attention on fa FA_FRAG8 instead of fm's FULL_ATTN form (#1440; M1-M4 only)
V[fmbk16]="SHARPLIGHT_ATTN_FM_CFG=16"                                              # fm with 16-key tiles (default 32; #1440)
V[fmqreg]="SHARPLIGHT_ATTN_FM_CFG=32,1"                                            # fm with its query fragments in registers instead of threadgroup memory (#1440)
variants=(${=VARIANTS:-base fafrag8 fmbk16 fmqreg sgm16 sgm16w sgn16 t6464 db1 oldsg nosplit mvfam10 hostmel})
out=$(mktemp -t sl-1260-ab)
langarg=(); [[ -n $lang ]] && langarg=(-l $lang)
for r in $(seq 1 $rounds); do
  for f in $files; do
    for v in $variants; do
      res=$(env ${=BASE} ${=V[$v]} SHARPLIGHT_SPEECH_TIMING=1 dotnet $dll $model $f $langarg --provider metal --repeat $repeat 2>&1 >/dev/null)
      warm=$(echo "$res" | grep -o 'audio in [0-9.]* s' | awk 'NR>1{print $3}' | sort -n | awk '{a[NR]=$1} END{if(NR) print (NR%2 ? a[(NR+1)/2] : (a[NR/2]+a[NR/2+1])/2)}')
      last=$(echo "$res" | awk '/^\[speech-timing\] request/{buf=""} {buf=buf"\n"$0} END{print buf}')
      enc=$(echo "$last" | awk '$1=="Encoder"{print $6}'); win=$(echo "$last" | awk '$1=="Encoder"{print $4}')
      step=$(echo "$last" | awk '$1=="Step"{print $6, $9, $12, $4}')
      line="r$r $v ${f:t} warm_median_s=${warm:-FAILED} encoder_ms=$enc windows=$win step_ms=${step[(w)1]} step_device_ms=${step[(w)2]} step_host_ms=${step[(w)3]} steps=${step[(w)4]}"
      echo "$line" | tee -a $out
      [[ -z $warm ]] && echo "$res" | grep -v '^   at ' | tail -5
    done
    if [[ -n $TRANSCRIBE_CPP ]]; then
      tres=$(${=TRANSCRIBE_CPP} -m $model $langarg --backend metal -r $repeat $f 2>&1)
      echo "r$r transcribe.cpp ${f:t} $(echo "$tres" | grep -o 'realtime:.*') $(echo "$tres" | grep -o 'timings:.*' | tail -1)" | tee -a $out
    fi
  done
done
echo "--- best round per cell (warm median s)"
awk '$2!="transcribe.cpp"{split($4,a,"="); k=$2" "$3; if (a[2]!="FAILED" && (!(k in best) || a[2]+0 < best[k]+0)) best[k]=a[2]} END {for (k in best) print k, best[k]}' $out | sort -k2,2 -k1,1
if [[ -n $PROFILE ]]; then
  for f in $files; do
    echo "--- profile base ${f:t}: GPU ms per launch kind (profiled, inflated)"
    env ${=BASE} SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_SPEECH_TIMING=1 dotnet $dll $model $f $langarg --provider metal --repeat 2 2>&1 >/dev/null \
      | awk '/run 1 of 2/{f=1;next} f' | head -60
  done
fi
rm -f $out
