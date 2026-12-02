# Sourced by .github/workflows/android.yml before the desktop run of Sharplight.AndroidCheck: desktop-tier.sh ANDROID.json sets the
# desktop runtime to the Android run's CPU tier, so tools/android-check/compare.py compares like with like (#708, #797).
#
#   SHARPLIGHT_CPU_ISA = the Android run's `isa` (the kernels' tier)
#   DOTNET_EnableAVX=0   when an x64 Android build ran without FMA (linux-bionic-x64 is compiled for x86-64-v2): the JIT's v128 tier
#                        still fuses multiply-adds (FMA3 / VEX), the Android build's does not
_tier="$(python3 -I -c 'import json, sys; c = json.load(open(sys.argv[1]))["capabilities"]; print(c["isa"], c.get("arch", ""), c.get("fma", ""))' "$1" 2>&1)" \
    || { echo "::error title=android-check desktop tier::$1 is no Sharplight.AndroidCheck result: $(tail -1 <<< "$_tier")"; head -c 2000 "$1"; return 1; }
read -r _isa _arch _fma <<< "$_tier"
export SHARPLIGHT_CPU_ISA="$_isa"
if [[ "$_arch" == x64 && "$_fma" == false && "$(uname -m)" == x86_64 ]]; then export DOTNET_EnableAVX=0; fi
echo "::notice title=android-check desktop tier::SHARPLIGHT_CPU_ISA=$SHARPLIGHT_CPU_ISA DOTNET_EnableAVX=${DOTNET_EnableAVX:-(unset)}"
unset _tier _isa _arch _fma
