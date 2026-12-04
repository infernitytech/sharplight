using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_logit_bias</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeLogitBias
{
    public int Token;
    public float Bias;
}
