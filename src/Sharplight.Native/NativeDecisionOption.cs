using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_decision_option</c> (#1497).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDecisionOption
{
    public byte* Key;
    public byte* Description;
}
