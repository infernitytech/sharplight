using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_decision_question</c> (#1497).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDecisionQuestion
{
    public byte* Id;
    public uint Kind;
    public uint Reserved;
    public byte* Instructions;
    public NativeDecisionOption* Options;
    public nuint OptionCount;
}
