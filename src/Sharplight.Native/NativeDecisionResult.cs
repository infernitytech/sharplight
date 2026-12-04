using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_decision_result</c> (#1497).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDecisionResult
{
    public uint StructSize;
    public uint AnswerSize;
    public nuint AnswerCount;
    public double TotalMs;
    public NativeDecisionAnswer* Answers;
    public int TokenCount;
    public uint Reserved;
}
