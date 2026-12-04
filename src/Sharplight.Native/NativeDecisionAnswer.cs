using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_decision_answer</c> (#1497).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeDecisionAnswer
{
    public uint StructSize;
    public uint Kind;
    public byte* Id;
    public byte* Choice;
    public double Score;
    public double Confidence;
    public double ProbabilityTrue;
    public nuint OptionCount;
    public byte** OptionKeys;
    public double* Probabilities;
}
