using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_span_scoring_result</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSpanScoringResult
{
    public uint StructSize;
    public uint QuestionCount;
    public nuint OptionCount;
    public double TotalMs;
    public float* Scores;
    public float* Probabilities;
    public int* OptionQuestions;
    public int* BestOptions;
    public int TokenCount;
    public uint Reserved;
}
