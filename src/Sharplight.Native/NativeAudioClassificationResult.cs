using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_classification_result</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeAudioClassificationResult
{
    public uint StructSize;
    public uint LabelSize;
    public nuint LabelCount;
    public NativeLabelScore* Labels;
    public double TotalMs;
}
