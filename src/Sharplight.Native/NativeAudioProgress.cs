using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_progress</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeAudioProgress
{
    public uint StructSize;
    public uint Reserved;
    public ulong Step;
    public ulong TotalSteps;
    public double Fraction;
    public double ElapsedMs;
}
