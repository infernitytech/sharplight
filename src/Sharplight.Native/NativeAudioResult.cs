using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_result</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeAudioResult
{
    public uint StructSize;
    public uint Channels;
    public nuint Frames;
    public double DurationMs;
    public double TotalMs;
    public float* Samples;
    public uint SampleRate;
    public uint Reserved;
    public ulong Seed;
}
