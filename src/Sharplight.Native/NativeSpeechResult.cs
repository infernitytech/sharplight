using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_speech_result</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSpeechResult
{
    public uint StructSize;
    public uint Channels;
    public nuint Frames;
    public double DurationMs;
    public double TotalMs;
    public byte* Voice;
    public float* Samples;
    public uint SampleRate;
    public uint Reserved;
}
