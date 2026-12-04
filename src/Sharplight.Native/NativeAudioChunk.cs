using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_chunk</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeAudioChunk
{
    public uint StructSize;
    public uint Channels;
    public nuint Frames;
    public double StartMs;
    public float* Samples;
    public uint SampleRate;
    public uint Reserved;
}
