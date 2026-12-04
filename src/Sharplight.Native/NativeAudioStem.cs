using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_stem</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeAudioStem
{
    public uint StructSize;
    public uint Channels;
    public nuint Frames;
    public byte* Name;
    public float* Samples;
    public uint SampleRate;
    public uint Reserved;
}
