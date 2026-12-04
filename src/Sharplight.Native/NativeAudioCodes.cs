using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_codes</c> (#1489): the result of an encode and the input of a decode.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeAudioCodes
{
    public uint StructSize;
    public uint Codebooks;
    public nuint Frames;
    public int* Codes;
    public nuint ScaleCount;
    public float* Scales;
    public double FrameRate;
    public double TotalMs;
    public uint SampleRate;
    public uint Channels;
    public uint CodebookCount;
    public uint CodebookSize;
}
