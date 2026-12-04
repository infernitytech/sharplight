using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_codec_options</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeAudioCodecOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public int Codebooks;
    public uint Reserved;
}
