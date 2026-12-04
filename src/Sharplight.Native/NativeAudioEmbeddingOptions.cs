using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_embedding_options</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeAudioEmbeddingOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public int LongAudio;
    public uint Reserved;
}
