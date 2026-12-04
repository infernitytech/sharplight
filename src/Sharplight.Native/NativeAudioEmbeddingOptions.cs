using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_audio_embedding_options</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeAudioEmbeddingOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public int LongAudio;
    public uint Reserved;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1518): NULL = the large arrays stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
