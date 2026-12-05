using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_embedding_options</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeEmbeddingOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* Prompt;
    public nint Cancellation;
    public int Dimensions;
    public uint Reserved;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1518): NULL = the large arrays stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
