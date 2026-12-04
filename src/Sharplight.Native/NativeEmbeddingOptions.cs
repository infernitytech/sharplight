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
}
