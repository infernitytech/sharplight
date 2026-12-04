using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_sparse_embedding_options</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeSparseEmbeddingOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public int MaxEntries;
    public uint Reserved;
}
