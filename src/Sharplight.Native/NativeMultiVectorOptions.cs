using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_multi_vector_options</c> (#1490).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeMultiVectorOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1518): NULL = the large arrays stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
