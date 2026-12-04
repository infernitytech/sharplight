using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_separation_options</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeSeparationOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeAudioProgress*, void> OnProgress;
    public void* UserData;
    public float Overlap;
    public uint Reserved;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1518): NULL = the large arrays stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
