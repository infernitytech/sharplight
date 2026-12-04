using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_output_allocator</c> (#1518): where the large arrays of a result go (docs/c-api.md, "Output buffers").</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeOutputAllocator
{
    public uint StructSize;
    public uint Reserved;
    public delegate* unmanaged[Cdecl]<void*, nuint, nuint, void*> Allocate;
    public void* UserData;
}
