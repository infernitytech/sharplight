using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_load_options</c> and <c>sharplight_prepare_options</c> (the same layout; the first's flags are reserved).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeCallOptions
{
    public uint StructSize;
    public uint Flags;
    public delegate* unmanaged[Cdecl]<void*, NativeProgress*, void> Progress;
    public void* ProgressUserData;
    public nint Cancellation;
}
