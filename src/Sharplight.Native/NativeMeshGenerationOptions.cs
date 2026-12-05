using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_mesh_generation_options</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeMeshGenerationOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* Prompt;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeGenerationProgress*, void> OnProgress;
    public void* UserData;
    public ulong Seed;
    public int Resolution;
    public int Steps;
    public float GuidanceScale;
    public float ForegroundRatio;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1531): NULL = the mesh arrays and the GLB stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
