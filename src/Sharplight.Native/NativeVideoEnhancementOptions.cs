using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_video_enhancement_options</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeVideoEnhancementOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeGenerationProgress*, void> OnProgress;
    public void* UserData;
    public ulong Seed;
    public double FramesPerSecond;
    public int Width;
    public int Height;
    public float Scale;
    public int FramesPerBatch;
    public int ColorCorrection;
    public uint Reserved;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1518): NULL = the large arrays stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
