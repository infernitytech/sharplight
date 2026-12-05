using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_image_generation_options</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeImageGenerationOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* NegativePrompt;
    public byte* Sampler;
    public NativeImage* Image;
    public NativeImage* Mask;
    public NativeImage* ReferenceImages;
    public nuint ReferenceImageCount;
    public NativeImageControl* Controls;
    public nuint ControlCount;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeGenerationProgress*, void> OnProgress;
    public void* UserData;
    public ulong Seed;
    public int Width;
    public int Height;
    public int Steps;
    public int Count;
    public int PreviewInterval;
    public float GuidanceScale;
    public float ImageGuidanceScale;
    public float Strength;
    public float AestheticScore;
    public float NegativeAestheticScore;
    public float RefinerStart;
    public uint Reserved;

    /// <summary><c>const sharplight_output_allocator *output</c> (#1518): NULL = the large arrays stay in the result's allocation.</summary>
    public NativeOutputAllocator* Output;
}
