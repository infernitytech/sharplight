using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_image_generation_info</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeImageGenerationInfo
{
    public uint StructSize;
    public uint Flags;
    public int Width;
    public int Height;
    public int Steps;
    public float GuidanceScale;
    public float ImageGuidanceScale;
    public float AestheticScore;
    public int MaxReferenceImages;
    public int ControlNets;
    public byte* Sampler;
    public nuint ControlModeCount;
    public int* ControlModes;
    public int SizeMultiple;
    public uint Reserved;
}
