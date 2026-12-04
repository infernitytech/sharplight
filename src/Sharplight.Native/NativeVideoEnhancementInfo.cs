using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_video_enhancement_info</c> (#1488).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeVideoEnhancementInfo
{
    public uint StructSize;
    public int ColorCorrection;
    public float Scale;
    public int FramesPerBatch;
    public int SizeMultiple;
    public int FrameMultiple;
}
