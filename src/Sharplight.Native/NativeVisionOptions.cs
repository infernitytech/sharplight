using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_vision_options</c> (#1487).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeVisionOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public byte* Mode;
    public byte* Input;
    public int TopK;
    public int MaxDetections;
    public float ScoreThreshold;
    public float NmsIou;
    public int MaxTokens;
    public int TileSize;
    public int TilePadding;
    public uint Reserved;
}
