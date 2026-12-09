using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_model_options</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeModelOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* Path;
    public byte* Task;
    public byte* Device;
    public byte* KvType;
    public byte* Projector;
    public long KvTokens;
    public int ContextLength;
    public int Slots;
    public int BatchTokens;
    public int ImageTokens;
    public int DefaultImageTokens;
    public uint Reserved;
}
