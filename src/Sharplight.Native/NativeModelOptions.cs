using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_model_options</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeModelOptions
{
    public uint StructSize;
    public int ContextLength;
    public byte* Path;
    public byte* Device;
    public byte* KvType;
    public byte* Projector;
    public long KvTokens;
    public int Slots;
    public int BatchTokens;
    public int CpuOffload;
    public uint Reserved;
    public byte* Task;
}
