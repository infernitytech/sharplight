using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_rerank_options</c> (#1485).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeRerankOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* Instruction;
    public nint Cancellation;
}
