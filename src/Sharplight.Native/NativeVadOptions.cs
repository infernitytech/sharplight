using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_vad_options</c> (#1489).</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct NativeVadOptions
{
    public uint StructSize;
    public uint Flags;
    public nint Cancellation;
    public float Threshold;
    public float NegativeThreshold;
    public uint MinSpeechMs;
    public uint MaxSpeechMs;
    public uint MinSilenceMs;
    public uint SpeechPadMs;
}
