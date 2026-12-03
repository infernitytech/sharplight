using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_live_transcription_options</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeLiveOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* Language;
    public byte* Prompt;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeTranscriptUpdate*, void> OnUpdate;
    public void* UserData;
    public uint UpdateIntervalMs;
    public uint MaxPendingAudioMs;
    public int AgreementPasses;
    public uint Reserved;
}
