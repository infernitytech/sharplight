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
    public uint UpdateIntervalMs;
    public uint MaxPendingAudioMs;
    public int AgreementPasses;
    public uint Reserved;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, NativeTranscriptUpdate*, void> OnUpdate;
    public void* UserData;
}

/// <summary><c>sharplight_transcript_update</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeTranscriptUpdate
{
    public uint StructSize;
    public int Kind;
    public double StartMs;
    public double EndMs;
    public double ReceivedMs;
    public byte* Text;
    public byte* Language;
}
