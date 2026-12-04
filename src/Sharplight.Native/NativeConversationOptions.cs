using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary><c>sharplight_speech_conversation_options</c> (#1500).</summary>
[StructLayout(LayoutKind.Sequential)]
internal unsafe struct NativeConversationOptions
{
    public uint StructSize;
    public uint Flags;
    public byte* Voice;
    public nint Cancellation;
    public delegate* unmanaged[Cdecl]<void*, byte*, double, void> OnText;
    public delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void> OnAudio;
    public void* UserData;
    public ulong Seed;
    public uint ListenAfterMs;
    public uint ChunkFrames;
    public float AudioTemperature;
    public int AudioTopK;
    public float AudioTopP;
    public float TextTemperature;
    public int TextTopK;
    public float TextTopP;
}
