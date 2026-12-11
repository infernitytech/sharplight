namespace Sharplight.Native;

/// <summary>The handle tables of the API.</summary>
internal static class NativeHandles
{
    private static long s_next;

    public static HandleTable<NativeEngine> Engines { get; } = new("engine");

    public static HandleTable<NativeModel> Models { get; } = new("model");

    public static HandleTable<NativeLiveTranscription> LiveTranscriptions { get; } = new("live transcription");

    public static HandleTable<NativeSpeechConversation> SpeechConversations { get; } = new("speech conversation");

    public static HandleTable<NativeSegmentationImage> SegmentationImages { get; } = new("segmentation image");

    public static HandleTable<NativeVadStream> VadStreams { get; } = new("voice activity stream");

    public static HandleTable<CancellationTokenSource> Cancellations { get; } = new("cancellation");

    /// <summary>A new handle: multiples of 16 look like aligned pointers to the host's tools.</summary>
    public static nint Next() => (nint)(Interlocked.Increment(ref s_next) * 16);
}
