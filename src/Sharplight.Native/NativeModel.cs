using Sharplight.Hosting;

namespace Sharplight.Native;

/// <summary>
/// What a model handle stands for: the model's options and, while it is loaded (or loading), its registration in the engine's model host
/// under <see cref="Name"/>. Its state is changed by <see cref="NativeEngine"/> only.
/// </summary>
/// <param name="engine">The engine's handle.</param>
/// <param name="name">The unique name it is registered under.</param>
/// <param name="options">The model's options.</param>
internal sealed class NativeModel(nint engine, string name, HostedModelOptions options)
{
    /// <summary>The engine's handle.</summary>
    public nint Engine { get; } = engine;

    /// <summary>The name in the model host.</summary>
    public string Name { get; } = name;

    /// <summary>The options it is registered with.</summary>
    public HostedModelOptions Options { get; } = options;

    /// <summary>Guards the registration.</summary>
    public Lock Gate { get; } = new();

    /// <summary>Registered in the host (loading or loaded); it then holds a device use.</summary>
    public bool Registered { get; set; }

    /// <summary>Why the last load failed, until the next load starts.</summary>
    public string? LastError { get; set; }

    /// <summary>The live transcription running on it (#959), set and cleared by <see cref="NativeLiveTranscription"/> only.</summary>
    public NativeLiveTranscription? Live;

    /// <summary>The speech conversation running on it (#1500), set and cleared by <see cref="NativeSpeechConversation"/> only.</summary>
    public NativeSpeechConversation? Conversation;

    /// <summary>
    /// Held by whoever runs the model's speech recognizer (a recognizer runs one request at a time): a live transcription for its whole run,
    /// a whole-recording transcription (#982) for its call.
    /// </summary>
    public SemaphoreSlim Recognizer { get; } = new(1, 1);

    /// <summary>
    /// The encoded images of its promptable segmenter (#1499), guarded by <see cref="Gate"/>; <see cref="NativeEngine.Release"/> invalidates them.
    /// </summary>
    public HashSet<NativeSegmentationImage> SegmentationImages { get; } = [];

    /// <summary>The streams of its voice activity detector (#2873), guarded by <see cref="Gate"/>; <see cref="NativeEngine.Release"/> invalidates them.</summary>
    public HashSet<NativeVadStream> VadStreams { get; } = [];

    /// <summary>Where it was loaded last.</summary>
    public string? LastDevice { get; set; }
}
