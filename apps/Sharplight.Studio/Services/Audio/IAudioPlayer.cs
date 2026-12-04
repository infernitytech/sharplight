namespace Sharplight.Studio.Services.Audio;

/// <summary>Plays audio through the system's audio output, at the shared volume of <see cref="Hub"/>.</summary>
internal interface IAudioPlayer
{
    /// <summary>Whether audio can be played on this machine (an audio output device was found).</summary>
    public bool IsAvailable { get; }

    /// <summary>Why <see cref="IsAvailable"/> is false, or what plays the sound.</summary>
    public string Description { get; }

    /// <summary>The volume and mute switch every playback follows, and which player has the output.</summary>
    public AudioPlaybackHub Hub { get; }

    /// <summary>
    /// Plays <paramref name="audio"/> under the control of <paramref name="transport"/> (pause, seek, loop; the position heard is reported
    /// back to it) and completes when the end was played; cancelling stops it.
    /// </summary>
    /// <param name="audio">The decoded audio.</param>
    /// <param name="transport">The playback's controls.</param>
    /// <param name="cancellationToken">Stops playback.</param>
    public Task PlayAsync(Sharplight.Audio.AudioBuffer audio, AudioTransport transport, CancellationToken cancellationToken);

    /// <summary>
    /// Plays buffers as they arrive on one output stream, back to back (speech streamed while it is generated), and completes when the sequence ended and
    /// everything was played; cancelling stops it.
    /// </summary>
    /// <param name="audio">The buffers, in order (all at one sample rate); the player disposes each one once it has queued it.</param>
    /// <param name="cancellationToken">Stops playback.</param>
    public Task PlayStreamAsync(IAsyncEnumerable<Sharplight.Audio.AudioBuffer> audio, CancellationToken cancellationToken);
}
