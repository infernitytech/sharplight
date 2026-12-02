namespace Sharplight.Llm.Serving;

/// <summary>
/// One placeholder group of a recording in an <see cref="AudioPrompts"/> prompt: the rows <paramref name="firstRow"/> … of the recording's
/// embedding, which the group's placeholder tokens stand for.
/// </summary>
internal sealed class AudioMedia(AudioPrompts owner, AudioRecording recording, int firstRow, int rows, UInt128 hash) : MediaContent(hash, rows)
{
    /// <summary>The prompt builder (and encoder) the recording belongs to.</summary>
    public AudioPrompts Owner { get; } = owner;

    /// <summary>The recording.</summary>
    public AudioRecording Recording { get; } = recording;

    /// <summary>The first row of the recording's embedding this group holds.</summary>
    public int FirstRow { get; } = firstRow;

    /// <inheritdoc/>
    public override IMediaEncoder Encoder => Owner;
}
