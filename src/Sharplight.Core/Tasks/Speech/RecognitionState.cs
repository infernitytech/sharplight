namespace Sharplight.Speech;

/// <summary>The progress of one recognition request across the windows of a recording.</summary>
/// <param name="options">The request settings.</param>
/// <param name="contentFrames">Feature frames that hold the recording (without the front end's padding).</param>
/// <param name="history">Tokens that prompt the next window (the request prompt, then previous text when conditioning on it).</param>
internal sealed class RecognitionState(SpeechRecognitionOptions options, int contentFrames, List<int> history)
{
    /// <summary>The request settings.</summary>
    public SpeechRecognitionOptions Options { get; } = options;

    /// <summary>Feature frames that hold the recording.</summary>
    public int ContentFrames { get; } = Math.Max(contentFrames, 1);

    /// <summary>Tokens that prompt the next window.</summary>
    public List<int> History { get; } = history;

    /// <summary>The first feature frame of the next window.</summary>
    public int Seek { get; set; }

    /// <summary>The end of the last speech with word timings, in seconds from the start of the recording.</summary>
    public double LastSpeech { get; set; }

    /// <summary>
    /// The audio the features were made of (the chunk, or the compacted recording), for the loudness check after a window's text
    /// (<see cref="EncoderDecoderSpeechRecognizer"/>, #2888); empty when not set.
    /// </summary>
    public ReadOnlyMemory<float> Samples { get; init; }

    /// <summary>
    /// The tokens of a window whose text ended before its speech did (#2888); they prompt the next window, which continues there. Cleared once
    /// that window is decoded.
    /// </summary>
    public IReadOnlyList<int>? Carry { get; set; }

    /// <summary>The language token of the request, once given or detected; null for single-language models.</summary>
    public int? Language { get; set; }
}
