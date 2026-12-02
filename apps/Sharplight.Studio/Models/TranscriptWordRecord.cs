namespace Sharplight.Studio.Models;

/// <summary>One word of a stored transcript segment.</summary>
/// <param name="Text">The word as it appears in the text (with its leading space).</param>
/// <param name="Start">Start, in seconds from the beginning of the audio.</param>
/// <param name="End">End, in seconds.</param>
internal sealed record TranscriptWordRecord(string Text, double Start, double End);
