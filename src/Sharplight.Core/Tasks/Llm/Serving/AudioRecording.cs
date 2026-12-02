namespace Sharplight.Llm.Serving;

/// <summary>A recording of an <see cref="AudioPrompts"/> prompt: mono samples at the tower's rate and their hash.</summary>
/// <param name="Samples">Mono samples at <see cref="AudioPrompts.SampleRate"/>.</param>
/// <param name="Hash">128 bits of SHA-256 of the samples.</param>
/// <param name="Rows">The recording's embedding rows.</param>
internal sealed record AudioRecording(float[] Samples, UInt128 Hash, int Rows);
