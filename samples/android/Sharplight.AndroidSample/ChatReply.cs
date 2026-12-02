namespace Sharplight.AndroidSample;

/// <summary>A finished reply of <see cref="SmallLlm"/>.</summary>
/// <param name="Text">The reply.</param>
/// <param name="Tokens">The generated token ids.</param>
/// <param name="FirstToken">From the request to the first generated token (prefill and the first sample).</param>
/// <param name="DecodeTokensPerSecond">Tokens per second after the first one.</param>
internal sealed record ChatReply(string Text, IReadOnlyList<int> Tokens, TimeSpan FirstToken, double DecodeTokensPerSecond);
