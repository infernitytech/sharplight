namespace Sharplight.Audio;

/// <summary>The result of <see cref="IAudioEmbedder.EmbedAudioAsync"/> and <see cref="IAudioEmbedder.EmbedTextAsync"/>.</summary>
/// <param name="Embedding">
/// The embedding vector (<see cref="IAudioEmbedder.Dimensions"/> values; unit length unless <see cref="AudioEmbeddingOptions.Normalize"/> was off).
/// </param>
public sealed record AudioEmbeddingResult(ReadOnlyMemory<float> Embedding);
