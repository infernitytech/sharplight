namespace Sharplight.Models;

/// <summary>
/// The dimensions of a language model that size its KV cache, as an importer reads them before the model is opened
/// (<see cref="ModelInspection.Dimensions"/>). Every value is null when the files (or the part read) do not state it.
/// </summary>
/// <param name="Layers">Transformer blocks.</param>
/// <param name="AttentionHeads">Attention (query) heads; the largest when the count varies per layer.</param>
/// <param name="KeyValueHeads">Key/value heads; the largest when the count varies per layer.</param>
/// <param name="HiddenSize">Hidden size.</param>
/// <param name="KeyLength">Rows of a key head (default: hidden size / heads).</param>
/// <param name="ValueLength">Rows of a value head (default: the key length).</param>
/// <param name="ContextLength">Context length the model was trained for.</param>
/// <param name="VocabularySize">Tokens in the vocabulary.</param>
/// <param name="KvLoraRank">Rank of the compressed (latent) KV cache of multi-head latent attention, else null.</param>
/// <param name="RopeDimension">Rotary dimensions per head cached next to the latent of latent attention, else null.</param>
public sealed record ModelDimensions(
    int? Layers,
    int? AttentionHeads,
    int? KeyValueHeads,
    int? HiddenSize,
    int? KeyLength,
    int? ValueLength,
    int? ContextLength,
    int? VocabularySize,
    int? KvLoraRank = null,
    int? RopeDimension = null);
