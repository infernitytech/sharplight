namespace Sharplight.Hub.Catalog;

/// <summary>
/// The activations of a text embedder's or reranker's packed graph (<see cref="CatalogPackageInspector.MeasureEncoder"/>, #2722): the engine compiles it
/// for the batch tokens or the model's longest input when longer (<c>EncoderLoadDefaults.PassRows</c>), so a long-context embedder (Qwen3-Embedding:
/// 32,768 tokens) holds the activations of a pass of its whole input. The manifest's <c>overhead</c> counts <paramref name="MaxActivationBytes"/>,
/// <c>longestInput</c> the growth per token between the two passes.
/// </summary>
/// <param name="BatchTokens">Rows of a batch pass (the load defaults' batch tokens).</param>
/// <param name="BatchActivationBytes">Activation estimate of a pass of <paramref name="BatchTokens"/> rows.</param>
/// <param name="MaxTokens">The model's longest input.</param>
/// <param name="MaxActivationBytes">Activation estimate of the pass the engine compiles (<c>max(batch tokens, longest input)</c> rows).</param>
public sealed record PackageEncoderMemory(int BatchTokens, long BatchActivationBytes, int MaxTokens, long MaxActivationBytes)
{
    /// <summary>Activation bytes per token of the longest input above <see cref="BatchTokens"/> (rounded up); 0 when the longest input fits a batch pass.</summary>
    public long BytesPerToken => MaxTokens <= BatchTokens ? 0 : (Math.Max(0, MaxActivationBytes - BatchActivationBytes) + MaxTokens - BatchTokens - 1) / (MaxTokens - BatchTokens);
}
