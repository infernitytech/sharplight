namespace Sharplight.FeedTool;

/// <summary>
/// One variant (package) of a feed model in <c>tools/model-feed/feed-models.json</c>: what it is built from (a verified-catalog variant, by
/// default the model's source) and, optionally, the quantization Sharplight applies to it. Its id is logical: the quantization, never the
/// upstream file format (<c>q4-k-m</c>, <c>bf16</c>, <c>qat-q4-0</c>).
/// </summary>
internal sealed record FeedVariantDefinition
{
    /// <summary>Variant id within the model (lower case <c>[a-z0-9-]</c>); the package id is <c>&lt;model&gt;.&lt;variant&gt;</c>.</summary>
    public string Id { get; init; } = "";

    /// <summary>Catalog entry of the source, or <see langword="null"/> for the model's.</summary>
    public string? Entry { get; init; }

    /// <summary>Catalog variant of the source, or <see langword="null"/> for the model's.</summary>
    public string? Source { get; init; }

    /// <summary>
    /// Quantization mix Sharplight applies to the converted source (<c>Q4_K_M</c>, <c>Q6_K</c>, <c>Q8_0</c>: llama-quantize's rules,
    /// <c>QuantizationMix</c>), or <see langword="null"/> to publish the source's weights as they are.
    /// </summary>
    public string? Quantize { get; init; }

    /// <summary>
    /// With <see cref="Quantize"/>: compute an importance matrix (llama-imatrix's statistics) from the feed's committed calibration text
    /// (<c>tools/model-feed/calibration/</c>, never the text the quality check scores) on the converted source and quantize with ggml's
    /// importance-weighted quantizers; also allows mixes that need one (IQ1 / IQ2). The manifest records the text, its SHA-256 and the
    /// chunks in <c>provenance.converter.options</c> and in its verification summary (docs/model-feed.md "Feed models").
    /// </summary>
    public bool Calibrate { get; init; }

    /// <summary>
    /// With <see cref="Quantize"/>: the note of a passed comparison of the quantized weights with their source (perplexity and KL divergence
    /// of the next-token distributions against the unquantized package, llama.cpp's numbers for the same mix; docs/model-feed.md
    /// "Quality checks"). The manifest then keeps the source's verification level instead of capping it at <c>partial</c> and puts the note
    /// into its summary. <see langword="null"/>: not compared.
    /// </summary>
    public string? Verified { get; init; }

    /// <summary>The variant hosts offer first (exactly one per model).</summary>
    public bool Recommended { get; init; }

    /// <summary>Label override (default: the mix name, or the source variant's quantization).</summary>
    public string? Label { get; init; }

    /// <summary>Quality tier override (default: from the mix, or the source variant's tier).</summary>
    public string? Quality { get; init; }

    /// <summary>Quality note override.</summary>
    public string? QualityNote { get; init; }
}
