namespace Sharplight.Hub;

/// <summary>One search result.</summary>
public sealed record HubModelSummary
{
    /// <summary>Repository id (<c>owner/name</c>).</summary>
    public required string Id { get; init; }

    /// <summary>Downloads in the last 30 days.</summary>
    public long Downloads { get; init; }

    /// <summary>Number of likes.</summary>
    public long Likes { get; init; }

    /// <summary>Downloading requires accepting the repository's terms (and <c>HF_TOKEN</c>).</summary>
    public bool Gated { get; init; }

    /// <summary>Library tag (e.g. <c>transformers</c>, <c>gguf</c>), or <see langword="null"/>.</summary>
    public string? Library { get; init; }

    /// <summary>Pipeline tag (e.g. <c>text-generation</c>), or <see langword="null"/>.</summary>
    public string? Pipeline { get; init; }

    /// <summary>Parameter count reported by the Hub (GGUF or safetensors metadata), or <see langword="null"/>.</summary>
    public long? Parameters { get; init; }

    /// <summary>Formats the repository's files provide.</summary>
    public IReadOnlyList<ModelFormat> Formats { get; init; } = [];

    /// <summary>Pullable variants (GGUF quantizations, ONNX model files); empty for a single checkpoint.</summary>
    public IReadOnlyList<string> Variants { get; init; } = [];

    /// <summary>The <c>general.architecture</c> the Hub read from the repository's GGUF files, or <see langword="null"/>.</summary>
    public string? GgufArchitecture { get; init; }

    /// <summary>The <c>model_type</c> of the repository's <c>config.json</c> as the Hub reports it, or <see langword="null"/>.</summary>
    public string? ModelType { get; init; }

    /// <summary>The <c>quantization_config.quant_method</c> of the repository's <c>config.json</c> as the Hub reports it (<c>mlx</c> for an MLX
    /// configuration without a method), or <see langword="null"/>.</summary>
    public string? QuantizationMethod { get; init; }

    /// <summary>The repository's GGUF files are all multimodal projectors (mmproj).</summary>
    public bool HasProjectorOnly { get; init; }

    /// <summary>When the repository was created, or <see langword="null"/> when the Hub did not say.</summary>
    public DateTimeOffset? CreatedAt { get; init; }

    /// <summary>The license id from the repository's <c>license:</c> tag (e.g. <c>apache-2.0</c>), or <see langword="null"/>.</summary>
    public string? License { get; init; }

    /// <summary>When the repository was last updated, or <see langword="null"/> when the Hub did not say.</summary>
    public DateTimeOffset? LastModified { get; init; }

    /// <summary>The model format Sharplight cannot read that the repository ships when it has no supported one (<see cref="RepoLayouts.UnsupportedFormat"/>), or <see langword="null"/>.</summary>
    public string? UnsupportedFormat { get; init; }

    /// <summary>What the model does, from the pipeline tag, the library and the repository name (<see cref="ModelTasks.From"/>).</summary>
    public ModelTask Task => ModelTasks.From(Pipeline, Library, Id);
}
