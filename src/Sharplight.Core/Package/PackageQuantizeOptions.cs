using System.Text.RegularExpressions;
using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>How <see cref="PackageQuantizer"/> re-quantizes the weights of a package.</summary>
public sealed class PackageQuantizeOptions
{
    /// <summary>The storage type matrix weights are converted to (e.g. <see cref="DataType.Q4_K"/>).</summary>
    public required DataType Type { get; set; }

    /// <summary>
    /// A llama.cpp-style mix (e.g. <see cref="QuantizationMix.TryGet"/>("Q4_K_M")) whose per-weight rules choose each weight's type, or
    /// <see langword="null"/> to give every converted weight <see cref="Type"/> (as <c>llama-quantize --pure</c>). When set,
    /// <see cref="Type"/> should be the mix's <see cref="QuantizationMix.Type"/>; <see cref="Overrides"/> still win over the mix's rules.
    /// </summary>
    public QuantizationMix? Mix { get; set; }

    /// <summary>
    /// Importance matrix (llama.cpp's imatrix: mean squared activations per input column) by canonical weight name, or
    /// <see langword="null"/>. Each entry holds <c>K</c> values for a weight of rows of <c>K</c> elements, or <c>E · K</c> for a stacked
    /// expert weight <c>[E, N, K]</c> (one vector per expert). Weights with an entry are encoded with ggml's importance-weighted
    /// quantizers (<c>quantize_q4_K(…, quant_weights)</c> etc.) where the requantizer has them; weights without one use the reference
    /// quantizers.
    /// </summary>
    public IReadOnlyDictionary<string, float[]>? Importance { get; set; }

    /// <summary>The type of the output head (and a tied embedding table) with a <see cref="Mix"/> (<c>--output-tensor-type</c>), or <see langword="null"/>.</summary>
    public DataType? OutputType { get; set; }

    /// <summary>The type of an untied token embedding table with a <see cref="Mix"/> (<c>--token-embedding-type</c>), or <see langword="null"/>.</summary>
    public DataType? TokenEmbeddingType { get; set; }

    /// <summary>
    /// The source architecture name for llama.cpp's per-architecture rules (GGUF <c>general.architecture</c> or Hugging Face
    /// <c>model_type</c>, e.g. <c>glm5-next</c>, <c>raon1</c>), replacing the package's <c>general.source_architecture</c>; for packages
    /// converted before that key was stored. <see langword="null"/> = the package's own.
    /// </summary>
    public string? SourceArchitecture { get; set; }

    /// <summary>Converts the rows; required (the CPU provider's <c>CpuWeightRequantizer.Instance</c>).</summary>
    public required IWeightRequantizer Requantizer { get; set; }

    /// <summary>
    /// Per-weight choices, checked in order before <see cref="Type"/>: the first pattern that matches a weight name (anywhere in it,
    /// <see cref="Regex.IsMatch(string)"/>) gives its type, or keeps the weight as it is when the type is <see langword="null"/>
    /// (e.g. <c>output\.weight</c> → <see cref="DataType.Q6_K"/>, <c>^vision\.</c> → keep).
    /// </summary>
    public IList<(Regex Pattern, DataType? Type)> Overrides { get; } = [];

    /// <summary>
    /// Also convert weights only read as embedding tables (the table operand of <c>Gather</c>, default true, as llama.cpp does);
    /// a table that a product reads too (tied output) follows the products.
    /// </summary>
    public bool IncludeEmbeddings { get; set; } = true;

    /// <summary>
    /// Convert weights whose current type stores as many or fewer bits per element than the target (default false: such weights,
    /// e.g. Q4_K weights of a Q8_0 target, are kept, since converting cannot restore precision they lost).
    /// </summary>
    public bool AllowUpcast { get; set; }

    /// <summary>
    /// Store the package's precompiled artifact sets with the result (default false). The re-typed graphs need other kernels, so
    /// most code entries of the old sets are dead weight; precompile the result instead.
    /// </summary>
    public bool KeepArtifacts { get; set; }

    /// <summary>Report what would be converted without writing a package.</summary>
    public bool DryRun { get; set; }

    /// <summary>Receives progress messages, or <see langword="null"/>.</summary>
    public Action<string>? Log { get; set; }
}
