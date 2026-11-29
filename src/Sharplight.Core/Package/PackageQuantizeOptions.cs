using System.Text.RegularExpressions;
using Sharplight.Tensors;

namespace Sharplight.Package;

/// <summary>How <see cref="PackageQuantizer"/> re-quantizes the weights of a package.</summary>
public sealed class PackageQuantizeOptions
{
    /// <summary>
    /// The storage type matrix weights are converted to (e.g. <see cref="DataType.Q4_K"/>). With a <see cref="Mix"/>, set it to the mix's
    /// <see cref="QuantizationMix.DefaultType"/>.
    /// </summary>
    public required DataType Type { get; set; }

    /// <summary>
    /// A llama.cpp-style mix (<see cref="QuantizationMix"/>, e.g. Q4_K_M) choosing each weight's type by its role and layer, or
    /// <see langword="null"/> to convert every weight to <see cref="Type"/> (as <c>llama-quantize --pure</c>). <see cref="Overrides"/>
    /// still come first.
    /// </summary>
    public QuantizationMix? Mix { get; set; }

    /// <summary>
    /// Importance matrix (llama.cpp's imatrix: per input column the mean squared activation the weight saw) by weight name, or
    /// <see langword="null"/>. A weight's entry has one value per column (<c>Shape[-1]</c>), times the leading dimensions for stacked
    /// weights (one vector per MoE expert). Covered weights are encoded with ggml's importance-weighted quantizers; others with the
    /// reference ones.
    /// </summary>
    public IReadOnlyDictionary<string, float[]>? Importance { get; set; }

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
