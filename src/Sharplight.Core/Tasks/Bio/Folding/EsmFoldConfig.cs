using System.Globalization;
using Sharplight.Models;

namespace Sharplight.Bio;

/// <summary>
/// The folding hyper-parameters of an ESMFold model (<see cref="CanonicalKeys.BioFoldingPrefix"/> keys of the model's metadata; a missing key takes
/// esmfold_v1's value). The layer widths come from the weights.
/// </summary>
internal sealed record EsmFoldConfig
{
    /// <summary>Trunk passes: the first pass plus the recycles (transformers' <c>max_recycles</c>, used when no count is requested).</summary>
    public int Recycles { get; init; } = 4;

    /// <summary>Folding trunk blocks.</summary>
    public int Blocks { get; init; } = 48;

    /// <summary>Head width of the sequence attention.</summary>
    public int SequenceHeadWidth { get; init; } = 32;

    /// <summary>Head width of the triangle attention.</summary>
    public int PairwiseHeadWidth { get; init; } = 32;

    /// <summary>Relative position bins on either side.</summary>
    public int PositionBins { get; init; } = 32;

    /// <summary>The language model's classifier token.</summary>
    public int ClsToken { get; init; }

    /// <summary>The language model's end token.</summary>
    public int EosToken { get; init; } = 2;

    /// <summary>The language model token of every residue type (AlphaFold order, then X).</summary>
    public int[] ResidueTokens { get; init; } = [];

    /// <summary>Structure module blocks (one set of weights, applied repeatedly).</summary>
    public int StructureBlocks { get; init; } = 8;

    /// <summary>Per-head scalar channels of the invariant point attention.</summary>
    public int IpaDim { get; init; } = 16;

    /// <summary>Heads of the invariant point attention.</summary>
    public int IpaHeads { get; init; } = 12;

    /// <summary>Query / key points per head.</summary>
    public int QkPoints { get; init; } = 4;

    /// <summary>Value points per head.</summary>
    public int VPoints { get; init; } = 8;

    /// <summary>Residual blocks of the angle network.</summary>
    public int ResnetBlocks { get; init; } = 2;

    /// <summary>Layers of the structure module transition.</summary>
    public int TransitionLayers { get; init; } = 1;

    /// <summary>Scale from the structure module's translations to Ångström.</summary>
    public float TranslationScale { get; init; } = 10f;

    /// <summary>Epsilon of the point norms and the angle normalization.</summary>
    public float Epsilon { get; init; } = 1e-8f;

    /// <summary>The configuration in <paramref name="metadata"/>.</summary>
    /// <param name="metadata">The model's source metadata.</param>
    /// <exception cref="InvalidDataException">The residue tokens are missing.</exception>
    public static EsmFoldConfig Read(IReadOnlyDictionary<string, object> metadata)
    {
        int Int(string key, int fallback)
            => metadata.TryGetValue(CanonicalKeys.BioFoldingPrefix + key, out var v) ? Convert.ToInt32(v, CultureInfo.InvariantCulture) : fallback;
        float Float(string key, float fallback)
            => metadata.TryGetValue(CanonicalKeys.BioFoldingPrefix + key, out var v) ? Convert.ToSingle(v, CultureInfo.InvariantCulture) : fallback;

        var tokens = metadata.TryGetValue(CanonicalKeys.BioFoldingResidueTokens, out var t)
            ? ValueConverter.Convert<int[]>(t, "Metadata", CanonicalKeys.BioFoldingResidueTokens)
            : throw new InvalidDataException($"ESMFold: the model has no '{CanonicalKeys.BioFoldingResidueTokens}'.");
        if (tokens.Length != ResidueConstants.RestypeCount)
        {
            throw new InvalidDataException($"ESMFold: '{CanonicalKeys.BioFoldingResidueTokens}' has {tokens.Length} entries, not {ResidueConstants.RestypeCount}.");
        }

        return new EsmFoldConfig
        {
            Recycles = Int("recycles", 4),
            Blocks = Int("blocks", 48),
            SequenceHeadWidth = Int("sequence_head_width", 32),
            PairwiseHeadWidth = Int("pairwise_head_width", 32),
            PositionBins = Int("position_bins", 32),
            ClsToken = Int("cls_token", 0),
            EosToken = Int("eos_token", 2),
            ResidueTokens = tokens,
            StructureBlocks = Int("structure.blocks", 8),
            IpaDim = Int("structure.ipa_dim", 16),
            IpaHeads = Int("structure.heads", 12),
            QkPoints = Int("structure.qk_points", 4),
            VPoints = Int("structure.v_points", 8),
            ResnetBlocks = Int("structure.resnet_blocks", 2),
            TransitionLayers = Int("structure.transition_layers", 1),
            TranslationScale = Float("structure.translation_scale", 10f),
            Epsilon = Float("structure.epsilon", 1e-8f),
        };
    }
}
