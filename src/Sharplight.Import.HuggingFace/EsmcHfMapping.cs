using System.Text.RegularExpressions;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Hugging Face <c>esmc</c> (ESM C, biohub/ESMC-300M / -600M / -6B: <c>EsmcForMaskedLM</c>, <c>EsmcModel</c>): a pre-norm bidirectional encoder of protein
/// sequences with biased layer norms in front of attention and MLP, bias-free projections, full-width bias-free query / key layer norms
/// (<c>self_attn.q_norm</c> / <c>k_norm</c> over all heads, before the rotary embedding; canonical <c>attention.qk_norm_type</c> = "layer"), rotary
/// embeddings over the whole head (rotate-half, base 10000), a SwiGLU MLP and a bias-free final layer norm. Every sub-layer output is divided
/// by √(layers / 36) before its residual add (the <c>esm</c> package's <c>scale_residue</c>), canonical <c>residual.scale</c>. The masked-LM head
/// (<c>lm_head.dense</c>, GELU, <c>lm_head.layer_norm</c>, an untied <c>lm_head.decoder</c> with bias) becomes <c>mlm_head.*</c> like ESM-2's, and
/// <see cref="CanonicalKeys.BioSequenceAlphabet"/> ("protein") gives the model the <see cref="WellKnown.PredictMaskedGraph"/>. ESM C has no token
/// dropout and no absolute positions. The older <c>esm</c>-package releases (<c>esmc_300m_2024_12_v0.pth</c>, an empty config.json) carry the same
/// weights in the package's fused layout and are not read; use the Hugging Face repositories.
/// </summary>
internal sealed partial class EsmcHfMapping : HfDecoderFamilyMapping
{
    /// <summary>The layer count at which the <c>esm</c> package's residual scaling √(layers / 36) is 1.</summary>
    private const double ResidualScaleLayers = 36.0;

    private static readonly IReadOnlyDictionary<string, string> s_global = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["esmc.embed_tokens.weight"] = "token_embedding.weight",
        ["embed_tokens.weight"] = "token_embedding.weight",
        ["esmc.norm.weight"] = "output_norm.weight",
        ["norm.weight"] = "output_norm.weight",
        ["lm_head.dense.weight"] = "mlm_head.dense.weight",
        ["lm_head.dense.bias"] = "mlm_head.dense.bias",
        ["lm_head.layer_norm.weight"] = "mlm_head.norm.weight",
        ["lm_head.layer_norm.bias"] = "mlm_head.norm.bias",
        ["lm_head.decoder.weight"] = "mlm_head.decoder.weight",
        ["lm_head.decoder.bias"] = "mlm_head.decoder.bias",
    };

    [GeneratedRegex(@"^(?:esmc\.)?layers\.(\d+)\.(.+)$")]
    private static partial Regex EsmcLayerName();

    /// <inheritdoc/>
    public override IReadOnlyList<string> ModelTypes { get; } = ["esmc"];

    /// <inheritdoc/>
    protected override bool LayerNorm => true;

    /// <inheritdoc/>
    protected override IReadOnlyDictionary<string, string> GlobalTensors => s_global;

    /// <inheritdoc/>
    protected override Regex LayerName => EsmcLayerName();

    /// <inheritdoc/>
    protected override string BareTrunkMarker => "";   // the names above carry both the esmc.-prefixed and the bare (EsmcModel) form

    /// <inheritdoc/>
    protected override float NormEpsilon(HfConfig c) => 1e-5f;   // torch's LayerNorm default, fixed in the esm package

    /// <inheritdoc/>
    protected override string Activation(HfConfig c) => "silu";

    /// <inheritdoc/>
    public override IEnumerable<string> Validate(HfConfig config)
    {
        if (config.GetBool("attention_bias") == true || config.GetBool("mlp_bias") == true)
        {
            yield return "esmc: biased projections (attention_bias / mlp_bias) are not part of ESM C.";
        }

        if (config.GetString("hidden_act") is { } act && act != "silu")
        {
            yield return $"esmc: hidden_act '{act}' is not supported (ESM C uses SwiGLU).";
        }

        if (config.GetBool("scale_residue") == false)
        {
            yield return "esmc: scale_residue = false is not supported.";
        }
    }

    /// <inheritdoc/>
    protected override void AddHyperParameters(Dictionary<string, object> md, HfConfig c)
    {
        md["decoder.attention.causal"] = false;
        md["decoder.attention.qk_norm_type"] = "layer";
        md["decoder.attention.qk_norm_eps"] = 1e-5f;
        md["decoder.residual.scale"] = (float)(1.0 / Math.Sqrt(LayerCount(c) / ResidualScaleLayers));
        md[CanonicalKeys.BioSequenceAlphabet] = "protein";
    }
}
