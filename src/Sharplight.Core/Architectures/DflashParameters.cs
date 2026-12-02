using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of a DFlash drafter (<c>dflash.*</c>, see <see cref="DflashDraftHead"/>), checked against its target.</summary>
internal sealed class DflashParameters
{
    public DflashParameters(ModelSource drafter, int targetHidden)
    {
        Hidden = drafter.Arch<int>("hidden_size");
        Layers = drafter.Arch<int>("layer_count");
        Heads = drafter.Arch<int>("head_count");
        KvHeads = drafter.Arch<int>("kv_head_count");
        HeadDim = drafter.Arch<int>("head_dim");
        Eps = drafter.Arch("norm_eps", 1e-6f);
        RopeBase = drafter.Arch("rope.base", 10000f);
        RopeDims = drafter.Arch("rope.dims", HeadDim);
        RopeAttentionScale = drafter.Arch("rope.attention_scale", 1f);
        RopeStyle = drafter.Arch("rope.style", "neox");
        LatentRank = drafter.Arch("mla.kv_rank", 0);
        LatentKeyDims = drafter.Arch("mla.key_dim", 0);
        LatentValueDims = drafter.Arch("mla.value_dim", 0);
        Features = DflashDraftHead.TargetLayers(drafter).Length * targetHidden;
        Causal = drafter.Arch("causal", false);
        Window = drafter.Arch("sliding_window", 0);
        var sliding = drafter.Arch("sliding_layers", Array.Empty<int>());
        SlidingLayers = [.. Enumerable.Range(0, Layers).Select(il => Window > 0 && (sliding.Length == 0 || (il < sliding.Length && sliding[il] != 0)))];
        ConvTaps = DflashDraftHead.ConvTaps(drafter);
        ConvGroupSize = drafter.Arch("conv.group_size", 1);
        LatticeCandidates = DflashDraftHead.LatticeCandidates(drafter);
        SelectorRank = drafter.Arch("selector.rank", 0);
        EmbeddingScale = drafter.Arch("embedding_scale", 0f);
        AttentionScale = drafter.Arch("attention.scale", 0f) is var scale && scale != 0f ? scale : 1f / MathF.Sqrt(LatentRank > 0 ? LatentKeyDims : HeadDim);
        ValueScale = drafter.Arch("attention.value_scale", 0f);
        LogitScale = drafter.Arch("logit_scale", 0f);
        Softcap = drafter.Arch("final_logit_softcap", 0f);
        SoftcapAfterCorrection = drafter.Arch("selector.softcap_after_correction", false);
        Activation = drafter.Arch("mlp.activation", "silu") switch
        {
            "silu" => "Silu",
            "gelu_tanh" => "GeluTanh",
            var other => throw new InvalidDataException($"dflash: MLP activation '{other}' is not supported."),
        };

        if (drafter.Weight("markov.w1.weight") is { } w1)
        {
            MarkovRank = (int)w1.Shape[-1].Fixed;
            MarkovVocab = (int)(drafter.Weight("markov.w2.weight") ?? throw new InvalidDataException("dflash: the Markov head has no markov.w2.weight.")).Shape[0].Fixed;
            MarkovJoint = drafter.Weight("markov.joint.weight") is not null;
            MarkovContext = drafter.Weight("markov.context_mix") is not null;
            if (LatticeCandidates > 0)
            {
                throw new InvalidDataException("dflash: a Markov head and a selector lattice cannot be combined.");
            }

            if (MarkovContext && !MarkovJoint)
            {
                throw new InvalidDataException("dflash: the Markov head's target-feature mix needs its gated form (markov.joint.weight).");
            }

            SampleFromAnchor = drafter.Arch("sample_from_anchor", false);
            MarkovDraftRows = drafter.Weight(DflashDraftHead.MarkovDraftRowsWeight) is not null;
            if (drafter.Weight("draft_to_target") is not null && !MarkovDraftRows)
            {
                throw new InvalidDataException($"dflash: a Markov head over a reduced vocabulary needs {DflashDraftHead.MarkovDraftRowsWeight} (markov.w1 at the draft tokens).");
            }

            if (drafter.Weight("confidence.weight") is { } conf)
            {
                Confidence = true;
                if (conf.Shape[-1] != Hidden + MarkovRank || conf.Shape.Elements() != Hidden + MarkovRank)
                {
                    throw new InvalidDataException($"dflash: the confidence head reads {conf.Shape}, expected [1, {Hidden + MarkovRank}].");
                }
            }
        }

        if ((MarkovContext || drafter.Weight("layers.0.context.mix") is not null) && targetHidden != Hidden)
        {
            throw new InvalidDataException($"dflash: target-feature mixes need the target's hidden size {targetHidden}, the drafter has {Hidden}.");
        }

        MaskEmbeddings = drafter.Weight("mask_embedding.weight") is { } masks ? (int)masks.Shape[0].Fixed : 0;
        LayerContext = drafter.Weight("layers.0.context.mix") is not null;
        BlockSize = Math.Max(2, drafter.Arch("block_size", 16));
        // llama.cpp's DSpark blocks (mask embeddings or hyper-connection stages, sliding layers) share the mask row of their anchor: every block
        // row sees the window of the anchor's position. The window here counts from the block's last row, so it is longer by the block's other
        // rows (full blocks; a speculator with shorter blocks shortens it, WellKnown.DraftBlockWindowRows).
        AttentionWindow = Window > 0 && DflashDraftHead.BlockUniformWindow(drafter) ? Window + BlockSize - 1 : Window;
        HyperConnections = StreamHyperConnectionOptions.Read(drafter, Eps);
        RowWindow = !Causal && DflashDraftHead.RowWindow(drafter);
        if (HyperConnections is not null)
        {
            ReadHyperConnectionStages(drafter);
        }

        if (drafter.Weight("fc.weight") is { } fc && fc.Shape[-1] != Features)
        {
            throw new InvalidDataException($"dflash: the drafter fuses {fc.Shape[-1]} feature columns, the target's {DflashDraftHead.TargetLayers(drafter).Length} layers have {Features}.");
        }

        if (LatentRank > 0)
        {
            if (LatentKeyDims <= RopeDims || LatentValueDims <= 0 || RopeDims <= 0)
            {
                throw new InvalidDataException($"dflash: latent attention with key {LatentKeyDims} / value {LatentValueDims} / rope {RopeDims} dimensions is not supported.");
            }

            if (ConvTaps > 0 || LatticeCandidates > 0 || LayerContext || MarkovContext)
            {
                throw new InvalidDataException("dflash: latent-attention stages take no convolution, selector or per-layer context.");
            }
        }

        if (ConvTaps > 0 && (ConvGroupSize <= 0 || Hidden % ConvGroupSize != 0))
        {
            throw new InvalidDataException($"dflash: conv.group_size {ConvGroupSize} does not divide the hidden size {Hidden}.");
        }

        if (LatticeCandidates > 0 && SelectorRank <= 0)
        {
            throw new InvalidDataException("dflash: the selector has no rank.");
        }
    }

    // DSpark's DeepSeek-V4 / V4.1 stages (#813): hyper-connection streams, compressed-KV attention at ratio 0 (one K = V row per position),
    // MoE with clamped SwiGLU, a learned final collapse (V4) or the single-pass collapse (V4.1).
    private void ReadHyperConnectionStages(ModelSource drafter)
    {
        Moe = MoeOptions.Read(drafter, normalizeDefault: true);
        OutputGroups = drafter.Arch("attention.output_groups", 0);
        QueryNorm = drafter.Arch("attention.query_norm", false);
        MoeSwigluClamp = drafter.Arch("moe.swiglu_clamp", Array.Empty<float>());
        MlpSwigluClamp = drafter.Arch("mlp.swiglu_clamp", MoeSwigluClamp);
        SwigluClampInput = drafter.Arch("moe.swiglu_clamp_input", true);
        if (!Moe.IsValid || drafter.Weight("layers.0.mlp.router.weight") is null)
        {
            throw new InvalidDataException("dflash: hyper-connection stages need routed experts (moe.expert_count / moe.expert_used_count, mlp.router.weight).");
        }

        if (OutputGroups <= 0 || (Heads * HeadDim) % OutputGroups != 0 || KvHeads != 1 || RopeDims <= 0 || RopeDims >= HeadDim || RopeStyle != "gptj")
        {
            throw new InvalidDataException($"dflash: hyper-connection stages need one K = V head ({KvHeads}), interleaved rope on part of the head ({RopeDims} of {HeadDim}, {RopeStyle}) and output groups dividing the heads ({OutputGroups}).");
        }

        if (MarkovRank <= 0 || MarkovJoint || ConvTaps > 0 || LatticeCandidates > 0 || LayerContext || LatentRank > 0 || MaskEmbeddings > 0)
        {
            throw new InvalidDataException("dflash: hyper-connection stages take the plain DSpark Markov head and no convolution, selector, per-layer context, latent attention or mask embeddings.");
        }

        if (!HyperConnections!.LaggedCollapse && drafter.Weight("output_hc.fn.weight") is null)
        {
            throw new InvalidDataException("dflash: hyper-connection stages without the single-pass collapse need output_hc.{fn.weight,base,scale}.");
        }
    }

    /// <summary>The non-causal windows count from each row's own position (<see cref="DflashDraftHead.RowWindow"/>, DeepSeek-V4's stages).</summary>
    public bool RowWindow { get; }
    /// <summary>DSpark's DeepSeek-V4 / V4.1 stages: the residual streams (<c>hyper_connections.*</c>); null for the other backbones.</summary>
    public StreamHyperConnectionOptions? HyperConnections { get; }
    /// <summary>The routed experts of the hyper-connection stages (<c>moe.*</c>).</summary>
    public MoeOptions? Moe { get; private set; }
    /// <summary>Output groups of the hyper-connection stages' attention (<c>attention.output_groups</c>, <c>attention.o_group.weight</c> [G, R, H·D/G]).</summary>
    public int OutputGroups { get; private set; }
    /// <summary>The hyper-connection stages' queries get a per-head RMS norm without weight (<c>attention.query_norm</c>, DeepSeek-V4).</summary>
    public bool QueryNorm { get; private set; }
    /// <summary>Per-layer SwiGLU clamp of the routed experts (<c>moe.swiglu_clamp</c>; 0: none).</summary>
    public float[] MoeSwigluClamp { get; private set; } = [];
    /// <summary>Per-layer SwiGLU clamp of the shared expert (<c>mlp.swiglu_clamp</c>; default the routed experts').</summary>
    public float[] MlpSwigluClamp { get; private set; } = [];
    /// <summary>The SwiGLU clamps also bound the gate input before the SiLU (<see cref="ClampedSwigluActivation"/>).</summary>
    public bool SwigluClampInput { get; private set; }

    public int Hidden { get; }
    public int Layers { get; }
    public int Heads { get; }
    public int KvHeads { get; }
    public int HeadDim { get; }
    public float Eps { get; }
    public float RopeBase { get; }
    public int RopeDims { get; }
    public float RopeAttentionScale { get; }
    /// <summary>Rotary layout: "neox" (halves) or "gptj" (interleaved pairs; the latent-attention stages).</summary>
    public string RopeStyle { get; }
    /// <summary>
    /// Rank of the key / value latent of multi-head latent attention stages (<c>mla.kv_rank</c>, Mistral Large 4's DSpark backbone); 0: plain
    /// attention. The cache then holds one row of latent + rotary key per position (<see cref="LatentAttention"/>).
    /// </summary>
    public int LatentRank { get; }
    /// <summary>Query / key dimensions per head of the latent attention (<c>mla.key_dim</c> = non-rotary + rotary).</summary>
    public int LatentKeyDims { get; }
    /// <summary>Value dimensions per head of the latent attention (<c>mla.value_dim</c>).</summary>
    public int LatentValueDims { get; }
    /// <summary>Width of the target features (taps · target hidden size).</summary>
    public int Features { get; }
    public bool Causal { get; }
    public int Window { get; }
    public bool[] SlidingLayers { get; }
    public int ConvTaps { get; }
    public int ConvGroupSize { get; }
    public int LatticeCandidates { get; }
    public int SelectorRank { get; }
    public float EmbeddingScale { get; }
    public float AttentionScale { get; }
    public float ValueScale { get; }
    public float LogitScale { get; }
    public float Softcap { get; }
    /// <summary>The soft cap applies to the selector's lattice scores (logit + correction), not to the logits (DFlash2 <c>after_correction</c>).</summary>
    public bool SoftcapAfterCorrection { get; }
    /// <summary>Rank of the DSpark Markov head (<c>markov.w1.weight</c> [V, rank]); 0 without one.</summary>
    public int MarkovRank { get; }
    /// <summary>Vocabulary of the Markov head's bias (<c>markov.w2.weight</c> rows; the logits beyond it are padding of the LM head).</summary>
    public int MarkovVocab { get; }
    /// <summary>The Markov head carries a gated state along the block (<c>markov.joint.weight</c>, Inkling 2's recurrent head).</summary>
    public bool MarkovJoint { get; }
    /// <summary>The gated head also reads a mix of the target features of the last committed token (<c>markov.context_mix</c>).</summary>
    public bool MarkovContext { get; }
    /// <summary>The pending-token row is a prediction slot (<c>sample_from_anchor</c>, <see cref="WellKnown.DraftSampleFromAnchor"/>).</summary>
    public bool SampleFromAnchor { get; }
    /// <summary>The Markov head drafts over a reduced vocabulary and reads <see cref="DflashDraftHead.MarkovDraftRowsWeight"/> for its drafts.</summary>
    public bool MarkovDraftRows { get; }
    /// <summary>The Markov head has a confidence head (<c>confidence.{weight,bias}</c>, <see cref="WellKnown.DraftConfidence"/>).</summary>
    public bool Confidence { get; }
    /// <summary>
    /// Block positions the Markov chain drafts: every row with <see cref="SampleFromAnchor"/>, else every row after the pending token.
    /// </summary>
    public int MarkovSteps => SampleFromAnchor ? BlockSize : BlockSize - 1;
    /// <summary>Mask embeddings per block position (<c>mask_embedding.weight</c> rows; 0: the mask token's embedding).</summary>
    public int MaskEmbeddings { get; }
    /// <summary>Every layer mixes the target features itself and has context K / V projections of its own (<c>layers.N.context.mix</c>).</summary>
    public bool LayerContext { get; }
    /// <summary>Block length the drafter was trained on.</summary>
    public int BlockSize { get; }
    /// <summary>The sliding window of the attention op (see <see cref="Window"/>; DSpark blocks count it from their anchor).</summary>
    public int AttentionWindow { get; }
    /// <summary>The unary op of the gated MLP.</summary>
    public string Activation { get; }

    /// <summary>
    /// Width of the hidden-state input rows: features, context flag, two columns per convolution tap, two for the lattice link, five for a Markov
    /// head (<see cref="DflashDraftHead.MarkovColumns"/>).
    /// </summary>
    public int InputWidth => Features + 1 + (2 * ConvTaps) + (LatticeCandidates > 0 ? 2 : 0) + (MarkovRank > 0 ? DflashDraftHead.MarkovColumns : 0);
}
