using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// Emits the <see cref="WellKnown.VisionEncodeGraph"/> of a ViT-style vision tower described by the canonical
/// <see cref="VisionParameters"/> and <c>vision.*</c> weights (documented on <see cref="VisionParameters"/>):
/// patch embedding (a MatMul over the patchified input, optionally normed: GLM-4V) + learned position embedding (bilinear or bicubic taps) →
/// optional class row (EVA2-CLIP: appended after the patches; attention without rotary embedding does not depend on row order, and the output
/// layout leaves it out; tiled InternViT: one class row per view, placed by the trunk-order input and dropped again before the merger; Inkling 2 and Llama 4: the same
/// (one view or a class row per tile), the class row at the rotary origin) → optional norm of the trunk input (Inkling 2, Llama 4) → pre-norm or post-norm transformer blocks (LayerNorm or RMS norm, fused or separate QKV bidirectional multi-head attention with axial 2-D rotary
/// embedding, over the whole image or within windows (Qwen2.5-VL), grouped-query with per-head query / key norms (LFM3-VL), plain or gated MLP, optional layer
/// scales: InternViT; or gated depthwise-convolution blocks over the patch grid, LFM3-VL; optionally a ViT merger after one
/// layer that halves the grid, MiniCPM-V 4.6) → optional trunk post-norm (PaddleOCR-VL, GLM-4V) →
/// patch merger (optional per-patch norm, m×m merge, optional linear downsample and linear/LayerNorm/GELU projection (GLM-4V), plain or
/// gated 2-layer MLP, optionally with an activation after its second layer: Llama 4) producing embeddings of the language model's hidden size, optionally followed by an output stage (HunyuanVL: a learned
/// separator row after every row of merged tokens, a linear projection, learned begin / end rows and a final norm, composed through the
/// output-layout input). DeepStack towers
/// (Qwen3-VL) also merge the outputs of selected layers (m×m merge, LayerNorm, 2-layer MLP each) and append them to the embedding row.
/// Shared by every architecture that uses such a tower; it does not know which file the weights came from.
/// </summary>
internal static class VisionTowerGraph
{
    public static ComputeGraph Build(VisionParameters p, Func<string, WeightInfo?> weights)
    {
        var b = new GraphBuilder(WellKnown.VisionEncodeGraph, weights);
        var N = Dim.Sym(VisionParameters.PatchSymbol);
        int H = p.HiddenSize;
        int heads = p.HeadCount;
        int D = p.HeadDim;

        Value x;
        Value positions;
        Value? embIndex = null;
        Value embWeight;
        Value? windowSpans = null;
        Value? windowOrder = null;
        Value? layout = null;
        Value? trunkOrder = null;
        Value? patchRows = null;
        Value? vitSpans = null;
        Value? mergedSpans = null;
        Value? convNeighbors = null;
        Value? resamplerQueries = null;
        Value? resamplerSpans = null;
        using (b.Group("input"))
        {
            var patches = b.Input(VisionParameters.PatchesInput, InputRole.Media, DataType.F32, new Shape(N, p.PatchDim));
            positions = b.Input(VisionParameters.PositionsInput, InputRole.Positions, DataType.I32, new Shape(N, 2));
            if (!p.DensePositionWeights)
            {
                embIndex = b.Input(VisionParameters.EmbeddingIndexInput, InputRole.Other, DataType.I32, new Shape(N, p.PositionTaps));
            }

            embWeight = b.Input(VisionParameters.EmbeddingWeightInput, InputRole.Other, DataType.F32, new Shape(N, p.PositionTaps));
            if (p.ClassRowPerView)
            {
                // InternViT on tiles: every view's class row joins its patches in the trunk (S = N + views rows); Inkling 2: one view, no windows.
                var S = Dim.Sym(VisionParameters.TrunkSymbol);
                trunkOrder = b.Input(VisionParameters.TrunkOrderInput, InputRole.Other, DataType.I32, new Shape(S));
                patchRows = b.Input(VisionParameters.PatchRowsInput, InputRole.Other, DataType.I32, new Shape(N));
                if (p.TileSize > 0)
                {
                    windowSpans = b.Input(VisionParameters.WindowSpansInput, InputRole.RowSpans, DataType.I32, new Shape(S, 2));
                }
            }
            else if (p.WindowSize > 0 || p.TileSize > 0)
            {
                // Tiled towers (Idefics3) attend within each tile: one window per tile, already in output order.
                windowSpans = b.Input(VisionParameters.WindowSpansInput, InputRole.RowSpans, DataType.I32, new Shape(N, 2));
            }

            if (p.VitMergerLayer >= 0)
            {
                // MiniCPM-V 4.6: the ViT merger's 2×2 windows over the patches and the views over the merged rows.
                vitSpans = b.Input(VisionParameters.VitMergerSpansInput, InputRole.Other, DataType.I32, new Shape(N, 2));
                mergedSpans = b.Input(VisionParameters.MergedSpansInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(VisionParameters.VitMergedSymbol), 2));
            }

            if (p.ConvLayers.Length > 0)
            {
                convNeighbors = b.Input(VisionParameters.ConvNeighborsInput, InputRole.Other, DataType.I32, new Shape(N, (long)p.ConvKernelSize * p.ConvKernelSize));
            }

            if (p.WindowSize > 0)
            {
                windowOrder = b.Input(VisionParameters.WindowOrderInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(VisionParameters.MergedSymbol)));
            }

            if (p.ResamplerQueries > 0)
            {
                // MiniCPM-V's perceiver resampler: per output row, its learned query and its view's patches.
                var R = Dim.Sym(VisionParameters.OutputSymbol);
                resamplerQueries = b.Input(VisionParameters.ResamplerQueriesInput, InputRole.Other, DataType.I32, new Shape(R));
                resamplerSpans = b.Input(VisionParameters.ResamplerSpansInput, InputRole.Other, DataType.I32, new Shape(R, 2));
            }

            if (p.HasLayout)
            {
                layout = b.Input(VisionParameters.LayoutInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(VisionParameters.OutputSymbol)));
            }

            if (b.HasWeight("vision.patch_input_norm.weight"))
            {
                // Gemma 4 unified (gemma4uv): a norm of the flattened pixel patches before the patch embedding.
                patches = Norm(b, p, patches, "vision.patch_input_norm");
            }

            x = Linear(b, patches, "vision.patch_embed.weight", "vision.patch_embed.bias", "patch_embed");
            if (b.HasWeight("vision.patch_norm.weight"))
            {
                x = Norm(b, p, x, "vision.patch_norm");
            }
        }

        if (p.PositionEmbeddingCount > 0)
        {
            using var _ = b.Group("position_embedding");
            var table = b.Weight("vision.position_embedding.weight");
            Value? sum = null;
            if (embIndex is null)
            {
                // Dense resampling weights [N, count]: the product with the table [count, hidden] (MatMul takes it as [hidden, count]).
                sum = b.MatMul(embWeight, b.Contiguous(b.Permute(table, 1, 0)), "pos_embd_resampled");
            }

            for (int k = 0; embIndex is not null && k < p.PositionTaps; k++)
            {
                var idx = b.Reshape(b.Slice(embIndex, 1, k, 1), 0);
                var term = b.Mul(b.Gather(table, idx), b.Slice(embWeight, 1, k, 1));
                sum = sum is null ? term : b.Add(sum, term);
            }
            x = b.Add(x, sum!, "inp_pos_embd");
        }

        if (p.ClassToken)
        {
            var classRow = b.Add(Row(b, "vision.class_embedding"), Row(b, "vision.class_position_embedding"), "class_row");
            x = b.Concat(0, x, classRow);
            if (trunkOrder is not null)
            {
                // Per view: its class row, then its patches.
                x = b.Gather(x, trunkOrder, "trunk_rows");
            }
        }

        if (b.HasWeight("vision.pre_norm.weight"))
        {
            // Inkling 2, Llama 4: a norm of every trunk input row (patches with their position embedding, the class row).
            x = Norm(b, p, x, "vision.pre_norm");
        }

        Value? cos = null;
        Value? sinSigned = null;
        if (p.RopeBase > 0)
        {
            (cos, sinSigned) = RotaryTables(b, p, positions, trunkOrder);
        }

        var deepstack = new List<Value>();
        for (int il = 0; il < p.LayerCount; il++)
        {
            using var _ = b.Group($"vision.layers.{il}");
            bool windowed = windowSpans is not null && Array.IndexOf(p.FullAttentionLayers, il) < 0;
            x = Array.IndexOf(p.ConvLayers, il) >= 0
                ? ConvLayer(b, p, x, il, convNeighbors!)
                : EncoderLayer(b, p, x, il, cos, sinSigned, windowed ? windowSpans : null, p.KvHeadCount);
            if (il == p.VitMergerLayer)
            {
                x = VitMerger(b, p, x, vitSpans!);
                windowSpans = mergedSpans;
            }
            if (Array.IndexOf(p.DeepstackLayers, il) >= 0)
            {
                string d = $"vision.deepstack.{il}.";
                var merged = Norm(b, p, Merge(b, x, p), d + "norm");
                var dsUp = Linear(b, merged, d + "up.weight", d + "up.bias");
                deepstack.Add(Linear(b, Activation(b, dsUp, p.MergerActivation), d + "down.weight", d + "down.bias", $"{d}out"));
            }
        }

        if (patchRows is not null)
        {
            x = b.Gather(x, patchRows, "patch_rows");
        }

        if (b.HasWeight("vision.post_norm.weight"))
        {
            x = Norm(b, p, x, "vision.post_norm");
        }

        if (resamplerQueries is not null)
        {
            using var _ = b.Group("vision.resampler");
            b.Output(VisionParameters.EmbeddingsOutput, Resampler(b, p, x, positions, resamplerQueries, resamplerSpans!));
            return b.Build();
        }

        if (p.MergerPool)
        {
            using var _ = b.Group("merger");
            b.Output(VisionParameters.EmbeddingsOutput, PooledOutput(b, p, x));
            return b.Build();
        }

        using (b.Group("merger"))
        {
            var h = Merge(b, b.HasWeight("vision.merger.norm.weight") ? MergerNorm(b, p, x, "vision.merger.norm") : x, p);
            if (b.HasWeight("vision.merger.merged_norm.weight"))
            {
                // LFM2-VL: a LayerNorm of the merged rows (pixel unshuffle) before the MLP.
                h = MergerNorm(b, p, h, "vision.merger.merged_norm");
            }

            if (!b.HasWeight("vision.merger.up.weight"))
            {
                // Idefics3: the merged rows (pixel shuffle) projected by one linear map.
                b.Output(VisionParameters.EmbeddingsOutput, Linear(b, h, "vision.merger.out.weight", "vision.merger.out.bias", "merger_out"));
                return b.Build();
            }

            if (b.HasWeight("vision.merger.downsample.weight"))
            {
                // A stride-m convolution over each m×m window (GLM-4V), i.e. a linear map of the merged row.
                h = Linear(b, h, "vision.merger.downsample.weight", "vision.merger.downsample.bias");
            }

            if (b.HasWeight("vision.merger.proj.weight"))
            {
                // GLM-4V: linear → LayerNorm → exact GELU before the MLP.
                var proj = Linear(b, h, "vision.merger.proj.weight", "vision.merger.proj.bias");
                var normed = b.Emit1("LayerNorm", [proj, b.Weight("vision.merger.proj_norm.weight"), b.Weight("vision.merger.proj_norm.bias")],
                    Attributes.From(("eps", p.MergerNormEps ?? p.NormEps)));
                h = b.Unary("Gelu", normed);
            }

            var up = Linear(b, h, "vision.merger.up.weight", "vision.merger.up.bias");
            var act = b.HasWeight("vision.merger.gate.weight")
                ? b.Mul(Activation(b, Linear(b, h, "vision.merger.gate.weight", "vision.merger.gate.bias"), p.MergerActivation), up)
                : Activation(b, up, p.MergerActivation);
            bool outputStage = layout is not null || b.HasWeight("vision.merger.out.weight") || b.HasWeight("vision.merger.out_norm.weight");
            var down = Linear(b, act, "vision.merger.down.weight", "vision.merger.down.bias", outputStage ? "merger_down" : VisionParameters.EmbeddingsOutput);
            if (p.MergerDownActivation)
            {
                // Llama 4's adapter: the activation after both of its layers.
                down = Activation(b, down, p.MergerActivation);
            }

            var rows = deepstack.Count == 0 ? down : b.Concat(1, [down, .. deepstack]);
            // Windowed towers run window by window; the output goes back to merge-window raster order.
            rows = windowOrder is null ? rows : b.Gather(rows, windowOrder);
            b.Output(VisionParameters.EmbeddingsOutput, outputStage ? OutputStage(b, p, rows, layout) : rows);
        }
        return b.Build();
    }

    /// <summary>
    /// Gemma 4's output: the m×m patches of every merge unit averaged and scaled by √hidden, standardized (<c>vision.std_bias</c>, <c>vision.std_scale</c>),
    /// RMS-normed without weight and projected (<c>vision.merger.out.weight</c>, no bias). Gemma 3's: the plain average, RMS-normed with
    /// <c>vision.merger.pool_norm.weight</c> and projected. Gemma 4 unified's (merge size 1, plain mean): every patch row RMS-normed without weight and projected.
    /// </summary>
    private static Value PooledOutput(GraphBuilder b, VisionParameters p, Value x)
    {
        int H = p.HiddenSize;
        var units = Merge(b, x, p);
        Value sum = b.Slice(units, 1, 0, H);
        for (int k = 1; k < p.MergeUnit; k++)
        {
            sum = b.Add(sum, b.Slice(units, 1, (long)k * H, H));
        }

        float scale = p.PoolScale == VisionParameters.MeanPoolScale ? 1f / p.MergeUnit : MathF.Sqrt(H) / p.MergeUnit;
        // One patch per unit and the plain mean (Gemma 4 unified, merge size 1): the rows as they are.
        var pooled = scale == 1f ? sum : b.Scale(sum, scale, 0f, "pooled");
        if (p.Standardize)
        {
            pooled = b.Mul(b.Sub(pooled, b.Weight("vision.std_bias")), b.Weight("vision.std_scale"), "standardized");
        }

        var normed = b.RmsNorm(pooled, b.HasWeight("vision.merger.pool_norm.weight") ? b.Weight("vision.merger.pool_norm.weight") : null, p.MergerNormEps ?? p.NormEps);
        return Linear(b, normed, "vision.merger.out.weight", "vision.merger.out.bias", "merger_out");
    }

    /// <summary>
    /// The output stage after the merger MLP: the table [merged rows | class row | separator] is projected (<c>vision.merger.out</c>), the begin / end rows are
    /// appended, the layout picks the output rows from it and <c>vision.merger.out_norm</c> norms them. Every step is row-wise, so the rows are
    /// composed last.
    /// </summary>
    private static Value OutputStage(GraphBuilder b, VisionParameters p, Value merged, Value? layout)
    {
        var table = merged;
        if (p.RowSeparator)
        {
            table = b.Concat(0, table, Row(b, "vision.merger.row_separator"));
        }

        if (b.HasWeight("vision.merger.out.weight"))
        {
            table = Linear(b, table, "vision.merger.out.weight", "vision.merger.out.bias", "merger_out");
        }

        if (p.ImageBoundary)
        {
            table = b.Concat(0, table, Row(b, "vision.merger.begin"), Row(b, "vision.merger.end"));
        }

        var rows = layout is null ? table : b.Gather(table, layout);
        return b.HasWeight("vision.merger.out_norm.weight") ? MergerNorm(b, p, rows, "vision.merger.out_norm") : rows;
    }

    // A learned vector [width] as one row [1, width].
    private static Value Row(GraphBuilder b, string name)
    {
        var w = b.Weight(name);
        return b.Reshape(w, 1, w.Shape[0].Fixed);
    }

    private static Value MergerNorm(GraphBuilder b, VisionParameters p, Value x, string name)
        => Norm(b, p with { NormType = p.MergerNormType ?? p.NormType }, x, name, p.MergerNormEps);

    /// <summary>
    /// One transformer block of the tower (<c>vision.layers.{il}.*</c>), pre-norm or post-norm (<see cref="VisionParameters.NormPlacement"/>): bidirectional
    /// multi-head attention (fused or separate QKV, optional rotary tables, optionally restricted by <paramref name="mask"/>: i32 window spans or an f32
    /// additive mask, see the Attention op) and a plain or gated MLP. Post-norm blocks (EVA2-CLIP) norm the attention and MLP outputs before their
    /// residuals: x + norm(attn(x)), x + norm(mlp(x)). With <paramref name="kvHeads"/> (separate projections, pre-norm only) keys and values have
    /// fewer heads, each shared by a group of query heads.
    /// </summary>
    internal static Value EncoderLayer(GraphBuilder b, VisionParameters p, Value x, int il, Value? cos, Value? sinSigned, Value? mask, int kvHeads = 0)
    {
        int heads = p.HeadCount;
        int D = p.HeadDim;
        int H = p.AttentionWidth;   // width of q / k / v (the hidden size unless head_dim says otherwise, Kimi K3.1)
        Value? windowSpans = mask;
        string w = $"vision.layers.{il}.";
        // Row count: the symbolic patch count (kept by 0) or, in static graphs, the fixed one.
        long n = x.Shape[0].IsSymbolic ? 0 : x.Shape[0].Fixed;
        bool postNorm = p.NormPlacement == "post";
        bool sandwich = p.NormPlacement == "sandwich";
        float scale = p.AttentionScale != 0f ? p.AttentionScale : 1f / MathF.Sqrt(D);
        var h = postNorm ? x : Norm(b, p, x, w + "input_norm");
        Value qk;
        Value v;
        if (kvHeads > 0 && kvHeads != heads)
        {
            var gq = b.Reshape(Linear(b, h, w + "attention.q.weight", w + "attention.q.bias"), n, heads, D);
            var gk = b.Reshape(Linear(b, h, w + "attention.k.weight", w + "attention.k.bias"), n, kvHeads, D);
            var gv = b.Reshape(Linear(b, h, w + "attention.v.weight", w + "attention.v.bias"), n, kvHeads, D);
            if (p.QkNorm)
            {
                // Per-head RMS norms of the queries and keys (LFM3-VL), before the rotation.
                gq = b.RmsNorm(gq, b.Weight(w + "attention.q_norm.weight"), p.NormEps);
                gk = b.RmsNorm(gk, b.Weight(w + "attention.k_norm.weight"), p.NormEps);
            }

            if (cos is not null)
            {
                gq = Rotate(b, gq, cos, sinSigned!, D, p.RopeLayout);
                gk = Rotate(b, gk, cos, sinSigned!, D, p.RopeLayout);
            }

            var ga = b.Emit1("Attention", mask is not null ? [gq, gk, gv, mask] : [gq, gk, gv], Attributes.From(("scale", scale), ("causal", false)), $"{w}attn");
            var go = LayerScale(b, Linear(b, b.Reshape(ga, n, (long)heads * D), w + "attention.o.weight", w + "attention.o.bias"), w + "attention.layer_scale");
            return Mlp(b, p, b.Add(x, go, $"{w}attn_residual"), w);
        }

        // Query / key norms over the whole row ([hidden] weights, InternViT-6B) apply before the split into heads, per-head ones (Gemma 4) after.
        bool rowQkNorm = p.QkNorm && b.Weight(w + "attention.q_norm.weight").Shape[0].Fixed == H && H != D;
        if (b.HasWeight(w + "attention.qkv.weight"))
        {
            var qkv = Linear(b, h, w + "attention.qkv.weight", w + "attention.qkv.bias");          // [N, 3H]: q | k | v
            var qkRows = b.Slice(qkv, 1, 0, 2L * H);
            if (rowQkNorm)
            {
                qkRows = b.Concat(1, b.RmsNorm(b.Slice(qkRows, 1, 0, H), b.Weight(w + "attention.q_norm.weight"), p.NormEps),
                    b.RmsNorm(b.Slice(qkRows, 1, H, H), b.Weight(w + "attention.k_norm.weight"), p.NormEps));
            }

            qk = b.Reshape(qkRows, n, 2 * heads, D);                                             // [N, 2·heads, D]
            v = b.Reshape(b.Slice(qkv, 1, 2L * H, H), n, heads, D);
        }
        else
        {
            var q1 = Linear(b, h, w + "attention.q.weight", w + "attention.q.bias");
            var k1 = Linear(b, h, w + "attention.k.weight", w + "attention.k.bias");
            if (rowQkNorm)
            {
                q1 = b.RmsNorm(q1, b.Weight(w + "attention.q_norm.weight"), p.NormEps);
                k1 = b.RmsNorm(k1, b.Weight(w + "attention.k_norm.weight"), p.NormEps);
            }

            qk = b.Concat(1, b.Reshape(q1, n, heads, D), b.Reshape(k1, n, heads, D));
            v = b.Reshape(Linear(b, h, w + "attention.v.weight", w + "attention.v.bias"), n, heads, D);
        }

        if (p.QkNorm && !rowQkNorm)
        {
            // Per-head RMS norms of the queries and keys (Gemma 4), before the rotation.
            qk = b.Concat(1, b.RmsNorm(b.Slice(qk, 1, 0, heads), b.Weight(w + "attention.q_norm.weight"), p.NormEps),
                b.RmsNorm(b.Slice(qk, 1, heads, heads), b.Weight(w + "attention.k_norm.weight"), p.NormEps));
        }

        if (p.ValueNorm)
        {
            v = b.RmsNorm(v, null, p.NormEps);
        }

        if (cos is not null)
        {
            qk = Rotate(b, qk, cos, sinSigned!, D, p.RopeLayout);
        }

        var q = b.Slice(qk, 1, 0, heads);
        var k = b.Slice(qk, 1, heads, heads);
        var attn = b.Emit1("Attention", windowSpans is not null ? [q, k, v, windowSpans] : [q, k, v], Attributes.From(("scale", scale), ("causal", false)), $"{w}attn");
        var o = LayerScale(b, Linear(b, b.Reshape(attn, n, H), w + "attention.o.weight", w + "attention.o.bias"), w + "attention.layer_scale");
        if (sandwich)
        {
            o = Norm(b, p, o, w + "attention.post_norm");
        }

        x = b.Add(x, postNorm ? Norm(b, p, o, w + "input_norm") : o, $"{w}attn_residual");
        return Mlp(b, p, x, w);
    }

    /// <summary>
    /// A gated depthwise-convolution block (LFM3-VL, <c>vision.layers.{il}.*</c>): the normed row (<c>input_norm</c>) projected by <c>conv.in_proj</c> to
    /// [a | b | c]; the gated a·c convolved over the patch grid with the depthwise kernel <c>conv.spatial</c> [k², hidden] (tap t of patch i reads row
    /// <paramref name="neighbors"/>[i, t] of [gated | zero row]), times b, through <c>conv.out_proj</c>; residual, then the MLP.
    /// </summary>
    private static Value ConvLayer(GraphBuilder b, VisionParameters p, Value x, int il, Value neighbors)
    {
        int H = p.HiddenSize;
        string w = $"vision.layers.{il}.";
        var h = Norm(b, p, x, w + "input_norm");
        var proj = Linear(b, h, w + "conv.in_proj.weight", w + "conv.in_proj.bias");                 // [N, 3H]: a | b | c
        var gated = b.Mul(b.Slice(proj, 1, 0, H), b.Slice(proj, 1, 2L * H, H), $"{w}conv_gated");
        Value conv = gated;
        if (b.HasWeight(w + "conv.spatial.weight"))
        {
            var kernel = b.Weight(w + "conv.spatial.weight");
            var padded = b.Concat(0, gated, b.Constant($"{w}conv_zero", DataType.F32, new Shape(1, H), new byte[H * sizeof(float)]));
            Value? sum = null;
            int taps = p.ConvKernelSize * p.ConvKernelSize;
            for (int t = 0; t < taps; t++)
            {
                var idx = b.Reshape(b.Slice(neighbors, 1, t, 1), 0);
                var term = b.Mul(b.Gather(padded, idx), b.Slice(kernel, 0, t, 1));
                sum = sum is null ? term : b.Add(sum, term);
            }

            conv = sum!;
        }

        var o = Linear(b, b.Mul(b.Slice(proj, 1, H, H), conv), w + "conv.out_proj.weight", w + "conv.out_proj.bias");
        return Mlp(b, p, b.Add(x, o, $"{w}conv_residual"), w);
    }

    private static Value Mlp(GraphBuilder b, VisionParameters p, Value x, string w)
    {
        bool postNorm = p.NormPlacement == "post";
        var h = postNorm ? x : Norm(b, p, x, w + "post_attention_norm");
        var up = Linear(b, h, w + "mlp.up.weight", w + "mlp.up.bias");
        var act = b.HasWeight(w + "mlp.gate.weight")
            ? b.Mul(Activation(b, Linear(b, h, w + "mlp.gate.weight", w + "mlp.gate.bias"), p.Activation), up)
            : Activation(b, up, p.Activation);
        var down = Linear(b, act, w + "mlp.down.weight", w + "mlp.down.bias");
        if (p.NormPlacement == "sandwich")
        {
            down = Norm(b, p, down, w + "mlp.post_norm");
        }

        down = LayerScale(b, down, w + "mlp.layer_scale");

        return b.Add(x, postNorm ? Norm(b, p, down, w + "post_attention_norm") : down, $"{w}l_out");
    }

    /// <summary>
    /// MiniCPM-V 4.6's ViT merger (<c>vision.vit_merger.*</c>): attention within every 2×2 window of patches (<paramref name="spans"/>; LayerNorm
    /// <c>input_norm</c>, no rotary embedding) plus the residual, then each window (4 consecutive rows) merged into one row: the mean of its rows plus
    /// the MLP <c>down</c>(GELU-tanh(<c>up</c>(LayerNorm <c>merged_norm</c> of the concatenated rows))). [N, hidden] → [P, hidden], P = N / 4.
    /// </summary>
    private static Value VitMerger(GraphBuilder b, VisionParameters p, Value x, Value spans)
    {
        using var _ = b.Group("vision.vit_merger");
        const string w = "vision.vit_merger.";
        int H = p.HiddenSize;
        var h = Norm(b, p, x, w + "input_norm");
        var q = b.Reshape(Linear(b, h, w + "attention.q.weight", w + "attention.q.bias"), 0, p.HeadCount, p.HeadDim);
        var k = b.Reshape(Linear(b, h, w + "attention.k.weight", w + "attention.k.bias"), 0, p.HeadCount, p.HeadDim);
        var v = b.Reshape(Linear(b, h, w + "attention.v.weight", w + "attention.v.bias"), 0, p.HeadCount, p.HeadDim);
        var attn = b.Emit1("Attention", [q, k, v, spans], Attributes.From(("scale", 1f / MathF.Sqrt(p.HeadDim)), ("causal", false)), $"{w}attn");
        x = b.Add(x, Linear(b, b.Reshape(attn, 0, H), w + "attention.o.weight", w + "attention.o.bias"), $"{w}attn_residual");
        var windows = b.Emit1("Reshape", [x], Attributes.From(("shape", new long[] { 0, 4L * H }), ("outer_symbol", VisionParameters.VitMergedSymbol)));
        Value sum = b.Slice(windows, 1, 0, H);
        for (int i = 1; i < 4; i++)
        {
            sum = b.Add(sum, b.Slice(windows, 1, (long)i * H, H));
        }

        var up = Linear(b, Norm(b, p, windows, w + "merged_norm"), w + "up.weight", w + "up.bias");
        var down = Linear(b, Activation(b, up, "gelu_tanh"), w + "down.weight", w + "down.bias");
        return b.Add(down, b.Scale(sum, 0.25f, 0f), $"{w}out");
    }

    /// <summary>
    /// MiniCPM-V's perceiver resampler (<c>vision.resampler.*</c>, see <see cref="VisionParameters"/>): one cross-attention of the learned queries over each
    /// view's trunk rows. Values are LayerNorm <c>kv_norm</c>(<c>kv_proj</c>(x)), keys the values plus the 2-D sincos embedding of the patch's (row, col)
    /// in its view ([sin(col·ω), cos(col·ω), sin(row·ω), cos(row·ω)], ω_i = 10000^(−i / (W/4))); queries are LayerNorm <c>q_norm</c>(<c>query</c>), one per
    /// output row (<paramref name="queries"/>), each attending to its view's patches (<paramref name="spans"/>); then <c>attention.o</c>, LayerNorm
    /// <c>post_norm</c> and <c>proj</c>. [N, hidden] → [R, W].
    /// </summary>
    private static Value Resampler(GraphBuilder b, VisionParameters p, Value x, Value positions, Value queries, Value spans)
    {
        const string w = "vision.resampler.";
        int width = p.OutHiddenSize;
        int heads = p.ResamplerHeads > 0 ? p.ResamplerHeads : width / 128;
        int hd = width / heads;
        int f = width / 4;
        var omega = new float[f];
        for (int i = 0; i < f; i++)
        {
            // numpy's float32 omega: 1 / 10000 ** (i / f).
            omega[i] = 1f / MathF.Pow(10000f, (float)i / f);
        }

        var values = Norm(b, p, Linear(b, x, w + "kv_proj.weight"), w + "kv_norm");
        var pos = b.Emit1("Cast", [positions], Attributes.From(("type", DataType.F32.Name)));
        var cw = b.Constant("resampler_omega", DataType.F32, new Shape(1, f), Bytes(omega));
        var col = b.Mul(b.Slice(pos, 1, 1, 1), cw);
        var row = b.Mul(b.Slice(pos, 1, 0, 1), cw);
        var sincos = b.Concat(1, b.Unary("Sin", col), b.Unary("Cos", col), b.Unary("Sin", row), b.Unary("Cos", row));
        var keys = b.Add(values, sincos, "resampler_keys");
        var query = Norm(b, p, b.Weight(w + "query"), w + "q_norm");
        var q = b.Reshape(b.Gather(Linear(b, query, w + "attention.q.weight", w + "attention.q.bias"), queries, "resampler_queries"), 0, heads, hd);
        var k = b.Reshape(Linear(b, keys, w + "attention.k.weight", w + "attention.k.bias"), 0, heads, hd);
        var v = b.Reshape(Linear(b, values, w + "attention.v.weight", w + "attention.v.bias"), 0, heads, hd);
        var attn = b.Emit1("Attention", [q, k, v, spans], Attributes.From(("scale", 1f / MathF.Sqrt(hd)), ("causal", false)), "resampler_attn");
        var o = Linear(b, b.Reshape(attn, 0, width), w + "attention.o.weight", w + "attention.o.bias");
        return Linear(b, Norm(b, p, o, w + "post_norm"), w + "proj.weight", null, "resampler_out");
    }

    /// <summary>
    /// A linear map (<see cref="GraphBuilder.Linear"/>) with the optional clamps of Gemma 4's clippable linears (#1335): when the model has
    /// <c>{stem}.input_min</c> / <c>.input_max</c> (stem = the weight name without <c>.weight</c>) the input is clamped to them before the
    /// product, with <c>.output_min</c> / <c>.output_max</c> the product (bias included) after it; a missing bound is unbounded (llama.cpp's
    /// gemma4v <c>build_mm</c>, ±FLT_MAX). Each bound is a one-element weight broadcast over the rows.
    /// </summary>
    private static Value Linear(GraphBuilder b, Value x, string weight, string? biasWeight = null, string? name = null)
    {
        string stem = weight.EndsWith(".weight", StringComparison.Ordinal) ? weight[..^".weight".Length] : weight;
        x = Clamp(b, x, b.TryWeight(stem + ".input_min"), b.TryWeight(stem + ".input_max"), null);
        var lo = b.TryWeight(stem + ".output_min");
        var hi = b.TryWeight(stem + ".output_max");
        bool clampOutput = lo is not null || hi is not null;
        var y = b.Linear(x, weight, biasWeight, clampOutput ? null : name);
        return clampOutput ? Clamp(b, y, lo, hi, name) : y;
    }

    private static Value Clamp(GraphBuilder b, Value x, Value? lo, Value? hi, string? name)
    {
        if (lo is not null)
        {
            x = b.Binary("Max", x, lo, hi is null ? name : null);
        }

        if (hi is not null)
        {
            x = b.Binary("Min", x, hi, name);
        }

        return x;
    }

    // A residual branch times its per-channel layer scale (InternViT's ls1 / ls2), when the tower has one.
    private static Value LayerScale(GraphBuilder b, Value x, string name) => b.HasWeight(name) ? b.Mul(x, b.Weight(name)) : x;

    // m×m neighbouring patches (consecutive in merge-window order) → one row of m²·hidden; after a ViT merger (which merged 2×2 already) the
    // remaining (m/2)² rows.
    private static Value Merge(GraphBuilder b, Value x, VisionParameters p)
    {
        int unit = p.VitMergerLayer >= 0 ? p.MergeUnit / 4 : p.MergeUnit;
        return unit == 1 ? x
            : b.Emit1("Reshape", [x], Attributes.From(("shape", new long[] { 0, (long)unit * p.HiddenSize }), ("outer_symbol", VisionParameters.MergedSymbol)));
    }

    internal static Value Norm(GraphBuilder b, VisionParameters p, Value x, string name, float? eps = null) => p.NormType == "rms"
        ? b.RmsNorm(x, b.Weight(name + ".weight"), eps ?? p.NormEps)
        : b.Emit1("LayerNorm", [x, b.Weight(name + ".weight"), b.Weight(name + ".bias")], Attributes.From(("eps", eps ?? p.NormEps)));

    internal static Value Activation(GraphBuilder b, Value x, string kind) => kind switch
    {
        "gelu_tanh" => b.Unary("GeluTanh", x),
        "gelu" => b.Unary("Gelu", x),
        "silu" => b.Silu(x),
        "quick_gelu" => b.Mul(x, b.Unary("Sigmoid", b.Scale(x, 1.702f))),
        _ => throw new NotSupportedException($"Vision activation '{kind}'."),
    };

    /// <summary>
    /// Axial 2-D rotary tables for positions (row, col): per axis head_dim/4 frequencies base^(-2j/(head_dim/2)); the angles
    /// [row·f | col·f] are repeated to span the head (rotation pairs (i, i + head_dim/2)). Returns cos and the sign-folded
    /// sin (negated on the first half) as [N, 1, D], so that rotate(x) = x·cos + swap_halves(x)·sinSigned. The interleaved layout (Pixtral)
    /// rotates adjacent pairs (2i, 2i + 1): pair i &lt; head_dim/4 by row·f_i, pair head_dim/4 + i by col·f_i·base^(-2/head_dim) (the odd
    /// frequencies of the head), each angle repeated for both elements of its pair and the sine negated on the even elements. The pairwise layout
    /// (Inkling 2) rotates adjacent pairs too, pair i &lt; head_dim/4 by col·f_i and pair head_dim/4 + i by row·f_i; the alternating one (Kimi-VL) pair 2j by
/// col·f_j and pair 2j + 1 by row·f_j. A tower with a class token in its
    /// trunk (<paramref name="trunkOrder"/>) puts the class row at position (0, 0) and the patches at (row + 1, col + 1), in trunk order.
    /// </summary>
    private static (Value Cos, Value SinSigned) RotaryTables(GraphBuilder b, VisionParameters p, Value positions, Value? trunkOrder)
    {
        int D = p.HeadDim;
        int F = D / 4;
        bool split = p.RopeLayout == VisionParameters.SplitRopeLayout;
        bool pairwise = p.RopeLayout == VisionParameters.PairwiseRopeLayout;
        bool alternating = p.RopeLayout == VisionParameters.AlternatingRopeLayout;
        bool interleaved = pairwise || alternating || p.RopeLayout == VisionParameters.InterleavedRopeLayout;
        var freqs = new float[F];
        var oddFreqs = new float[F];
        for (int j = 0; j < F; j++)
        {
            freqs[j] = (float)Math.Pow(p.RopeBase, -2.0 * j / (D / 2));
            oddFreqs[j] = (float)Math.Pow(p.RopeBase, -(4.0 * j + 2) / D);
        }

        var signs = new float[D];
        for (int i = 0; i < D; i++)
        {
            // Paired: the first half of the head takes the negated sine. Split: the first quarter of each half does. Interleaved: the even elements.
            signs[i] = (interleaved ? i % 2 == 0 : split ? i % (D / 2) < F : i < D / 2) ? -1f : 1f;
        }

        var cf = b.Constant("rope_freqs", DataType.F32, new Shape(1, F), Bytes(freqs));
        var cs = b.Constant("rope_signs", DataType.F32, new Shape(1, 1, D), Bytes(signs));

        var pos = b.Emit1("Cast", [positions], Attributes.From(("type", DataType.F32.Name)));
        if (p.ClassToken && trunkOrder is not null)
        {
            // [patches (1-based) | class row at the origin] in trunk order.
            pos = b.Gather(b.Concat(0, b.Scale(pos, 1f, 1f), b.Constant("rope_class_position", DataType.F32, new Shape(1, 2), new byte[2 * sizeof(float)])), trunkOrder,
                "trunk_positions");
        }

        var row = b.Mul(b.Slice(pos, 1, 0, 1), cf);
        Value angle;
        if (alternating)
        {
            // Adjacent pairs alternating column, row (pair 2j by col·f_j, pair 2j + 1 by row·f_j): [col_0, row_0, col_1, row_1, ...].
            var col = b.Mul(b.Slice(pos, 1, 1, 1), cf);
            var pairs = b.Reshape(b.Concat(2, b.Reshape(col, 0, F, 1), b.Reshape(row, 0, F, 1)), 0, 2 * F, 1);
            angle = b.Reshape(b.Concat(2, pairs, pairs), 0, 1, D);
        }
        else if (pairwise)
        {
            // Adjacent pairs, the columns on the first half, the rows on the second, the same frequencies.
            var col = b.Mul(b.Slice(pos, 1, 1, 1), cf);
            var pairs = b.Reshape(b.Concat(1, col, row), 0, 2 * F, 1);
            angle = b.Reshape(b.Concat(2, pairs, pairs), 0, 1, D);
        }
        else if (interleaved)
        {
            var col = b.Mul(b.Slice(pos, 1, 1, 1), b.Constant("rope_freqs_odd", DataType.F32, new Shape(1, F), Bytes(oddFreqs)));
            var pairs = b.Reshape(b.Concat(1, row, col), 0, 2 * F, 1);
            angle = b.Reshape(b.Concat(2, pairs, pairs), 0, 1, D);
        }
        else
        {
            var col = b.Mul(b.Slice(pos, 1, 1, 1), cf);
            // Paired: [row | col | row | col]. Split (Gemma 4, x = column first): [col | col | row | row].
            Value half = split ? b.Concat(1, col, col) : b.Concat(1, row, col);
            angle = b.Reshape(split ? b.Concat(1, half, b.Concat(1, row, row)) : b.Concat(1, half, half), 0, 1, D);
        }

        var cos = b.Unary("Cos", angle, "rope_cos");
        var sin = b.Mul(b.Unary("Sin", angle), cs, "rope_sin");
        return (cos, sin);
    }

    private static Value Rotate(GraphBuilder b, Value x, Value cos, Value sinSigned, int D, string layout = VisionParameters.PairedRopeLayout)
    {
        int q = D / 4;
        Value swapped;
        if (layout is VisionParameters.InterleavedRopeLayout or VisionParameters.PairwiseRopeLayout or VisionParameters.AlternatingRopeLayout)
        {
            // Adjacent pairs (2i, 2i + 1) swapped: x viewed as [N, heads·D/2, 2].
            long heads = x.Shape[1].Fixed;
            var pairs = b.Reshape(x, 0, heads * (D / 2), 2);
            swapped = b.Reshape(b.Concat(2, b.Slice(pairs, 2, 1, 1), b.Slice(pairs, 2, 0, 1)), 0, heads, D);
        }
        else if (layout == VisionParameters.SplitRopeLayout)
        {
            swapped = b.Concat(2, b.Slice(x, 2, q, q), b.Slice(x, 2, 0, q), b.Slice(x, 2, 3L * q, q), b.Slice(x, 2, 2L * q, q));
        }
        else
        {
            swapped = b.Concat(2, b.Slice(x, 2, D / 2, D / 2), b.Slice(x, 2, 0, D / 2));
        }

        return b.Add(b.Mul(x, cos), b.Mul(swapped, sinSigned));
    }

    private static byte[] Bytes(float[] v)
    {
        var r = new byte[v.Length * 4];
        Buffer.BlockCopy(v, 0, r, 0, r.Length);
        return r;
    }
}
