using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.ThreeD;

namespace Sharplight.Architectures;

/// <summary>
/// VGGT's tracking head (<c>track_head.*</c>, the authors' <c>TrackHead</c>): a DPT feature extractor (features 128, no position embeddings, output at half
/// the image size) whose maps the tracker normalizes (<c>fmap_norm</c>), and the tracker's update transformer (<c>EfficientUpdateFormer</c>: input norm and
/// projection to 384, 64 virtual tracks, six rounds of a time block over each track's views and a space round over the points of each view: virtual ← points
/// cross attention, virtual self attention, points ← virtual cross attention; output norm and a 130-wide flow head) with the correlation MLP before it and the
/// feature update / visibility / confidence predictors after it. The iterations, the correlation pyramid and the embeddings run on the host
/// (<c>MultiViewTracking</c>); <see cref="ReconstructionGraphs.TrackUpdate"/> is one iteration's network part.
/// </summary>
/// <remarks>
/// <c>nn.MultiheadAttention</c>'s packed <c>in_proj_weight</c> / <c>in_proj_bias</c> are imported split into <c>q_proj</c>, <c>k_proj</c> and <c>v_proj</c>
/// weights; <c>track_head.tracker.query_ref_token</c> as [2, 388], <c>track_head.tracker.updateformer.virual_tracks</c> (sic) as [64, 384].
/// </remarks>
internal sealed partial class VggtAdapter
{
    /// <summary>The most query points one tracking request may have.</summary>
    public const int MaxTrackQueries = 4096;

    private const string TrackPrefix = "track_head.";
    private const string Tracker = "track_head.tracker.";
    private const int TrackIterations = 4;
    private const int TrackStride = 2;
    private const int TrackChannels = 128;
    private const int TrackLevels = 7;
    private const int TrackRadius = 4;
    private const int TrackHidden = 384;
    private const int TrackHeads = 8;
    private const int TrackDepth = 6;
    private const int VirtualTracks = 64;

    private static bool HasTrackHead(ModelSource src)
        => src.Weight(Tracker + "updateformer.flow_head.weight") is not null && src.Weight(TrackPrefix + "feature_extractor.norm.weight") is not null;

    // The track head's DPT feature maps after the tracker's layer norm: [views, (H/2)·(W/2), 128], channels last.
    private static Value TrackFeatures(GraphBuilder b, Value[] features, Dims d, int height, int width)
    {
        var maps = DptHead(b, TrackPrefix + "feature_extractor", features, d, height, width, positions: false, featureOnly: true);
        long pixels = (long)(height / 2) * (width / 2);
        var channelsLast = b.Contiguous(b.Permute(b.Reshape(maps, d.Views, TrackChannels, pixels), 0, 2, 1));
        return b.LayerNormModule(channelsLast, Tracker + "fmap_norm", 1e-5f);
    }

    // One refinement step: rows are point-major (point · views + view).
    private static ComputeGraph BuildTrackUpdate(ModelSource src, int views, int queries)
    {
        int rows = queries * views;
        int corrWidth = TrackLevels * (2 * TrackRadius + 1) * (2 * TrackRadius + 1);
        int flowWidth = TrackChannels + 4;
        int inputWidth = (3 * TrackChannels) + 4;
        var b = new GraphBuilder(ReconstructionGraphs.TrackUpdate, src.Weight);
        var corr = b.Input(ReconstructionGraphs.TrackCorrelationsInput, InputRole.Media, DataType.F32, new Shape(rows, corrWidth));
        var flows = b.Input(ReconstructionGraphs.TrackFlowsInput, InputRole.Media, DataType.F32, new Shape(rows, flowWidth));
        var state = b.Input(ReconstructionGraphs.TrackStateInput, InputRole.Media, DataType.F32, new Shape(rows, TrackChannels));
        var positions = b.Input(ReconstructionGraphs.TrackPositionsInput, InputRole.Media, DataType.F32, new Shape(rows, inputWidth));

        var correlation = Mlp(b, corr, Tracker + "corr_mlp.");
        var x = b.Add(b.Concat(1, flows, correlation, state), positions);

        // The query reference token: the first of the pair on view 0, the second on the others.
        var token = b.Weight(Tracker + "query_ref_token");
        var reference = views == 1 ? b.Slice(token, 0, 0, 1) : b.Concat(0, [b.Slice(token, 0, 0, 1), .. Enumerable.Repeat(b.Slice(token, 0, 1, 1), views - 1)]);
        x = b.Reshape(b.Add(b.Reshape(x, queries, views, inputWidth), b.Reshape(reference, 1, views, inputWidth)), rows, inputWidth);

        Value flow;
        using (b.Group(Tracker + "updateformer"))
        {
            flow = UpdateFormer(b, x, queries, views);
        }

        var delta = b.Contiguous(b.Slice(flow, 1, 0, 2));
        var deltaFeatures = b.Contiguous(b.Slice(flow, 1, 2, TrackChannels));
        // GroupNorm with one group over [rows, C] is a layer norm over C.
        var update = b.Unary("Gelu", b.Linear(b.LayerNormModule(deltaFeatures, Tracker + "ffeat_norm", 1e-5f), Tracker + "ffeat_updater.0.weight",
            Tracker + "ffeat_updater.0.bias"));
        var next = b.Add(update, state);
        b.Output(ReconstructionGraphs.TrackDeltaOutput, delta);
        b.Output(ReconstructionGraphs.TrackStateOutput, next);
        b.Output(ReconstructionGraphs.TrackVisibilityOutput, b.Linear(next, Tracker + "vis_predictor.0.weight", Tracker + "vis_predictor.0.bias"));
        b.Output(ReconstructionGraphs.TrackConfidenceOutput, b.Linear(next, Tracker + "conf_predictor.0.weight", Tracker + "conf_predictor.0.bias"));
        return b.Build();
    }

    private static Value UpdateFormer(GraphBuilder b, Value x, int queries, int views)
    {
        const string p = Tracker + "updateformer.";
        int points = queries * views;
        int all = (queries + VirtualTracks) * views;
        var tokens = b.Linear(b.LayerNormModule(x, p + "input_norm", 1e-5f), p + "input_transform.weight", p + "input_transform.bias");
        var initial = tokens;

        // The virtual tracks, each repeated over the views: [64 · views, hidden] after the points' rows (track-major as the points).
        var virtualTracks = b.Reshape(b.Weight(p + "virual_tracks"), VirtualTracks, 1, TrackHidden);
        var repeated = views == 1 ? virtualTracks : b.Concat(1, [.. Enumerable.Repeat(virtualTracks, views)]);
        tokens = b.Concat(0, tokens, b.Reshape(repeated, (long)VirtualTracks * views, TrackHidden));
        for (int i = 0; i < TrackDepth; i++)
        {
            using (b.Group($"{p}time_blocks.{i}"))
            {
                tokens = AttentionBlock(b, tokens, $"{p}time_blocks.{i}.", all, views);
            }

            using (b.Group($"{p}space.{i}"))
            {
                // Track-major [tracks, views, hidden] → view-major [views, tracks, hidden].
                var space = b.Contiguous(b.Permute(b.Reshape(tokens, queries + VirtualTracks, views, TrackHidden), 1, 0, 2));
                var pointRows = b.Reshape(b.Contiguous(b.Slice(space, 1, 0, queries)), points, TrackHidden);
                var virtualRows = b.Reshape(b.Contiguous(b.Slice(space, 1, queries, VirtualTracks)), (long)VirtualTracks * views, TrackHidden);
                virtualRows = CrossAttentionBlock(b, virtualRows, pointRows, $"{p}space_virtual2point_blocks.{i}.", VirtualTracks, queries, views);
                virtualRows = AttentionBlock(b, virtualRows, $"{p}space_virtual_blocks.{i}.", VirtualTracks * views, VirtualTracks);
                pointRows = CrossAttentionBlock(b, pointRows, virtualRows, $"{p}space_point2virtual_blocks.{i}.", queries, VirtualTracks, views);
                space = b.Concat(1, b.Reshape(pointRows, views, queries, TrackHidden), b.Reshape(virtualRows, views, VirtualTracks, TrackHidden));
                tokens = b.Reshape(b.Contiguous(b.Permute(space, 1, 0, 2)), all, TrackHidden);
            }
        }

        var output = b.Add(b.Slice(tokens, 0, 0, points), initial);
        return b.Linear(b.LayerNormModule(output, p + "output_norm", 1e-5f), p + "flow_head.weight", p + "flow_head.bias");
    }

    // The tracker's self-attention block (co-tracker's AttnBlock): the residual starts from the normalized input. Sequences of `sequence` rows attend within.
    private static Value AttentionBlock(GraphBuilder b, Value x, string p, int rows, int sequence)
    {
        x = b.LayerNormModule(x, p + "norm1", 1e-5f);
        x = b.Add(x, MultiHead(b, x, x, p + "attn.", rows, rows, sequence, sequence));
        return b.Add(x, Mlp(b, b.LayerNormModule(x, p + "norm2", 1e-5f), p + "mlp."));
    }

    // CrossAttnBlock: normalized queries attend to the normalized context; `sequences` groups of `queryRows` query rows see their group's `keyRows` key rows.
    private static Value CrossAttentionBlock(GraphBuilder b, Value x, Value context, string p, int queryRows, int keyRows, int sequences)
    {
        x = b.LayerNormModule(x, p + "norm1", 1e-5f);
        context = b.LayerNormModule(context, p + "norm_context", 1e-5f);
        x = b.Add(x, MultiHead(b, x, context, p + "cross_attn.", queryRows * sequences, keyRows * sequences, queryRows, keyRows));
        return b.Add(x, Mlp(b, b.LayerNormModule(x, p + "norm2", 1e-5f), p + "mlp."));
    }

    // nn.MultiheadAttention (8 heads, batch first) with the packed projection split at import; query row blocks of `querySequence` rows see key row blocks of
    // `keySequence` rows.
    private static Value MultiHead(GraphBuilder b, Value x, Value context, string p, int queryRows, int keyRows, int querySequence, int keySequence)
    {
        int headDim = TrackHidden / TrackHeads;
        var v = b.Linear(context, p + "v_proj.weight", p + "v_proj.bias");
        Value attended;
        if (keySequence == 1)
        {
            // One key per sequence: the softmax is 1, so each query row takes its sequence's value row.
            attended = querySequence == 1
                ? v
                : b.Reshape(b.Concat(1, [.. Enumerable.Repeat(b.Reshape(v, keyRows, 1, TrackHidden), querySequence)]), queryRows, TrackHidden);
        }
        else
        {
            var q = b.Reshape(b.Linear(x, p + "q_proj.weight", p + "q_proj.bias"), queryRows, TrackHeads, headDim);
            var k = b.Reshape(b.Linear(context, p + "k_proj.weight", p + "k_proj.bias"), keyRows, TrackHeads, headDim);
            float scale = 1f / MathF.Sqrt(headDim);
            var attributes = querySequence < queryRows
                ? Attributes.From(("scale", scale), ("causal", false), ("sequence_rows", (long)querySequence), ("sequence_keys", (long)keySequence))
                : Attributes.From(("scale", scale), ("causal", false));
            attended = b.Reshape(b.Emit1("Attention", [q, k, b.Reshape(v, keyRows, TrackHeads, headDim)], attributes, $"{p}attention"), queryRows, TrackHidden);
        }

        return b.Linear(attended, p + "out_proj.weight", p + "out_proj.bias");
    }

    private static Value Mlp(GraphBuilder b, Value x, string p)
        => b.Linear(b.Unary("Gelu", b.Linear(x, p + "fc1.weight", p + "fc1.bias")), p + "fc2.weight", p + "fc2.bias");
}
