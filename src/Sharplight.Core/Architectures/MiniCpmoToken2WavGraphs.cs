using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The flow of MiniCPM-o 4.5's token2wav (Step-Audio2's <c>CausalMaskedDiffWithXvec</c>) as graphs of generic ops, run the way the reference streams:
/// a chunk of speech tokens after a cache (the keys and values the voice's prompt and the earlier chunks left in every attention layer, and the rows
/// the causal convolutions saw last). Each graph also outputs what the chunk adds to the cache (its keys | values, its last convolution rows), which
/// <see cref="MiniCpmoToken2Wav"/> appends and trims between chunks.
/// <list type="bullet">
/// <item><see cref="EncodeGraph"/>: <c>UpsampleConformerEncoderV2.forward_chunk</c> plus the projections: token embedding, linear + LayerNorm + √d, the
/// pre-lookahead convolutions (over the chunk's tokens and the next chunk's first three, whose rows <see cref="LookaheadMaskInput"/> zeroes for the last
/// chunk; the cached two rows in front of the second convolution), six conformer layers with Transformer-XL relative-position attention over
/// the cached prompt keys and the chunk's, a nearest ×2 upsampling with a five-tap convolution over the four cached upsampled rows, a second embedding
/// and four layers at the mel frame rate, the final LayerNorm and <c>encoder_proj</c>: <c>mu</c> [2T, 80]; and the speaker condition (the normalized
/// x-vector through <c>spk_embed_affine_layer</c>).</item>
/// <item><see cref="EstimateGraph"/>: one evaluation of the DiT estimator (<c>DiT.forward_chunk</c>): the sinusoidal time embedding and its MLP, the
/// input projection of [x, mu, speaker, cond], sixteen adaLN-zero blocks (attention with per-head q / k LayerNorms over the cached keys and the
/// chunk's, no positions; a causal convolution block whose two cached rows stand in front of each convolution; a tanh-GELU MLP) and the
/// modulated final layer: the velocity [F, 80].</item>
/// </list>
/// The conformer's relative attention keeps the generic <c>RelativeAttention</c> op (as many query rows as key rows): the chunk's queries come first,
/// padded by the cached keys as dummy queries, and the distance table is shifted by the prompt length, so query i (at position P + i) sees key j at
/// distance P + i − j; the dummy rows' outputs are dropped by gathering the first T rows.
/// </summary>
internal static class MiniCpmoToken2WavGraphs
{
    /// <summary>The encoder graph's name.</summary>
    public const string EncodeGraph = "t2w_encode";

    /// <summary>The name of the encoder graph over device-resident conformer caches (#1583).</summary>
    public const string StateEncodeGraph = "t2w_encode_states";

    /// <summary>0 … P − 1 [P]: the cached rows of a token-rate layer's state (encoder over states).</summary>
    public const string CacheRowsInput = "cache_rows";

    /// <summary>0 … 2P − 1 [2P]: the cached rows of a frame-rate layer's state (encoder over states).</summary>
    public const string UpCacheRowsInput = "up_cache_rows";

    /// <summary>The rows of [cache, chunk] a token-rate layer writes back [K], from <see cref="KeepToScalar"/> on (encoder over states).</summary>
    public const string KeepInput = "conformer_keep";

    /// <summary>The rows of [cache, chunk] a frame-rate layer writes back [KU], from <see cref="UpKeepToScalar"/> on (encoder over states).</summary>
    public const string UpKeepInput = "conformer_up_keep";

    /// <summary>Rows a token-rate layer writes back (symbol).</summary>
    public const string KeepSymbol = "K";

    /// <summary>Rows a frame-rate layer writes back (symbol).</summary>
    public const string UpKeepSymbol = "KU";

    /// <summary>The first row of a token-rate layer's state the kept rows go to.</summary>
    public const string KeepToScalar = "t2w_conformer_to";

    /// <summary>The first row of a frame-rate layer's state the kept rows go to.</summary>
    public const string UpKeepToScalar = "t2w_conformer_up_to";

    /// <summary>The estimator graph's name.</summary>
    public const string EstimateGraph = "t2w_estimate";

    /// <summary>The chunk's speech tokens followed by the pre-lookahead tokens (the next chunk's first ones; anything for the last chunk) [T + lookahead].</summary>
    public const string TokensInput = "tokens";

    /// <summary>The cached prompt tokens (symbol of the token-rate cache rows).</summary>
    public const string PromptSymbol = "P";

    /// <summary>The cached prompt frames of the estimator (symbol).</summary>
    public const string CacheSymbol = "C";

    /// <summary>The chunk's mel frames in the estimator (symbol).</summary>
    public const string FrameSymbol = "F";

    /// <summary>The row distances of the token-rate layers [2(P + T) − 1, 1]: P + (P + T) − 1 − r for row r.</summary>
    public const string DistancesInput = "distances";

    /// <summary>The row distances of the frame-rate layers [2(2P + 2T) − 1, 1].</summary>
    public const string UpDistancesInput = "up_distances";

    /// <summary>0 … T − 1 [T] (the chunk's rows of the embedded tokens and of the token-rate attention output).</summary>
    public const string RowsInput = "rows";

    /// <summary>0 … 2T − 1 [2T] (the chunk's rows of the frame-rate attention output).</summary>
    public const string UpRowsInput = "up_rows";

    /// <summary>1 for the chunk's rows and the pre-lookahead rows, 0 for the pre-lookahead rows of the last chunk (zero padding) [T + lookahead, 1].</summary>
    public const string LookaheadMaskInput = "lookahead_mask";

    /// <summary>T, T + 1 [2]: the rows of [cache, first convolution's output] that become the next pre-lookahead cache.</summary>
    public const string LookaheadTailInput = "lookahead_tail";

    /// <summary>2T … 2T + 3 [4]: the rows of [cache, upsampled rows] that become the next upsampling cache.</summary>
    public const string UpsampleTailInput = "upsample_tail";

    /// <summary>The next pre-lookahead cache [2, 512].</summary>
    public const string LookaheadCacheOutput = "lookahead_cache_out";

    /// <summary>The next upsampling cache [4, 512].</summary>
    public const string UpsampleCacheOutput = "upsample_cache_out";

    /// <summary>F, F + 1 [2]: the rows of [cache, convolution input] that become a block's next convolution cache.</summary>
    public const string ConvTailInput = "conv_tail";

    /// <summary>The cached last two rows of the pre-lookahead layer's first convolution (after its leaky ReLU) [2, 512].</summary>
    public const string LookaheadCacheInput = "lookahead_cache";

    /// <summary>The cached last four upsampled rows (before the up-layer convolution) [4, 512].</summary>
    public const string UpsampleCacheInput = "upsample_cache";

    /// <summary>The speaker x-vector [1, 192].</summary>
    public const string SpeakerInput = "speaker";

    /// <summary>The output mean [2T, 80].</summary>
    public const string MuOutput = "mu";

    /// <summary>The output speaker condition [1, 80].</summary>
    public const string SpeakerOutput = "speaker_condition";

    /// <summary>The current sample [F, 80].</summary>
    public const string SampleInput = "x";

    /// <summary>The encoder's mean [F, 80] (zero for the unconditional evaluation).</summary>
    public const string MeanInput = "mu";

    /// <summary>The speaker condition [1, 80] (zero for the unconditional evaluation).</summary>
    public const string ConditionSpeakerInput = "speaker";

    /// <summary>The mel condition [F, 80] (zero after a prompt).</summary>
    public const string CondInput = "cond";

    /// <summary>The flow time t [1, 1].</summary>
    public const string TimeInput = "t";

    /// <summary>The velocity output [F, 80].</summary>
    public const string VelocityOutput = "velocity";

    internal const int Hidden = 512;
    internal const int Heads = 8;
    internal const int HeadDim = 64;
    internal const int MelBins = 80;
    private const string Flow = "flow.";

    /// <summary>The cached keys | values of a conformer layer (token-rate layers first): [rows, heads, 2 · head dim] (the cache stores them heads first).</summary>
    /// <param name="layer">The layer, 0 … token layers + frame layers − 1.</param>
    public static string LayerCacheInput(int layer) => $"layer_kv.{layer}";

    /// <summary>The chunk's keys | values of a conformer layer [T or 2T, heads, 2 · head dim] (appended after the cached rows).</summary>
    /// <param name="layer">The layer.</param>
    public static string LayerCacheOutput(int layer) => $"layer_kv_out.{layer}";

    /// <summary>The chunk's keys | values of an estimator block [F, heads, 2 · head dim] (put in front of the cached rows, as the reference does).</summary>
    /// <param name="block">The block.</param>
    public static string BlockCacheOutput(int block) => $"block_kv_out.{block}";

    /// <summary>The next convolution rows of an estimator block [2, 2 · hidden].</summary>
    /// <param name="block">The block.</param>
    public static string BlockConvOutput(int block) => $"block_conv_out.{block}";

    /// <summary>The cached keys | values of an estimator block [C, heads, 2 · head dim].</summary>
    /// <param name="block">The block.</param>
    public static string BlockCacheInput(int block) => $"block_kv.{block}";

    /// <summary>The cached convolution rows of an estimator block [2, 2 · hidden] (first convolution's input | second's).</summary>
    /// <param name="block">The block.</param>
    public static string BlockConvInput(int block) => $"block_conv.{block}";

    /// <summary>
    /// Builds the encoder graph. With <paramref name="states"/> (#1583) the conformer caches are device states instead of inputs and outputs: a layer
    /// reads its P (2P) cached rows (<see cref="CacheRowsInput"/>), attends them and the chunk's rows as before, and writes the rows of [cache, chunk]
    /// that stay (<see cref="KeepInput"/>: the chunk's rows after the cache, or the trim's last rows behind the prompt's) back into its state.
    /// </summary>
    /// <param name="weights">Looks up the weights.</param>
    /// <param name="layers">Conformer layers at the token rate (6).</param>
    /// <param name="upLayers">Conformer layers at the frame rate (4).</param>
    /// <param name="lookahead">The pre-lookahead tokens (3).</param>
    /// <param name="states">The device caches, or <see langword="null"/> for caches as inputs.</param>
    public static ComputeGraph BuildEncoder(Func<string, WeightInfo?> weights, int layers, int upLayers, int lookahead, MiniCpmoToken2WavFlowStates? states = null)
    {
        var b = new GraphBuilder(states is null ? EncodeGraph : StateEncodeGraph, weights);
        var T = Dim.Sym(WellKnown.TokenSymbol);
        var P = Dim.Sym(PromptSymbol);
        var one = Dim.Of(1);
        var keys = P + T;
        var upKeys = keys + keys;
        var tokens = b.Input(TokensInput, InputRole.TokenIds, DataType.I32, new Shape(T + Dim.Of(lookahead)));
        var lookaheadMask = b.Input(LookaheadMaskInput, InputRole.Other, DataType.F32, new Shape(T + Dim.Of(lookahead), 1));
        var lookaheadTail = b.Input(LookaheadTailInput, InputRole.Other, DataType.I32, new Shape(2));
        var upsampleTail = b.Input(UpsampleTailInput, InputRole.Other, DataType.I32, new Shape(4));
        var distances = b.Input(DistancesInput, InputRole.Positions, DataType.I32, new Shape(keys + keys - one, 1));
        var upDistances = b.Input(UpDistancesInput, InputRole.Other, DataType.I32, new Shape(upKeys + upKeys - one, 1));
        var rows = b.Input(RowsInput, InputRole.Other, DataType.I32, new Shape(T));
        var upRows = b.Input(UpRowsInput, InputRole.Other, DataType.I32, new Shape(T + T));
        var lookaheadCache = b.Input(LookaheadCacheInput, InputRole.Other, DataType.F32, new Shape(2, Hidden));
        var upsampleCache = b.Input(UpsampleCacheInput, InputRole.Other, DataType.F32, new Shape(4, Hidden));
        var speaker = b.Input(SpeakerInput, InputRole.Other, DataType.F32, new Shape(1, 192));
        var caches = new LayerCache[layers + upLayers];
        if (states is null)
        {
            for (int i = 0; i < caches.Length; i++)
            {
                caches[i] = new LayerCache(b.Input(LayerCacheInput(i), InputRole.Other, DataType.F32, new Shape(i < layers ? P : P + P, Heads, 2 * HeadDim)), null, null, null);
            }
        }
        else
        {
            if (states.Layers.Length != caches.Length || states.TokenLayers != layers)
            {
                throw new ArgumentException($"The states hold {states.Layers.Length} conformer layers, the encoder has {layers} + {upLayers}.", nameof(states));
            }

            var cacheRows = b.Input(CacheRowsInput, InputRole.Other, DataType.I32, new Shape(P));
            var upCacheRows = b.Input(UpCacheRowsInput, InputRole.Other, DataType.I32, new Shape(P + P));
            var keep = b.Input(KeepInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(KeepSymbol)));
            var upKeep = b.Input(UpKeepInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(UpKeepSymbol)));
            for (int i = 0; i < caches.Length; i++)
            {
                var state = b.State(states.Layers[i]);
                caches[i] = i < layers
                    ? new LayerCache(b.Gather(state, cacheRows), state, keep, KeepToScalar)
                    : new LayerCache(b.Gather(state, upCacheRows), state, upKeep, UpKeepToScalar);
            }
        }

        var embedded = b.Gather(b.Weight(Flow + "input_embedding.weight"), tokens, "t2w.token_embedding");
        embedded = b.Mul(Embed(b, embedded, Flow + "encoder.embed.out"), lookaheadMask);
        var x = b.Gather(embedded, rows);
        var positions = PositionEmbeddings(b, distances, "t2w.positions");

        // PreLookaheadLayer.forward_chunk: the lookahead rows (zero for the last chunk) after the chunk's, the cached rows in front of the second convolution.
        string pre = Flow + "encoder.pre_lookahead_layer.";
        var h = b.Conv1dModule(embedded, pre + "conv1", 0, 0);
        h = b.Concat(0, lookaheadCache, b.Emit1("LeakyRelu", [h], Attributes.From(("alpha", 0.01f))));
        b.Output(LookaheadCacheOutput, b.Gather(h, lookaheadTail));
        h = b.Conv1dModule(h, pre + "conv2", 0, 0);
        x = b.Add(h, x);
        for (int i = 0; i < layers; i++)
        {
            x = Layer(b, x, caches[i], positions, rows, $"{Flow}encoder.encoders.{i}.", LayerCacheOutput(i));
        }

        // Upsample1D.forward_chunk: nearest ×2, the four cached upsampled rows in front, a five-tap convolution.
        x = b.Emit1("Interpolate1d", [x], Attributes.From(("mode", "nearest"), ("up", 2L), ("down", 1L)));
        x = b.Concat(0, upsampleCache, x);
        b.Output(UpsampleCacheOutput, b.Gather(x, upsampleTail));
        x = b.Conv1dModule(x, Flow + "encoder.up_layer.conv", 0, 0);
        x = Embed(b, x, Flow + "encoder.up_embed.out");
        var upPositions = PositionEmbeddings(b, upDistances, "t2w.up_positions");
        for (int i = 0; i < upLayers; i++)
        {
            x = Layer(b, x, caches[layers + i], upPositions, upRows, $"{Flow}encoder.up_encoders.{i}.", LayerCacheOutput(layers + i));
        }

        x = b.LayerNormModule(x, Flow + "encoder.after_norm", 1e-5f);
        b.Output(MuOutput, b.Linear(x, Flow + "encoder_proj.weight", Flow + "encoder_proj.bias", MuOutput));

        b.Output(SpeakerOutput, SpeakerCondition(b, speaker));
        return b.Build();
    }

    /// <summary>Builds the estimator graph.</summary>
    /// <param name="weights">Looks up the weights.</param>
    /// <param name="blocks">The DiT blocks (16).</param>
    public static ComputeGraph BuildEstimator(Func<string, WeightInfo?> weights, int blocks)
    {
        var b = new GraphBuilder(EstimateGraph, weights);
        var F = Dim.Sym(FrameSymbol);
        var C = Dim.Sym(CacheSymbol);
        var sample = b.Input(SampleInput, InputRole.Other, DataType.F32, new Shape(F, MelBins));
        var mu = b.Input(MeanInput, InputRole.Other, DataType.F32, new Shape(F, MelBins));
        var speaker = b.Input(ConditionSpeakerInput, InputRole.Other, DataType.F32, new Shape(1, MelBins));
        var cond = b.Input(CondInput, InputRole.Other, DataType.F32, new Shape(F, MelBins));
        var time = b.Input(TimeInput, InputRole.Other, DataType.F32, new Shape(1, 1));
        var convTail = b.Input(ConvTailInput, InputRole.Other, DataType.I32, new Shape(2));
        string e = Flow + "decoder.estimator.";

        var activated = TimeCondition(b, time, e);

        var spread = b.Add(b.Scale(mu, 0f), speaker);
        var x = b.Linear(b.Concat(1, sample, mu, spread, cond), e + "in_proj.weight", e + "in_proj.bias");
        for (int i = 0; i < blocks; i++)
        {
            var cache = b.Input(BlockCacheInput(i), InputRole.Other, DataType.F32, new Shape(C, Heads, 2 * HeadDim));
            var conv = b.Input(BlockConvInput(i), InputRole.Other, DataType.F32, new Shape(2, 2 * Hidden));
            x = Block(b, x, activated, cache, conv, convTail, $"{e}blocks.{i}.", i);
        }

        b.Output(VelocityOutput, FinalLayer(b, x, activated, e));
        return b.Build();
    }

    /// <summary>The speaker condition [1, 80]: the x-vector [1, 192] through <c>F.normalize</c> and <c>spk_embed_affine_layer</c>.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="speaker">The x-vector.</param>
    internal static Value SpeakerCondition(GraphBuilder b, Value speaker)
    {
        var norm = b.Unary("Sqrt", b.Scale(b.Emit1("Reduce", [b.Unary("Square", speaker)], Attributes.From(("mode", "sum"), ("axes", new long[] { 1 }), ("keepdims", true))), 1f, 1e-24f));
        var normalized = b.Mul(speaker, b.Unary("Recip", norm));
        return b.Linear(normalized, Flow + "spk_embed_affine_layer.weight", Flow + "spk_embed_affine_layer.bias", SpeakerOutput);
    }

    /// <summary>The DiT's activated time condition SiLU(TimestepEmbedder(t)): [cos, sin] of t · 1000 · 10000^(−i/128), then Linear, SiLU, Linear.</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="time">The flow time [1, 1].</param>
    /// <param name="e">The estimator's weight prefix.</param>
    internal static Value TimeCondition(GraphBuilder b, Value time, string e)
    {
        const int half = 128;
        var frequencies = new float[half];
        for (int i = 0; i < half; i++)
        {
            frequencies[i] = MathF.Exp(-MathF.Log(10000f) * i / half);
        }

        var angles = b.Mul(b.Scale(time, 1000f), b.Constant("t2w.time_frequencies", new Shape(1, half), frequencies));
        var c = b.Concat(1, b.Unary("Cos", angles), b.Unary("Sin", angles));
        c = b.Linear(b.Silu(b.Linear(c, e + "t_embedder.mlp.0.weight", e + "t_embedder.mlp.0.bias")), e + "t_embedder.mlp.2.weight", e + "t_embedder.mlp.2.bias");
        return b.Silu(c);
    }

    /// <summary>The DiT's modulated final layer: the velocity [F, 80].</summary>
    /// <param name="b">The graph builder.</param>
    /// <param name="x">The last block's output.</param>
    /// <param name="activated">The activated time condition.</param>
    /// <param name="e">The estimator's weight prefix.</param>
    internal static Value FinalLayer(GraphBuilder b, Value x, Value activated, string e)
    {
        var final = b.Linear(activated, e + "final_layer.adaLN_modulation.1.weight", e + "final_layer.adaLN_modulation.1.bias");
        x = Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), b.Slice(final, 1, 0, Hidden), b.Slice(final, 1, Hidden, Hidden));
        return b.Linear(x, e + "final_layer.linear.weight", e + "final_layer.linear.bias", VelocityOutput);
    }

    // DiTBlock.forward_chunk: attention, convolution block, MLP, each modulated, gated and added.
    private static Value Block(GraphBuilder b, Value x, Value activated, Value cache, Value conv, Value convTail, string p, int index)
    {
        using var _ = b.Group(p.TrimEnd('.'));
        var modulation = b.Linear(activated, p + "adaLN_modulation.1.weight", p + "adaLN_modulation.1.bias");
        Value Chunk(int i) => b.Slice(modulation, 1, (long)i * Hidden, Hidden);

        var h = Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), Chunk(0), Chunk(1));
        var q = HeadNorm(b, b.Reshape(b.Linear(h, p + "attn.to_q.weight", p + "attn.to_q.bias"), 0, Heads, HeadDim), p + "attn.q_norm");
        var k = HeadNorm(b, b.Reshape(b.Linear(h, p + "attn.to_k.weight", p + "attn.to_k.bias"), 0, Heads, HeadDim), p + "attn.k_norm");
        var v = b.Reshape(b.Linear(h, p + "attn.to_v.weight", p + "attn.to_v.bias"), 0, Heads, HeadDim);
        b.Output(BlockCacheOutput(index), b.Concat(2, k, v));
        k = b.Concat(0, k, b.Slice(cache, 2, 0, HeadDim));
        v = b.Concat(0, v, b.Slice(cache, 2, HeadDim, HeadDim));
        var attention = b.Emit1("Attention", [q, k, v], Attributes.From(("scale", 1f / MathF.Sqrt(HeadDim)), ("causal", false)), p + "attn");
        attention = b.Linear(b.Reshape(attention, 0, Hidden), p + "attn.proj.weight", p + "attn.proj.bias");
        x = b.Add(x, b.Mul(Chunk(2), attention));

        h = Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), Chunk(6), Chunk(7));
        h = b.Concat(0, b.Slice(conv, 1, 0, Hidden), h);
        var tail = b.Gather(h, convTail);
        h = b.Conv1dModule(h, p + "conv.block.1", 0, 0);
        h = b.Unary("Mish", b.LayerNormModule(h, p + "conv.block.3", 1e-5f));
        h = b.Concat(0, b.Slice(conv, 1, Hidden, Hidden), h);
        b.Output(BlockConvOutput(index), b.Concat(1, tail, b.Gather(h, convTail)));
        h = b.Conv1dModule(h, p + "conv.block.6", 0, 0);
        x = b.Add(x, b.Mul(Chunk(8), h));

        h = Modulate(b, b.Emit1("LayerNorm", [x], Attributes.From(("eps", 1e-6f))), Chunk(3), Chunk(4));
        h = b.Linear(b.Unary("GeluTanh", b.Linear(h, p + "mlp.fc1.weight", p + "mlp.fc1.bias")), p + "mlp.fc2.weight", p + "mlp.fc2.bias");
        return b.Add(x, b.Mul(Chunk(5), h), p + "out");
    }

    // A conformer layer's cache: its rows [P or 2P, heads, 2 · head dim], and with device caches the state, the rows to keep and their offset scalar.
    private sealed record LayerCache(Value Cache, Value? State, Value? Keep, string? KeepTo);

    // x · (1 + scale) + shift.
    internal static Value Modulate(GraphBuilder b, Value x, Value shift, Value scale) => b.Add(b.Mul(x, b.Scale(scale, 1f, 1f)), shift);

    internal static Value HeadNorm(GraphBuilder b, Value x, string module) => b.LayerNormModule(x, module, 1e-5f);

    // A conformer layer over the cached keys: pre-norm relative-position attention and a SiLU feed-forward block. The chunk's keys | values are an output,
    // or with a state the kept rows of [cache, chunk] are written back into it (the write depends on the cache's read, so it comes after it).
    private static Value Layer(GraphBuilder b, Value x, LayerCache layer, Value positions, Value rows, string p, string cacheOutput)
    {
        using var _ = b.Group(p.TrimEnd('.'));
        var cache = layer.Cache;
        var h = b.LayerNormModule(x, p + "norm_mha", 1e-12f);
        var q = b.Reshape(b.Linear(h, p + "self_attn.linear_q.weight", p + "self_attn.linear_q.bias"), 0, Heads, HeadDim);
        var k = b.Reshape(b.Linear(h, p + "self_attn.linear_k.weight", p + "self_attn.linear_k.bias"), 0, Heads, HeadDim);
        var v = b.Reshape(b.Linear(h, p + "self_attn.linear_v.weight", p + "self_attn.linear_v.bias"), 0, Heads, HeadDim);
        if (layer.State is { } state)
        {
            b.CacheWrite(state, b.Gather(b.Concat(0, cache, b.Concat(2, k, v)), layer.Keep!), layer.KeepTo!);
        }
        else
        {
            b.Output(cacheOutput, b.Concat(2, k, v));
        }

        var cachedKeys = b.Slice(cache, 2, 0, HeadDim);
        k = b.Concat(0, cachedKeys, k);
        v = b.Concat(0, b.Slice(cache, 2, HeadDim, HeadDim), v);
        var relative = b.Reshape(b.Linear(positions, p + "self_attn.linear_pos.weight"), 0, Heads, HeadDim);
        var content = b.Concat(0, b.Add(q, b.Weight(p + "self_attn.pos_bias_u")), cachedKeys);
        var position = b.Concat(0, b.Add(q, b.Weight(p + "self_attn.pos_bias_v")), cachedKeys);
        var attention = b.Emit1("RelativeAttention", [content, position, k, v, relative], Attributes.From(("scale", 1f / MathF.Sqrt(HeadDim))), p + "attn");
        attention = b.Gather(b.Reshape(attention, 0, Hidden), rows);
        x = b.Add(x, b.Linear(attention, p + "self_attn.linear_out.weight", p + "self_attn.linear_out.bias"));
        h = b.LayerNormModule(x, p + "norm_ff", 1e-12f);
        var ff = b.Linear(b.Silu(b.Linear(h, p + "feed_forward.w_1.weight", p + "feed_forward.w_1.bias")), p + "feed_forward.w_2.weight", p + "feed_forward.w_2.bias");
        return b.Add(x, ff, p + "out");
    }

    // LinearNoSubsampling: linear, LayerNorm, then the relative positional encoding's x · √d.
    internal static Value Embed(GraphBuilder b, Value x, string module)
    {
        x = b.Linear(x, module + ".0.weight", module + ".0.bias");
        x = b.LayerNormModule(x, module + ".1", 1e-5f);
        return b.Scale(x, MathF.Sqrt(Hidden));
    }

    // ESPnet's relative positional encoding: sin and cos of distance · 10000^(−2i/d), interleaved: [rows, d].
    internal static Value PositionEmbeddings(GraphBuilder b, Value distances, string name)
    {
        int half = Hidden / 2;
        var frequencies = new float[half];
        for (int i = 0; i < half; i++)
        {
            frequencies[i] = MathF.Exp(2 * i * -(MathF.Log(10000f) / Hidden));
        }

        var table = b.Constant(name + ".frequencies", new Shape(1, half), frequencies);
        var angles = b.Mul(b.Emit1("Cast", [distances], Attributes.From(("type", "f32"))), table);
        var sine = b.Reshape(b.Unary("Sin", angles), 0, half, 1);
        var cosine = b.Reshape(b.Unary("Cos", angles), 0, half, 1);
        return b.Reshape(b.Concat(2, sine, cosine), 0, Hidden);
    }
}
