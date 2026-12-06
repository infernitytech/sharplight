using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The graphs of pi0 policies (<see cref="Pi0Adapter"/>).
/// <para>
/// <see cref="VisionGraph"/>: one camera image (host-patchified, [grid², 3 · patch²]) through PaliGemma's SigLIP tower (patch embedding, position
/// table, pre-norm blocks, <c>vision.post_norm</c>) and the linear projector (<c>vision.merger.out</c>, PaliGemma's canonical name) into the language model's width, unscaled.
/// </para>
/// <para>
/// <see cref="SampleGraph"/>: one whole prediction, as <c>PI0Pytorch.sample_actions</c> runs it. The prefix is the image rows of the real cameras
/// (empty cameras are masked out of every attention in LeRobot, so they are left out) followed by the prompt's token embeddings (scaled by √width),
/// without padding; the PaliGemma language model runs it bidirectionally, and only its keys and values (after RoPE, at positions 0 .. P − 1) are
/// kept. The suffix is the projected state row followed by one row per action: <c>action_time_mlp_out(silu(action_time_mlp_in([action_in_proj(x),
/// time embedding])))</c>. The action expert (a Gemma with the same heads) runs it at positions P .. P + horizon, its queries attending the
/// prefix's keys and values followed by its own (the state row only its own: the action rows are not visible to it); the final norm, the
/// action rows and <c>action_out_proj</c> give the velocity v, and <c>x ← x + dt · v</c> with <c>dt = −1 / steps</c> from the noise at t = 1 down to
/// t = 0, the steps unrolled. The sinusoidal timestep embeddings of the steps (t = 1 + k · dt in float32, periods min · (max / min)^(i / (w/2 − 1)),
/// sin then cos, computed in float64 as LeRobot does) are constants.
/// </para>
/// </summary>
internal static class Pi0Graph
{
    /// <summary>The vision graph's name.</summary>
    public const string VisionGraph = "pi0_vision";

    /// <summary>The sampling graph's name.</summary>
    public const string SampleGraph = "pi0_sample";

    /// <summary>The vision graph's input: the patchified image [grid², 3 · patch²].</summary>
    public const string PatchesInput = "patches";

    /// <summary>The vision graph's output: the image's language-model rows [grid², text width].</summary>
    public const string EmbeddingsOutput = "embeddings";

    /// <summary>The sampling graph's input: the cameras' image rows, f32 [<see cref="ImageRowsSymbol"/>, text width].</summary>
    public const string ImageRowsInput = "image_rows";

    /// <summary>The sampling graph's input: the prompt's tokens, i32 [T].</summary>
    public const string TokensInput = "tokens";

    /// <summary>The sampling graph's input: the prefix positions 0 .. P − 1, i32 [P, 1].</summary>
    public const string PrefixPositionsInput = "prefix_positions";

    /// <summary>The sampling graph's input: the suffix positions P .. P + horizon, i32 [horizon + 1, 1].</summary>
    public const string SuffixPositionsInput = "suffix_positions";

    /// <summary>The sampling graph's input: the normalized state padded to the model's width, f32 [1, max state].</summary>
    public const string StateInput = "state";

    /// <summary>The sampling graph's input: the initial noise, f32 [horizon, max action].</summary>
    public const string NoiseInput = "noise";

    /// <summary>The sampling graph's output: the normalized actions, f32 [horizon, max action].</summary>
    public const string ActionsOutput = "actions";

    /// <summary>The symbol of the image rows (cameras · grid²).</summary>
    public const string ImageRowsSymbol = "I";

    /// <summary>Builds the vision graph.</summary>
    /// <param name="weights">Finds a weight by name.</param>
    /// <param name="p">The policy's shape.</param>
    public static ComputeGraph BuildVision(Func<string, WeightInfo?> weights, Pi0Parameters p) => BuildVision(weights, VisionTower(p));

    /// <summary>Builds the vision graph of a SigLIP tower (pi0, pi0-FAST: <see cref="Pi0FastAdapter"/>).</summary>
    /// <param name="weights">Finds a weight by name.</param>
    /// <param name="o">The tower (weights under <c>vision.</c>, the projector <c>vision.merger.out</c>).</param>
    public static ComputeGraph BuildVision(Func<string, WeightInfo?> weights, ImageTowerOptions o)
    {
        int grid = o.ImageSize / o.Patch;
        var b = new GraphBuilder(VisionGraph, weights);
        var patches = b.Input(PatchesInput, InputRole.Media, DataType.F32, new Shape(grid * grid, 3 * o.Patch * o.Patch));
        var x = ImageTowerGraph.Embed(b, patches, o, out int rows);
        x = TowerBlocks.Layers(b, x, o.Tower, rows, causal: false);
        using (b.Group("vision.output"))
        {
            x = b.LayerNormModule(x, "vision.post_norm", o.Tower.Eps);
        }

        using (b.Group("vision.merger"))
        {
            x = b.Linear(x, "vision.merger.out.weight", "vision.merger.out.bias");
        }

        b.Output(EmbeddingsOutput, x);
        return b.Build();
    }

    /// <summary>Builds the sampling graph.</summary>
    /// <param name="weights">Finds a weight by name.</param>
    /// <param name="p">The policy's shape.</param>
    public static ComputeGraph BuildSample(Func<string, WeightInfo?> weights, Pi0Parameters p)
    {
        var b = new GraphBuilder(SampleGraph, weights);
        var imageRows = Dim.Sym(ImageRowsSymbol);
        var tokenRows = Dim.Sym(WellKnown.TokenSymbol);
        var prefixRows = imageRows + tokenRows;
        int suffixRows = p.Horizon + 1;
        var images = b.Input(ImageRowsInput, InputRole.Other, DataType.F32, new Shape(imageRows, p.TextHidden));
        var tokens = b.Input(TokensInput, InputRole.TokenIds, DataType.I32, new Shape(tokenRows));
        var prefixPositions = b.Input(PrefixPositionsInput, InputRole.Other, DataType.I32, new Shape(prefixRows, 1));
        var suffixPositions = b.Input(SuffixPositionsInput, InputRole.Other, DataType.I32, new Shape(suffixRows, 1));
        var state = b.Input(StateInput, InputRole.Other, DataType.F32, new Shape(1, p.MaxStateDim));
        var noise = b.Input(NoiseInput, InputRole.Other, DataType.F32, new Shape(p.Horizon, p.MaxActionDim));
        var rope = Attributes.From(("dims", (long)p.HeadDim), ("base", p.RopeBase), ("style", "neox"));
        float scale = 1f / MathF.Sqrt(p.HeadDim);

        // The prefix: image rows, then the scaled token embeddings; its keys and values per layer.
        Value x;
        using (b.Group(Pi0Adapter.TextPrefix + "embedding"))
        {
            var embedded = b.Mul(b.Gather(b.Weight(Pi0Adapter.TextPrefix + "token_embd.weight"), tokens), Scalar(b, "embedding_scale", MathF.Sqrt(p.TextHidden)));
            x = b.Concat(0, images, embedded);
        }

        var keys = new Value[p.TextLayers];
        var values = new Value[p.TextLayers];
        for (int il = 0; il < p.TextLayers; il++)
        {
            using var _ = b.Group($"{Pi0Adapter.TextPrefix}layers.{il}");
            string n = $"{Pi0Adapter.TextPrefix}layers.{il}.";
            var h = b.RmsNorm(x, b.Weight(n + "attention_norm.weight"), p.NormEps);
            var q = b.Emit1("Rope", [Heads(b, h, n + "attention.q.weight", p.Heads, p.HeadDim), prefixPositions], rope);
            keys[il] = b.Emit1("Rope", [Heads(b, h, n + "attention.k.weight", p.KvHeads, p.HeadDim), prefixPositions], rope);
            values[il] = Heads(b, h, n + "attention.v.weight", p.KvHeads, p.HeadDim);
            if (il + 1 == p.TextLayers)
            {
                break;                                           // the last layer's output feeds nothing: only its keys and values are used
            }

            var attended = b.Emit1("Attention", [q, keys[il], values[il]], Attributes.From(("scale", scale), ("causal", false)));
            x = b.Add(x, b.MatMul(b.Reshape(attended, 0, p.Heads * p.HeadDim), b.Weight(n + "attention.o.weight")));
            x = b.Add(x, Mlp(b, b.RmsNorm(x, b.Weight(n + "mlp_norm.weight"), p.NormEps), n));
        }

        // The suffix's fixed parts: the state row and the timestep embeddings of the steps.
        string a = Pi0Adapter.ActionPrefix;
        Value stateRow;
        using (b.Group(a + "state"))
        {
            stateRow = b.Linear(state, a + "state_proj.weight", a + "state_proj.bias");
        }

        var timeTable = b.Constant("time_embeddings", DataType.F32, new Shape(p.Steps, p.ExpertHidden), MemoryMarshal.AsBytes(TimeEmbeddings(p).AsSpan()).ToArray());
        float dt = -1f / p.Steps;
        var xt = noise;
        for (int step = 0; step < p.Steps; step++)
        {
            Value s;
            using (b.Group($"{a}step.{step}"))
            {
                var actionRows = b.Linear(xt, a + "in_proj.weight", a + "in_proj.bias");
                var time = b.Emit1("Expand", [b.Slice(timeTable, 0, step, 1)], Attributes.From(("shape", new long[] { p.Horizon, p.ExpertHidden })));
                var fused = b.Linear(b.Silu(b.Linear(b.Concat(1, actionRows, time), a + "time_mlp_in.weight", a + "time_mlp_in.bias")),
                    a + "time_mlp_out.weight", a + "time_mlp_out.bias");
                s = b.Concat(0, stateRow, fused);
            }

            for (int il = 0; il < p.TextLayers; il++)
            {
                using var _ = b.Group($"{Pi0Adapter.ExpertPrefix}layers.{il}");
                string n = $"{Pi0Adapter.ExpertPrefix}layers.{il}.";
                var h = b.RmsNorm(s, b.Weight(n + "attention_norm.weight"), p.NormEps);
                var q = b.Emit1("Rope", [Heads(b, h, n + "attention.q.weight", p.Heads, p.HeadDim), suffixPositions], rope);
                var k = b.Emit1("Rope", [Heads(b, h, n + "attention.k.weight", p.KvHeads, p.HeadDim), suffixPositions], rope);
                var v = Heads(b, h, n + "attention.v.weight", p.KvHeads, p.HeadDim);
                // The state row sees the prefix and itself, the action rows see the prefix and the whole suffix (LeRobot's blockwise mask
                // [1, 1, 0, ..., 0]): two unmasked attentions.
                var attention = Attributes.From(("scale", scale), ("causal", false));
                var stateAttended = b.Emit1("Attention", [b.Slice(q, 0, 0, 1), b.Concat(0, keys[il], b.Slice(k, 0, 0, 1)), b.Concat(0, values[il], b.Slice(v, 0, 0, 1))], attention);
                var actionAttended = b.Emit1("Attention", [b.Slice(q, 0, 1, p.Horizon), b.Concat(0, keys[il], k), b.Concat(0, values[il], v)], attention);
                var attended = b.Concat(0, stateAttended, actionAttended);
                s = b.Add(s, b.MatMul(b.Reshape(attended, 0, p.Heads * p.HeadDim), b.Weight(n + "attention.o.weight")));
                s = b.Add(s, Mlp(b, b.RmsNorm(s, b.Weight(n + "mlp_norm.weight"), p.NormEps), n));
            }

            using (b.Group($"{a}step.{step}.update"))
            {
                s = b.RmsNorm(s, b.Weight(Pi0Adapter.ExpertPrefix + "norm.weight"), p.NormEps);
                var velocity = b.Linear(b.Slice(s, 0, 1, p.Horizon), a + "out_proj.weight", a + "out_proj.bias");
                xt = b.Add(xt, b.Scale(velocity, dt));
            }
        }

        b.Output(ActionsOutput, xt);
        return b.Build();
    }

    /// <summary>The SigLIP tower's options (weights under <c>vision.</c>, no class token, tanh GELU).</summary>
    /// <param name="p">The policy's shape.</param>
    public static ImageTowerOptions VisionTower(Pi0Parameters p)
        => new(new TowerOptions(p.VisionLayers, p.VisionHidden, p.VisionHeads, p.VisionEps, "gelu_tanh", "vision."), p.Patch, p.ImageSize, 0, "none");

    /// <summary>
    /// The sinusoidal embeddings of the Euler steps' times [steps, width] (LeRobot's <c>create_sinusoidal_pos_embedding</c>: the time in float32, the
    /// periods and the sines and cosines in float64, rounded to float32).
    /// </summary>
    /// <param name="p">The policy's shape.</param>
    internal static float[] TimeEmbeddings(Pi0Parameters p)
    {
        int half = p.ExpertHidden / 2;
        var table = new float[p.Steps * p.ExpertHidden];
        double dt = -1.0 / p.Steps;
        for (int step = 0; step < p.Steps; step++)
        {
            double time = (float)(1.0 + (step * dt));
            for (int i = 0; i < half; i++)
            {
                double fraction = half == 1 ? 0 : (double)i / (half - 1);
                double period = p.MinPeriod * Math.Pow(p.MaxPeriod / p.MinPeriod, fraction);
                double angle = time * (1.0 / period * 2 * Math.PI);
                table[(step * p.ExpertHidden) + i] = (float)Math.Sin(angle);
                table[(step * p.ExpertHidden) + half + i] = (float)Math.Cos(angle);
            }
        }

        return table;
    }

    // Gemma's MLP: down(gelu_tanh(gate(x)) · up(x)).
    private static Value Mlp(GraphBuilder b, Value h, string n)
        => b.MatMul(b.Mul(b.Unary("GeluTanh", b.MatMul(h, b.Weight(n + "mlp.gate.weight"))), b.MatMul(h, b.Weight(n + "mlp.up.weight"))), b.Weight(n + "mlp.down.weight"));

    private static Value Heads(GraphBuilder b, Value x, string weight, int heads, int headDim) => b.Reshape(b.MatMul(x, b.Weight(weight)), 0, heads, headDim);

    private static Value Scalar(GraphBuilder b, string name, float value)
        => b.Constant(name, DataType.F32, new Shape(1), MemoryMarshal.AsBytes(new[] { value }.AsSpan()).ToArray());
}
