using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The action graph of OpenVLA-OFT policies (<see cref="OpenVlaAdapter"/> with an L1-regression action head): one bidirectional pass of the language
/// model over the whole sequence predicts a chunk of actions at once (openvla-oft's parallel decoding, <c>predict_action</c> with
/// <c>action_head</c>).
/// <para>
/// openvla-oft's sequence is the start token, the image rows of every camera, the projected proprio state (one row, when the model has a proprio
/// projector), the rest of the prompt (ending with the empty token), <c>horizon · action dim</c> placeholder rows whose embeddings are zero and the
/// stop token. The language model runs it with bidirectional attention (openvla-oft's transformers fork drops the causal mask), its final norm
/// applied; the action head reads <c>horizon · action dim</c> rows starting at the prompt's last token (openvla-oft slices the hidden states from
/// <c>patches + prompt tokens − 1</c> on, one row before the first placeholder), regroups them to [horizon, action dim · hidden] and maps them through
/// the MLP ResNet (<c>LayerNorm</c>, <c>fc1</c>, ReLU, residual blocks <c>x + ReLU(fc(LayerNorm(x)))</c>, <c>LayerNorm</c>, <c>fc2</c>) to the
/// normalized actions.
/// </para>
/// <para>
/// With unmasked attention the rows' order in the tensor does not matter, only their RoPE positions: so the graph keeps the rows the head reads in
/// front (the prompt's last token, then the placeholders, then the stop token and the start token) and the image, proprio and prompt rows, whose
/// count varies, behind them, and the host passes every row's position in openvla-oft's order (<see cref="PositionsInput"/>).
/// </para>
/// </summary>
internal static class OpenVlaOftGraph
{
    /// <summary>The graph name.</summary>
    public const string GraphName = "openvla_oft_actions";

    /// <summary>Input: the cameras' image rows, f32 [<see cref="ImageRowsSymbol"/>, hidden].</summary>
    public const string ImageRowsInput = "image_rows";

    /// <summary>Input: the prompt's tokens between the start token and the last token, i32 [T].</summary>
    public const string TokensInput = "tokens";

    /// <summary>Input: the prompt's last token, the stop token and the start token, i32 [3].</summary>
    public const string AnchorTokensInput = "anchor_tokens";

    /// <summary>Input (models with a proprio projector): the normalized robot state, f32 [1, state width].</summary>
    public const string ProprioInput = "proprio";

    /// <summary>Input: the positions of the graph's rows (see the class remarks), i32 [rows, 1].</summary>
    public const string PositionsInput = "positions";

    /// <summary>Output: the normalized actions, f32 [horizon, action dim].</summary>
    public const string ActionsOutput = "actions";

    /// <summary>Output: the language-model rows the action head reads, f32 [horizon · action dim, hidden].</summary>
    public const string HiddenOutput = "action_hidden";

    /// <summary>The symbol of the image rows (cameras · patches).</summary>
    public const string ImageRowsSymbol = "I";

    /// <summary>The weight prefix of the action head.</summary>
    public const string ActionHeadPrefix = "action_head.";

    /// <summary>The weight prefix of the proprio projector.</summary>
    public const string ProprioPrefix = "proprio_projector.";

    /// <summary>The rows in front of the image rows: the head's rows, the last placeholder, the stop token and the start token.</summary>
    /// <param name="p">The model's shape.</param>
    public static int FixedRows(OpenVlaOftParameters p) => p.ActionRows + 3;

    /// <summary>Builds the graph.</summary>
    /// <param name="weight">Finds a weight by name.</param>
    /// <param name="p">The model's shape.</param>
    public static ComputeGraph Build(Func<string, WeightInfo?> weight, OpenVlaOftParameters p)
    {
        var b = new GraphBuilder(GraphName, weight);
        var imageRows = Dim.Sym(ImageRowsSymbol);
        var tokenRows = Dim.Sym(WellKnown.TokenSymbol);
        int fixedRows = FixedRows(p) + (p.ProprioWidth > 0 ? 1 : 0);
        var images = b.Input(ImageRowsInput, InputRole.Other, DataType.F32, new Shape(imageRows, p.Hidden));
        var tokens = b.Input(TokensInput, InputRole.TokenIds, DataType.I32, new Shape(tokenRows));
        var anchors = b.Input(AnchorTokensInput, InputRole.Other, DataType.I32, new Shape(3));
        var positions = b.Input(PositionsInput, InputRole.Other, DataType.I32, new Shape(imageRows + tokenRows + fixedRows, 1));
        var rope = Attributes.From(("dims", (long)p.HeadDim), ("base", p.RopeBase), ("style", "neox"));
        float scale = 1f / MathF.Sqrt(p.HeadDim);

        Value x;
        using (b.Group("input"))
        {
            var table = b.Weight("token_embedding.weight");
            var anchorRows = b.Gather(table, anchors);
            var placeholders = b.Constant("placeholders", DataType.F32, new Shape(p.ActionRows, p.Hidden), new byte[(long)p.ActionRows * p.Hidden * sizeof(float)]);
            List<Value> parts = [b.Slice(anchorRows, 0, 0, 1), placeholders, b.Slice(anchorRows, 0, 1, 2), images];
            if (p.ProprioWidth > 0)
            {
                var state = b.Input(ProprioInput, InputRole.Other, DataType.F32, new Shape(1, p.ProprioWidth));
                using (b.Group("proprio_projector"))
                {
                    parts.Add(b.LinearModule(b.Unary("Gelu", b.LinearModule(state, ProprioPrefix + "fc1")), ProprioPrefix + "fc2"));
                }
            }

            parts.Add(b.Gather(table, tokens));
            x = b.Concat(0, [.. parts]);
        }

        for (int il = 0; il < p.Layers; il++)
        {
            using var _ = b.Group($"layers.{il}");
            string n = $"layers.{il}.";
            var h = b.RmsNorm(x, b.Weight(n + "input_norm.weight"), p.NormEps);
            var q = b.Emit1("Rope", [Heads(b, h, n + "attention.q", p.Heads, p.HeadDim), positions], rope);
            var k = b.Emit1("Rope", [Heads(b, h, n + "attention.k", p.KvHeads, p.HeadDim), positions], rope);
            var v = Heads(b, h, n + "attention.v", p.KvHeads, p.HeadDim);
            var attended = b.Emit1("Attention", [q, k, v], Attributes.From(("scale", scale), ("causal", false)));
            x = b.Add(x, b.Linear(b.Reshape(attended, 0, p.Heads * p.HeadDim), n + "attention.o.weight", n + "attention.o.bias"));
            var m = b.RmsNorm(x, b.Weight(n + "post_attention_norm.weight"), p.NormEps);
            var gated = b.Mul(b.Silu(b.Linear(m, n + "mlp.gate.weight", n + "mlp.gate.bias")), b.Linear(m, n + "mlp.up.weight", n + "mlp.up.bias"));
            x = b.Add(x, b.Linear(gated, n + "mlp.down.weight", n + "mlp.down.bias"));
        }

        Value hidden;
        using (b.Group("output"))
        {
            // The head's rows lead the tensor; a gather of rows 0 .. A − 1 (not a prefix slice) gives them a fixed outer extent for the reshape.
            var rows = Enumerable.Range(0, p.ActionRows).ToArray();
            var index = b.Constant("action_rows", DataType.I32, new Shape(p.ActionRows), System.Runtime.InteropServices.MemoryMarshal.AsBytes(rows.AsSpan()).ToArray());
            hidden = b.RmsNorm(b.Gather(x, index), b.Weight("output_norm.weight"), p.NormEps);
        }

        Value y;
        using (b.Group("action_head"))
        {
            string a = ActionHeadPrefix;
            y = b.Reshape(hidden, p.Horizon, (long)p.ActionDim * p.Hidden);
            y = b.Unary("Relu", b.LinearModule(b.LayerNormModule(y, a + "input_norm", 1e-5f), a + "fc1"));
            for (int i = 0; i < p.HeadBlocks; i++)
            {
                y = b.Add(y, b.Unary("Relu", b.LinearModule(b.LayerNormModule(y, $"{a}blocks.{i}.norm", 1e-5f), $"{a}blocks.{i}.fc")));
            }

            y = b.LinearModule(b.LayerNormModule(y, a + "output_norm", 1e-5f), a + "fc2");
        }

        b.Output(ActionsOutput, y);
        b.Output(HiddenOutput, hidden);
        return b.Build();
    }

    /// <summary>The model's shape, from the weights and the decoder's hyper-parameters.</summary>
    /// <param name="src">The model source.</param>
    /// <param name="horizon">The action chunk length.</param>
    public static OpenVlaOftParameters ParametersOf(ModelSource src, int horizon)
    {
        WeightInfo Need(string name) => src.Weight(name) ?? throw new InvalidDataException($"openvla-oft: the weight '{name}' is missing.");
        int layers = 0;
        while (src.Weight($"layers.{layers}.attention.q.weight") is not null)
        {
            layers++;
        }

        int blocks = 0;
        while (src.Weight($"{ActionHeadPrefix}blocks.{blocks}.fc.weight") is not null)
        {
            blocks++;
        }

        int hidden = (int)Need("token_embedding.weight").Shape[1].Fixed;
        int heads = src.Get<int>("decoder.attention.head_count");
        int headDim = src.Get("decoder.attention.head_dim", hidden / heads);
        int actionDim = (int)Need(ActionHeadPrefix + "fc2.weight").Shape[0].Fixed;
        long headInput = Need(ActionHeadPrefix + "fc1.weight").Shape[1].Fixed;
        if (headInput != (long)actionDim * hidden)
        {
            throw new InvalidDataException($"openvla-oft: the action head reads {headInput} values per step, not action dim {actionDim} x hidden {hidden}.");
        }

        int proprio = src.Weight(ProprioPrefix + "fc1.weight") is { } fc1 ? (int)fc1.Shape[1].Fixed : 0;
        return new OpenVlaOftParameters(layers, hidden, heads, src.Get("decoder.attention.kv_head_count", heads), headDim, src.Get("decoder.norm_eps", 1e-6f),
            src.Get("decoder.rope.base", 10000f), horizon, actionDim, blocks, proprio);
    }

    private static Value Heads(GraphBuilder b, Value x, string module, int heads, int headDim)
        => b.Reshape(b.Linear(x, module + ".weight", module + ".bias"), 0, heads, headDim);
}
