using System.Text.Json;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The real dimensions of EXL3 modules. exllamav3's <c>Linear</c> zero-pads both features of a module to the next multiple of 128 before
/// it quantizes (Hadamard blocks of 128), so a model whose widths are not multiples of 128 has wider modules (and biases) than its config
/// says: gpt-oss 2880 -> 2944, a vocabulary of 100278 -> 100352, an MLP of 8256 -> 8320. Padded inputs only ever see zeros and padded
/// outputs stand for nothing the model has, so the importer drops both. The files do not record the original widths; they are found among
/// the widths the config declares.
/// </summary>
internal sealed class HfExl3Padding
{
    private static readonly string[] s_outputHeads = ["lm_head", "head", "output", "unembed"];
    private static readonly string[] s_towers = ["vision", "visual", "audio"];
    private static readonly string[] s_hiddenKeys = ["hidden_size", "d_model", "n_embd", "dim", "moe_latent_size", "routed_expert_hidden_size"];
    private static readonly string[] s_vocabKeys = ["vocab_size", "unpadded_vocab_size"];
    private static readonly string[] s_headKeys =
        ["num_attention_heads", "num_key_value_heads", "num_global_key_value_heads", "swa_num_attention_heads", "swa_num_key_value_heads", "n_head", "linear_num_key_heads", "linear_num_value_heads"];
    private static readonly string[] s_headDimKeys =
        ["head_dim", "global_head_dim", "swa_head_dim", "v_head_dim", "qk_head_dim", "qk_nope_head_dim", "linear_key_head_dim", "linear_value_head_dim"];

    private readonly HashSet<long> _hidden = [];
    private readonly HashSet<long> _vocabulary = [];
    private readonly HashSet<long> _feedForward = [];
    private readonly HashSet<long> _attention = [];
    private readonly HashSet<long> _outputGroups = [];
    private readonly HashSet<long> _all = [];

    /// <summary>Collects the widths <paramref name="config"/> declares.</summary>
    public HfExl3Padding(HfConfig config)
    {
        AddKeys(_hidden, config, s_hiddenKeys);
        AddKeys(_vocabulary, config, s_vocabKeys);
        AddFeedForward(config);
        AddAttention(config);
        AddOutputGroups(config);
        _all.UnionWith([.. _hidden, .. _vocabulary, .. _feedForward, .. _attention]);
    }

    /// <summary>Which widths of the model a module's dimension may be.</summary>
    private enum Role
    {
        Unknown,
        Hidden,
        Vocabulary,
        FeedForward,
        Attention,
        OutputGroup,
    }

    /// <summary>
    /// The real output and input features of <paramref name="module"/> stored with <paramref name="outputs"/> x <paramref name="inputs"/>.
    /// A width the config does not declare stays as stored (fused projections, state-space expansions).
    /// </summary>
    /// <exception cref="NotSupportedException">Several declared widths pad to a stored one and the module's name does not decide.</exception>
    public (long Outputs, long Inputs) Trim(string module, long outputs, long inputs)
    {
        var (output, input) = Roles(module);
        return (Real(module, outputs, output), Real(module, inputs, input));
    }

    /// <summary>
    /// Like <see cref="Trim"/> for a module exllamav3 left unquantized (it stores those padded too); only modules whose role the name tells are trimmed.
    /// </summary>
    public (long Outputs, long Inputs) TrimDense(string module, long outputs, long inputs)
    {
        // exllamav3 neither pads nor quantizes vision and audio towers.
        if (s_towers.Any(tower => module.Contains(tower, StringComparison.Ordinal)))
        {
            return (outputs, inputs);
        }

        var (output, input) = Roles(module);
        return (output == Role.Unknown ? outputs : Real(module, outputs, output), input == Role.Unknown ? inputs : Real(module, inputs, input));
    }

    /// <summary>
    /// The real shapes of the slices <c>module.slice.i</c> exllamav3 cuts a wide MLP into (<c>MLP.intermediate_split_size</c>): the gate /
    /// up projections by output rows, the down projection by input columns, every slice <c>I / n / 128 * 128</c> wide but the last, which
    /// takes the rest, and each padded to 128 on its own.
    /// </summary>
    /// <param name="module">The sliced module (without <c>.slice.i</c>).</param>
    /// <param name="stored">The stored (outputs, inputs) of slices 0 .. n - 1.</param>
    /// <returns>Whether the slices are row ranges (else column ranges), and their real shapes.</returns>
    /// <exception cref="NotSupportedException">The module's sliced axis is unknown, or the slices do not share the other axis.</exception>
    public (bool Rows, (long Outputs, long Inputs)[] Slices) TrimSlices(string module, IReadOnlyList<(long Outputs, long Inputs)> stored)
    {
        if (module.EndsWith(".wo_a", StringComparison.Ordinal))
        {
            // DeepSeek-V4's grouped output projection: slice g holds output rows [g r, (g + 1) r) of the low rank r = o_lora_rank and reads the
            // g-th group of heads (exllamav3 modules/dsv4.py: frange_dim 0); each slice is a module of its own, padded on its own.
            return (true, [.. stored.Select(s => (Real(module, s.Outputs, Role.OutputGroup), Real(module, s.Inputs, Role.OutputGroup)))]);
        }

        var (output, input) = Roles(module);
        bool rows = output == Role.FeedForward;
        if (!rows && input != Role.FeedForward)
        {
            throw new NotSupportedException($"{module}: EXL3 module stored in {stored.Count} slices, along an axis the importer does not know for this module.");
        }

        var across = stored.Select(s => rows ? s.Inputs : s.Outputs).Distinct().ToList();
        if (across.Count != 1)
        {
            throw new NotSupportedException($"{module}: EXL3 slices of different widths ({string.Join(", ", across)}) across the sliced axis.");
        }

        long other = Real(module, across[0], rows ? input : output);
        var widths = stored.Select(s => rows ? s.Outputs : s.Inputs).ToArray();
        var real = new[] { _feedForward, _all }.Select(declared => declared
                .Select(total => SliceWidths(total, widths.Length))
                .Where(slices => slices.Zip(widths).All(pair => pair.First > 0 && Pad(pair.First) == pair.Second))
                .DistinctBy(slices => string.Join(",", slices))
                .ToList())
            .FirstOrDefault(found => found.Count > 0);
        if (real is { Count: > 1 })
        {
            throw new NotSupportedException($"{module}: EXL3 slices padded to {string.Join(", ", widths)}, but several declared widths cut into them.");
        }

        var sliced = real?[0] ?? widths;
        return (rows, [.. sliced.Select(width => rows ? (width, other) : (other, width))]);
    }

    /// <summary>exllamav3's slice widths of an MLP of <paramref name="total"/> intermediate features cut into <paramref name="count"/>.</summary>
    private static long[] SliceWidths(long total, int count)
    {
        long width = total / count / HfExl3Decoder.HadamardSize * HfExl3Decoder.HadamardSize;
        var widths = Enumerable.Repeat(width, count).ToArray();
        widths[^1] = total - width * (count - 1);
        return widths;
    }

    /// <summary>
    /// The real width of a quantized token embedding stored <paramref name="stored"/> wide (exllamav3 pads it to its groups of
    /// <paramref name="group"/>): the declared hidden width that pads to it, else the stored width.
    /// </summary>
    /// <exception cref="NotSupportedException">Several declared hidden widths pad to it.</exception>
    public long EmbeddingWidth(long stored, int group)
    {
        var padded = _hidden.Where(width => (width + group - 1) / group * group == stored).Order().ToList();
        return padded.Count switch
        {
            0 => stored,
            1 => padded[0],
            _ => throw new NotSupportedException(
                $"EXL3 quantized embedding padded to {stored}, but the config declares several hidden widths that pad to it ({string.Join(", ", padded)})."),
        };
    }

    private static (Role Output, Role Input) Roles(string module)
    {
        string leaf = module[(module.LastIndexOf('.') + 1)..];
        if (s_outputHeads.Contains(leaf))
        {
            return (Role.Vocabulary, Role.Hidden);
        }

        switch (leaf)
        {
            case "q_proj" or "k_proj" or "v_proj" or "q_a_proj" or "kv_a_proj_with_mqa":
                return (Role.Attention, Role.Hidden);
            case "q_b_proj" or "kv_b_proj":
                return (Role.Attention, Role.Attention);
            case "o_proj":
                return (Role.Hidden, Role.Attention);
            // An attention output gate is as wide as the heads (Muse Glimmer's self_attn.gate_proj).
            case "gate_proj" or "up_proj" when !module.Contains("attn", StringComparison.Ordinal):
            case "w1" or "w3":
                return (Role.FeedForward, Role.Hidden);
            case "down_proj" or "w2":
                return (Role.Hidden, Role.FeedForward);
            default:
                return (Role.Unknown, Role.Unknown);
        }
    }

    private long Real(string module, long stored, Role role)
    {
        var declared = role switch
        {
            Role.Hidden => _hidden,
            Role.Vocabulary => _vocabulary,
            Role.FeedForward => _feedForward,
            Role.Attention => _attention,
            Role.OutputGroup => _outputGroups,
            _ => _all,
        };
        return Match(module, stored, declared) ?? Match(module, stored, _all) ?? stored;
    }

    /// <summary>The declared width that pads to <paramref name="stored"/> (that width itself when declared), or null.</summary>
    private static long? Match(string module, long stored, HashSet<long> declared)
    {
        if (declared.Contains(stored))
        {
            return stored;
        }

        var padded = declared.Where(width => Pad(width) == stored).ToList();
        return padded.Count <= 1
            ? padded.Count == 1 ? padded[0] : null
            : throw new NotSupportedException(
                $"{module}: EXL3 module padded to {stored}, but the config declares several widths that pad to it ({string.Join(", ", padded.Order())}).");
    }

    private static long Pad(long width) => (width + HfExl3Decoder.HadamardSize - 1) / HfExl3Decoder.HadamardSize * HfExl3Decoder.HadamardSize;

    private void AddFeedForward(HfConfig config)
    {
        foreach (string key in config.Keys)
        {
            if (key.Contains("intermediate_size", StringComparison.Ordinal) || key is "ffn_dim" or "ffn_hidden_size" or "n_inner" or "feed_forward_size")
            {
                AddKeys(_feedForward, config, [key]);
            }
        }

        // The experts every token passes are one MLP of their joint width.
        foreach (long shared in Values(config, ["n_shared_experts", "num_shared_experts", "moe_num_shared_experts"]).Where(count => count is > 1 and < 64).ToList())
        {
            foreach (long width in Values(config, ["moe_intermediate_size"]))
            {
                _feedForward.Add(shared * width);
            }
        }
    }

    private void AddAttention(HfConfig config)
    {
        var heads = Values(config, s_headKeys).ToList();
        var dims = Values(config, s_headDimKeys).ToList();
        if (dims.Count == 0)
        {
            // Without a head_dim the heads share the hidden size.
            dims.AddRange(from hidden in Values(config, ["hidden_size", "d_model", "n_embd"])
                          from count in Values(config, ["num_attention_heads", "n_head"])
                          where hidden % count == 0
                          select hidden / count);
        }

        // Multi-head latent attention: keys are a position-free and a rotary part, the compressed key-values carry the rotary part along.
        if (config.GetInt("qk_nope_head_dim") is { } nope)
        {
            dims.Add(nope + (config.GetInt("qk_rope_head_dim") ?? 0));
            dims.Add(nope + (config.GetInt("v_head_dim") ?? 0));
        }

        foreach (long count in heads)
        {
            foreach (long dim in dims)
            {
                Add(_attention, count * dim);
            }
        }

        if (config.GetInt("kv_lora_rank") is { } rank)
        {
            Add(_attention, rank + (config.GetInt("qk_rope_head_dim") ?? 0));
        }

        AddKeys(_attention, config, ["q_lora_rank", "kv_lora_rank"]);
    }

    /// <summary>DeepSeek-V4's grouped output projection: the low rank and the width of one group of heads.</summary>
    private void AddOutputGroups(HfConfig config)
    {
        if (config.GetInt("o_groups") is not { } groups || groups <= 0)
        {
            return;
        }

        AddKeys(_outputGroups, config, ["o_lora_rank"]);
        foreach (long count in Values(config, ["num_attention_heads", "n_heads"]))
        {
            foreach (long dim in Values(config, ["head_dim"]))
            {
                if (count * dim % groups == 0)
                {
                    Add(_outputGroups, count * dim / groups);
                }
            }
        }
    }

    private static void AddKeys(HashSet<long> widths, HfConfig config, string[] keys)
    {
        foreach (long value in Values(config, keys))
        {
            Add(widths, value);
        }
    }

    private static void Add(HashSet<long> widths, long width)
    {
        if (width > 1)
        {
            widths.Add(width);
        }
    }

    /// <summary>The positive integers of <paramref name="keys"/>: scalars, and the distinct entries of per-layer lists.</summary>
    private static IEnumerable<long> Values(HfConfig config, string[] keys)
    {
        foreach (string key in keys)
        {
            if (config.Get(key) is not { } value)
            {
                continue;
            }

            IEnumerable<JsonElement> elements = value.ValueKind == JsonValueKind.Array ? value.EnumerateArray() : [value];
            foreach (var element in elements)
            {
                if (element.ValueKind == JsonValueKind.Number && element.TryGetInt64(out long width) && width > 0)
                {
                    yield return width;
                }
            }
        }
    }
}
