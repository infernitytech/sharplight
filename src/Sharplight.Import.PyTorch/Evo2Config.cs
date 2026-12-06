using System.Globalization;

namespace Sharplight.Import.PyTorch;

/// <summary>
/// The architecture settings of an Evo 2 checkpoint (#1850). The Hugging Face repositories (arcinstitute/evo2_1b_base, evo2_7b, evo2_40b, ...) hold
/// only a raw torch state dict and a config.json without the architecture; the settings live in the evo2 package's YAML configs
/// (github.com/ArcInstitute/evo2, <c>evo2/configs/*.yml</c>, chosen per checkpoint name by <c>evo2/utils.py</c>). They are read from a <c>*.yml</c>
/// beside the checkpoint when there is one, else from the copy of the published configs below (by the checkpoint's file name). The sizes
/// (hidden size, layers, block kinds, filter lengths and groups, MLP width, state size) come from the tensors.
/// </summary>
internal sealed class Evo2Config
{
    // The settings of evo2/configs/*.yml that are not visible in the tensors, per checkpoint name (evo2/utils.py: CHECKPOINT_NAMES → CONFIG_MAP).
    private static readonly Dictionary<string, Dictionary<string, string>> s_published = new(StringComparer.Ordinal)
    {
        ["evo2_1b_base"] = Published(15, "10000", null, 8192),        // evo2-1b-8k.yml
        ["evo2_7b_base"] = Published(32, "10000", null, 32768),       // evo2-7b-8k.yml
        ["evo2_7b_microviridae"] = Published(32, "10000", null, 32768),   // evo2-7b-8k.yml
        ["evo2_7b_262k"] = Published(32, "10000", "32", 262144),      // evo2-7b-262k.yml
        ["evo2_7b"] = Published(32, "10000", "128", 1048576),         // evo2-7b-1m.yml
        ["evo2_20b"] = Published(64, "1000000", "128", 1048576),      // evo2-20b-1m.yml
        ["evo2_40b_base"] = Published(64, "1000000", null, 8192),     // evo2-40b-8k.yml
        ["evo2_40b"] = Published(64, "1000000", "128", 1048576),      // evo2-40b-1m.yml
    };

    // Settings every published Evo 2 config shares.
    private static readonly Dictionary<string, string> s_family = new(StringComparer.Ordinal)
    {
        ["eps"] = "0.000001",
        ["mlp_activation"] = "gelu",
        ["evo2_style_activations"] = "True",
        ["column_split"] = "True",
        ["column_split_hyena"] = "False",
        ["interleave"] = "True",
        ["hyena_flip_x1x2"] = "False",
        ["proj_groups"] = "1",
        ["tie_embeddings"] = "True",
        ["use_interpolated_rotary_pos_emb"] = "False",
    };

    private readonly Dictionary<string, string> _values;

    private Evo2Config(Dictionary<string, string> values, string source)
    {
        _values = values;
        Source = source;
    }

    /// <summary>Where the settings came from (a YAML path or "published config of &lt;name&gt;").</summary>
    public string Source { get; }

    /// <summary>Attention heads (<c>num_attention_heads</c>).</summary>
    public int HeadCount => Int("num_attention_heads");

    /// <summary>The rotary base (<c>rotary_emb_base</c>).</summary>
    public float RopeBase => Float("rotary_emb_base");

    /// <summary>The linear position scale's factor, or null without <c>use_interpolated_rotary_pos_emb</c>.</summary>
    public float? RopeScalingFactor => Bool("use_interpolated_rotary_pos_emb") && _values.ContainsKey("rotary_emb_scaling_factor") ? Float("rotary_emb_scaling_factor") : null;

    /// <summary>The trained context (<c>max_seqlen</c>).</summary>
    public int ContextLength => Int("max_seqlen");

    /// <summary>The RMS norm's eps (<c>eps</c>).</summary>
    public float Eps => Float("eps");

    /// <summary>The MLP activation (<c>mlp_activation</c>).</summary>
    public string MlpActivation => _values["mlp_activation"];

    /// <summary>Whether only layer 0's MLP is activated (<c>evo2_style_activations</c>; later layers are bilinear).</summary>
    public bool ActivateFirstLayerOnly => Bool("evo2_style_activations");

    /// <summary>Whether the output projection is the token embedding (<c>tie_embeddings</c>).</summary>
    public bool TieEmbeddings => Bool("tie_embeddings");

    /// <summary>
    /// Reads the settings of the checkpoint <paramref name="checkpoint"/>: a <c>*.yml</c> / <c>*.yaml</c> beside it, else the published config of its
    /// name; null when neither exists.
    /// </summary>
    /// <param name="checkpoint">The <c>.pt</c> file.</param>
    public static Evo2Config? Find(string checkpoint)
    {
        string dir = Path.GetDirectoryName(Path.GetFullPath(checkpoint))!;
        var yaml = Directory.EnumerateFiles(dir, "*.yml").Concat(Directory.EnumerateFiles(dir, "*.yaml")).Order(StringComparer.Ordinal).FirstOrDefault();
        if (yaml is not null)
        {
            var values = new Dictionary<string, string>(s_family, StringComparer.Ordinal);
            foreach (var (key, value) in FlatYaml.Read(yaml))
            {
                values[key] = value;
            }

            return new Evo2Config(values, yaml);
        }

        string name = NameOf(checkpoint);
        if (s_published.TryGetValue(name, out var published))
        {
            var values = new Dictionary<string, string>(s_family, StringComparer.Ordinal);
            foreach (var (key, value) in published)
            {
                values[key] = value;
            }

            return new Evo2Config(values, $"published config of {name}");
        }

        return null;
    }

    /// <summary>The checkpoint's name: its file name up to the first dot (<c>evo2_7b.pt</c> → <c>evo2_7b</c>).</summary>
    /// <param name="checkpoint">The <c>.pt</c> file.</param>
    public static string NameOf(string checkpoint) => Path.GetFileName(checkpoint).Split('.')[0];

    /// <summary>The settings this importer does not implement, as messages (empty when the checkpoint is supported).</summary>
    public IEnumerable<string> Unsupported()
    {
        if (!Bool("column_split"))
        {
            yield return "attention projections without the column split (column_split: False)";
        }

        if (Bool("column_split_hyena"))
        {
            yield return "per-head split Hyena projections (column_split_hyena: True)";
        }

        if (!Bool("interleave"))
        {
            yield return "Hyena projections without the interleave (interleave: False)";
        }

        if (Bool("hyena_flip_x1x2"))
        {
            yield return "hyena_flip_x1x2: True";
        }

        if (Int("proj_groups") != 1)
        {
            yield return "grouped-query attention (proj_groups other than 1)";
        }

        if (_values.TryGetValue("smeared_gqa", out var smeared) && ParseBool(smeared))
        {
            yield return "smeared_gqa";
        }
    }

    private static Dictionary<string, string> Published(int heads, string ropeBase, string? scaling, int maxSeqlen)
    {
        var values = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["num_attention_heads"] = heads.ToString(CultureInfo.InvariantCulture),
            ["rotary_emb_base"] = ropeBase,
            ["max_seqlen"] = maxSeqlen.ToString(CultureInfo.InvariantCulture),
        };
        if (scaling is not null)
        {
            values["rotary_emb_scaling_factor"] = scaling;
            values["use_interpolated_rotary_pos_emb"] = "True";
        }

        return values;
    }

    private string Value(string key)
        => _values.TryGetValue(key, out var value) ? value : throw new InvalidDataException($"evo2 config ({Source}): '{key}' is missing.");

    private int Int(string key) => int.Parse(Value(key), NumberStyles.Integer, CultureInfo.InvariantCulture);

    private float Float(string key) => float.Parse(Value(key), NumberStyles.Float, CultureInfo.InvariantCulture);

    private bool Bool(string key) => ParseBool(Value(key));

    private static bool ParseBool(string value) => value.Equals("true", StringComparison.OrdinalIgnoreCase);
}
