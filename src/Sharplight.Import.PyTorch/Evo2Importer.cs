using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Tokenizers.Greedy;

namespace Sharplight.Import.PyTorch;

/// <summary>
/// Importer for Evo 2 checkpoints (StripedHyena 2, #1850: arcinstitute/evo2_1b_base, evo2_7b, evo2_40b, ...; a raw torch state dict
/// <c>evo2_*.pt</c> in vortex's module layout, read with the restricted unpickler) → canonical <c>striped_hyena</c> (documented on
/// <c>StripedHyenaAdapter</c>). The architecture settings come from <see cref="Evo2Config"/> (the evo2 package's YAML beside the checkpoint, or the
/// published config of the checkpoint's name), the sizes and the block kinds from the tensors.
/// </summary>
/// <remarks>
/// <para>
/// Blocks: <c>inner_mha_cls.*</c> → <c>attention</c>; <c>filter.log_poles</c> → <c>hyena</c> (HCL: the modal filter
/// <c>h[t] = Σₙ r[c,n]·exp(log_pole[c,n]·t)</c> with real poles, stored as complex (exp(log_pole), 0) / (r, 0)); <c>filter.h</c> → <c>hyena_fir</c> (HCS / HCM:
/// an explicit filter of K taps per group of hidden / groups channels, expanded per channel; vortex runs K ≥ 128 as an FFT convolution, whose tap 0
/// multiplies the current row, and shorter filters as a cross-correlation, whose last tap does: the long ones are reversed). Hyena projections:
/// vortex interleaves the convolved 3·hidden channels (<c>interleave</c>: x2 = channels 0, 3, 6, ..., x1 = 1, 4, ..., v = 2, 5, ...); the importer
/// reorders the projection rows and the short filter's taps into three contiguous blocks x2 | x1 | v instead (the short filter is depthwise, so the
/// permutation commutes with it). Attention: the fused <c>Wqkv</c> is stored per head q | k | v (<c>column_split</c>) and gathered into q | k | v
/// as vortex does on load; the stored rotary <c>inv_freq</c> (bf16 values, which vortex rotates with as float32) becomes the <c>Rope</c> op's
/// per-frequency divisors (<c>attention.rope_factors</c>), and <c>use_interpolated_rotary_pos_emb</c> the linear position scale. MLP: the
/// activation only in layer 0 (<c>evo2_style_activations</c>). Transformer Engine's FP8 metadata (<c>*._extra_state</c>, pickled <c>io.BytesIO</c>,
/// read as inert objects) is dropped: the input projections run on their bf16 weights.
/// </para>
/// <para>
/// Tokenizer: vortex's <c>CharLevelTokenizer</c> (UTF-8 bytes, id = byte value, no BOS / EOS) becomes tokenizer model <c>greedy</c> over the
/// characters U+0000-U+01FF with id = code point; ASCII text (nucleotide letters) tokenizes exactly as vortex does, other characters become the
/// unknown token 32 (vortex would emit their UTF-8 bytes). The model is marked as DNA (<see cref="CanonicalKeys.BioSequenceAlphabet"/>), so it
/// serves as a causal <c>IBioSequenceModel</c> as well as a language model.
/// </para>
/// <para>The 40B ships as <c>evo2_40b.pt.part0</c> / <c>.part1</c>, byte ranges of one file: concatenate them into <c>evo2_40b.pt</c> first, as the evo2 package does.</para>
/// </remarks>
internal sealed partial class Evo2Importer : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "evo2";

    private const int AsciiEnd = 128;
    private const int UnknownId = 32;

    private readonly TorchCheckpointOptions _options;

    /// <summary>Creates the importer.</summary>
    /// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
    public Evo2Importer(TorchCheckpointOptions? torch = null)
    {
        // The state dict is the file's top-level dictionary; Transformer Engine's _extra_state entries are pickled io.BytesIO objects.
        _options = TorchCheckpointOptions.With(torch, unwrapStateDict: false, inertModulePrefixes: ["_io"]);
    }

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 10;

    /// <inheritdoc/>
    /// <remarks>Recognizes what <see cref="CanOpen"/> accepts; a checkpoint without a config (unknown name, no YAML beside it) is reported as unsupported.</remarks>
    public ModelInspection? Inspect(ModelInspectionSource source)
    {
        if (source.Path is not { } path || !CanOpen(path))
        {
            return null;
        }

        return new ModelInspection
        {
            Format = Format,
            Kind = ModelKinds.TextGeneration,
            Support = Evo2Config.Find(CheckpointOf(path)!) is null ? SupportLevel.Unsupported : SupportLevel.Supported,
        };
    }

    /// <inheritdoc/>
    public bool CanOpen(string path)
    {
        if (CheckpointOf(path) is not { } checkpoint)
        {
            return false;
        }

        try
        {
            using var file = TorchCheckpointFile.Open(checkpoint, _options);
            return IsEvo2(file.Tensors.Keys);
        }
        catch (Exception e) when (e is InvalidDataException or UnsafePickleException or NotSupportedException or IOException)
        {
            return false;
        }
    }

    /// <summary>Opens an Evo 2 checkpoint.</summary>
    /// <param name="path">The <c>.pt</c> file or the folder holding it (one <c>.pt</c>).</param>
    /// <returns>The canonical source; it owns the memory-mapped file.</returns>
    /// <exception cref="NotSupportedException">The file is not an Evo 2 checkpoint, has no known config, or uses settings this importer does not implement.</exception>
    public ModelSource Open(string path)
    {
        string checkpoint = CheckpointOf(path) ?? throw new NotSupportedException($"{path}: no Evo 2 checkpoint (.pt) found.");
        var config = Evo2Config.Find(checkpoint) ?? throw new NotSupportedException(
            $"{Path.GetFileName(checkpoint)}: no Evo 2 config — put the evo2 package's YAML for this checkpoint (evo2/configs/*.yml) beside it, "
            + "or use one of the published names (evo2_1b_base, evo2_7b, evo2_40b, ...).");
        if (config.Unsupported().ToList() is { Count: > 0 } unsupported)
        {
            throw new NotSupportedException($"{Path.GetFileName(checkpoint)}: {string.Join("; ", unsupported)} not supported.");
        }

        using var scope = new ImporterScope();
        var file = scope.Own(TorchCheckpointFile.Open(checkpoint, _options));
        if (!IsEvo2(file.Tensors.Keys))
        {
            throw new NotSupportedException($"{Path.GetFileName(checkpoint)}: not an Evo 2 (StripedHyena 2) checkpoint.");
        }

        var raw = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        foreach (var (key, entry) in file.Tensors)
        {
            if (entry.Permutation is not null)
            {
                throw new NotSupportedException($"{Path.GetFileName(checkpoint)}: tensor '{key}' is not contiguous.");
            }

            raw[key] = file.ToWeightInfo(entry, key);
        }

        var (weights, metadata) = Map(raw, config);
        string folder = Path.GetFileName(Path.GetDirectoryName(Path.GetFullPath(checkpoint))) ?? "";
        metadata[CanonicalKeys.Name] = folder.Length > 0 ? folder : Evo2Config.NameOf(checkpoint);
        return new ModelSource
        {
            Format = FormatName,
            Architecture = Architecture,
            Metadata = metadata,
            Weights = weights,
            OwnedResources = scope.Complete(),
            Path = checkpoint,
        };
    }

    private const string Architecture = "striped_hyena";

    // The single .pt of a folder (the downloaded repository), or the file itself.
    private static string? CheckpointOf(string path)
    {
        if (Directory.Exists(path))
        {
            var files = Directory.GetFiles(path, "*.pt");
            return files.Length == 1 ? files[0] : null;
        }

        return File.Exists(path) && Path.GetExtension(path).Equals(".pt", StringComparison.OrdinalIgnoreCase) ? path : null;
    }

    private static bool IsEvo2(IEnumerable<string> names)
    {
        bool embedding = false, shortFilter = false, explicitFilter = false;
        foreach (string name in names)
        {
            embedding |= name == "embedding_layer.weight";
            shortFilter |= name.EndsWith(".filter.short_filter_weight", StringComparison.Ordinal) && name.StartsWith("blocks.", StringComparison.Ordinal);
            explicitFilter |= name.EndsWith(".filter.h", StringComparison.Ordinal) || name.EndsWith(".filter.log_poles", StringComparison.Ordinal);
        }

        return embedding && shortFilter && explicitFilter;
    }

    private static (Dictionary<string, WeightInfo> Weights, Dictionary<string, object> Metadata) Map(Dictionary<string, WeightInfo> raw, Evo2Config config)
    {
        var embedding = raw["embedding_layer.weight"];
        int vocab = (int)embedding.Shape[0].Fixed;
        int hidden = (int)embedding.Shape[1].Fixed;
        int heads = config.HeadCount;
        if (hidden % heads != 0)
        {
            throw new InvalidDataException($"evo2: hidden size {hidden} is not a multiple of {heads} heads.");
        }

        int headDim = hidden / heads;
        var blocks = new SortedDictionary<int, Dictionary<string, WeightInfo>>();
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        void Add(WeightInfo w) => weights[w.Name] = w;
        foreach (var (key, w) in raw)
        {
            var m = BlockName().Match(key);
            if (m.Success)
            {
                int index = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
                if (!blocks.TryGetValue(index, out var tensors))
                {
                    blocks[index] = tensors = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
                }

                tensors[m.Groups[2].Value] = w;
                continue;
            }

            switch (key)
            {
                case "embedding_layer.weight":
                    Add(WeightTransforms.Plain(w, "token_embedding.weight"));
                    break;
                case "norm.scale":
                    Add(WeightTransforms.Plain(w, "output_norm.weight"));
                    break;
                case "unembed.weight":
                    if (!config.TieEmbeddings)
                    {
                        Add(WeightTransforms.Plain(w, "lm_head.weight"));
                    }

                    break;
                default:
                    throw new NotSupportedException($"evo2: unexpected tensor '{key}'.");
            }
        }

        int layers = blocks.Count;
        if (layers == 0 || blocks.Keys.Last() != layers - 1)
        {
            throw new InvalidDataException("evo2: the block indices are not 0 .. n−1.");
        }

        var kinds = new string[layers];
        int shortFilter = 0;
        foreach (var (index, tensors) in blocks)
        {
            string prefix = $"layers.{index}.";
            kinds[index] = tensors.ContainsKey("inner_mha_cls.Wqkv.weight") ? "attention"
                : tensors.ContainsKey("filter.log_poles") ? "hyena"
                : tensors.ContainsKey("filter.h") ? "hyena_fir"
                : throw new InvalidDataException($"evo2: block {index} is neither attention nor a Hyena block.");
            foreach (var (suffix, w) in tensors)
            {
                if (suffix.EndsWith("_extra_state", StringComparison.Ordinal))
                {
                    continue;
                }

                switch (suffix)
                {
                    case "pre_norm.scale":
                        Add(WeightTransforms.Plain(w, prefix + "input_norm.weight"));
                        break;
                    case "post_norm.scale":
                        Add(WeightTransforms.Plain(w, prefix + "post_norm.weight"));
                        break;
                    case "mlp.l1.weight":
                        Add(WeightTransforms.Plain(w, prefix + "mlp.gate.weight"));
                        break;
                    case "mlp.l2.weight":
                        Add(WeightTransforms.Plain(w, prefix + "mlp.up.weight"));
                        break;
                    case "mlp.l3.weight":
                        Add(WeightTransforms.Plain(w, prefix + "mlp.down.weight"));
                        break;
                    case "projections.weight":
                        Add(Deinterleave(w, prefix + "hyena.in.weight", hidden));
                        break;
                    case "projections.bias":
                        Add(Deinterleave(WeightValues.ToF32(w, w.Name), prefix + "hyena.in.bias", hidden));
                        break;
                    case "filter.short_filter_weight":
                        shortFilter = (int)w.Shape[w.Shape.Rank - 1].Fixed;
                        Add(Deinterleave(WeightValues.ToF32(w, w.Name, new Shape(3L * hidden, shortFilter)), prefix + "hyena.conv.weight", hidden));
                        break;
                    case "filter.short_filter_bias":
                        Add(Deinterleave(WeightValues.ToF32(w, w.Name), prefix + "hyena.conv.bias", hidden));
                        break;
                    case "out_filter_dense.weight":
                        Add(WeightTransforms.Plain(w, prefix + "hyena.out.weight"));
                        break;
                    case "out_filter_dense.bias":
                        Add(WeightTransforms.Plain(w, prefix + "hyena.out.bias"));
                        break;
                    case "filter.D":
                        Add(WeightValues.ToF32(w, prefix + "hyena.d"));
                        break;
                    case "filter.log_poles":
                        Add(RealAsComplex(w, prefix + "hyena.poles", MathF.Exp));
                        break;
                    case "filter.residues":
                        Add(RealAsComplex(w, prefix + "hyena.residues", static v => v));
                        break;
                    case "filter.h":
                        Add(ExpandFilter(w, prefix + "hyena.filter.weight", hidden));
                        break;
                    case "inner_mha_cls.Wqkv.weight":
                        Add(w.GatherRows(prefix + "attention.qkv.weight", SplitBlocks(heads, headDim)));
                        break;
                    case "inner_mha_cls.Wqkv.bias":
                        Add(WeightValues.ToF32(w, w.Name).GatherRows(prefix + "attention.qkv.bias", SplitBlocks(heads, headDim)));
                        break;
                    case "inner_mha_cls.out_proj.weight":
                        Add(WeightTransforms.Plain(w, prefix + "attention.o.weight"));
                        break;
                    case "inner_mha_cls.out_proj.bias":
                        Add(WeightTransforms.Plain(w, prefix + "attention.o.bias"));
                        break;
                    case "inner_mha_cls.rotary_emb.inv_freq":
                        Add(RopeFactors(w, prefix + "attention.rope_factors", config.RopeBase, headDim));
                        break;
                    default:
                        if (!suffix.StartsWith("mixer.", StringComparison.Ordinal))   // a stray TE module of the attention blocks (mixer.dense._extra_state)
                        {
                            throw new NotSupportedException($"evo2: unexpected tensor 'blocks.{index}.{suffix}'.");
                        }

                        break;
                }
            }
        }

        string a = Architecture + ".";
        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [CanonicalKeys.Architecture] = Architecture,
            [a + "layer_count"] = layers,
            [a + "hidden_size"] = hidden,
            [a + "norm_eps"] = config.Eps,
            [a + "block_kinds"] = kinds,
            [a + "attention.head_count"] = heads,
            [a + "rope.base"] = config.RopeBase,
            [a + "hyena.short_filter_length"] = shortFilter,
            [a + "mlp.activation"] = config.MlpActivation,
            [a + "context_length"] = config.ContextLength,
            [CanonicalKeys.BioSequenceAlphabet] = "dna",
        };
        if (config.RopeScalingFactor is { } factor and > 0)
        {
            md[a + "rope.freq_scale"] = 1 / factor;
        }

        if (config.ActivateFirstLayerOnly)
        {
            md[a + "mlp.activations"] = Enumerable.Range(0, layers).Select(i => i == 0 ? config.MlpActivation : "identity").ToArray();
        }

        CodePointVocabulary.Add(md, vocab, 0, Math.Min(AsciiEnd, vocab), UnknownId);
        return (weights, md);
    }

    /// <summary>
    /// The rows of a [3·hidden, ...] tensor reordered from vortex's interleave (row 3i + b is channel i of part b) into the blocks x2 | x1 | v
    /// (row b·hidden + i), lazily and in the stored type.
    /// </summary>
    private static WeightInfo Deinterleave(WeightInfo w, string name, int hidden)
    {
        long inner = w.Shape.Elements() / (3L * hidden);
        var shape = w.Shape;
        return WeightInfo.Derived(name, w.Type, shape, () => WeightTransforms.ReorderVHeads(w.ReadArray(), w.Type.ElementSize, 1, hidden, 3, inner));
    }

    /// <summary>A real [H, N] or [H, N, 1] tensor as complex [H, N, 2] f32 (map(x), 0).</summary>
    private static WeightInfo RealAsComplex(WeightInfo w, string name, Func<float, float> map)
    {
        long channels = w.Shape[0].Fixed, states = w.Shape[1].Fixed;
        return WeightInfo.Derived(name, DataType.F32, new Shape(channels, states, 2), () =>
        {
            var values = WeightValues.ReadFloats(w);
            var complex = new float[values.Length * 2];
            for (int i = 0; i < values.Length; i++)
            {
                complex[2 * i] = map(values[i]);
            }

            return WeightValues.ToBytes(complex);
        });
    }

    /// <summary>
    /// The explicit filter [G, 1, K] of an HCS / HCM block per channel [hidden, K] f32 (channel c uses group c / (hidden / G)), with tap K − 1 on the
    /// current row: vortex convolves K ≥ 128 taps by FFT (tap 0 on the current row), so those are reversed.
    /// </summary>
    private static WeightInfo ExpandFilter(WeightInfo w, string name, int hidden)
    {
        int groups = (int)w.Shape[0].Fixed;
        int taps = (int)w.Shape[w.Shape.Rank - 1].Fixed;
        if (hidden % groups != 0)
        {
            throw new InvalidDataException($"evo2: {w.Name} has {groups} filter groups for {hidden} channels.");
        }

        bool reverse = taps >= 128;
        return WeightInfo.Derived(name, DataType.F32, new Shape(hidden, taps), () =>
        {
            var filters = WeightValues.ReadFloats(w);
            var expanded = new float[(long)hidden * taps];
            int perGroup = hidden / groups;
            for (int c = 0; c < hidden; c++)
            {
                var source = filters.AsSpan(c / perGroup * taps, taps);
                var target = expanded.AsSpan(c * taps, taps);
                source.CopyTo(target);
                if (reverse)
                {
                    target.Reverse();
                }
            }

            return WeightValues.ToBytes(expanded);
        });
    }

    /// <summary>
    /// The <c>Rope</c> op's per-frequency divisors that make it rotate with the stored frequencies: θᵢ = position · base^(−2i/d) / factorᵢ, so
    /// factorᵢ = base^(−2i/d) / inv_freqᵢ.
    /// </summary>
    private static WeightInfo RopeFactors(WeightInfo w, string name, float ropeBase, int headDim)
    {
        int count = (int)w.Shape.Elements();
        if (count != headDim / 2)
        {
            throw new InvalidDataException($"evo2: {w.Name} has {count} frequencies for head size {headDim}.");
        }

        return WeightInfo.Derived(name, DataType.F32, new Shape(count), () =>
        {
            var stored = WeightValues.ReadFloats(w);
            var factors = new float[count];
            for (int i = 0; i < count; i++)
            {
                factors[i] = (float)(Math.Pow(ropeBase, -2.0 * i / headDim) / stored[i]);
            }

            return WeightValues.ToBytes(factors);
        });
    }

    /// <summary>The row blocks of the per-head q | k | v layout, in the order q (all heads) | k | v: source rows head · 3·d + part · d.</summary>
    private static IEnumerable<(long FirstRow, long Rows)> SplitBlocks(int heads, int headDim)
    {
        for (int part = 0; part < 3; part++)
        {
            for (int head = 0; head < heads; head++)
            {
                yield return ((long)(head * 3 + part) * headDim, headDim);
            }
        }
    }

    [GeneratedRegex(@"^blocks\.(\d+)\.(.+)$")]
    private static partial Regex BlockName();
}
