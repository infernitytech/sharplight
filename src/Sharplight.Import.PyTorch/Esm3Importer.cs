using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.PyTorch;

/// <summary>
/// Importer for ESM3-open (#1852: biohub/esm3-sm-open-v1, formerly EvolutionaryScale/esm3-sm-open-v1; the <c>esm</c> package's
/// <c>data/weights/esm3_sm_open_v1.pth</c>, a raw torch state dict of <c>esm.models.esm3.ESM3</c>) → the canonical bidirectional <c>decoder</c> of a
/// <c>bio-sequence</c> model, the sequence track only: embeddings, masked predictions and variant scores through <c>IBioSequenceModel</c>, like ESM C.
/// </summary>
/// <remarks>
/// <para>
/// The trunk is ESM C's block (<c>UnifiedTransformerBlock</c>): a biased LayerNorm and a fused bias-free q | k | v projection
/// (<c>attn.layernorm_qkv.0</c> / <c>.1</c>, split into q / k / v), full-width bias-free q / k LayerNorms (<c>attn.q_ln</c> / <c>k_ln</c>), rotary
/// embeddings over the whole head (rotate-half, base 10000), a biased LayerNorm and a fused SwiGLU projection (<c>ffn.0</c> / <c>ffn.1</c>: gate | up,
/// split), <c>ffn.3</c> down, every sub-layer output divided by √(layers / 36), a bias-free final LayerNorm (<c>transformer.norm</c>). The sequence
/// head (<c>output_heads.sequence_head</c>: Linear, GELU, LayerNorm, Linear, 64 rows for 33 tokens) becomes <c>mlm_head.*</c>.
/// </para>
/// <para>
/// ESM3 sums one embedding per track. With the sequence track alone the package fills the others with fixed tokens that depend only on the sequence
/// token (<c>ESM3.forward</c>): structure token mask (BOS / EOS / pad / chain break where the sequence has them), secondary structure / SASA pad,
/// function pad (8 × <c>function_embed</c> row 0, concatenated), residue annotations pad (an <c>EmbeddingBag</c> padding index: zero), average pLDDT 1
/// and per-residue pLDDT 0 (RBF-encoded into 16 bins, then <c>plddt_projection</c> / <c>structure_per_res_plddt_projection</c>). The importer folds all
/// of them into the token embedding table, row by row in the package's order of addition, so the result is exact. Block 0's geometric attention
/// (<c>geom_attn</c>) needs backbone frames: without coordinates every frame is masked and the package zeroes its output (<c>mask_and_zero_frameless</c>,
/// bias-free <c>out_proj</c>), so it is dropped together with the structure / secondary structure / SASA / function / residue heads. Structure,
/// function and coordinate conditioning (the multi-track model, the VQ-VAE structure encoder / decoder, the function decoder) are not imported.
/// </para>
/// <para>Tokenizer: the package's <c>EsmSequenceTokenizer</c> (33 tokens, ESM C's), as tokenizer model <c>greedy</c> with <c>&lt;cls&gt;</c> … <c>&lt;eos&gt;</c> around each sequence.</para>
/// </remarks>
internal sealed partial class Esm3Importer : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "esm3";

    private const string Architecture = "decoder";
    private const string Prefix = "decoder.";

    // The esm package's ESM3 constants (esm/utils/constants/esm3.py) for the folded track embeddings.
    private const int SequenceBos = 0;
    private const int SequencePad = 1;
    private const int SequenceEos = 2;
    private const int SequenceChainBreak = 31;
    private const int StructureMask = 4096;
    private const int StructureEos = 4097;
    private const int StructureBos = 4098;
    private const int StructurePad = 4099;
    private const int StructureChainBreak = 4100;
    private const int Ss8Pad = 0;
    private const int SasaPad = 0;
    private const int InterProPad = 0;
    private const int FunctionDepth = 8;
    private const int PlddtBins = 16;
    private const float AveragePlddt = 1f;
    private const float PerResiduePlddt = 0f;
    private const double ResidualScaleLayers = 36.0;
    private const int ContextLength = 2048;

    private const int TypeNormal = 1;
    private const int TypeControl = 3;

    // EsmSequenceTokenizer's vocabulary in id order (esm/tokenization/sequence_tokenizer.py), the same as ESM C's tokenizer.json.
    private static readonly string[] s_tokens =
    [
        "<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K", "Q", "N", "F", "Y", "M", "H", "W", "C",
        "X", "B", "U", "Z", "O", ".", "-", "|", "<mask>",
    ];

    private static readonly HashSet<string> s_controls = new(StringComparer.Ordinal) { "<cls>", "<pad>", "<eos>", "<unk>", "|", "<mask>" };

    private static readonly IReadOnlyDictionary<string, string> s_heads = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["transformer.norm.weight"] = "output_norm.weight",
        ["output_heads.sequence_head.0.weight"] = "mlm_head.dense.weight",
        ["output_heads.sequence_head.0.bias"] = "mlm_head.dense.bias",
        ["output_heads.sequence_head.2.weight"] = "mlm_head.norm.weight",
        ["output_heads.sequence_head.2.bias"] = "mlm_head.norm.bias",
        ["output_heads.sequence_head.3.weight"] = "mlm_head.decoder.weight",
        ["output_heads.sequence_head.3.bias"] = "mlm_head.decoder.bias",
    };

    private static readonly IReadOnlyDictionary<string, string> s_layer = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["attn.layernorm_qkv.0.weight"] = "input_norm.weight",
        ["attn.layernorm_qkv.0.bias"] = "input_norm.bias",
        ["attn.q_ln.weight"] = "attention.q_norm.weight",
        ["attn.k_ln.weight"] = "attention.k_norm.weight",
        ["attn.out_proj.weight"] = "attention.o.weight",
        ["ffn.0.weight"] = "post_attention_norm.weight",
        ["ffn.0.bias"] = "post_attention_norm.bias",
        ["ffn.3.weight"] = "mlp.down.weight",
    };

    [GeneratedRegex(@"^transformer\.blocks\.(\d+)\.(.+)$")]
    private static partial Regex BlockName();

    private readonly TorchCheckpointOptions _options;

    /// <summary>Creates the importer.</summary>
    /// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
    public Esm3Importer(TorchCheckpointOptions? torch = null)
    {
        _options = TorchCheckpointOptions.With(torch, unwrapStateDict: false);
    }

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 10;

    /// <inheritdoc/>
    public ModelInspection? Inspect(ModelInspectionSource source)
        => source.Path is { } path && CanOpen(path)
            ? new ModelInspection { Format = Format, Kind = ModelKinds.BioSequence, Support = SupportLevel.Supported }
            : null;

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
            return IsEsm3(file.Tensors.Keys);
        }
        catch (Exception e) when (e is InvalidDataException or UnsafePickleException or NotSupportedException or IOException)
        {
            return false;
        }
    }

    /// <summary>Opens an ESM3 checkpoint.</summary>
    /// <param name="path">The <c>.pth</c> file, or the downloaded repository (the trunk in <c>data/weights/esm3_*.pth</c>).</param>
    /// <returns>The canonical source; it owns the memory-mapped file.</returns>
    /// <exception cref="NotSupportedException">The file is not an ESM3 checkpoint.</exception>
    public ModelSource Open(string path)
    {
        string checkpoint = CheckpointOf(path) ?? throw new NotSupportedException($"{path}: no ESM3 checkpoint (esm3_*.pth) found.");
        using var scope = new ImporterScope();
        var file = scope.Own(TorchCheckpointFile.Open(checkpoint, _options));
        if (!IsEsm3(file.Tensors.Keys))
        {
            throw new NotSupportedException($"{Path.GetFileName(checkpoint)}: not an ESM3 checkpoint (no encoder.sequence_embed / geometric attention).");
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

        var (weights, metadata) = Map(raw);
        metadata[CanonicalKeys.Name] = NameOf(checkpoint);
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

    // The trunk .pth of a downloaded repository (data/weights/esm3_*.pth, or one beside it), or the file itself. The structure encoder / decoder and
    // function decoder files (esm3_structure_encoder_v0.pth, ...) are not trunks.
    private static string? CheckpointOf(string path)
    {
        if (Directory.Exists(path))
        {
            var candidates = new[] { Path.Combine(path, "data", "weights"), path }
                .Where(Directory.Exists)
                .SelectMany(dir => Directory.GetFiles(dir, "esm3*.pth"))
                .Where(IsTrunkName)
                .ToArray();
            return candidates.Length == 1 ? candidates[0] : null;
        }

        return File.Exists(path) && Path.GetExtension(path).Equals(".pth", StringComparison.OrdinalIgnoreCase) ? path : null;
    }

    private static bool IsTrunkName(string file)
    {
        string name = Path.GetFileNameWithoutExtension(file);
        return !name.Contains("_encoder", StringComparison.Ordinal) && !name.Contains("_decoder", StringComparison.Ordinal);
    }

    private static bool IsEsm3(IEnumerable<string> names)
    {
        bool sequence = false, structure = false, geometric = false;
        foreach (string name in names)
        {
            sequence |= name == "encoder.sequence_embed.weight";
            structure |= name == "encoder.structure_tokens_embed.weight";
            geometric |= name.StartsWith("transformer.blocks.", StringComparison.Ordinal) && name.Contains(".geom_attn.", StringComparison.Ordinal);
        }

        return sequence && structure && geometric;
    }

    // The repository folder's name (…/esm3-sm-open-v1/data/weights/esm3_sm_open_v1.pth → esm3-sm-open-v1), else the file name.
    private static string NameOf(string checkpoint)
    {
        var dir = new DirectoryInfo(Path.GetDirectoryName(Path.GetFullPath(checkpoint))!);
        if (dir.Name == "weights" && dir.Parent is { Name: "data", Parent: { } repository })
        {
            return repository.Name;
        }

        return Path.GetFileNameWithoutExtension(checkpoint);
    }

    private static (Dictionary<string, WeightInfo> Weights, Dictionary<string, object> Metadata) Map(Dictionary<string, WeightInfo> raw)
    {
        var sequenceEmbed = Require(raw, "encoder.sequence_embed.weight");
        int hidden = (int)sequenceEmbed.Shape[1].Fixed;
        var qkv0 = Require(raw, "transformer.blocks.0.attn.layernorm_qkv.1.weight");
        bool fullWidthNorm = Require(raw, "transformer.blocks.0.attn.q_ln.weight").Shape[0].Fixed == hidden;
        if (qkv0.Shape[0].Fixed != 3L * hidden || !fullWidthNorm)
        {
            throw new InvalidDataException($"esm3: unexpected attention shapes (q | k | v {qkv0.Shape}, hidden {hidden}).");
        }

        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        void Add(WeightInfo w) => weights[w.Name] = w;
        var layers = new SortedSet<int>();
        int ffn = 0;
        foreach (var (key, w) in raw)
        {
            if (s_heads.TryGetValue(key, out var head))
            {
                Add(WeightTransforms.Plain(w, head));
                continue;
            }

            var m = BlockName().Match(key);
            if (!m.Success)
            {
                continue;   // track embeddings (folded below) and the other tracks' heads
            }

            int index = int.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
            string suffix = m.Groups[2].Value;
            string prefix = $"layers.{index}.";
            layers.Add(index);
            if (s_layer.TryGetValue(suffix, out var canonical))
            {
                Add(WeightTransforms.Plain(w, prefix + canonical));
            }
            else if (suffix == "attn.layernorm_qkv.1.weight")
            {
                Add(w.RowSlice(prefix + "attention.q.weight", 0, hidden));
                Add(w.RowSlice(prefix + "attention.k.weight", hidden, hidden));
                Add(w.RowSlice(prefix + "attention.v.weight", 2L * hidden, hidden));
            }
            else if (suffix == "ffn.1.weight")
            {
                ffn = (int)(w.Shape[0].Fixed / 2);
                Add(w.RowSlice(prefix + "mlp.gate.weight", 0, ffn));
                Add(w.RowSlice(prefix + "mlp.up.weight", ffn, ffn));
            }
            else if (!suffix.StartsWith("geom_attn.", StringComparison.Ordinal))
            {
                throw new NotSupportedException($"esm3: unexpected tensor '{key}'.");
            }
        }

        if (!weights.ContainsKey("mlm_head.decoder.weight") || !weights.ContainsKey("output_norm.weight"))
        {
            throw new InvalidDataException("esm3: the checkpoint has no sequence head or final norm.");
        }

        Add(TokenEmbedding(raw, sequenceEmbed, hidden));
        int layerCount = layers.Count;
        if (layerCount == 0 || layers.Max != layerCount - 1)
        {
            throw new InvalidDataException("esm3: the transformer blocks are not numbered 0 … n-1.");
        }

        // MultiHeadAttention's head size: the package builds ESM3 with d_model / n_heads = 64 (esm3_sm_open_v1: 1536 / 24).
        const int HeadSize = 64;
        if (hidden % HeadSize != 0)
        {
            throw new InvalidDataException($"esm3: hidden size {hidden} is not a multiple of the head size {HeadSize}.");
        }

        var md = new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [CanonicalKeys.Architecture] = Architecture,
            [CanonicalKeys.SourceArchitecture] = FormatName,
            [Prefix + "layer_count"] = layerCount,
            [Prefix + "hidden_size"] = hidden,
            [Prefix + "ffn_hidden_size"] = ffn,
            [Prefix + "norm_eps"] = 1e-5f,
            [Prefix + "norm.type"] = "layer",
            [Prefix + "attention.head_count"] = hidden / HeadSize,
            [Prefix + "attention.kv_head_count"] = hidden / HeadSize,
            [Prefix + "attention.head_dim"] = HeadSize,
            [Prefix + "attention.causal"] = false,
            [Prefix + "attention.qk_norm_type"] = "layer",
            [Prefix + "attention.qk_norm_eps"] = 1e-5f,
            [Prefix + "rope.dim"] = HeadSize,
            [Prefix + "rope.base"] = 10000f,
            [Prefix + "rope.style"] = "neox",
            [Prefix + "mlp.activation"] = "silu",
            [Prefix + "residual.scale"] = (float)(1.0 / Math.Sqrt(layerCount / ResidualScaleLayers)),
            [Prefix + "context_length"] = ContextLength,
            [CanonicalKeys.BioSequenceAlphabet] = "protein",
        };
        AddTokenizer(md);
        return (weights, md);
    }

    private static WeightInfo Require(Dictionary<string, WeightInfo> raw, string name)
        => raw.TryGetValue(name, out var w) ? w : throw new InvalidDataException($"esm3: tensor '{name}' is missing.");

    /// <summary>
    /// The sequence embedding with the other tracks' fixed embeddings of a sequence-only input added per token (see the remarks), in the order
    /// <c>EncodeInputs.forward</c> adds them: sequence, average pLDDT, per-residue pLDDT, structure, SS8, SASA, function (residue annotations: zero).
    /// </summary>
    private static WeightInfo TokenEmbedding(Dictionary<string, WeightInfo> raw, WeightInfo sequenceEmbed, int hidden)
    {
        var structure = Require(raw, "encoder.structure_tokens_embed.weight");
        var ss8 = Require(raw, "encoder.ss8_embed.weight");
        var sasa = Require(raw, "encoder.sasa_embed.weight");
        var plddt = Require(raw, "encoder.plddt_projection.weight");
        var plddtBias = Require(raw, "encoder.plddt_projection.bias");
        var perResidue = Require(raw, "encoder.structure_per_res_plddt_projection.weight");
        var perResidueBias = Require(raw, "encoder.structure_per_res_plddt_projection.bias");
        var functions = Enumerable.Range(0, FunctionDepth).Select(k => Require(raw, $"encoder.function_embed.{k}.weight")).ToArray();
        int rows = (int)sequenceEmbed.Shape[0].Fixed;
        return WeightInfo.Derived("token_embedding.weight", DataType.F32, new Shape(rows, hidden), () =>
        {
            var table = WeightValues.ReadFloats(sequenceEmbed);
            var average = Project(plddt, plddtBias, Rbf(AveragePlddt), hidden);
            var residue = Project(perResidue, perResidueBias, Rbf(PerResiduePlddt), hidden);
            var ss8Row = Row(ss8, Ss8Pad, hidden);
            var sasaRow = Row(sasa, SasaPad, hidden);
            var function = new float[hidden];
            int width = hidden / FunctionDepth;
            for (int k = 0; k < FunctionDepth; k++)
            {
                if (functions[k].Shape[1].Fixed != width)
                {
                    throw new InvalidDataException($"esm3: function embedding {k} is {functions[k].Shape}, expected {width} columns.");
                }

                Row(functions[k], InterProPad, width).CopyTo(function, k * width);
            }

            var structureRows = new Dictionary<int, float[]>();
            for (int t = 0; t < rows; t++)
            {
                int token = t switch
                {
                    SequenceBos => StructureBos,
                    SequencePad => StructurePad,
                    SequenceEos => StructureEos,
                    SequenceChainBreak => StructureChainBreak,
                    _ => StructureMask,
                };
                if (!structureRows.TryGetValue(token, out var structureRow))
                {
                    structureRows[token] = structureRow = Row(structure, token, hidden);
                }

                var row = table.AsSpan(t * hidden, hidden);
                for (int i = 0; i < hidden; i++)
                {
                    row[i] = row[i] + average[i] + residue[i] + structureRow[i] + ss8Row[i] + sasaRow[i] + function[i];
                }
            }

            return WeightValues.ToBytes(table);
        });
    }

    private static float[] Row(WeightInfo w, int row, int width) => WeightValues.ReadFloats(w, (long)row * width, width);

    // esm.utils.misc.rbf(value, 0, 1, 16): exp(-((value - centre) / (1 / 16))²) at 16 evenly spaced centres (torch.linspace(0, 1, 16)).
    private static float[] Rbf(float value)
    {
        var encoded = new float[PlddtBins];
        float step = 1f / (PlddtBins - 1);
        for (int i = 0; i < PlddtBins; i++)
        {
            // torch.linspace fills the first half forwards from the start and the second half backwards from the end.
            float centre = i < PlddtBins / 2 ? i * step : 1f - (step * (PlddtBins - 1 - i));
            float z = (value - centre) / (1f / PlddtBins);
            encoded[i] = MathF.Exp(-(z * z));
        }

        return encoded;
    }

    private static float[] Project(WeightInfo weight, WeightInfo bias, float[] input, int hidden)
    {
        var w = WeightValues.ReadFloats(weight);
        var result = WeightValues.ReadFloats(bias);
        if (w.Length != (long)hidden * input.Length || result.Length != hidden)
        {
            throw new InvalidDataException($"esm3: {weight.Name} is {weight.Shape}, expected [{hidden}, {input.Length}].");
        }

        for (int o = 0; o < hidden; o++)
        {
            float sum = 0;
            for (int i = 0; i < input.Length; i++)
            {
                sum += w[(o * input.Length) + i] * input[i];
            }

            result[o] += sum;
        }

        return result;
    }

    private static void AddTokenizer(Dictionary<string, object> md)
    {
        md[CanonicalKeys.TokenizerModel] = "greedy";
        md[CanonicalKeys.TokenizerTokens] = s_tokens;
        md[CanonicalKeys.TokenizerTokenTypes] = s_tokens.Select(t => s_controls.Contains(t) ? TypeControl : TypeNormal).ToArray();
        md[CanonicalKeys.TokenizerAddBos] = true;
        md[CanonicalKeys.TokenizerAddEos] = true;
        md[CanonicalKeys.TokenizerBosId] = SequenceBos;
        md[CanonicalKeys.TokenizerClassifierId] = SequenceBos;
        md[CanonicalKeys.TokenizerEosId] = SequenceEos;
        md[CanonicalKeys.TokenizerSeparatorId] = SequenceEos;
        md[CanonicalKeys.TokenizerPadId] = SequencePad;
        md[CanonicalKeys.TokenizerUnkId] = 3;
        md[CanonicalKeys.TokenizerMaskId] = Array.IndexOf(s_tokens, "<mask>");
    }
}
