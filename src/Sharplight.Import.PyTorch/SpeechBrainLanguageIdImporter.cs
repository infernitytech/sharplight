using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.PyTorch;

/// <summary>
/// Importer for SpeechBrain's ECAPA-TDNN language identifiers (<c>speechbrain/lang-id-voxlingua107-ecapa</c>, #2872): a folder with <c>hyperparams.yaml</c>,
/// <c>embedding_model.ckpt</c> (the ECAPA-TDNN encoder), <c>classifier.ckpt</c> (the x-vector classifier head) and <c>label_encoder.txt</c> (the languages,
/// <c>'en: English' => 20</c>), read with the restricted unpickler → canonical <c>ecapa_language_id</c> (documented on <c>EcapaLanguageIdentifierAdapter</c>).
/// The layer sizes come from the tensors, the dilations and the front end (<c>n_mels</c>, <c>sample_rate</c>, <c>n_fft</c>, <c>win_length</c> /
/// <c>hop_length</c> in ms) from <c>hyperparams.yaml</c> with SpeechBrain's defaults. SpeechBrain's module wrappers (<c>conv.conv</c>, <c>norm.norm</c>,
/// <c>linear.w</c>) are unwrapped to the canonical names.
/// </summary>
public sealed partial class SpeechBrainLanguageIdImporter : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "speechbrain-language-id";

    private const string Architecture = "ecapa_language_id";
    private const string HyperParametersName = "hyperparams.yaml";
    private const string EncoderName = "embedding_model.ckpt";
    private const string ClassifierName = "classifier.ckpt";
    private const string LabelsName = "label_encoder.txt";

    private readonly TorchCheckpointOptions _options;

    /// <summary>Creates the importer.</summary>
    /// <param name="torch">The configured pickle limits (<see cref="TorchCheckpointOptions"/> from the container), or <see langword="null"/> for the defaults.</param>
    public SpeechBrainLanguageIdImporter(TorchCheckpointOptions? torch = null)
    {
        _options = TorchCheckpointOptions.With(torch, unwrapStateDict: false);
    }

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 10;

    /// <inheritdoc/>
    /// <remarks>Recognizes what <see cref="CanOpen"/> accepts (the folder layout and the encoder class in <c>hyperparams.yaml</c>); nothing else is checked before the import.</remarks>
    public ModelInspection? Inspect(ModelInspectionSource source)
        => source.Path is { } path && CanOpen(path)
            ? new ModelInspection { Format = Format, Kind = ModelKinds.SpokenLanguageIdentification, Support = SupportLevel.Supported }
            : null;

    /// <inheritdoc/>
    public bool CanOpen(string path)
    {
        string folder = FolderOf(path);
        string yaml = Path.Combine(folder, HyperParametersName);
        if (!File.Exists(yaml) || !File.Exists(Path.Combine(folder, EncoderName)) || !File.Exists(Path.Combine(folder, ClassifierName))
            || !File.Exists(Path.Combine(folder, LabelsName)))
        {
            return false;
        }

        try
        {
            string text = File.ReadAllText(yaml);
            return text.Contains("ECAPA_TDNN", StringComparison.Ordinal) && text.Contains("Xvector.Classifier", StringComparison.Ordinal);
        }
        catch (IOException)
        {
            return false;
        }
    }

    // The folder of the downloaded repository, also when one of its files is given.
    private static string FolderOf(string path) => Directory.Exists(path) ? path : Path.GetDirectoryName(Path.GetFullPath(path)) ?? path;

    /// <summary>Opens a SpeechBrain language identifier.</summary>
    /// <param name="path">The folder, or one of its files.</param>
    /// <returns>The canonical source; it owns the memory-mapped checkpoints.</returns>
    /// <exception cref="NotSupportedException">The folder is not an ECAPA-TDNN language identifier, its tensors are not float32 or its front end has settings Sharplight does not implement.</exception>
    public ModelSource Open(string path)
    {
        string folder = FolderOf(path);
        var yaml = FlatYaml.Read(Path.Combine(folder, HyperParametersName));
        using var scope = new ImporterScope();
        var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
        AddCheckpoint(weights, scope.Own(TorchCheckpointFile.Open(Path.Combine(folder, EncoderName), _options)), "encoder.");
        AddCheckpoint(weights, scope.Own(TorchCheckpointFile.Open(Path.Combine(folder, ClassifierName), _options)), "classifier.");
        string[] labels = ReadLabels(Path.Combine(folder, LabelsName));
        var metadata = HyperParameters(weights, yaml, labels.Length);
        metadata[CanonicalKeys.Architecture] = Architecture;
        metadata[CanonicalKeys.Name] = Path.GetFileName(Path.TrimEndingDirectorySeparator(Path.GetFullPath(folder)));
        metadata[CanonicalKeys.ClassifierLabels] = labels;
        return new ModelSource
        {
            Format = FormatName,
            Architecture = Architecture,
            Metadata = metadata,
            Weights = weights,
            OwnedResources = scope.Complete(),
            Path = folder,
        };
    }

    // The checkpoint's float32 tensors under prefix with SpeechBrain's wrapper modules unwrapped (conv.conv.weight → conv.weight, norm.norm.* → norm.*,
    // linear.w.weight → linear.weight, DNN.block_i → blocks.i); the batch norms' counters are dropped.
    private static void AddCheckpoint(Dictionary<string, WeightInfo> weights, TorchCheckpointFile file, string prefix)
    {
        foreach (var (key, entry) in file.Tensors)
        {
            if (key.EndsWith(".num_batches_tracked", StringComparison.Ordinal))
            {
                continue;
            }

            if (entry.DType != TorchDType.Float32 || entry.Permutation is not null)
            {
                throw new NotSupportedException($"{prefix}{key}: not a contiguous float32 tensor.");
            }

            string name = prefix + Wrapper().Replace(Block().Replace(key, "blocks.$1."), ".");
            weights[name] = new WeightInfo
            {
                Name = name,
                Type = DataType.F32,
                Shape = new Shape(entry.Shape.Select(d => (Dim)d)),
                Source = file.Source(entry),
            };
        }
    }

    // The language codes in class order from lines "'en: English' => 20" (the code before the colon, the whole label without one).
    private static string[] ReadLabels(string path)
    {
        var labels = new SortedDictionary<int, string>();
        foreach (string line in File.ReadLines(path))
        {
            var m = LabelLine().Match(line);
            if (!m.Success || m.Groups[1].Value == "starting_index")
            {
                continue;
            }

            string label = m.Groups[1].Value;
            int colon = label.IndexOf(':', StringComparison.Ordinal);
            labels[int.Parse(m.Groups[2].Value, CultureInfo.InvariantCulture)] = (colon > 0 ? label[..colon] : label).Trim();
        }

        if (labels.Count == 0 || labels.Keys.First() != 0 || labels.Keys.Last() != labels.Count - 1)
        {
            throw new NotSupportedException($"{path}: the labels are not numbered 0..n-1.");
        }

        return [.. labels.Values];
    }

    private static Dictionary<string, object> HyperParameters(Dictionary<string, WeightInfo> weights, Dictionary<string, string> yaml, int labelCount)
    {
        WeightInfo Weight(string name) => weights.TryGetValue(name, out var w) ? w : throw new NotSupportedException($"Not an ECAPA-TDNN language identifier: no '{name}'.");
        int Dim(string name, int axis) => (int)Weight(name).Shape[axis].Fixed;
        int Yaml(string key, int fallback) => yaml.TryGetValue(key, out var v) && int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out int i) ? i : fallback;

        foreach (var (key, unsupported) in (ReadOnlySpan<(string, string)>)[("deltas", "true"), ("context", "true"), ("std_norm", "true")])
        {
            if (yaml.TryGetValue(key, out var v) && v.Equals(unsupported, StringComparison.OrdinalIgnoreCase))
            {
                throw new NotSupportedException($"hyperparams.yaml: {key}: {v} is not supported (the front end is SpeechBrain's Fbank with sentence mean normalization).");
            }
        }

        int blocks = 1;
        while (weights.ContainsKey($"encoder.blocks.{blocks}.tdnn1.conv.weight"))
        {
            blocks++;
        }

        var channels = new List<int> { Dim("encoder.blocks.0.conv.weight", 0) };
        var kernels = new List<int> { Dim("encoder.blocks.0.conv.weight", 2) };
        for (int i = 1; i < blocks; i++)
        {
            channels.Add(Dim($"encoder.blocks.{i}.tdnn2.conv.weight", 0));
            kernels.Add(Dim($"encoder.blocks.{i}.res2net_block.blocks.0.conv.weight", 2));
        }

        channels.Add(Dim("encoder.mfa.conv.weight", 0));
        kernels.Add(Dim("encoder.mfa.conv.weight", 2));
        int[] dilations = yaml.TryGetValue("dilations", out var d)
            ? [.. d.Trim('[', ']').Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(v => int.Parse(v, CultureInfo.InvariantCulture))]
            : [1, .. Enumerable.Range(2, blocks - 1), 1];
        if (dilations.Length != channels.Count)
        {
            throw new NotSupportedException($"hyperparams.yaml: {dilations.Length} dilations for {channels.Count} encoder layers.");
        }

        int classifierBlocks = 0;
        while (weights.ContainsKey($"classifier.blocks.{classifierBlocks}.linear.weight"))
        {
            classifierBlocks++;
        }

        int melBins = Dim("encoder.blocks.0.conv.weight", 1);
        if (Yaml("n_mels", melBins) != melBins || Dim("classifier.out.weight", 0) != labelCount)
        {
            throw new NotSupportedException($"hyperparams.yaml: n_mels {Yaml("n_mels", melBins)} for a {melBins}-channel encoder, or {labelCount} labels for {Dim("classifier.out.weight", 0)} outputs.");
        }

        int sampleRate = Yaml("sample_rate", 16000);
        const string A = Architecture + ".";
        return new Dictionary<string, object>(StringComparer.Ordinal)
        {
            [A + "sample_rate"] = sampleRate,
            [A + "fft_size"] = Yaml("n_fft", 400),
            [A + "window_size"] = (int)Math.Round(sampleRate / 1000.0 * Yaml("win_length", 25)),
            [A + "hop_length"] = (int)Math.Round(sampleRate / 1000.0 * Yaml("hop_length", 10)),
            [A + "mel_bins"] = melBins,
            [A + "channels"] = channels.ToArray(),
            [A + "kernels"] = kernels.ToArray(),
            [A + "dilations"] = dilations,
            [A + "attention_channels"] = Dim("encoder.asp.tdnn.conv.weight", 0),
            [A + "res2net_scale"] = channels[1] / Dim("encoder.blocks.1.res2net_block.blocks.0.conv.weight", 1),
            [A + "se_channels"] = Dim("encoder.blocks.1.se_block.conv1.weight", 0),
            [A + "embedding"] = Dim("encoder.fc.weight", 0),
            [A + "classifier_blocks"] = classifierBlocks,
        };
    }

    [GeneratedRegex(@"\.(?:conv|norm|w)\.(?=(?:weight|bias|running_mean|running_var)$)")]
    private static partial Regex Wrapper();

    [GeneratedRegex(@"DNN\.block_(\d+)\.")]
    private static partial Regex Block();

    [GeneratedRegex(@"^'(.*)'\s*=>\s*(\d+)\s*$")]
    private static partial Regex LabelLine();
}
