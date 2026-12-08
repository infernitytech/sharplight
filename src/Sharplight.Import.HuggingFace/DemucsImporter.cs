using System.Buffers.Binary;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Importer for Demucs models in the demucs package's Hub layout (<c>demucs.hf</c>, adefossez/HTDemucs, HTDemucs-ft, HTDemucs-6s): a folder with the bag definition
/// <c>&lt;name&gt;.yaml</c> (<c>models</c>: signatures, optional <c>weights</c>: per model the weight of each stem) and one <c>&lt;signature&gt;.safetensors</c> per model whose
/// metadata holds the model class (<c>klass</c>) and its constructor arguments (<c>args</c>, <c>kwargs</c> as JSON). → canonical <c>demucs</c> (documented on
/// <c>DemucsAdapter</c>; the hyper-parameters and weights through <see cref="DemucsHfMapping"/>). A bag of several models (<c>htdemucs_ft</c>: one fine-tuned model per stem)
/// keeps model <c>i</c>'s weights below <c>models.{i}.</c> and the weight matrix as <c>demucs.bag.weights</c>; the adapter runs every model and mixes their estimates.
/// </summary>
/// <remarks>
/// Only <c>demucs.htdemucs.HTDemucs</c> models with the options <see cref="DemucsHfMapping"/> supports, all of the same shape, are read; quantized exports (a
/// <c>structure</c> entry: diffq packed states) and the older Demucs / HDemucs classes are not. A single <c>.safetensors</c> file of this form opens as one model.
/// Nothing in the files is executed: the metadata is JSON.
/// </remarks>
/// <param name="options">Import options, or <see langword="null"/> for the defaults.</param>
public sealed partial class DemucsImporter(HuggingFaceImportOptions? options = null) : IModelImporter
{
    /// <summary>The format id.</summary>
    public const string FormatName = "demucs";

    private const string HtDemucsClass = "demucs.htdemucs.HTDemucs";

    /// <inheritdoc/>
    public string Format => FormatName;

    /// <inheritdoc/>
    public int Priority => 20;

    /// <inheritdoc/>
    /// <remarks>Recognizes what <see cref="CanOpen"/> accepts and reports its kind from the folder layout; nothing else is checked before the import.</remarks>
    public ModelInspection? Inspect(ModelInspectionSource source)
        => source.Path is { } path && CanOpen(path) ? new ModelInspection { Format = Format, Kind = ModelKinds.AudioSeparation, Support = SupportLevel.Supported } : null;

    /// <inheritdoc/>
    public bool CanOpen(string path)
    {
        try
        {
            return Find(path) is not null;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException or JsonException or InvalidDataException or FormatException)
        {
            return false;
        }
    }

    /// <summary>Opens a Demucs model folder (or its bag yaml / single safetensors file).</summary>
    /// <param name="path">The folder, its <c>.yaml</c> bag definition or one model's <c>.safetensors</c> file.</param>
    /// <returns>The canonical source; it owns the memory-mapped weights.</returns>
    /// <exception cref="NotSupportedException">The files are not a supported Demucs model.</exception>
    public ModelSource Open(string path)
    {
        options ??= HuggingFaceImportOptions.Default;
        var (name, files, bagWeights) = Find(path) ?? throw new NotSupportedException($"'{path}' is not a Demucs model (a bag .yaml with one .safetensors per model, demucs.hf layout).");
        var mapping = new DemucsHfMapping();
        var opened = new List<SafetensorsFile>();
        try
        {
            IReadOnlyDictionary<string, object>? hyper = null;
            var weights = new Dictionary<string, WeightInfo>(StringComparer.Ordinal);
            string[]? sources = null;
            for (int m = 0; m < files.Count; m++)
            {
                var file = SafetensorsFile.Open(files[m]);
                opened.Add(file);
                using var config = Config(file.Metadata, files[m]);
                if (mapping.Validate(config).ToList() is { Count: > 0 } problems)
                {
                    throw new NotSupportedException($"{name}: {string.Join(" ", problems)}");
                }

                var mapped = mapping.MapHyperParameters(config, options);
                if (hyper is null)
                {
                    hyper = mapped;
                    sources = config.GetStringArray("sources");
                }
                else if (mapped.Count != hyper.Count || mapped.Any(kv => !hyper.TryGetValue(kv.Key, out var v) || !Equals(v, kv.Value)))
                {
                    throw new NotSupportedException($"{name}: the models of the bag differ in shape ({Path.GetFileName(files[0])}, {Path.GetFileName(files[m])}); only bags of equal models are supported.");
                }

                string prefix = files.Count > 1 ? $"models.{m}." : "";
                foreach (var (k, w) in mapping.MapWeights(config, file.Tensors, options))
                {
                    weights[prefix + k] = prefix.Length == 0 ? w : w.As(prefix + k);
                }
            }

            int stems = sources?.Length ?? 4;
            var md = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                [CanonicalKeys.Architecture] = mapping.Architecture,
                [CanonicalKeys.Name] = name,
                [CanonicalKeys.SourceArchitecture] = "htdemucs",
            };
            foreach (var (k, v) in hyper!)
            {
                md[k] = v;
            }

            if (files.Count > 1)
            {
                var rows = bagWeights ?? [.. Enumerable.Range(0, files.Count).Select(_ => Enumerable.Repeat(1f, stems).ToArray())];
                if (rows.Length != files.Count || rows.Any(r => r.Length != stems))
                {
                    throw new NotSupportedException($"{name}: the bag's weights must have one row of {stems} stem weights per model ({files.Count}).");
                }

                for (int s = 0; s < stems; s++)
                {
                    if (rows.Sum(r => r[s]) <= 0)
                    {
                        throw new NotSupportedException($"{name}: no model of the bag has a positive weight for stem {s}.");
                    }
                }

                md[mapping.Architecture + ".bag.weights"] = string.Join(';', rows.Select(r => string.Join(',', r.Select(w => w.ToString("R", CultureInfo.InvariantCulture)))));
            }

            return new ModelSource
            {
                Format = FormatName,
                Architecture = mapping.Architecture,
                Metadata = md,
                Weights = weights,
                OwnedResources = [.. opened],
                Path = path,
            };
        }
        catch
        {
            foreach (var file in opened)
            {
                file.Dispose();
            }

            throw;
        }
    }

    // The model name, its safetensors files in bag order and the bag weights (null: all 1) of a folder, yaml or safetensors path; null when it is not this layout.
    private static (string Name, IReadOnlyList<string> Files, float[][]? Weights)? Find(string path)
    {
        if (File.Exists(path) && path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            if (!IsHtDemucs(path))
            {
                return null;
            }

            // A file of a bag opens as the bag when the folder's yaml lists it.
            string dir = Path.GetDirectoryName(Path.GetFullPath(path))!;
            string signature = Path.GetFileNameWithoutExtension(path);
            foreach (string yaml in Directory.EnumerateFiles(dir, "*.yaml").Order(StringComparer.Ordinal))
            {
                if (ReadBag(yaml) is { } bag && bag.Models.Contains(signature) && Bag(yaml, bag) is { } found)
                {
                    return found;
                }
            }

            return (signature, [path], null);
        }

        if (File.Exists(path) && path.EndsWith(".yaml", StringComparison.OrdinalIgnoreCase))
        {
            return ReadBag(path) is { } bag ? Bag(path, bag) : null;
        }

        if (!Directory.Exists(path))
        {
            return null;
        }

        foreach (string yaml in Directory.EnumerateFiles(path, "*.yaml").Order(StringComparer.Ordinal))
        {
            if (ReadBag(yaml) is { } bag && Bag(yaml, bag) is { } found)
            {
                return found;
            }
        }

        return null;
    }

    private static (string Name, IReadOnlyList<string> Files, float[][]? Weights)? Bag(string yaml, (string[] Models, float[][]? Weights, double? Segment) bag)
    {
        string dir = Path.GetDirectoryName(Path.GetFullPath(yaml))!;
        var files = bag.Models.Select(sig => Path.Combine(dir, sig + ".safetensors")).ToList();
        if (files.Count == 0 || !files.All(File.Exists) || !IsHtDemucs(files[0]))
        {
            return null;
        }

        return (Path.GetFileNameWithoutExtension(yaml), files, bag.Weights);
    }

    // The bag definition: `models` (signatures), optional `weights` ([models][stems]) and `segment`, as the demucs package's export writes them (flow lists, or block
    // lists of signatures). Returns null for other yaml files.
    private static (string[] Models, float[][]? Weights, double? Segment)? ReadBag(string yaml)
    {
        var info = new FileInfo(yaml);
        if (info.Length > 64 * 1024)
        {
            return null;
        }

        var entries = new Dictionary<string, string>(StringComparer.Ordinal);
        string? key = null;
        foreach (string raw in File.ReadAllLines(yaml))
        {
            string line = raw.Split('#')[0].TrimEnd();
            if (line.Length == 0)
            {
                continue;
            }

            if (!char.IsWhiteSpace(line[0]) && line[0] != '-' && line[0] != ']' && TopKey().Match(line) is { Success: true } top)
            {
                key = top.Groups[1].Value;
                entries[key] = top.Groups[2].Value.Trim();
            }
            else if (key is not null)
            {
                entries[key] += "\n" + line.Trim();
            }
        }

        if (!entries.TryGetValue("models", out string? modelsText))
        {
            return null;
        }

        string[]? models = modelsText.TrimStart().StartsWith('[')
            ? FlowList(modelsText)?.AsArray().Select(n => n!.ToString()).ToArray()
            : [.. modelsText.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(l => l.Trim()).Where(l => l.StartsWith('-')).Select(l => l[1..].Trim().Trim('\'', '"'))];
        if (models is not { Length: > 0 } || models.Any(m => m.Length == 0 || m.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0 || m.Contains("..", StringComparison.Ordinal)))
        {
            return null;
        }

        float[][]? weights = null;
        if (entries.TryGetValue("weights", out string? weightsText) && weightsText.Trim() is { Length: > 0 } wt && wt != "null")
        {
            weights = FlowList(wt) is JsonArray rows
                ? [.. rows.Select(r => r!.AsArray().Select(v => (float)v!.GetValue<double>()).ToArray())]
                : throw new NotSupportedException($"{yaml}: unsupported weights entry.");
        }

        double? segment = entries.TryGetValue("segment", out string? segmentText) && double.TryParse(segmentText, NumberStyles.Float, CultureInfo.InvariantCulture, out double sv) ? sv : null;
        if (segment is not null)
        {
            throw new NotSupportedException($"{yaml}: a bag segment (overriding the models' own) is not supported.");
        }

        return (models, weights, segment);
    }

    // A YAML flow list of numbers and (quoted) strings as JSON: single quotes become double quotes, "1." becomes "1.0".
    private static JsonNode? FlowList(string text)
    {
        string json = BareNumber().Replace(text.Replace('\'', '"'), "$1.0");
        return JsonNode.Parse(json, documentOptions: new JsonDocumentOptions { AllowTrailingCommas = true });
    }

    // Whether the safetensors header's metadata names the HTDemucs class (reads the header only).
    private static bool IsHtDemucs(string path)
    {
        using var stream = File.OpenRead(path);
        Span<byte> size = stackalloc byte[8];
        if (stream.ReadAtLeast(size, 8, throwOnEndOfStream: false) < 8)
        {
            return false;
        }

        long length = BinaryPrimitives.ReadInt64LittleEndian(size);
        if (length <= 2 || length > 16 << 20 || length > stream.Length - 8)
        {
            return false;
        }

        var header = new byte[length];
        stream.ReadExactly(header);
        using var doc = JsonDocument.Parse(header);
        return doc.RootElement.TryGetProperty("__metadata__", out var meta) && meta.ValueKind == JsonValueKind.Object && meta.TryGetProperty("klass", out var klass)
            && klass.ValueKind == JsonValueKind.String && klass.GetString()!.StartsWith("demucs.", StringComparison.Ordinal);
    }

    // The constructor arguments as a config.json HfConfig reads (the segment fraction as a number).
    private static HfConfig Config(IReadOnlyDictionary<string, string> metadata, string file)
    {
        string klass = metadata.GetValueOrDefault("klass") ?? "";
        if (klass != HtDemucsClass)
        {
            throw new NotSupportedException($"{Path.GetFileName(file)}: Demucs class '{klass}' is not supported ({HtDemucsClass}).");
        }

        if (metadata.ContainsKey("structure"))
        {
            throw new NotSupportedException($"{Path.GetFileName(file)}: quantized (diffq) Demucs exports are not supported.");
        }

        if (metadata.TryGetValue("args", out string? args) && JsonNode.Parse(args) is JsonArray { Count: > 0 })
        {
            throw new NotSupportedException($"{Path.GetFileName(file)}: positional constructor arguments are not supported.");
        }

        var kwargs = JsonNode.Parse(metadata.GetValueOrDefault("kwargs") ?? "{}") as JsonObject
            ?? throw new InvalidDataException($"{Path.GetFileName(file)}: the kwargs metadata is not a JSON object.");
        foreach (var (k, v) in kwargs.ToList())
        {
            if (v is JsonObject { } o && o["_type"]?.GetValue<string>() == "fraction")
            {
                kwargs[k] = o["numerator"]!.GetValue<double>() / o["denominator"]!.GetValue<double>();
            }
        }

        return HfConfig.Parse(kwargs.ToJsonString(), Path.GetDirectoryName(Path.GetFullPath(file))!);
    }

    [GeneratedRegex(@"^([A-Za-z_][A-Za-z0-9_]*)\s*:(.*)$")]
    private static partial Regex TopKey();

    [GeneratedRegex(@"(\d)\.(?!\d)")]
    private static partial Regex BareNumber();
}
