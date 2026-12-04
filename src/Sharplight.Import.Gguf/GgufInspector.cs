using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Import.Gguf;

/// <summary>
/// <see cref="GgufImporter.Inspect"/>: reads the header and tensor table of a GGUF file (of every shard of a split model) from its first bytes and
/// checks them against the importer's mapping (<see cref="GgufSupport.Validate"/>) without reading tensor data.
/// </summary>
internal static partial class GgufInspector
{
    /// <summary>Bytes read from the start of a file on disk (and of each shard) for its header and tensor table.</summary>
    internal const int PrefixBytes = 64 << 20;

    /// <summary>The prefix sizes <see cref="ReadPrefix"/> tries.</summary>
    private static readonly int[] s_steps = [2 << 20, 16 << 20, PrefixBytes];

    /// <summary>The <c>general.architecture</c> values of llama.cpp's bidirectional encoders (embedding models and cross-encoder rerankers).</summary>
    private static readonly HashSet<string> s_encoderArchitectures = new(StringComparer.Ordinal)
    {
        "bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3",
    };

    /// <summary>The <c>general.architecture</c> values of whisper.cpp / transcribe.cpp speech-recognition files.</summary>
    private static readonly HashSet<string> s_speechArchitectures = new(StringComparer.Ordinal) { "whisper", "parakeet", "canary", "qwen3_asr", "asr" };

    /// <summary>Inspects a GGUF file on disk, files read before a download, or an architecture name; null when the source holds no GGUF file.</summary>
    /// <param name="source">What to inspect.</param>
    public static ModelInspection? Inspect(ModelInspectionSource source)
    {
        if (source.Architecture is { } architecture)
        {
            return string.Equals(source.Format, ModelFormats.Gguf, StringComparison.OrdinalIgnoreCase)
                ? FromHeader(new Dictionary<string, object> { ["general.architecture"] = architecture }, null, name: null)
                : null;
        }

        if (source.Path is { } path)
        {
            return FromPath(path);
        }

        var files = source.Files.Where(file => IsGguf(file.Key, file.Value.Span)).OrderBy(file => file.Key, StringComparer.Ordinal).ToList();
        if (files.Count == 0)
        {
            return null;
        }

        return FromPrefixes(files[0].Value.Span, [.. files.Skip(1).Select(file => file.Value)], Path.GetFileName(files[0].Key), tasks: []);
    }

    /// <summary>A GGUF file on disk, with the tensor tables of all its shards when it is the first shard of a split model.</summary>
    private static ModelInspection? FromPath(string path)
    {
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }

            var prefix = ReadPrefix(path);
            if (!IsGguf(path, prefix))
            {
                return null;
            }

            var shards = new List<ReadOnlyMemory<byte>>();
            var shard = ShardPattern().Match(Path.GetFileName(path));
            bool complete = true;
            if (shard.Success && int.Parse(shard.Groups[1].Value, CultureInfo.InvariantCulture) == 1)
            {
                int count = int.Parse(shard.Groups[2].Value, CultureInfo.InvariantCulture);
                for (int i = 2; i <= count; i++)
                {
                    string next = Path.Combine(Path.GetDirectoryName(path) ?? "",
                        Path.GetFileName(path)[..shard.Index] + string.Create(CultureInfo.InvariantCulture, $"-{i:D5}-of-{shard.Groups[2].Value}.gguf"));
                    if (!File.Exists(next))
                    {
                        complete = false;
                        break;
                    }

                    shards.Add(ReadPrefix(next));
                }
            }

            var tasks = GgufRecognitionTasks.ForFile(path);
            var inspection = FromPrefixes(prefix, shards, Path.GetFileName(path), tasks);
            return complete ? inspection : inspection with { WeightTypes = null, IsComplete = false, Problems = [] };
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private static ModelInspection FromPrefixes(ReadOnlySpan<byte> first, IReadOnlyList<ReadOnlyMemory<byte>> shards, string name, IReadOnlyList<string> tasks)
    {
        if (GgufHeaderProbe.IsBigEndian(first))
        {
            return new ModelInspection { Format = ModelFormats.Gguf, Unreadable = GgufFile.BigEndianMessage, Support = SupportLevel.Unsupported };
        }

        var metadata = GgufHeaderProbe.ReadMetadata(first);
        List<GgufTensorEntry>? tensors = GgufHeaderProbe.ReadTensorTable(first)?.ToList();
        foreach (var shard in shards)
        {
            if (tensors is null)
            {
                break;
            }

            var more = GgufHeaderProbe.ReadTensorTable(shard.Span);
            tensors = more is null ? null : [.. tensors, .. more];
        }

        return FromHeader(metadata, tensors, name) with { Tasks = tasks };
    }

    /// <summary>The inspection of GGUF metadata and, when the whole tensor table was read (of every shard), its tensors.</summary>
    /// <param name="metadata">The metadata of the (first) file.</param>
    /// <param name="tensors">The tensor table of every shard, or null when not read.</param>
    /// <param name="name">The file name (some kinds are told by it), or null.</param>
    internal static ModelInspection FromHeader(IReadOnlyDictionary<string, object> metadata, IReadOnlyList<GgufTensorEntry>? tensors, string? name)
    {
        var inspection = new ModelInspection { Format = ModelFormats.Gguf, Dimensions = DimensionsOf(GgufHeaderProbe.ShapeOf(metadata)) };
        if (metadata.GetValueOrDefault("general.architecture") is not string architecture)
        {
            return inspection;
        }

        inspection = inspection with
        {
            Architecture = architecture,
            WeightTypes = tensors is null ? null : WeightTypesOf(tensors),
        };

        // openbmb's MiniCPM-o audio tower: architecture whisper (shared with whisper.cpp's speech models) with audio_pool_step, the test of FindCompanions.
        if (architecture == "whisper" && metadata.ContainsKey("audio_pool_step"))
        {
            return inspection with { CompanionRole = AuxiliaryRoles.Audio, Support = SupportLevel.Supported, IsComplete = true };
        }

        if (GgufSupport.IsProjector(architecture))
        {
            return inspection with { CompanionRole = AuxiliaryRoles.Mmproj, Support = GgufSupport.GetArchitectureSupport(architecture), IsComplete = true };
        }

        var level = GgufSupport.GetArchitectureSupport(architecture);
        inspection = inspection with
        {
            Support = level,
            SupportNote = level == SupportLevel.Partial ? GgufSupport.GetPartialSupportNote(architecture) : null,
            IsDraftModel = GgufSupport.IsDraftModel(architecture),
            Kind = KindOf(architecture, metadata, name),
        };
        if (level == SupportLevel.Unsupported)
        {
            return inspection with { Problems = [$"GGUF architecture '{architecture}' has no canonical mapping."], IsComplete = true };
        }

        if (inspection.IsDraftModel || tensors is null)
        {
            return inspection;
        }

        var check = GgufSupport.Validate(metadata, tensors);
        return inspection with { Problems = check.Problems, IsComplete = check.IsComplete, IsDraftModel = check.IsDraftModel };
    }

    /// <summary>
    /// The kind a GGUF file probably has: whisper.cpp / transcribe.cpp speech files recognize speech, llama.cpp's encoders embed (or rank, with
    /// <c>pooling_type</c> 4 or a name that says so), a file named like OuteTTS speaks, a decoder named a reranker ranks, everything else generates text.
    /// </summary>
    private static string KindOf(string architecture, IReadOnlyDictionary<string, object> metadata, string? name)
    {
        if (s_speechArchitectures.Contains(architecture))
        {
            return ModelKinds.SpeechRecognition;
        }

        bool named(string text) => name?.Contains(text, StringComparison.OrdinalIgnoreCase) == true;
        if (s_encoderArchitectures.Contains(architecture))
        {
            bool ranking = metadata.TryGetValue($"{architecture}.pooling_type", out var pooling) && GgufConvert.TryConvert(pooling, out long type) && type == 4;
            return ranking || named("rerank") ? ModelKinds.TextReranking : ModelKinds.TextEmbedding;
        }

        if (named("outetts"))
        {
            return ModelKinds.SpeechSynthesis;
        }

        return named("rerank") ? ModelKinds.TextReranking : ModelKinds.TextGeneration;
    }

    private static IReadOnlyList<WeightTypeCount> WeightTypesOf(IReadOnlyList<GgufTensorEntry> tensors)
        => [.. GgufHeaderProbe.CountTypes(tensors).OrderBy(pair => pair.Key).Select(pair => GgmlTypes.TryGetDataType(pair.Key) is { } type
            ? new WeightTypeCount(type.Name.ToUpperInvariant(), type, pair.Value)
            : new WeightTypeCount(string.Create(CultureInfo.InvariantCulture, $"ggml type id {pair.Key}"), null, pair.Value))];

    /// <summary>The dimensions of GGUF metadata (null when the layer count is missing).</summary>
    internal static ModelDimensions? DimensionsOf(GgufModelShape shape)
        => shape.BlockCount is null ? null
            : new ModelDimensions(shape.BlockCount, shape.HeadCount, shape.KvHeadCount, shape.EmbeddingLength, shape.KeyLength, shape.ValueLength,
                shape.ContextLength, shape.VocabularySize, shape.KvLoraRank, shape.KvLoraRank is > 0 ? shape.RopeDimension : null);

    private static bool IsGguf(string name, ReadOnlySpan<byte> bytes)
        => bytes.Length >= 4 ? bytes[..4].SequenceEqual("GGUF"u8) : name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);

    /// <summary>The start of a file, read in growing steps until it holds the whole tensor table (or <see cref="PrefixBytes"/> were read).</summary>
    private static byte[] ReadPrefix(string path)
    {
        using var file = File.OpenRead(path);
        byte[] buffer = [];
        foreach (int step in s_steps)
        {
            int length = (int)Math.Min(step, file.Length);
            if (length <= buffer.Length)
            {
                break;
            }

            int read = buffer.Length;
            Array.Resize(ref buffer, length);
            file.Position = read;
            file.ReadExactly(buffer.AsSpan(read));
            if (GgufHeaderProbe.IsBigEndian(buffer) || GgufHeaderProbe.ReadTensorTable(buffer) is not null)
            {
                break;
            }
        }

        return buffer;
    }

    [GeneratedRegex(@"-(\d{5})-of-(\d{5})\.gguf$", RegexOptions.IgnoreCase)]
    private static partial Regex ShardPattern();
}
