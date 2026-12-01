using System.Text.RegularExpressions;

namespace Sharplight.Import.Gguf;

/// <summary>
/// One logical model that may be split over several GGUF shards (<c>name-00001-of-00003.gguf</c>).
/// Metadata comes from the first shard; tensor lists are merged. Disposing unmaps every shard.
/// </summary>
public sealed partial class GgufModelFiles : IDisposable
{
    private readonly List<GgufFile> _files;
    private readonly List<GgufTensorInfo> _tensors = [];
    private readonly Dictionary<string, GgufTensorInfo> _byName = new(StringComparer.Ordinal);

    [GeneratedRegex(@"^(?<prefix>.*)-(?<idx>\d{5})-of-(?<n>\d{5})\.gguf$", RegexOptions.IgnoreCase)]
    private static partial Regex ShardRegex();

    private GgufModelFiles(List<GgufFile> files)
    {
        _files = files;
        foreach (var file in files)
        {
            foreach (var tensor in file.Tensors)
            {
                _tensors.Add(tensor);
                _byName[tensor.Name] = tensor;
            }
        }
    }

    /// <summary>The opened shards in order (one entry for an unsplit model).</summary>
    public IReadOnlyList<GgufFile> Files => _files;

    /// <summary>The first shard, which holds the model's metadata.</summary>
    public GgufFile First => _files[0];

    /// <summary>The metadata of the first shard.</summary>
    public IReadOnlyDictionary<string, object> Metadata => First.Metadata;

    /// <summary>The tensors of all shards, shard by shard in file order.</summary>
    public IReadOnlyList<GgufTensorInfo> Tensors => _tensors;

    internal string? Architecture => First.Architecture;

    internal GgufTensorInfo? FindTensor(string name) => _byName.GetValueOrDefault(name);

    /// <summary>Opens a single file, or all shards when <paramref name="path"/> names a split shard.</summary>
    /// <param name="path">A <c>.gguf</c> file; for a split model the first shard (<c>-00001-of-N</c>).</param>
    /// <exception cref="ArgumentException"><paramref name="path"/> names a shard other than the first.</exception>
    /// <exception cref="InvalidDataException">A file is not a well-formed GGUF file.</exception>
    public static GgufModelFiles Open(string path) => Open(path, GgufFile.Open);

    /// <summary>The same as <see cref="Open(string)"/> for files of which only the start may be there (<see cref="GgufFile.OpenHeader(string)"/>).</summary>
    /// <param name="path">A <c>.gguf</c> file; for a split model the first shard, with the (starts of the) others next to it.</param>
    /// <exception cref="ArgumentException"><paramref name="path"/> names a shard other than the first.</exception>
    /// <exception cref="InvalidDataException">A file ends within its header, or is not a well-formed GGUF file.</exception>
    public static GgufModelFiles OpenHeader(string path) => Open(path, GgufFile.OpenHeader);

    /// <summary>The same as <see cref="OpenHeader(string)"/> for the first bytes of every shard, in order (one for an unsplit model).</summary>
    /// <param name="prefixes">The first bytes of each shard.</param>
    /// <param name="name">What errors call the model.</param>
    /// <exception cref="InvalidDataException">Bytes end within a header, are not well-formed, or a shard is missing.</exception>
    public static GgufModelFiles OpenHeader(IReadOnlyList<ReadOnlyMemory<byte>> prefixes, string name)
    {
        ArgumentNullException.ThrowIfNull(prefixes);
        ArgumentOutOfRangeException.ThrowIfZero(prefixes.Count, nameof(prefixes));
        var files = new List<GgufFile>();
        try
        {
            foreach (var prefix in prefixes)
            {
                files.Add(GgufFile.OpenHeader(prefix.Span, name));
            }

            if (files[0].TryGet<long>("split.count", out long shards) && shards > 1 && shards != files.Count)
            {
                throw new InvalidDataException($"{name}: the model is split into {shards} files, but the start of {files.Count} was given.");
            }

            return new GgufModelFiles(files);
        }
        catch
        {
            foreach (var file in files)
            {
                file.Dispose();
            }

            throw;
        }
    }

    private static GgufModelFiles Open(string path, Func<string, GgufFile> open)
    {
        var files = new List<GgufFile>();
        try
        {
            var shardMatch = ShardRegex().Match(System.IO.Path.GetFileName(path));
            var first = open(path);
            files.Add(first);
            if (shardMatch.Success)
            {
                OpenRemainingShards(path, shardMatch, first, files, open);
            }

            return new GgufModelFiles(files);
        }
        catch
        {
            foreach (var file in files)
            {
                file.Dispose();
            }

            throw;
        }
    }

    private static void OpenRemainingShards(string path, Match shardMatch, GgufFile first, List<GgufFile> files, Func<string, GgufFile> open)
    {
        int index = int.Parse(shardMatch.Groups["idx"].Value);
        int count = int.Parse(shardMatch.Groups["n"].Value);
        if (first.TryGet<int>("split.count", out var declaredCount) && declaredCount > 0)
        {
            count = declaredCount;
        }

        if (index != 1)
        {
            throw new ArgumentException("Pass the first shard (-00001-of-N) of a split model.", nameof(path));
        }

        string directory = System.IO.Path.GetDirectoryName(path) ?? ".";
        string prefix = shardMatch.Groups["prefix"].Value;
        int width = shardMatch.Groups["idx"].Length;
        for (int i = 2; i <= count; i++)
        {
            string shardIndex = i.ToString().PadLeft(width, '0');
            string shardCount = count.ToString().PadLeft(width, '0');
            files.Add(open(System.IO.Path.Combine(directory, $"{prefix}-{shardIndex}-of-{shardCount}.gguf")));
        }
    }

    /// <summary>Unmaps all shards.</summary>
    public void Dispose()
    {
        foreach (var file in _files)
        {
            file.Dispose();
        }
    }
}
