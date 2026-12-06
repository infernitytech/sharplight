using System.Text.Json;
using Sharplight.Import.PyTorch;
using Sharplight.Models;

namespace Sharplight.Import.Safetensors;

/// <summary>
/// All shards of a safetensors checkpoint. Shards are discovered via <c>model.safetensors.index.json</c>
/// (<c>weight_map</c>) or, without an index, as all <c>*.safetensors</c> files in the directory except the heads that decision models keep
/// beside the checkpoint (<c>joint_head.safetensors</c>, <c>decision_head.safetensors</c>), LeRobot's processor state (<c>policy_*processor*.safetensors</c>) and weight variants beside <c>model.safetensors</c>
/// (<c>model.fp32.safetensors</c>, ...).
/// </summary>
internal sealed class SafetensorsCheckpoint : IDisposable
{
    private readonly List<SafetensorsFile> _files = [];
    private readonly Dictionary<string, SafetensorsTensor> _tensors = new(StringComparer.Ordinal);

    /// <summary>The tensors of all shards by name.</summary>
    public IReadOnlyDictionary<string, SafetensorsTensor> Tensors => _tensors;

    // Heads stored beside a checkpoint and imported on their own (decision models), not shards of it.
    private static readonly HashSet<string> s_sideFiles = new(StringComparer.Ordinal) { "joint_head.safetensors", "decision_head.safetensors" };

    private SafetensorsCheckpoint()
    {
    }

    // The decision heads, and the state of LeRobot's processor pipelines (policy_preprocessor_step_5_normalizer_processor.safetensors: dataset
    // statistics), which the policy's mapping reads on its own.
    private static bool IsSideFile(string path)
    {
        string name = Path.GetFileName(path);
        return s_sideFiles.Contains(name) || (name.StartsWith("policy_", StringComparison.Ordinal) && name.Contains("processor", StringComparison.Ordinal));
    }

    /// <summary>Opens every shard of the checkpoint in <paramref name="directory"/>.</summary>
    /// <exception cref="FileNotFoundException">No shard exists, or the index lists a missing shard.</exception>
    /// <exception cref="InvalidDataException">A tensor name appears in more than one shard.</exception>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="torch">Unpickler settings for <c>pytorch_model*.bin</c> shards, or <see langword="null"/> for the defaults.</param>
    public static SafetensorsCheckpoint Open(string directory, TorchCheckpointOptions? torch = null) => Open(directory, DiscoverShards(directory), torch);

    /// <summary>Opens the given checkpoint files (<c>*.safetensors</c> or PyTorch <c>*.bin</c>) as the shards of one checkpoint.</summary>
    /// <exception cref="FileNotFoundException">No file is given.</exception>
    /// <exception cref="InvalidDataException">A tensor name appears in more than one file.</exception>
    /// <param name="directory">The checkpoint directory (for messages).</param>
    /// <param name="files">The files.</param>
    /// <param name="torch">Unpickler settings for PyTorch files, or <see langword="null"/> for the defaults.</param>
    public static SafetensorsCheckpoint OpenFiles(string directory, IEnumerable<string> files, TorchCheckpointOptions? torch = null) => Open(directory, files, torch);

    /// <summary>
    /// Opens the shards of Mistral's native export in <paramref name="directory"/> (<c>consolidated*.safetensors</c>) that hold tensors
    /// <paramref name="wanted"/> selects: with <c>consolidated.safetensors.index.json</c> only the shards it lists for them (the other shards may be absent:
    /// Mistral Large 4 keeps its DSpark drafter in the last shard alone), else every <c>consolidated*.safetensors</c> file.
    /// </summary>
    /// <exception cref="FileNotFoundException">No shard exists, or the index lists a missing shard for a selected tensor.</exception>
    /// <param name="directory">The checkpoint directory.</param>
    /// <param name="wanted">Selects tensor names by the index.</param>
    public static SafetensorsCheckpoint OpenConsolidated(string directory, Func<string, bool> wanted)
    {
        string index = Path.Combine(directory, ConsolidatedIndex);
        List<string> shards;
        if (File.Exists(index))
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(index));
            var names = new SortedSet<string>(StringComparer.Ordinal);
            if (doc.RootElement.TryGetProperty("weight_map", out var weightMap))
            {
                foreach (var entry in weightMap.EnumerateObject())
                {
                    if (wanted(entry.Name) && entry.Value.GetString() is { } shardName && Path.GetFileName(shardName) == shardName)
                    {
                        names.Add(shardName);
                    }
                }
            }

            shards = [.. names.Select(shardName =>
            {
                var full = Path.Combine(directory, shardName);
                return File.Exists(full) ? full : throw new FileNotFoundException($"Shard '{shardName}' listed in {ConsolidatedIndex} is missing.", full);
            })];
        }
        else
        {
            shards = [.. Directory.EnumerateFiles(directory, "consolidated*.safetensors").OrderBy(p => p, StringComparer.Ordinal)];
        }

        return Open(directory, shards, null);
    }

    /// <summary>
    /// The tensor names the shard index <c>model.safetensors.index.json</c> (<c>weight_map</c>) of <paramref name="directory"/> lists, or null
    /// when the directory has no index or the index has no <c>weight_map</c> object.
    /// </summary>
    /// <param name="directory">The checkpoint directory.</param>
    public static IReadOnlyList<string>? IndexedTensorNames(string directory)
    {
        string index = Path.Combine(directory, "model.safetensors.index.json");
        if (!File.Exists(index))
        {
            return null;
        }

        var root = JsonValues.ReadFile(index);
        return root.TryGetProperty("weight_map", out var map) && map.ValueKind == JsonValueKind.Object
            ? [.. map.EnumerateObject().Select(p => p.Name)]
            : null;
    }

    /// <summary>Whether <paramref name="directory"/> holds shards of Mistral's native export (<c>consolidated*.safetensors</c>).</summary>
    public static bool HasConsolidated(string directory) => Directory.EnumerateFiles(directory, "consolidated*.safetensors").Any();

    private const string ConsolidatedIndex = "consolidated.safetensors.index.json";

    private static bool IsConsolidated(string path) => Path.GetFileName(path).StartsWith("consolidated", StringComparison.Ordinal);

    private static SafetensorsCheckpoint Open(string directory, IEnumerable<string> shards, TorchCheckpointOptions? torch)
    {
        var checkpoint = new SafetensorsCheckpoint();
        try
        {
            foreach (var shard in shards)
            {
                var file = SafetensorsFile.OpenAny(shard, torch);
                checkpoint._files.Add(file);
                foreach (var (name, tensor) in file.Tensors)
                {
                    if (!checkpoint._tensors.TryAdd(name, tensor))
                    {
                        throw new InvalidDataException($"Tensor '{name}' appears in more than one shard ({checkpoint._tensors[name].File.Path}, {shard}).");
                    }
                }
            }

            if (checkpoint._files.Count == 0)
            {
                throw new FileNotFoundException($"No *.safetensors or pytorch_model*.bin files in '{directory}'.");
            }

            return checkpoint;
        }
        catch
        {
            checkpoint.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Adds the tensors of a checkpoint file kept beside the shards (KRAFTON's auxiliary MTP block in <c>mtp/model.safetensors</c>; OpenVLA-OFT's
    /// action head in <c>action_head--150000_checkpoint.pt</c>, a PyTorch file), their names prefixed with <paramref name="prefix"/>.
    /// </summary>
    /// <exception cref="InvalidDataException">A tensor name is already in the checkpoint.</exception>
    /// <param name="path">The file (<c>*.safetensors</c>, else a PyTorch checkpoint).</param>
    /// <param name="prefix">Put in front of the file's tensor names.</param>
    /// <param name="torch">Unpickler settings for a PyTorch file, or <see langword="null"/> for the defaults.</param>
    public void AddSideFile(string path, string prefix = "", TorchCheckpointOptions? torch = null)
    {
        var file = SafetensorsFile.OpenAny(path, torch);
        _files.Add(file);
        foreach (var (name, tensor) in file.Tensors)
        {
            if (!_tensors.TryAdd(prefix + name, tensor))
            {
                throw new InvalidDataException($"Tensor '{prefix}{name}' of {path} is already in the checkpoint ({_tensors[prefix + name].File.Path}).");
            }
        }
    }

    /// <summary>True when <paramref name="dir"/> holds weights: safetensors shards or, failing those, PyTorch <c>pytorch_model*.bin</c> shards.</summary>
    public static bool HasWeights(string dir) => HasSafetensors(dir) || TorchShards(dir).Any();

    private static bool HasSafetensors(string dir) =>
        Directory.EnumerateFiles(dir, "*.safetensors").Any(p => !IsSideFile(p));

    // PyTorch checkpoints are read only when the directory has no safetensors, as transformers prefers safetensors.
    private static IEnumerable<string> TorchShards(string dir)
    {
        string? index = Directory.EnumerateFiles(dir, "pytorch_model*.bin.index.json").OrderBy(p => p, StringComparer.Ordinal).FirstOrDefault();
        if (index != null)
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes(index));
            var names = new SortedSet<string>(StringComparer.Ordinal);
            if (doc.RootElement.TryGetProperty("weight_map", out var weightMap))
            {
                foreach (var entry in weightMap.EnumerateObject())
                {
                    if (entry.Value.GetString() is { } shardName && Path.GetFileName(shardName) == shardName)
                    {
                        names.Add(shardName);
                    }
                }
            }

            return names.Select(shardName =>
            {
                var full = Path.Combine(dir, shardName);
                return File.Exists(full) ? full : throw new FileNotFoundException($"Shard '{shardName}' listed in {Path.GetFileName(index)} is missing.", full);
            }).ToList();
        }

        return Directory.EnumerateFiles(dir, "pytorch_model*.bin").OrderBy(p => p, StringComparer.Ordinal).ToList();
    }

    private static IEnumerable<string> DiscoverShards(string dir)
    {
        if (!HasSafetensors(dir))
        {
            return TorchShards(dir);
        }

        var all = Directory.EnumerateFiles(dir, "*.safetensors").Where(p => !IsSideFile(p))
            .OrderBy(p => p, StringComparer.Ordinal).ToList();
        // Mistral repositories ship the checkpoint twice: in transformers' names and as consolidated*.safetensors in Mistral's native names (with
        // their own index, which sorts first); the transformers form is the checkpoint here.
        if (all.Any(p => !IsConsolidated(p)))
        {
            all.RemoveAll(IsConsolidated);
        }

        string? index = Directory.EnumerateFiles(dir, "*.safetensors.index.json").OrderBy(p => p, StringComparer.Ordinal)
            .OrderBy(p => Path.GetFileName(p) == ConsolidatedIndex && all.Any(s => !IsConsolidated(s)) ? 1 : 0).FirstOrDefault();
        if (index == null)
        {
            return WithoutVariants(all);
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(index));
        var names = new SortedSet<string>(StringComparer.Ordinal);
        if (doc.RootElement.TryGetProperty("weight_map", out var weightMap))
        {
            foreach (var entry in weightMap.EnumerateObject())
            {
                if (entry.Value.GetString() is { } shardName)
                {
                    names.Add(shardName);
                }
            }
        }

        if (names.Count == 0)
        {
            return all;
        }

        return names.Select(shardName =>
        {
            var full = Path.Combine(dir, shardName);
            return File.Exists(full) ? full : throw new FileNotFoundException($"Shard '{shardName}' listed in {Path.GetFileName(index)} is missing.", full);
        });
    }

    /// <summary>
    /// Drops weight variants (<c>model.fp32.safetensors</c>, <c>model.fp16.safetensors</c>, ...), open_clip's export (<c>open_clip_*.safetensors</c>) and Mistral's native export (<c>consolidated.safetensors</c>) when the default <c>model.safetensors</c> is
    /// present: transformers loads a variant only when asked for it, and a variant repeats every tensor of the default file.
    /// </summary>
    /// <param name="shards">The safetensors files of the directory.</param>
    private static List<string> WithoutVariants(List<string> shards)
    {
        if (!shards.Any(p => Path.GetFileName(p) == "model.safetensors"))
        {
            return shards;
        }

        return shards.Where(p =>
        {
            string name = Path.GetFileName(p);
            // open_clip_model.safetensors (laion repositories) is the same checkpoint in open_clip's tensor names.
            // consolidated.safetensors (Mistral repositories) is the same checkpoint in mistral's native tensor names.
            return name == "model.safetensors" || !(name.StartsWith("model.", StringComparison.Ordinal) || name.StartsWith("open_clip_", StringComparison.Ordinal)
                || name == "consolidated.safetensors");
        }).ToList();
    }

    /// <summary>Unmaps every shard.</summary>
    public void Dispose()
    {
        foreach (var file in _files)
        {
            file.Dispose();
        }

        _files.Clear();
    }
}
