using System.Text;
using System.Text.RegularExpressions;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp's importance matrix files (<c>llama-imatrix</c> output, the <c>--imatrix</c> input of <c>llama-quantize</c>): the GGUF format
/// (<c>&lt;tensor&gt;.in_sum2</c> / <c>&lt;tensor&gt;.counts</c> pairs) and the legacy <c>.dat</c> format. <see cref="Load"/> returns the
/// values llama-quantize quantizes with (sums divided by the counts, per expert for stacked experts); <see cref="ToCanonical(IReadOnlyDictionary{string, float[]}, out IReadOnlyList{string}, string?)"/> renames
/// llama.cpp's tensor names (<c>blk.N.ffn_down.weight</c>) to the canonical names of a package (<c>layers.N.mlp.down.weight</c>), and
/// <see cref="ToGgufName(string, string?)"/> back. <see cref="Save"/> writes collected statistics (<see cref="MatMulInputStatistics"/>) in the GGUF format.
/// </summary>
public static partial class ImportanceMatrixFile
{
    /// <summary>
    /// Writes <paramref name="entries"/> as a llama-imatrix GGUF file: per weight <c>&lt;name&gt;.in_sum2</c> and <c>&lt;name&gt;.in_sum</c>
    /// [experts, columns] and <c>&lt;name&gt;.counts</c> [experts, 1], all f32, under the GGUF tensor names (<see cref="ToGgufName(string, string?)"/>),
    /// with <c>general.type</c> "imatrix", <c>imatrix.datasets</c>, <c>imatrix.chunk_count</c> and <c>imatrix.chunk_size</c>. Entries without
    /// rows are left out, as llama-imatrix leaves out tensors it never saw.
    /// </summary>
    /// <param name="path">The file to write (replaced if it exists).</param>
    /// <param name="entries">The statistics by product weight (canonical names).</param>
    /// <param name="datasets">The calibration files' names.</param>
    /// <param name="chunkCount">Chunks the statistics were collected over.</param>
    /// <param name="chunkSize">Tokens per chunk.</param>
    /// <param name="sourceArchitecture">The GGUF architecture the package came from (<c>general.source_architecture</c>), which decides the
    /// names that differ by architecture (<see cref="ToGgufName(string, string?)"/>); null when unknown.</param>
    /// <returns>The number of entries written.</returns>
    public static int Save(string path, IEnumerable<MatMulInputStatistics.Entry> entries, IReadOnlyList<string> datasets, int chunkCount, int chunkSize,
        string? sourceArchitecture = null)
    {
        ArgumentNullException.ThrowIfNull(entries);
        ArgumentNullException.ThrowIfNull(datasets);
        var writer = new GgufWriter()
            .AddMetadata("general.type", "imatrix")
            .AddMetadata("imatrix.datasets", datasets.ToArray())
            .AddMetadata("imatrix.chunk_count", (uint)chunkCount)
            .AddMetadata("imatrix.chunk_size", (uint)chunkSize);
        int written = 0;
        foreach (var e in entries.OrderBy(e => ToGgufName(e.Weight, sourceArchitecture), StringComparer.Ordinal))
        {
            if (e.Counts.All(c => c == 0))
            {
                continue;
            }

            string name = ToGgufName(e.Weight, sourceArchitecture);
            writer.AddTensorNe($"{name}.in_sum2", DataType.F32, Bytes(e.SumSquares), e.Columns, e.Experts);
            writer.AddTensorNe($"{name}.counts", DataType.F32, Bytes(e.Counts.Select(c => (float)c).ToArray()), 1, e.Experts);
            writer.AddTensorNe($"{name}.in_sum", DataType.F32, Bytes(e.Sums), e.Columns, e.Experts);
            written++;
        }

        writer.Write(path);
        return written;
    }

    /// <summary>
    /// The llama.cpp tensor name of a canonical weight name (the inverse of <see cref="ToCanonical(IReadOnlyDictionary{string, float[]}, out IReadOnlyList{string}, string?)"/>):
    /// <c>layers.N.mlp.down.weight</c> → <c>blk.N.ffn_down.weight</c>, <c>layers.N.ssm.in.weight</c> → <c>blk.N.ssm_in.weight</c>,
    /// <c>lm_head.weight</c> → <c>output.weight</c>; names with no llama.cpp counterpart are returned as they are. The recurrent and hybrid
    /// mixers' names come from <see cref="GgufLayerNames"/>; where llama.cpp names a canonical weight differently per architecture,
    /// <paramref name="sourceArchitecture"/> decides (without it the most common name is taken).
    /// </summary>
    /// <param name="canonical">The package's weight name.</param>
    /// <param name="sourceArchitecture">The GGUF architecture the package came from (<c>general.source_architecture</c>), or null when unknown.</param>
    public static string ToGgufName(string canonical, string? sourceArchitecture = null)
    {
        ArgumentNullException.ThrowIfNull(canonical);
        if (GgufTensorNames.GlobalGgufName(canonical) is { } global)
        {
            return global;
        }

        var m = CanonicalLayer().Match(canonical);
        return m.Success && GgufLayerNames.GgufSuffix(m.Groups[2].Value, sourceArchitecture) is { } suffix ? $"blk.{m.Groups[1].Value}.{suffix}" : canonical;
    }

    [GeneratedRegex(@"^layers\.(\d+)\.(.+)$")]
    private static partial Regex CanonicalLayer();

    private static ReadOnlyMemory<byte> Bytes(float[] values)
    {
        var bytes = new byte[values.Length * sizeof(float)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    /// <summary>Reads an importance matrix file.</summary>
    /// <param name="path">A GGUF or legacy <c>.dat</c> imatrix file.</param>
    /// <returns>The values by llama.cpp tensor name.</returns>
    /// <exception cref="InvalidDataException">The file is malformed or holds non-finite values.</exception>
    public static IReadOnlyDictionary<string, float[]> Load(string path)
    {
        Span<byte> magic = stackalloc byte[4];
        using (var probe = File.OpenRead(path))
        {
            probe.ReadExactly(magic);
        }

        var values = magic.SequenceEqual("GGUF"u8) ? LoadGguf(path) : LoadLegacy(path);
        foreach (var (name, v) in values)
        {
            if (v.Any(x => !float.IsFinite(x)))
            {
                throw new InvalidDataException($"The importance matrix holds non-finite values for {name}.");
            }
        }

        return values;
    }

    /// <summary>
    /// The entries of <paramref name="values"/> under canonical weight names: llama.cpp's <c>token_embd</c> / <c>output</c>, the generic
    /// decoder's per-layer tensors (<c>blk.N.attn_v.weight</c> → <c>layers.N.attention.v.weight</c>) and the recurrent mixers' (<c>blk.N.ssm_in.weight</c>
    /// → <c>layers.N.ssm.in.weight</c>, <see cref="GgufLayerNames"/>) are renamed; names that are not llama.cpp block names are kept as they are
    /// (they may already be canonical).
    /// </summary>
    /// <param name="values">The entries by llama.cpp tensor name (<see cref="Load"/>).</param>
    /// <param name="unmapped">Receives the llama.cpp block tensor names with no canonical name.</param>
    /// <param name="sourceArchitecture">The GGUF architecture the importance matrix was made for, or null when unknown.</param>
    public static IReadOnlyDictionary<string, float[]> ToCanonical(IReadOnlyDictionary<string, float[]> values, out IReadOnlyList<string> unmapped,
        string? sourceArchitecture = null)
        => ToCanonical(values, [], sourceArchitecture, out unmapped);

    /// <summary>
    /// The entries of <paramref name="values"/> under the package's weight names: an entry whose name is <see cref="ToGgufName(string, string?)"/>
    /// of one of <paramref name="weightNames"/> takes that weight's name (exact, also where one llama.cpp name stands for different canonical
    /// names in different layers, as <c>attn_q</c> in delta-attention hybrids); the others are renamed as by
    /// <see cref="ToCanonical(IReadOnlyDictionary{string, float[]}, out IReadOnlyList{string}, string?)"/>.
    /// </summary>
    /// <param name="values">The entries by llama.cpp tensor name (<see cref="Load"/>).</param>
    /// <param name="weightNames">The package's weight names.</param>
    /// <param name="sourceArchitecture">The GGUF architecture the package came from (<c>general.source_architecture</c>), or null when unknown.</param>
    /// <param name="unmapped">Receives the llama.cpp block tensor names with no canonical name.</param>
    public static IReadOnlyDictionary<string, float[]> ToCanonical(IReadOnlyDictionary<string, float[]> values, IEnumerable<string> weightNames,
        string? sourceArchitecture, out IReadOnlyList<string> unmapped)
    {
        ArgumentNullException.ThrowIfNull(values);
        ArgumentNullException.ThrowIfNull(weightNames);
        var byGgufName = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string weight in weightNames)
        {
            byGgufName.TryAdd(ToGgufName(weight, sourceArchitecture), weight);
        }

        var result = new Dictionary<string, float[]>(StringComparer.Ordinal);
        var missing = new List<string>();
        foreach (var (name, v) in values)
        {
            if ((byGgufName.GetValueOrDefault(name) ?? Canonical(name, sourceArchitecture)) is { } canonical)
            {
                result[canonical] = v;
            }
            else if (GgufTensorNames.Block().IsMatch(name))
            {
                missing.Add(name);
            }
            else
            {
                result[name] = v;
            }
        }

        unmapped = missing;
        return result;
    }

    private static string? Canonical(string name, string? sourceArchitecture)
    {
        if (GgufTensorNames.MapGlobal(name) is { } global)
        {
            return global;
        }

        var m = GgufTensorNames.Block().Match(name);
        return m.Success && GgufLayerNames.CanonicalSuffix(m.Groups[2].Value, sourceArchitecture) is { } suffix ? $"layers.{m.Groups[1].Value}.{suffix}" : null;
    }

    private static unsafe Dictionary<string, float[]> LoadGguf(string path)
    {
        using var file = GgufFile.Open(path);
        var sums = new Dictionary<string, GgufTensorInfo>(StringComparer.Ordinal);
        var counts = new Dictionary<string, GgufTensorInfo>(StringComparer.Ordinal);
        foreach (var t in file.Tensors)
        {
            if (t.Name.EndsWith(".in_sum2", StringComparison.Ordinal))
            {
                sums[t.Name[..^".in_sum2".Length]] = t;
            }
            else if (t.Name.EndsWith(".counts", StringComparison.Ordinal))
            {
                counts[t.Name[..^".counts".Length]] = t;
            }
        }

        var result = new Dictionary<string, float[]>(StringComparer.Ordinal);
        foreach (var (name, sum) in sums)
        {
            if (!counts.TryGetValue(name, out var count) || sum.DataType != DataType.F32 || count.DataType != DataType.F32)
            {
                throw new InvalidDataException($"Importance matrix entry {name}: in_sum2 and counts must both be present and f32.");
            }

            var s = new ReadOnlySpan<float>(file.BasePointer + sum.Offset, checked((int)(sum.ByteSize / 4)));
            var c = new ReadOnlySpan<float>(file.BasePointer + count.Offset, checked((int)(count.ByteSize / 4)));
            if (c.Length == 0 || s.Length % c.Length != 0)
            {
                throw new InvalidDataException($"Importance matrix entry {name}: {s.Length} sums do not split into {c.Length} counts.");
            }

            // As llama-quantize's load_imatrix: counts are whole numbers (lround), slices without calls get weight 1.
            int ne0 = s.Length / c.Length;
            var v = new float[s.Length];
            for (int j = 0; j < c.Length; j++)
            {
                float n = (float)Math.Round((double)c[j], MidpointRounding.AwayFromZero);
                for (int i = 0; i < ne0; i++)
                {
                    v[j * ne0 + i] = n > 0f ? s[j * ne0 + i] / n : 1f;
                }
            }

            result[name] = v;
        }

        return result;
    }

    private static Dictionary<string, float[]> LoadLegacy(string path)
    {
        using var reader = new BinaryReader(File.OpenRead(path), Encoding.UTF8);
        int entries = reader.ReadInt32();
        if (entries < 1)
        {
            throw new InvalidDataException("The importance matrix file holds no entries.");
        }

        var result = new Dictionary<string, float[]>(StringComparer.Ordinal);
        for (int e = 0; e < entries; e++)
        {
            int length = reader.ReadInt32();
            if (length < 0 || length > 4096)
            {
                throw new InvalidDataException($"Importance matrix entry {e}: implausible name length {length}.");
            }

            string name = Encoding.UTF8.GetString(reader.ReadBytes(length));
            int calls = reader.ReadInt32();
            int count = reader.ReadInt32();
            if (count < 1 || count > reader.BaseStream.Length / 4)
            {
                throw new InvalidDataException($"Importance matrix entry {name}: implausible value count {count}.");
            }

            var v = new float[count];
            for (int i = 0; i < count; i++)
            {
                float x = reader.ReadSingle();
                v[i] = calls > 0 ? x / calls : x;
            }

            result[name] = v;
        }

        return result;
    }
}
