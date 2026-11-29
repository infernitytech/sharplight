using System.Text;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// llama.cpp's importance matrix files (<c>llama-imatrix</c> output, the <c>--imatrix</c> input of <c>llama-quantize</c>): the GGUF format
/// (<c>&lt;tensor&gt;.in_sum2</c> / <c>&lt;tensor&gt;.counts</c> pairs) and the legacy <c>.dat</c> format. <see cref="Load"/> returns the
/// values llama-quantize quantizes with (sums divided by the counts, per expert for stacked experts); <see cref="ToCanonical"/> renames
/// llama.cpp's tensor names (<c>blk.N.ffn_down.weight</c>) to the canonical names of a package (<c>layers.N.mlp.down.weight</c>).
/// </summary>
public static class ImportanceMatrixFile
{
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
    /// The entries of <paramref name="values"/> under canonical weight names: llama.cpp's <c>token_embd</c> / <c>output</c> and the generic
    /// decoder's per-layer tensors (<c>blk.N.attn_v.weight</c> → <c>layers.N.attention.v.weight</c>) are renamed; names that are not
    /// llama.cpp block names are kept as they are (they may already be canonical).
    /// </summary>
    /// <param name="values">The entries by llama.cpp tensor name (<see cref="Load"/>).</param>
    /// <param name="unmapped">Receives the llama.cpp block tensor names with no canonical name.</param>
    public static IReadOnlyDictionary<string, float[]> ToCanonical(IReadOnlyDictionary<string, float[]> values, out IReadOnlyList<string> unmapped)
    {
        var result = new Dictionary<string, float[]>(StringComparer.Ordinal);
        var missing = new List<string>();
        foreach (var (name, v) in values)
        {
            if (Canonical(name) is { } canonical)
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

    private static string? Canonical(string name)
    {
        if (GgufTensorNames.MapGlobal(name) is { } global)
        {
            return global;
        }

        var m = GgufTensorNames.Block().Match(name);
        return m.Success && DecoderGgufMapping.LayerTensors.TryGetValue(m.Groups[2].Value, out var suffix) ? $"layers.{m.Groups[1].Value}.{suffix}" : null;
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
