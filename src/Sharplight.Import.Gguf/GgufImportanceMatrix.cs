using System.Text;
using Sharplight.Tensors;

namespace Sharplight.Import.Gguf;

/// <summary>
/// Reads llama.cpp importance matrices (<c>llama-imatrix</c> output) for re-quantizing packages (<c>PackageQuantizeOptions.Importance</c>):
/// the GGUF format (<c>&lt;tensor&gt;.in_sum2</c> / <c>&lt;tensor&gt;.counts</c> f32 tensors) and the legacy <c>.dat</c> format
/// (entries of name, call count and summed squares). Values are normalized as llama-quantize's load_imatrix does (sums over counts,
/// per expert for stacked expert weights; 1 for experts that were never called), and the llama.cpp tensor names are mapped onto
/// canonical weight names (<see cref="ForWeights"/>).
/// </summary>
public static class GgufImportanceMatrix
{
    /// <summary>
    /// Loads <paramref name="path"/> (GGUF or legacy format), keyed by the tensor names in the file (llama.cpp names such as
    /// <c>blk.0.attn_v.weight</c>).
    /// </summary>
    /// <exception cref="InvalidDataException">The file is neither format, or an entry is malformed or not finite.</exception>
    public static IReadOnlyDictionary<string, float[]> Load(string path)
    {
        var values = IsGguf(path) ? LoadGguf(path) : LoadLegacy(path);
        foreach (var (name, v) in values)
        {
            if (v.Any(x => !float.IsFinite(x)))
            {
                throw new InvalidDataException($"Importance matrix entry {name} holds a non-finite value.");
            }
        }

        return values;
    }

    /// <summary>
    /// Maps entries of <paramref name="matrix"/> (llama.cpp tensor names, or canonical names) onto the weights named
    /// <paramref name="weightNames"/>: <c>token_embd.weight</c> → <c>token_embedding.weight</c>, <c>output.weight</c> →
    /// <c>lm_head.weight</c>, <c>blk.N.attn_v.weight</c> → <c>layers.N.attention.v.weight</c>, ... Weights the importer split from a
    /// fused tensor (Phi-3's <c>attn_qkv</c> into q / k / v, <c>ffn_up</c> into gate / up) share its entry, since they read the same
    /// activations. Returns the entries by weight name and the file's entries that matched no weight.
    /// </summary>
    public static (IReadOnlyDictionary<string, float[]> ByWeight, IReadOnlyList<string> Unmatched) ForWeights(
        IReadOnlyDictionary<string, float[]> matrix, IEnumerable<string> weightNames)
    {
        var weights = new HashSet<string>(weightNames, StringComparer.Ordinal);
        var result = new Dictionary<string, float[]>(StringComparer.Ordinal);
        var unmatched = new List<string>();
        foreach (var (name, values) in matrix.OrderBy(kv => kv.Key, StringComparer.Ordinal))
        {
            bool any = false;
            foreach (var candidate in Candidates(name))
            {
                if (weights.Contains(candidate) && !result.ContainsKey(candidate))
                {
                    result[candidate] = values;
                    any = true;
                }
            }

            if (!any)
            {
                unmatched.Add(name);
            }
        }

        // Second pass: split tensors take the fused tensor's entry when the file has none of their own.
        foreach (var (name, values) in matrix)
        {
            foreach (var candidate in SplitCandidates(name))
            {
                if (weights.Contains(candidate) && !result.ContainsKey(candidate))
                {
                    result[candidate] = values;
                    unmatched.Remove(name);
                }
            }
        }

        return (result, unmatched);
    }

    private static IEnumerable<string> Candidates(string name)
    {
        yield return name;
        if (GgufTensorNames.MapGlobal(name) is { } global)
        {
            yield return global;
        }

        var m = GgufTensorNames.Block().Match(name);
        if (m.Success && DecoderGgufMapping.LayerTensors.TryGetValue(m.Groups[2].Value, out var canonical))
        {
            yield return $"layers.{m.Groups[1].Value}.{canonical}";
        }

        if (m.Success && m.Groups[2].Value == "attn_qkv.weight")
        {
            yield return $"layers.{m.Groups[1].Value}.attention.qkv.weight";
        }
    }

    private static IEnumerable<string> SplitCandidates(string name)
    {
        var m = GgufTensorNames.Block().Match(name);
        if (!m.Success)
        {
            yield break;
        }

        string layer = $"layers.{m.Groups[1].Value}.";
        switch (m.Groups[2].Value)
        {
            case "attn_qkv.weight":
                yield return layer + "attention.q.weight";
                yield return layer + "attention.k.weight";
                yield return layer + "attention.v.weight";
                break;
            case "ffn_up.weight":
                yield return layer + "mlp.gate.weight";
                break;
        }
    }

    private static bool IsGguf(string path)
    {
        using var stream = File.OpenRead(path);
        Span<byte> magic = stackalloc byte[4];
        return stream.Read(magic) == 4 && BitConverter.ToUInt32(magic) == GgufFile.Magic;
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

        if (sums.Count == 0)
        {
            throw new InvalidDataException($"{path} is a GGUF file without importance matrix entries (<tensor>.in_sum2).");
        }

        var result = new Dictionary<string, float[]>(StringComparer.Ordinal);
        foreach (var (name, sumTensor) in sums)
        {
            if (!counts.TryGetValue(name, out var countTensor) || sumTensor.DataType != DataType.F32 || countTensor.DataType != DataType.F32)
            {
                throw new InvalidDataException($"Importance matrix entry {name}: f32 sums and counts expected.");
            }

            var s = Floats(file, sumTensor);
            var c = Floats(file, countTensor);
            if (c.Length == 0)
            {
                continue;
            }

            if (s.Length == 0 || s.Length % c.Length != 0)
            {
                throw new InvalidDataException($"Importance matrix entry {name}: {s.Length} sums for {c.Length} counts.");
            }

            int ne0 = s.Length / c.Length;
            var values = new float[s.Length];
            for (int j = 0; j < c.Length; j++)
            {
                float count = (long)Math.Round((double)c[j], MidpointRounding.AwayFromZero);   // std::lround, then back to float
                for (int i = 0; i < ne0; i++)
                {
                    values[j * ne0 + i] = count > 0f ? s[j * ne0 + i] / count : 1f;
                }
            }

            result[name] = values;
        }

        return result;
    }

    private static unsafe float[] Floats(GgufFile file, GgufTensorInfo t)
    {
        file.ThrowIfDisposed();
        var values = new float[t.ByteSize / 4];
        new ReadOnlySpan<float>(file.BasePointer + t.Offset, values.Length).CopyTo(values);
        return values;
    }

    private static Dictionary<string, float[]> LoadLegacy(string path)
    {
        using var reader = new BinaryReader(File.OpenRead(path), Encoding.UTF8);
        long length = reader.BaseStream.Length;
        int entries = length >= 4 ? reader.ReadInt32() : 0;
        if (entries < 1 || entries > length / 12)
        {
            throw new InvalidDataException($"{path} is neither a GGUF nor a legacy llama.cpp importance matrix.");
        }

        var result = new Dictionary<string, float[]>(StringComparer.Ordinal);
        try
        {
            for (int e = 0; e < entries; e++)
            {
                int nameLength = reader.ReadInt32();
                if (nameLength < 0 || nameLength > 4096)
                {
                    throw new InvalidDataException($"{path}: entry {e} has a name of {nameLength} bytes.");
                }

                string name = Encoding.UTF8.GetString(reader.ReadBytes(nameLength));
                int calls = reader.ReadInt32();
                int count = reader.ReadInt32();
                if (count < 1 || count > (length - reader.BaseStream.Position) / 4)
                {
                    throw new InvalidDataException($"{path}: entry {name} has {count} values.");
                }

                var values = new float[count];
                for (int i = 0; i < count; i++)
                {
                    float sum = reader.ReadSingle();
                    values[i] = calls > 0 ? sum / calls : sum;
                }

                result[name] = values;
            }
        }
        catch (EndOfStreamException)
        {
            throw new InvalidDataException($"{path} ends inside an importance matrix entry.");
        }

        return result;
    }
}
