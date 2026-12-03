using Sharplight.Models;

namespace Sharplight.Package;

/// <summary>
/// Encodes the WCBK section: <c>i32 count</c>, then per weight with a codebook form (<see cref="WeightInfo.Codebook"/>) its name and the
/// names of its codes, codebooks and scales in the weight index. A weight that is decoded from that form
/// (<see cref="IsDecoded"/>) has no entry in the weight index and no bytes in the file: the reader rebuilds it from the three tensors.
/// </summary>
internal static class WeightCodebookCodec
{
    /// <summary>The weights of <paramref name="weights"/> with a form to store, in name order.</summary>
    public static IReadOnlyList<WeightInfo> Entries(IEnumerable<WeightInfo> weights)
        => [.. weights.Where(w => w is { Codebook: { } codebook, InputOrder: null } && w.Type == codebook.Codebooks.Type && w.Shape.Equals(codebook.DenseShape))
            .OrderBy(w => w.Name, StringComparer.Ordinal)];

    /// <summary>Whether <paramref name="w"/>'s bytes are decoded from its codebook form, so that storing the form stores the weight.</summary>
    public static bool IsDecoded(WeightInfo w)
        => w is { Codebook: { } codebook, InputOrder: null, Source: CodebookWeightSource source } && ReferenceEquals(source.Weight, codebook);

    /// <summary>Bytes of <paramref name="weights"/> as a package stores them: weights decoded from a codebook form count as that form.</summary>
    public static long StoredBytes(IEnumerable<WeightInfo> weights)
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        return weights.SelectMany(w => IsDecoded(w) ? w.Codebook!.Tensors : [w]).Where(w => names.Add(w.Name)).Sum(w => w.ByteSize);
    }

    /// <summary>Writes the forms of <paramref name="entries"/>.</summary>
    public static void Write(BinaryWriter w, IReadOnlyList<WeightInfo> entries)
    {
        w.Write(entries.Count);
        foreach (var e in entries)
        {
            MetadataCodec.WriteString(w, e.Name);
            foreach (var tensor in e.Codebook!.Tensors)
            {
                MetadataCodec.WriteString(w, tensor.Name);
            }
        }
    }

    /// <summary>Adds each weight the section names to <paramref name="weights"/> (decoded on demand), or its form to the stored weight of that name.</summary>
    /// <returns>The added (decoded) weights.</returns>
    /// <exception cref="InvalidDataException">A tensor of a form is missing, or the tensors are not a codebook layout of the weight.</exception>
    public static IReadOnlyList<WeightInfo> Apply(BinaryReader r, Dictionary<string, WeightInfo> weights)
    {
        int n = r.ReadInt32();
        var decoded = new List<WeightInfo>();
        for (int i = 0; i < n; i++)
        {
            string name = MetadataCodec.ReadString(r);
            var codebook = new CodebookWeight { Codes = Tensor(), Codebooks = Tensor(), Scales = Tensor() };
            WeightInfo dense;
            try
            {
                dense = codebook.ToDense(name);
            }
            catch (NotSupportedException e)
            {
                throw new InvalidDataException(e.Message, e);
            }

            if (!weights.TryGetValue(name, out var stored))
            {
                weights.Add(name, dense);
                decoded.Add(dense);
                continue;
            }

            if (stored.Type != dense.Type || !stored.Shape.Equals(dense.Shape))
            {
                throw new InvalidDataException($"Weight {stored} does not match its codebook form {dense}.");
            }

            weights[name] = new WeightInfo { Name = name, Type = stored.Type, Shape = stored.Shape, Source = stored.Source, Codebook = codebook };
            Graph.Optimization.CodebookDensification.Remember(codebook.Codes, weights[name]);

            WeightInfo Tensor()
            {
                string tensor = MetadataCodec.ReadString(r);
                return weights.GetValueOrDefault(tensor) ?? throw new InvalidDataException($"Weight {name}: its codebook tensor '{tensor}' is missing.");
            }
        }

        return decoded;
    }
}
