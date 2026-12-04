using System.Buffers.Binary;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// SpQR checkpoints (sparse-quantized representation, <c>quant_method spqr</c>, the spqr_quant <c>QuantizedLinear</c> state):
/// <c>X.dense_weights</c> I64, <c>X.row_offsets</c> I32, <c>X.col_vals</c> I32 and <c>X.in_perm</c> I32 become a dense F16
/// <c>X.weight</c> [N, K] while the weight is read.
/// </summary>
/// <remarks>
/// Layout (spqr_quant 0.2.0 <c>tensor_compress_interleaved</c>, read back by its <c>dequantize_compressed</c>): the [N, K] matrix (in the
/// permuted input order) is cut into 16 x 16 tiles, row tiles outer, column tiles inner, and every tile row is one 64-bit word: bits
/// 0-2 the 3-bit first-order scale code, 3-5 the zero-point code, 6-53 the sixteen 3-bit weight codes, 54-63 a fragment of the tile's
/// second-order statistics. The fragments of the tile's rows 2t and 2t + 1 are or-ed into byte t of a 64-bit word holding four f16
/// values: scale-of-scale, scale-of-zero, zero-of-scale, zero-of-zero. Then <c>s = ss * (q_s - sz)</c>, <c>z = zs * (q_z - zz)</c>
/// and the value <c>s * (q - z)</c>, every operation rounded to f16. The sparse outliers are CSR (<c>row_offsets</c> of N + 1) or
/// PTCSR (one offset per 16-row tile row, entry j belongs to row 16 r + j mod 16), each <c>col_vals</c> word the column in its low and
/// the f16 value in its high 16 bits; they are added to the value in f32 and the sum rounded to f16. <c>in_perm</c> packs two u16
/// per word: the kernel reads input <c>in_perm[j]</c> for column j, so column j lands at dense column <c>in_perm[j]</c> (an empty
/// tensor is the identity). Only 3 bits with 16 x 16 tiles exist (the library's kernels support nothing else), and N and K must be
/// multiples of 16. This is a dequantize-at-import fallback (no SpQR kernel); rows are decoded on demand.
/// </remarks>
internal static class HfSpqrWeights
{
    /// <summary>Tile height and width (<c>beta1</c>, <c>beta2</c>).</summary>
    internal const int Tile = 16;

    private static readonly string[] s_suffixes = [".dense_weights", ".row_offsets", ".col_vals", ".in_perm"];

    /// <summary>The checkpoint tensors with SpQR modules replaced by dense weights; <paramref name="tensors"/> itself when there are none.</summary>
    /// <exception cref="NotSupportedException">The settings or a module's layout are not readable.</exception>
    public static IReadOnlyDictionary<string, SafetensorsTensor> Resolve(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        if (!config.TryGetQuantization("quantization_config", out var settings)
            || !settings.TryGetProperty("quant_method", out var method) || method.GetString() != "spqr")
        {
            return tensors;
        }

        var modules = tensors.Keys.Where(name => name.EndsWith(".dense_weights", StringComparison.Ordinal))
            .Select(name => name[..^".dense_weights".Length])
            .Where(module => tensors.ContainsKey(module + ".row_offsets") && tensors.ContainsKey(module + ".col_vals"))
            .ToList();
        if (modules.Count == 0)
        {
            return tensors;
        }

        int bits = HfPackedBits.Int(settings, "bits", 3);
        int beta1 = HfPackedBits.Int(settings, "beta1", Tile);
        int beta2 = HfPackedBits.Int(settings, "beta2", Tile);
        if (bits != 3 || beta1 != Tile || beta2 != Tile)
        {
            throw new NotSupportedException($"SpQR with {bits} bits and {beta1} x {beta2} tiles (only 3 bits with 16 x 16 tiles are read).");
        }

        var result = new Dictionary<string, SafetensorsTensor>(tensors, StringComparer.Ordinal);
        foreach (string module in modules)
        {
            var weight = Convert(module, tensors);
            foreach (string suffix in s_suffixes)
            {
                result.Remove(module + suffix);
            }

            result[module + ".weight"] = weight;
        }

        return result;
    }

    private static unsafe SafetensorsTensor Convert(string module, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        string name = module + ".weight";
        var dense = tensors[module + ".dense_weights"];
        var offsets = tensors[module + ".row_offsets"];
        var values = tensors[module + ".col_vals"];
        tensors.TryGetValue(module + ".in_perm", out var permutation);
        long words = Count(dense);
        long offsetCount = Count(offsets);
        long valueCount = Count(values);
        long permutationCount = permutation is null ? 0 : Count(permutation);
        if (dense.DType != "I64" || offsets.DType != "I32" || values.DType != "I32" || offsetCount < 2
            || permutation is not null && permutationCount > 0 && permutation.DType != "I32")
        {
            throw new NotSupportedException($"{name}: SpQR tensors dense_weights {dense.DType} [{words}], row_offsets {offsets.DType} [{offsetCount}], col_vals {values.DType} [{valueCount}] are not a known layout.");
        }

        // CSR has one offset per row, PTCSR one per 16-row tile row; the dense words (N K / 16) and the permutation (K / 2 words) tell which.
        long rows;
        long columns;
        bool csr;
        if (permutationCount > 0)
        {
            columns = permutationCount * 2;
            rows = words * Tile / columns;
            csr = rows == offsetCount - 1;
        }
        else
        {
            rows = offsetCount - 1;
            csr = rows % Tile == 0 && words * Tile % rows == 0;
            rows = csr ? rows : rows * Tile;
            columns = words * Tile / rows;
        }

        if (rows % Tile != 0 || columns % Tile != 0 || columns > 65536 || rows * columns / Tile != words
            || (csr ? rows + 1 : rows / Tile + 1) != offsetCount)
        {
            throw new NotSupportedException($"{name}: SpQR module with {words} dense words, {offsetCount} row offsets and {permutationCount * 2} permuted inputs is not a [N, K] matrix of 16 x 16 tiles.");
        }

        int k = (int)columns;
        var target = new int[k];
        if (permutationCount > 0)
        {
            var seen = new bool[k];
            for (int j = 0; j < k; j++)
            {
                int value = BinaryPrimitives.ReadUInt16LittleEndian(new ReadOnlySpan<byte>(permutation!.Pointer + j * 2L, 2));
                if (value >= k || seen[value])
                {
                    throw new NotSupportedException($"{name}: SpQR in_perm is not a permutation of the {k} inputs.");
                }

                seen[value] = true;
                target[j] = value;
            }
        }
        else
        {
            for (int j = 0; j < k; j++)
            {
                target[j] = j;
            }
        }

        long last = BinaryPrimitives.ReadInt32LittleEndian(new ReadOnlySpan<byte>(offsets.Pointer + rows / (csr ? 1 : Tile) * 4L, 4));
        if (last > valueCount || last < 0)
        {
            throw new NotSupportedException($"{name}: SpQR row_offsets end at {last}, beyond the {valueCount} col_vals.");
        }

        var decoder = new HfSpqrDecoder(dense, offsets, values, csr, k, target);
        var converted = new WeightInfo
        {
            Name = name,
            Type = DataType.F16,
            Shape = new Shape([(Dim)rows, (Dim)columns]),
            Source = new HfRowConvertedSource(rows, columns * 2L, decoder.DecodeRow),
        };
        return new SafetensorsTensor
        {
            Name = name,
            DType = "F16",
            Type = DataType.F16,
            Shape = [rows, columns],
            Offset = dense.Offset,
            ByteLength = converted.ByteSize,
            File = dense.File,
            Converted = converted,
        };
    }

    private static long Count(SafetensorsTensor tensor) => tensor.Shape.Aggregate(1L, (a, b) => a * b);
}
