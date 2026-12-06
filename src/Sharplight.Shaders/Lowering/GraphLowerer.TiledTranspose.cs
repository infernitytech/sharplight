using System.Globalization;
using System.Text;
using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>Fewest elements from which a transposing copy takes the tiled kernel (below, the generic copy's one launch is as good).</summary>
    private const long TiledTransposeMinElements = 1 << 16;

    /// <summary>
    /// A dense copy whose source's unit-stride axis is not the destination's innermost axis (a transposing <c>Contiguous(Permute)</c>, e.g. the
    /// [P, P, C] ↔ [C, P, P] pair-tensor permutes of ESMFold's triangle multiplications, #1950) as 32 x 32 tiles through shared memory: the
    /// generic copy reads such a view with a stride between neighbouring threads, so every load fetches a sector for one element (11x the
    /// time for 4x the data at P = 1024). A workgroup reads a tile with the lanes along the source's unit-stride axis and writes it with the
    /// lanes along the destination's rows, so both sides move whole sectors. Same-type copies of 2- or 4-byte elements with static shapes only.
    /// </summary>
    /// <returns>True when the copy was emitted.</returns>
    private bool TryEmitTiledTranspose(TensorRef src, TensorRef dst, string name, IEnumerable<Node> nodes)
    {
        if (DiagnosticSwitches.NoTiledTranspose || src.Symbol is not null || dst.Symbol is not null || src.Type != dst.Type
            || src.Type.BlockSize != 1 || src.Type.ElementSize is not (2 or 4) || !dst.IsDense || src.Rank != dst.Rank
            || !src.Shape.SequenceEqual(dst.Shape) || dst.MaxElements < TiledTransposeMinElements)
        {
            return false;
        }

        // Size-1 axes dropped, neighbours the destination and source both walk as one axis merged (the destination is dense).
        var shape = new List<long>();
        var strides = new List<long>();
        for (int axis = 0; axis < src.Rank; axis++)
        {
            if (src.Shape[axis] == 1)
            {
                continue;
            }

            if (src.Strides[axis] == 0)
            {
                return false;   // broadcast
            }

            if (shape.Count > 0 && strides[^1] == src.Strides[axis] * src.Shape[axis])
            {
                shape[^1] *= src.Shape[axis];
                strides[^1] = src.Strides[axis];
                continue;
            }

            shape.Add(src.Shape[axis]);
            strides.Add(src.Strides[axis]);
        }

        int rank = shape.Count;
        int unit = strides.IndexOf(1);
        if (rank < 2 || unit < 0 || unit == rank - 1 || shape[unit] < 8 || shape[^1] < 8 || src.MaxSpanElements > uint.MaxValue
            || dst.MaxElements > uint.MaxValue)
        {
            return false;
        }

        var dense = TensorRef.DenseStrides([.. shape]);
        long rowsK = shape[unit], rowsL = shape[^1];
        long tilesK = (rowsK + 31) / 32, tilesL = (rowsL + 31) / 32;
        var batchAxes = Enumerable.Range(0, rank - 1).Where(a => a != unit).ToArray();
        long batch = batchAxes.Aggregate(1L, (acc, a) => acc * shape[a]);
        long groups = tilesK * tilesL * batch;
        if (groups > int.MaxValue)
        {
            return false;
        }

        string U(long v) => v.ToString(CultureInfo.InvariantCulture) + "u";
        string t = RawType(src.Type);
        var sb = new StringBuilder();
        sb.AppendLine("#include \"math_ext.slang\"");
        sb.AppendLine($"struct Params {{ {t}* in0; {t}* out0; }};");
        sb.AppendLine("groupshared uint tile[32][33];");
        sb.AppendLine("[shader(\"compute\")] [numthreads(256, 1, 1)]");
        sb.AppendLine("void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform Params p) {");
        sb.AppendLine("  uint lane = gtid.x & 31u; uint sub = gtid.x >> 5u;");
        sb.AppendLine($"  uint g = gid.x; uint l0 = (g % {U(tilesL)}) * 32u; g /= {U(tilesL)}; uint k0 = (g % {U(tilesK)}) * 32u; uint b = g / {U(tilesK)};");
        sb.AppendLine("  uint sbase = 0u; uint dbase = 0u;");
        for (int i = batchAxes.Length - 1; i >= 0; i--)
        {
            int a = batchAxes[i];
            sb.AppendLine($"  {{ uint c = b % {U(shape[a])}; b /= {U(shape[a])}; sbase += c * {U(strides[a])}; dbase += c * {U(dense[a])}; }}");
        }

        // Load: lanes along the source's unit-stride axis k; tile[l][k].
        sb.AppendLine("  [ForceUnroll] for (uint r = 0u; r < 4u; r++) {");
        sb.AppendLine("    uint k = k0 + lane; uint l = l0 + sub + r * 8u;");
        sb.AppendLine($"    if (k < {U(rowsK)} && l < {U(rowsL)}) tile[sub + r * 8u][lane] = uint(p.in0[sbase + k + l * {U(strides[^1])}]);");
        sb.AppendLine("  }");
        sb.AppendLine("  GroupMemoryBarrierWithGroupSync();");
        // Store: lanes along the destination's innermost axis l.
        sb.AppendLine("  [ForceUnroll] for (uint r = 0u; r < 4u; r++) {");
        sb.AppendLine("    uint k = k0 + sub + r * 8u; uint l = l0 + lane;");
        sb.AppendLine($"    if (k < {U(rowsK)} && l < {U(rowsL)}) p.out0[dbase + k * {U(dense[unit])} + l] = {t}(tile[lane][sub + r * 8u]);");
        sb.AppendLine("  }");
        sb.AppendLine("}");
        var kernel = _compiler.Compile("transpose.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        Emit(name + "-tiled", nodes, [Always(kernel, _ => new Grid((uint)groups))], [Pointer(src), Pointer(dst)], [src], [dst]);
        return true;
    }
}
