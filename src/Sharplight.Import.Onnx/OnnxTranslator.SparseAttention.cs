using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Import.Onnx;

// com.microsoft SparseAttention (Phi-3-small block-sparse attention) on the GroupQueryAttention building blocks.
internal sealed partial class OnnxTranslator
{
    /// <summary>
    /// SparseAttention: query [B, S, H·D] (or packed QKV [B, S, (H + 2·Hkv)·D]), key/value [B, S, Hkv·D], past key/value [B, Hkv, M, D]
    /// sharing their buffer with present key/value (M = the maximum cache length) → output [B, S, H·D] and present key/value. Row b holds
    /// key_total_sequence_lengths[b] tokens after this step, so its new tokens start at p_b = length_b - S; they overwrite rows p_b..p_b+S-1
    /// of the buffer and every other row is kept. Query i of row b (position p_b + i) sees key j iff j &lt;= p_b + i and the block pair
    /// ((p_b + i) / block, j / block) is set in the CSR block mask (block_row_indices [L, R + 1], block_col_indices [L, nnz]) of layout
    /// h mod L. The mask must be constant; the lengths may be runtime values. Rotary embedding (do_rotary) rotates at p_b + i.
    /// </summary>
    private void SparseAttention(OnnxNode n, TranslatedTensor?[] ins)
    {
        int heads = (int)n.Int("num_heads", 0);
        int kvHeads = (int)n.Int("kv_num_heads", 0);
        long block = n.Int("sparse_block_size", 0);
        string name = Nm(n);
        if (heads <= 0 || kvHeads <= 0 || block <= 0)
        {
            throw new InvalidDataException("SparseAttention needs num_heads, kv_num_heads and sparse_block_size");
        }

        var query = X(ins, 0);
        long s = query.Shape[1].Fixed;
        Value q, k, v;
        long d;
        if (Opt(ins, 1) is null)
        {
            d = query.Shape[2].Fixed / (heads + 2 * kvHeads);
            q = _b.Slice(query, 2, 0, heads * d);
            k = _b.Slice(query, 2, heads * d, kvHeads * d);
            v = _b.Slice(query, 2, (heads + kvHeads) * d, kvHeads * d);
        }
        else
        {
            q = query;
            k = X(ins, 1);
            v = X(ins, 2);
            d = q.Shape[2].Fixed / heads;
        }

        var pastKey = X(ins, 3);
        var pastValue = X(ins, 4);
        long t = pastKey.Shape[2].Fixed;
        var (starts, start) = StartsFromLengths(ins[8] ?? throw new InvalidDataException("SparseAttention needs key_total_sequence_lengths"), s, name);
        if (starts is [var p0] && (p0 < 0 || p0 + s > t))
        {
            throw new InvalidDataException($"SparseAttention writes rows {p0}..{p0 + s} of a {t}-row cache");
        }

        var qh = Rs(q, 0, s, heads, d);
        var kh = Rs(k, 0, s, kvHeads, d);
        if (n.Int("do_rotary", 0) != 0)
        {
            var (cos, sin) = RotaryAtStarts(ConstIn(ins, 9, "SparseAttention cos_cache"), ConstIn(ins, 10, "SparseAttention sin_cache"), s, starts, start, name);
            bool interleaved = n.Int("rotary_interleaved", 0) != 0;
            qh = Rotate(qh, cos, sin, interleaved);
            kh = Rotate(kh, cos, sin, interleaved);
        }

        qh = _b.Permute(qh, 0, 2, 1, 3);
        kh = OverwriteCache(pastKey, _b.Permute(kh, 0, 2, 1, 3), starts, start, name + ".k");
        var vh = OverwriteCache(pastValue, _b.Permute(Rs(v, 0, s, kvHeads, d), 0, 2, 1, 3), starts, start, name + ".v");
        if (n.Outputs.Count > 1 && n.Outputs[1] != "")
        {
            SetDyn(n, 1, kh);
        }

        if (n.Outputs.Count > 2 && n.Outputs[2] != "")
        {
            SetDyn(n, 2, vh);
        }

        var layouts = BlockLayouts(ConstIn(ins, 5, "SparseAttention block_row_indices"), ConstIn(ins, 6, "SparseAttention block_col_indices"), t, block);
        var bias = _b.Add(GqaMask(s, t, starts, start, true, -1, name), BlockSparseMask(layouts, heads, s, t, block, starts, start, name));
        float scale = n.Float("scale", 0f) is var sc && sc != 0 ? sc : 1f / MathF.Sqrt(d);
        var (y, _, _) = MultiHeadCore(qh, kh, vh, scale, bias, 0f, null, name, needScores: false);
        SetDyn(n, 0, MergeHeads(y, name));
    }

    /// <summary>
    /// Start rows p_b = length_b - S of the new tokens from per-row total lengths [B]: a constant uniform start, or a [B] value (a
    /// constant for constant ragged lengths, else computed at run time).
    /// </summary>
    private (long[]? Starts, Value? Start) StartsFromLengths(TranslatedTensor lengths, long s, string name)
    {
        if (!lengths.IsConst)
        {
            return (null, _b.Scale(AsValue(lengths), 1f, -s));
        }

        long[] starts = [.. lengths.C!.Ints().Select(l => l - s)];
        return starts.Distinct().Count() == 1
            ? ([starts[0]], null)
            : (null, F32Const([.. starts.Select(p => (float)p)], name + ".starts"));
    }

    /// <summary>
    /// The CSR block masks as dense [L, R, R] flags (R = the block rows covering <paramref name="t"/> positions; rows or columns the CSR
    /// does not reach stay unset).
    /// </summary>
    private static float[,,] BlockLayouts(OnnxConst rowIndices, OnnxConst colIndices, long t, long block)
    {
        if (rowIndices.Rank != 2 || colIndices.Rank != 2 || rowIndices.Dims[0] != colIndices.Dims[0])
        {
            throw new InvalidDataException("SparseAttention block_row_indices / block_col_indices must be [layouts, rows + 1] / [layouts, nnz]");
        }

        int count = (int)rowIndices.Dims[0];
        int csrRows = (int)rowIndices.Dims[1] - 1;
        int nnz = (int)colIndices.Dims[1];
        int rows = (int)((t + block - 1) / block);
        var offsets = rowIndices.Ints();
        var columns = colIndices.Ints();
        var flags = new float[count, rows, rows];
        for (int l = 0; l < count; l++)
        {
            for (int r = 0; r < Math.Min(rows, csrRows); r++)
            {
                long begin = offsets[l * (csrRows + 1) + r];
                long end = offsets[l * (csrRows + 1) + r + 1];
                if (begin < 0 || end < begin || end > nnz)
                {
                    throw new InvalidDataException($"SparseAttention block_row_indices of layout {l} are not CSR offsets into {nnz} columns");
                }

                for (long e = begin; e < end; e++)
                {
                    long c = columns[l * nnz + e];
                    if (c >= 0 && c < rows)
                    {
                        flags[l, r, c] = 1f;
                    }
                }
            }
        }

        return flags;
    }

    /// <summary>
    /// The additive block mask (0 where the block pair is set, -1e30 elsewhere; the causal mask is added separately) broadcastable to
    /// [B, H, S, T]: a constant [1, H or L, S, R] expanded over key columns for a constant start, else gathered from the layouts by the
    /// runtime query blocks.
    /// </summary>
    private Value BlockSparseMask(float[,,] layouts, int heads, long s, long t, long block, long[]? starts, Value? start, string name)
    {
        int count = layouts.GetLength(0);
        int rows = layouts.GetLength(1);
        // Key column j reads block column j / block.
        var columnBlock = IndexConstant(name + ".key_blocks", [.. Enumerable.Range(0, (int)t).Select(j => (int)(j / block))]);
        Value perLayout;   // [L, B or 1, S, T] flags
        if (starts is [var p])
        {
            var flags = new float[count * s * rows];
            for (int l = 0; l < count; l++)
            {
                for (long i = 0; i < s; i++)
                {
                    long r = (p + i) / block;
                    for (int c = 0; c < rows; c++)
                    {
                        flags[(l * s + i) * rows + c] = r < rows ? layouts[l, r, c] : 0f;
                    }
                }
            }

            var blockFlags = _b.Constant(name + ".block_flags", DataType.F32, new Shape(count, 1, s, rows), ToBytes(flags));
            perLayout = Emit("GatherAxis", [blockFlags, columnBlock], Attributes.From(("axis", 3L)));
        }
        else
        {
            // Query block of every position (positions past the cache read the last block row; they cannot occur in a valid model).
            var positionBlock = F32Const([.. Enumerable.Range(0, (int)t).Select(j => (float)Math.Min(j / block, rows - 1))], name + ".position_blocks");
            var positions = _b.Add(Rs(start!, 0, 1), F32Const([.. Enumerable.Range(0, (int)s).Select(i => (float)i)], name + ".offsets"));
            var clamped = Emit("Clip", [positions], Attributes.From(("min", 0f), ("max", (float)(t - 1))));
            var queryBlock = Emit("GatherAxis", [positionBlock, Emit("Cast", [clamped], Attributes.From(("type", "i32")))], Attributes.From(("axis", 0L)));
            var table = new float[count * rows * rows];
            for (int l = 0; l < count; l++)
            {
                for (int r = 0; r < rows; r++)
                {
                    for (int c = 0; c < rows; c++)
                    {
                        table[(l * rows + r) * rows + c] = layouts[l, r, c];
                    }
                }
            }

            var layoutTable = _b.Constant(name + ".layouts", DataType.F32, new Shape(count, rows, rows), ToBytes(table));
            var rowFlags = Emit("GatherAxis", [layoutTable, Emit("Cast", [queryBlock], Attributes.From(("type", "i32")))], Attributes.From(("axis", 1L)));  // [L, B, S, R]
            perLayout = Emit("GatherAxis", [rowFlags, columnBlock], Attributes.From(("axis", 3L)));
        }

        // Head h uses layout h mod L.
        if (count != heads && count != 1)
        {
            perLayout = Emit("GatherAxis", [perLayout, IndexConstant(name + ".head_layouts", [.. Enumerable.Range(0, heads).Select(h => h % count)])],
                Attributes.From(("axis", 0L)));
        }

        var bias = _b.Scale(perLayout, 1e30f, -1e30f);
        return _b.Permute(bias, 1, 0, 2, 3);
    }

    /// <summary>
    /// The present buffer [B, H, M, D] of a shared past/present buffer: rows p_b..p_b+S-1 replaced by the new keys or values [B, H, S, D],
    /// every other row kept. The start is the constant <paramref name="starts"/>[0], or the runtime rows <paramref name="start"/> [B].
    /// </summary>
    private Value OverwriteCache(Value buffer, Value fresh, long[]? starts, Value? start, string name)
    {
        long t = buffer.Shape[2].Fixed;
        long s = fresh.Shape[2].Fixed;
        if (starts is [var p])
        {
            var parts = new List<Value>();
            if (p > 0)
            {
                parts.Add(_b.Slice(buffer, 2, 0, p));
            }

            parts.Add(fresh);
            if (p + s < t)
            {
                parts.Add(_b.Slice(buffer, 2, p + s, t - p - s));
            }

            return parts.Count == 1 ? fresh : Emit("Concat", [.. parts], Attributes.From(("axis", 2L)));
        }

        var offsets = new float[t * s];
        for (long j = 0; j < t; j++)
        {
            for (long i = 0; i < s; i++)
            {
                offsets[j * s + i] = j - i;
            }
        }

        // select[b, j, i] = (j - i == p_b); row j is kept iff no new row lands there (j < p_b or j >= p_b + S).
        var first = Rs(start!, 0, 1, 1, 1);
        var select = _b.Binary("Equal", _b.Constant(name + ".rows", DataType.F32, new Shape(t, s), ToBytes(offsets)), first);
        var written = Emit("Reduce", [select], Attributes.From(("mode", "sum"), ("axes", L(-1)), ("keepdims", true)));
        var kept = _b.Mul(buffer, _b.Scale(written, -1f, 1f));
        return _b.Add(kept, Emit("BatchMatMul", [select, fresh]));
    }
}
