using System.Text;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

// Neighborhood attention (DiNAT / NAT).
internal sealed partial class GraphLowerer
{
    /// <summary>Queries per workgroup of <c>neighborhood_attention</c>: consecutive queries of one grid row, one per thread.</summary>
    private const int NeighborhoodQueriesPerGroup = 64;

    /// <summary>The window tables of <c>NeighborhoodAttention2D</c> per (height, width, kernel, dilation), shared by a stage's layers.</summary>
    private readonly Dictionary<(long, long, long, long), TensorRef> _neighborhoodTables = [];

    /// <summary>
    /// NeighborhoodAttention2D (see <c>StandardOps.NeighborhoodAttention2D</c>, #1280). The tiled kernel runs when it applies (head size a multiple of 4, the
    /// tile's window columns fit in shared memory; <see cref="TryLowerNeighborhoodAttentionTiled"/>, #1152: 4-21x faster per launch on the RTX 5090). Otherwise one
    /// thread per (query, head), 64 queries of one head per workgroup: each thread reads its kernel² keys and values straight from k and v (window starts
    /// per grid row and column from a table built with <see cref="NeighborhoodWindows"/>) and keeps an online softmax with the weighted values in registers,
    /// so nothing is gathered: the reuse of a key by the queries around it comes from the caches.
    /// </summary>
    private void LowerNeighborhoodAttention(Node n)
    {
        const int Threads = NeighborhoodQueriesPerGroup;
        var a = n.Attributes;
        var q = AsRowStridedF32(Ref(n.Inputs[0]), "natten-q");
        var k = AsRowStridedF32(Ref(n.Inputs[1]), "natten-k");
        var v = AsRowStridedF32(Ref(n.Inputs[2]), "natten-v");
        var rpb = AsDenseF32(Ref(n.Inputs[3]), "natten-rpb");
        var y = Produce(n.Output);
        long height = a.Get<long>("height");
        long width = a.Get<long>("width");
        long kernel = a.Get<long>("kernel");
        long dilation = a.Get("dilation", 1L);
        long heads = a.Get<long>("heads");
        long channels = q.Shape[1];
        long dim = channels / heads;
        long side = (2 * kernel) - 1;
        long rows = height * width;
        long qStride = RowStride(q), kStride = RowStride(k), vStride = RowStride(v);
        float scale = a.Get("scale", 1f / MathF.Sqrt(dim));
        if (TryLowerNeighborhoodAttentionTiled(n, q, k, v, rpb, y, height, width, kernel, dilation, heads, dim, scale))
        {
            return;
        }

        var table = NeighborhoodTable(height, width, kernel, dilation);
        var sb = new StringBuilder();
        // The row tile's union bounds the loop around the barriers: SL_UNIFORM (wgsl_ptr.slang on WGSL, #2146; the identity elsewhere).
        sb.AppendLine("#ifndef SL_UNIFORM\n#define SL_UNIFORM(x) (x)\n#endif");
        sb.AppendLine("struct Params { float* in0; float* in1; float* in2; float* in3; uint* in4; float* out0; };");
        sb.AppendLine($$"""
            [shader("compute")] [numthreads({{Threads}}, 1, 1)]
            void main(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID, uniform Params p) {
              uint query = gid.x * {{Threads}}u + lt.x;
              uint h = gid.y;
              if (query >= {{rows}}u) return;
              uint i = query / {{width}}u;
              uint j = query % {{width}}u;
              uint si = p.in4[i];
              uint bi = p.in4[{{height}}u + i];
              uint sj = p.in4[{{2 * height}}u + j];
              uint bj = p.in4[{{2 * height + width}}u + j];
              uint qb = query * {{qStride}}u + h * {{dim}}u;
              uint yb = query * {{channels}}u + h * {{dim}}u;
              float qv[{{dim}}];
              float acc[{{dim}}];
              for (uint d = 0u; d < {{dim}}u; d++) {
                qv[d] = p.in0[qb + d] * {{F(scale)}};
                acc[d] = 0.0;
              }
              float m = -3.0e38;
              float l = 0.0;
              for (uint ki = 0u; ki < {{kernel}}u; ki++) {
                uint kr = (si + ki * {{dilation}}u) * {{width}}u + sj;
                uint br = h * {{side * side}}u + (bi + ki) * {{side}}u + bj;
                for (uint kj = 0u; kj < {{kernel}}u; kj++) {
                  uint kp = kr + kj * {{dilation}}u;
                  uint kb = kp * {{kStride}}u + h * {{dim}}u;
                  uint vb = kp * {{vStride}}u + h * {{dim}}u;
                  float s = p.in3[br + kj];
                  for (uint d = 0u; d < {{dim}}u; d++) {
                    s += qv[d] * p.in1[kb + d];
                  }
                  float mn = max(m, s);
                  float c = exp(m - mn);
                  float e = exp(s - mn);
                  l = l * c + e;
                  for (uint d = 0u; d < {{dim}}u; d++) {
                    acc[d] = acc[d] * c + e * p.in2[vb + d];
                  }
                  m = mn;
                }
              }
              float inv = 1.0 / l;
              for (uint d = 0u; d < {{dim}}u; d++) {
                p.out0[yb + d] = acc[d] * inv;
              }
            }
            """);
        var compiled = _compiler.Compile("natten.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        var grid = new Grid((uint)((rows + Threads - 1) / Threads), (uint)heads);
        Emit($"natten {n.Output.Name}", [n], [Always(compiled, _ => grid)],
            [Pointer(q), Pointer(k), Pointer(v), Pointer(rpb), Pointer(table), Pointer(y)], [q, k, v, rpb, table], [y]);
    }

    /// <summary>The window starts and bias offsets of every grid row and column: [rowStart × H, rowBias × H, colStart × W, colBias × W].</summary>
    private TensorRef NeighborhoodTable(long height, long width, long kernel, long dilation)
    {
        var key = (height, width, kernel, dilation);
        if (_neighborhoodTables.TryGetValue(key, out var table))
        {
            return table;
        }

        int h = (int)height, w = (int)width, kk = (int)kernel, dil = (int)dilation;
        var words = new uint[2 * (h + w)];
        for (int i = 0; i < h; i++)
        {
            words[i] = (uint)NeighborhoodWindows.Start(i, h, kk, dil);
            words[h + i] = (uint)NeighborhoodWindows.BiasStart(i, h, kk, dil);
        }

        for (int j = 0; j < w; j++)
        {
            words[(2 * h) + j] = (uint)NeighborhoodWindows.Start(j, w, kk, dil);
            words[(2 * h) + w + j] = (uint)NeighborhoodWindows.BiasStart(j, w, kk, dil);
        }

        table = ConstTable($"natten-windows {height}x{width} k{kernel} d{dilation}", words);
        _neighborhoodTables[key] = table;
        return table;
    }

    /// <summary>Threads per workgroup of the tiled <c>natten_tiled</c> kernel: a tile of up to 64 queries of one residue class (modulo the dilation), one per thread.</summary>
    private const int NeighborhoodTileThreads = 64;

    /// <summary>The window and tile tables of the tiled kernel per (height, width, kernel, dilation), shared by a stage's layers.</summary>
    private readonly Dictionary<(long, long, long, long), TensorRef> _neighborhoodTiledTables = [];

    /// <summary>
    /// NeighborhoodAttention2D as query tiles (#1152): a workgroup takes up to TI × TJ queries of one head that lie in one residue class modulo the dilation
    /// (so their windows lie on one sub-grid and overlap), and streams the union of their windows through threadgroup memory one key row at a time: every key
    /// and value of the union is read from k / v once per tile (coalesced, a row of keys at a time) instead of once per query, and each thread scores its
    /// query against the row's kernel keys from shared memory, with one softmax rescale per row. Returns false (the per-query kernel runs) when a tile's column
    /// union would not fit the shared-memory budget.
    /// </summary>
    private bool TryLowerNeighborhoodAttentionTiled(Node n, TensorRef q, TensorRef k, TensorRef v, TensorRef rpb, TensorRef y, long height, long width,
        long kernel, long dilation, long heads, long dim, float scale)
    {
        const int Threads = NeighborhoodTileThreads;
        int h = (int)height, w = (int)width, dil = (int)dilation;
        // Tile sides: at most 32 columns (one warp per tile row on 32-wide subgroups) and 64 queries, balanced so that the last tile of a sub-grid is not mostly idle.
        int subH = (h + dil - 1) / dil, subW = (w + dil - 1) / dil;
        int tj = CeilDiv(subW, CeilDiv(subW, 32));
        int ti = CeilDiv(subH, CeilDiv(subH, Threads / tj));
        var rows = NeighborhoodTiles(h, ti, (int)kernel, dil);
        var cols = NeighborhoodTiles(w, tj, (int)kernel, dil);
        int rowTiles = rows.Length / 4;
        int colTiles = cols.Length / 4;
        int columnUnion = 0;
        for (int c = 3; c < cols.Length; c += 4)
        {
            columnUnion = Math.Max(columnUnion, (int)cols[c]);
        }

        // Keys and values of one union row as float4 rows padded by one vector (conflict-free reads across a warp's queries).
        long vectors = dim / 4;
        long stride = vectors + 1;
        if (dim % 4 != 0 || 2 * columnUnion * stride * 16 > Math.Min(_opt.MaxSharedMemory, 32768) || kernel > 15)
        {
            return false;
        }

        var table = NeighborhoodTiledTable(height, width, kernel, dilation, rows, cols);
        long channels = heads * dim;
        long side = (2 * kernel) - 1;
        long qStride = RowStride(q), kStride = RowStride(k), vStride = RowStride(v);
        bool vectorKv = k.ByteOffset % 16 == 0 && v.ByteOffset % 16 == 0 && kStride % 4 == 0 && vStride % 4 == 0;
        string loadQ = q.ByteOffset % 16 == 0 && qStride % 4 == 0 ? "*(float4*)(p.in0 + qb + 4u * d)"
            : "float4(p.in0[qb + 4u * d], p.in0[qb + 4u * d + 1u], p.in0[qb + 4u * d + 2u], p.in0[qb + 4u * d + 3u])";
        string store = y.ByteOffset % 16 == 0 ? "*(float4*)(p.out0 + yb + 4u * d) = o;"
            : "p.out0[yb + 4u * d] = o.x; p.out0[yb + 4u * d + 1u] = o.y; p.out0[yb + 4u * d + 2u] = o.z; p.out0[yb + 4u * d + 3u] = o.w;";
        // Unaligned k / v stage whole float4s built from scalar loads: one thread per vector, never per component. Components of one threadgroup
        // float4 stored by different threads lose writes on Metal (#2175: the offset-1 case gave 0 / garbage for every query on the Apple M6).
        string stage = vectorKv
            ? $$"""
                for (uint e = t; e < colUnion * {{vectors}}u; e += {{Threads}}u) {
                  uint c = e / {{vectors}}u;
                  uint d = e % {{vectors}}u;
                  ks[c * {{stride}}u + d] = *(float4*)(p.in1 + keyRow + c * {{dilation * kStride}}u + 4u * d);
                  vs[c * {{stride}}u + d] = *(float4*)(p.in2 + valueRow + c * {{dilation * vStride}}u + 4u * d);
                }
              """
            : $$"""
                for (uint e = t; e < colUnion * {{vectors}}u; e += {{Threads}}u) {
                  uint c = e / {{vectors}}u;
                  uint d = e % {{vectors}}u;
                  uint kx = keyRow + c * {{dilation * kStride}}u + 4u * d;
                  uint vx = valueRow + c * {{dilation * vStride}}u + 4u * d;
                  ks[c * {{stride}}u + d] = float4(p.in1[kx], p.in1[kx + 1u], p.in1[kx + 2u], p.in1[kx + 3u]);
                  vs[c * {{stride}}u + d] = float4(p.in2[vx], p.in2[vx + 1u], p.in2[vx + 2u], p.in2[vx + 3u]);
                }
              """;
        int rowTileBase = 2 * (h + w);
        int colTileBase = rowTileBase + (4 * rowTiles);
        var sb = new StringBuilder();
        // The row tile's union bounds the loop around the barriers: SL_UNIFORM (wgsl_ptr.slang on WGSL, #2146; the identity elsewhere).
        sb.AppendLine("#ifndef SL_UNIFORM\n#define SL_UNIFORM(x) (x)\n#endif");
        sb.AppendLine("struct Params { float* in0; float* in1; float* in2; float* in3; uint* in4; float* out0; };");
        sb.AppendLine($"groupshared float4 ks[{columnUnion * stride}];");
        sb.AppendLine($"groupshared float4 vs[{columnUnion * stride}];");
        sb.AppendLine($$"""
            [shader("compute")] [numthreads({{Threads}}, 1, 1)]
            void main(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID, uniform Params p) {
              uint t = lt.x;
              uint rt = {{rowTileBase}}u + gid.y * 4u;
              uint ct = {{colTileBase}}u + gid.x * 4u;
              uint h = gid.z;
              uint rowFirst = p.in4[rt];
              uint rowCount = p.in4[rt + 1u];
              uint rowLo = p.in4[rt + 2u];
              uint rowUnion = SL_UNIFORM(p.in4[rt + 3u]);
              uint colFirst = p.in4[ct];
              uint colCount = p.in4[ct + 1u];
              uint colLo = p.in4[ct + 2u];
              uint colUnion = p.in4[ct + 3u];
              uint ta = t / {{tj}}u;
              uint tb = t % {{tj}}u;
              bool active = ta < rowCount && tb < colCount;
              uint i = active ? rowFirst + ta * {{dilation}}u : rowFirst;
              uint j = active ? colFirst + tb * {{dilation}}u : colFirst;
              uint ru = (p.in4[i] - rowLo) / {{dilation}}u;
              uint bi = p.in4[{{height}}u + i];
              uint cu = (p.in4[{{2 * height}}u + j] - colLo) / {{dilation}}u;
              uint bj = p.in4[{{2 * height + width}}u + j];
              uint qb = (i * {{width}}u + j) * {{qStride}}u + h * {{dim}}u;
              uint yb = (i * {{width}}u + j) * {{channels}}u + h * {{dim}}u;
              float4 qv[{{vectors}}];
              float4 acc[{{vectors}}];
              [ForceUnroll] for (uint d = 0u; d < {{vectors}}u; d++) {
                qv[d] = {{loadQ}} * {{F(scale)}};
                acc[d] = float4(0.0);
              }
              float m = -3.0e38;
              float l = 0.0;
              for (uint u = 0u; u < rowUnion; u++) {
                uint unionRow = (rowLo + u * {{dilation}}u) * {{width}}u + colLo;
                uint keyRow = unionRow * {{kStride}}u + h * {{dim}}u;
                uint valueRow = unionRow * {{vStride}}u + h * {{dim}}u;
                GroupMemoryBarrierWithGroupSync();
            {{stage}}
                GroupMemoryBarrierWithGroupSync();
                if (active && u >= ru && u < ru + {{kernel}}u) {
                  uint br = h * {{side * side}}u + (bi + u - ru) * {{side}}u + bj;
                  float s[{{kernel}}];
                  float rm = m;
                  [ForceUnroll] for (uint kj = 0u; kj < {{kernel}}u; kj++) {
                    uint kb = (cu + kj) * {{stride}}u;
                    float4 x4 = float4(0.0);
                    [ForceUnroll] for (uint d = 0u; d < {{vectors}}u; d++) {
                      x4 += qv[d] * ks[kb + d];
                    }
                    float x = p.in3[br + kj] + ((x4.x + x4.y) + (x4.z + x4.w));
                    s[kj] = x;
                    rm = max(rm, x);
                  }
                  float r = exp(m - rm);
                  l *= r;
                  [ForceUnroll] for (uint d = 0u; d < {{vectors}}u; d++) {
                    acc[d] *= r;
                  }
                  [ForceUnroll] for (uint kj = 0u; kj < {{kernel}}u; kj++) {
                    uint kb = (cu + kj) * {{stride}}u;
                    float e = exp(s[kj] - rm);
                    l += e;
                    [ForceUnroll] for (uint d = 0u; d < {{vectors}}u; d++) {
                      acc[d] += e * vs[kb + d];
                    }
                  }
                  m = rm;
                }
              }
              if (active) {
                float inv = 1.0 / l;
                [ForceUnroll] for (uint d = 0u; d < {{vectors}}u; d++) {
                  float4 o = acc[d] * inv;
                  {{store}}
                }
              }
            }
            """);
        var compiled = _compiler.Compile("natten_tiled.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        var grid = new Grid((uint)colTiles, (uint)rowTiles, (uint)heads);
        Emit($"natten_tiled {n.Output.Name}", [n], [Always(compiled, _ => grid)],
            [Pointer(q), Pointer(k), Pointer(v), Pointer(rpb), Pointer(table), Pointer(y)], [q, k, v, rpb, table], [y]);
        return true;
    }

    private static int CeilDiv(int n, int d) => (n + d - 1) / d;

    /// <summary>
    /// q, k or v of NeighborhoodAttention2D (#1839): an f32 [rows, C] view with contiguous rows is read in place at its row stride (DiNAT's q / k / v are
    /// column slices of one fused qkv projection [N, 3C], which would otherwise cost three strided-to-dense copies per op); any other layout as a dense copy.
    /// </summary>
    private TensorRef AsRowStridedF32(TensorRef r, string why)
        => r.Type == DataType.F32 && r.Rank == 2 && (r.Strides[1] == 1 || r.Shape[1] == 1) && (r.Shape[0] == 1 || r.Strides[0] >= r.Shape[1])
            ? r : AsDenseF32(r, why);

    /// <summary>Elements between consecutive rows of a [rows, C] view from <see cref="AsRowStridedF32"/>.</summary>
    private static long RowStride(TensorRef r) => r.Shape[0] == 1 ? r.Shape[1] : r.Strides[0];

    /// <summary>
    /// The tiled kernel's table: the window starts and bias offsets of every grid row and column as in <see cref="NeighborhoodTable"/>, then the row tiles and
    /// the column tiles of <see cref="NeighborhoodTiles"/>.
    /// </summary>
    private TensorRef NeighborhoodTiledTable(long height, long width, long kernel, long dilation, uint[] rows, uint[] cols)
    {
        var key = (height, width, kernel, dilation);
        if (_neighborhoodTiledTables.TryGetValue(key, out var table))
        {
            return table;
        }

        int h = (int)height, w = (int)width, kk = (int)kernel, dil = (int)dilation;
        var words = new uint[(2 * (h + w)) + rows.Length + cols.Length];
        for (int i = 0; i < h; i++)
        {
            words[i] = (uint)NeighborhoodWindows.Start(i, h, kk, dil);
            words[h + i] = (uint)NeighborhoodWindows.BiasStart(i, h, kk, dil);
        }

        for (int j = 0; j < w; j++)
        {
            words[(2 * h) + j] = (uint)NeighborhoodWindows.Start(j, w, kk, dil);
            words[(2 * h) + w + j] = (uint)NeighborhoodWindows.BiasStart(j, w, kk, dil);
        }

        rows.CopyTo(words, 2 * (h + w));
        cols.CopyTo(words, (2 * (h + w)) + rows.Length);
        table = ConstTable($"natten-tiles {height}x{width} k{kernel} d{dilation}", words);
        _neighborhoodTiledTables[key] = table;
        return table;
    }

    /// <summary>
    /// The tiles of one axis of <paramref name="length"/> positions: each residue class modulo the dilation in runs of up to <paramref name="tile"/> of its
    /// positions, per tile [first position, positions in the tile, first position of the union of their windows, union length in positions of the sub-grid].
    /// The union length is computed, not assumed: the kernel streams as many union rows as the table says.
    /// </summary>
    private static uint[] NeighborhoodTiles(int length, int tile, int kernel, int dilation)
    {
        var list = new List<uint>();
        for (int r = 0; r < Math.Min(dilation, length); r++)
        {
            int positions = (length - r + dilation - 1) / dilation;
            for (int a0 = 0; a0 < positions; a0 += tile)
            {
                int count = Math.Min(tile, positions - a0);
                int lo = int.MaxValue, hi = int.MinValue;
                for (int a = a0; a < a0 + count; a++)
                {
                    int start = NeighborhoodWindows.Start(r + (a * dilation), length, kernel, dilation);
                    lo = Math.Min(lo, start);
                    hi = Math.Max(hi, start);
                }

                list.AddRange([(uint)(r + (a0 * dilation)), (uint)count, (uint)lo, (uint)(((hi - lo) / dilation) + kernel)]);
            }
        }

        return [.. list];
    }
}
