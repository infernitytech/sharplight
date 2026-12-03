using System.Text;
using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

// Neighborhood attention (DiNAT / NAT).
internal sealed partial class GraphLowerer
{
    /// <summary>Queries per workgroup of <c>neighborhood_attention</c>: consecutive queries of one grid row, one per thread.</summary>
    private const int NeighborhoodQueriesPerGroup = 64;

    /// <summary>The window tables of <c>NeighborhoodAttention2D</c> per (height, width, kernel, dilation), shared by a stage's layers.</summary>
    private readonly Dictionary<(long, long, long, long), TensorRef> _neighborhoodTables = [];

    /// <summary>
    /// NeighborhoodAttention2D (see <c>StandardOps.NeighborhoodAttention2D</c>, #1280): one thread per (query, head), 64 queries of one head per workgroup.
    /// Each thread reads its kernel² keys and values straight from k and v (window starts per grid row and column from a table built with
    /// <see cref="NeighborhoodWindows"/>) and keeps an online softmax with the weighted values in registers, so nothing is gathered: the reuse of a key
    /// by the queries around it comes from the caches.
    /// </summary>
    private void LowerNeighborhoodAttention(Node n)
    {
        const int Threads = NeighborhoodQueriesPerGroup;
        var a = n.Attributes;
        var q = AsDenseF32(Ref(n.Inputs[0]), "natten-q");
        var k = AsDenseF32(Ref(n.Inputs[1]), "natten-k");
        var v = AsDenseF32(Ref(n.Inputs[2]), "natten-v");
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
        float scale = a.Get("scale", 1f / MathF.Sqrt(dim));
        var table = NeighborhoodTable(height, width, kernel, dilation);
        var sb = new StringBuilder();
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
              uint qb = query * {{channels}}u + h * {{dim}}u;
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
                  uint kb = (kr + kj * {{dilation}}u) * {{channels}}u + h * {{dim}}u;
                  float s = p.in3[br + kj];
                  for (uint d = 0u; d < {{dim}}u; d++) {
                    s += qv[d] * p.in1[kb + d];
                  }
                  float mn = max(m, s);
                  float c = exp(m - mn);
                  float e = exp(s - mn);
                  l = l * c + e;
                  for (uint d = 0u; d < {{dim}}u; d++) {
                    acc[d] = acc[d] * c + e * p.in2[kb + d];
                  }
                  m = mn;
                }
              }
              float inv = 1.0 / l;
              for (uint d = 0u; d < {{dim}}u; d++) {
                p.out0[qb + d] = acc[d] * inv;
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
}
