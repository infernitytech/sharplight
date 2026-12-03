using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="DeviceOptions.MatMulInputStatistics"/> (llama-imatrix's collection, #319): per product weight and input column the sums of the
/// squared and plain activations in f32, in llama-imatrix's order (rows in order; experts slot by slot), and the row counts per expert slice.
/// </summary>
public class MatMulInputStatisticsTests
{
    [Fact]
    public void CollectsDenseAndExpertProductInputs()
    {
        const int K = 96, N = 8, E = 4, S = 2;
        var statistics = new MatMulInputStatistics { Filter = name => name != "skipped", MinRows = 16 };
        var options = new DeviceOptions { MatMulInputStatistics = statistics };
        using var device = Kit.Provider.OpenDevice(Kit.Provider.GetDevices()[0], options);

        var tg = new TestGraph();
        var x = tg.InF("x", TestGraph.T, K);
        var h = tg.InF("h", TestGraph.T, S, K);
        var ids = tg.In("ids", DataType.I32, TestGraph.T, S);
        tg.B.Output("dense", tg.B.Emit1("MatMul", [x, tg.WF("dense", Kit.Rand(N * K, 1), N, K)]));
        tg.B.Output("skipped", tg.B.Emit1("MatMul", [x, tg.WF("skipped", Kit.Rand(N * K, 2), N, K)]));
        // A gate / up pair over shared rows (one op), and a product over per-slot rows.
        tg.B.Output("gate", tg.B.Emit1("MatMulId", [x, tg.WF("gate", Kit.Rand(E * N * K, 3), E, N, K), ids]));
        tg.B.Output("up", tg.B.Emit1("MatMulId", [x, tg.WF("up", Kit.Rand(E * N * K, 4), E, N, K), ids]));
        tg.B.Output("down", tg.B.Emit1("MatMulId", [h, tg.WF("down", Kit.Rand(E * N * K, 5), E, N, K), ids]));
        using var m = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64 },
            DeviceReserveBytes = 0,
        });

        var expected = new Dictionary<string, (float[] Sq, float[] Sum, long[] Counts)>
        {
            ["dense"] = (new float[K], new float[K], new long[1]),
            ["gate"] = (new float[E * K], new float[E * K], new long[E]),
            ["up"] = (new float[E * K], new float[E * K], new long[E]),
            ["down"] = (new float[E * K], new float[E * K], new long[E]),
        };

        // 20 rows, then 7: the second pass is below MinRows for the plain matmul, the experts take it anyway.
        foreach (var (t, seed) in new[] { (20, 10), (7, 11) })
        {
            var xs = Kit.Rand(t * K, seed);
            var hs = Kit.Rand(t * S * K, seed + 100);
            var idv = Enumerable.Range(0, t * S).Select(i => i % 5 == 4 ? -1 : (i * 3 + i / 2) % E).ToArray();
            Kit.Set(m, x, xs);
            Kit.Set(m, h, hs);
            Kit.Set(m, ids, idv);
            m.Run(Kit.P(t));

            if (t >= 16)
            {
                var d = expected["dense"];
                d.Counts[0] += t;
                for (int r = 0; r < t; r++)
                {
                    Add(d, 0, xs.AsSpan(r * K, K));
                }
            }

            foreach (var name in new[] { "gate", "up", "down" })
            {
                var e = expected[name];
                for (int s = 0; s < S; s++)
                {
                    for (int r = 0; r < t; r++)
                    {
                        int ex = idv[r * S + s];
                        if (ex < 0)
                        {
                            continue;
                        }

                        e.Counts[ex]++;
                        Add(e, ex, name == "down" ? hs.AsSpan((r * S + s) * K, K) : xs.AsSpan(r * K, K));
                    }
                }
            }
        }

        Assert.Equal(expected.Keys.Order(), statistics.Entries.Keys.Order());
        foreach (var (name, e) in expected)
        {
            var got = statistics.Entries[name];
            Assert.Equal(e.Counts, got.Counts);
            Assert.Equal(e.Sq, got.SumSquares);
            Assert.Equal(e.Sum, got.Sums);
        }

        var importance = statistics.Entries["gate"].Importance();
        Assert.Equal(expected["gate"].Sq[K + 3] / expected["gate"].Counts[1], importance[K + 3]);
    }

    private static void Add((float[] Sq, float[] Sum, long[] Counts) e, int expert, ReadOnlySpan<float> row)
    {
        for (int j = 0; j < row.Length; j++)
        {
            e.Sq[expert * row.Length + j] += row[j] * row[j];
            e.Sum[expert * row.Length + j] += row[j];
        }
    }
}
