using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The chunked form of the RWKV-7 recurrence (<c>wkv7_chunked.slang</c>: 32-row chunks, intra-chunk matrices with per-channel decay,
/// the a bᵀ term through a triangular solve, a sequential pass of S ← Ac S + Hc) against the CPU oracle. Batches long enough for the
/// chunked form (at least 128 rows on SPIR-V; partial last chunks, several chunks per step) alternate with short batches of the token-by-token <c>wkv7</c>, so the
/// state is handed back and forth; single and multi-sequence (long and short runs in one step, a slot that starts over), f32 and
/// 16-bit states (rounded after every chunk by the chunked form, after every row by the oracle).
/// </summary>
public sealed class ChunkedWkv7Tests
{
    private const int Slots = 3;
    private const int N = 64;

    // (H, decay, amp): RWKV-7's decay w = exp(-e^-0.5 sigmoid(x)) in [0.545, 1]; "steep": w = exp(-6 u) down to 0.0025 per row (the
    // cumulative decay of a chunk then reaches e^-190, far beyond any factorized k / Gamma); "slow": w in [0.98, 1] (the state hardly
    // decays over the chunks); amp: the size of r, k, v.
    [Theory]
    [InlineData(4, "rwkv7", 1f, "f32")]
    [InlineData(32, "rwkv7", 1f, "f32")]
    [InlineData(2, "steep", 1f, "f32")]
    [InlineData(2, "slow", 1f, "f32")]
    [InlineData(2, "rwkv7", 4f, "f32")]
    [InlineData(4, "rwkv7", 1f, "bf16")]
    [InlineData(2, "rwkv7", 1f, "f16")]
    public void ChunkedMatchesCpu(int h, string decay, float amp, string stateType)
    {
        Gpu.Require();
        var (g, inputs) = Build(h, DataType.Get(stateType));
        int[] chunks = [300, 1, 64, 3, 63, 420, 1, 256, 97];
        var steps = chunks.Select((c, i) => new Step(c, 0, Inputs(inputs, c, h, 100 * i, decay, amp))).ToList();
        var (atol, rtol) = Tolerance(stateType, decay, amp);
        Diff.Check("Wkv7.chunked", g, steps, atol: atol, rtol: rtol, maxTokens: 512, what: $"H={h} decay={decay} amp={amp} state={stateType}");
    }

    [Theory]
    [InlineData(4, "f32")]
    [InlineData(4, "bf16")]
    [InlineData(2, "f16")]
    public void ChunkedMultiSequenceMatchesCpu(int h, string stateType)
    {
        Gpu.Require();
        var (single, inputs) = Build(h, DataType.Get(stateType));
        var g = MultiSequence.Transform(single, Slots).Graph;
        Value In(string name) => g.Inputs.Single(v => v.Name == name);

        // Long runs (chunked form) next to short ones (token by token) in one step; slot 0 starts over at step 3.
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 270), (1, 5) },
            new[] { (0, 1), (1, 1), (2, 290) },
            new[] { (0, 64), (1, 100), (2, 1) },
            new[] { (0, 257), (2, 2) },
            new[] { (0, 1), (1, 256), (2, 333) },
            new[] { (0, 1), (1, 1), (2, 1) },
        };
        const int ResetStep = 3;
        var length = new int[Slots];
        var steps = new List<Step>();
        foreach (var (step, si) in script.Select((x, i) => (x, i)))
        {
            if (si == ResetStep)
            {
                length[0] = 0;
            }

            int rows = step.Sum(x => x.Tokens);
            var seqRows = new int[rows * 4];
            var runs = new int[step.Length * 4];
            int r = 0;
            for (int u = 0; u < step.Length; u++)
            {
                var (slot, count) = step[u];
                for (int i = 0; i < count; i++, r++)
                {
                    seqRows[r * 4] = slot;
                    seqRows[r * 4 + 1] = length[slot] + i;
                    seqRows[r * 4 + 2] = count;
                    seqRows[r * 4 + 3] = u;
                }

                runs[u * 4] = slot;
                runs[u * 4 + 1] = r - count;
                runs[u * 4 + 2] = count;
                runs[u * 4 + 3] = length[slot];
                length[slot] += count;
            }

            var data = Inputs(inputs, rows, h, 100 * si, "rwkv7", 1f)
                .Select(x => (In(x.V.Name), x.Data))
                .Append((In(MultiSequence.RowsInput), seqRows))
                .Append((In("sequence_runs"), runs));
            steps.Add(new Step(rows, 0, [.. data]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        var (atol, rtol) = Tolerance(stateType, "rwkv7", 1f);
        Diff.Check("Wkv7.chunked.multi", g, steps, atol: atol, rtol: rtol, maxTokens: 640, what: $"H={h} state={stateType}");
    }

    /// <summary>
    /// Prefill passes cut at chunk ends give exactly the outputs of one pass (a 16-bit state is rounded after every chunk, so a pass
    /// ending there stores the state the longer pass continues from).
    /// </summary>
    [Theory]
    [InlineData("f32")]
    [InlineData("bf16")]
    public void PassesCutAtChunkEndsMatchOnePass(string stateType)
    {
        Gpu.Require();
        const int H = 4, Rows = 1024;
        var (g, inputs) = Build(H, DataType.Get(stateType));
        var all = Inputs(inputs, Rows, H, seed: 7, "rwkv7", 1f);
        float[] Outputs(int[] passes)
        {
            var steps = new List<Step>();
            int r0 = 0;
            foreach (int count in passes)
            {
                steps.Add(new Step(count, 0, [.. all.Select(x => (x.V, (Array)Slice(x.Data, r0, count)))]));
                r0 += count;
            }

            return [.. Diff.RunVulkan(g, steps, maxTokens: Rows).SelectMany(x => x)];
        }

        float[] Slice(Array data, int r0, int count)
        {
            var x = (float[])data;
            int width = x.Length / Rows;
            return x[(r0 * width)..((r0 + count) * width)];
        }

        var whole = Outputs([Rows]);
        Assert.Equal(whole, Outputs([256, 512, 256]));
        Assert.Equal(whole, Outputs([352, 672]));
    }

    /// <summary>
    /// f32: the chunked form computes in f32 like the oracle, in another order (outputs of unit-scale inputs are O(1-10)); 16-bit states:
    /// the rounding every 32 rows instead of every row (with the slow decay the state keeps growing, and an f16 state rounded at other
    /// rows drifts by ~1e-3 of its size: 4e-2 on the outputs after 150 rows, so the 16-bit cases use RWKV-7's decay range).
    /// </summary>
    private static (double Atol, double Rtol) Tolerance(string stateType, string decay, float amp) => stateType switch
    {
        "f32" => (decay == "slow" || amp > 1 ? 2e-4 : 5e-5, 5e-4),
        "f16" => (2e-2, 5e-2),
        _ => (5e-2, 5e-2),
    };

    private static (ComputeGraph Graph, Value[] Inputs) Build(int h, DataType stateType)
    {
        var tg = new TG();
        Value[] ins = [.. new[] { "r", "w", "k", "v", "a", "b" }.Select(name => tg.InF(name, TG.T, h, N))];
        var st = tg.State("wkv", stateType, StateKind.Recurrent, h, N, N);
        tg.B.Output("y", tg.B.Emit("Wkv7", [.. ins, st], null, writes: [st])[0]);
        return (tg.B.Build(), ins);
    }

    /// <summary>
    /// RWKV-7-like inputs: r, k, v in [-amp, amp]; a = -kk, b = kk · sigmoid(x) with kk unit-norm per head (as Rwkv7Adapter builds them);
    /// w by <paramref name="decay"/>.
    /// </summary>
    private static (Value V, Array Data)[] Inputs(Value[] inputs, int rows, int h, int seed, string decay, float amp)
    {
        long count = (long)rows * h * N;
        var rng = new Random(seed);
        var w = new float[count];
        for (long i = 0; i < count; i++)
        {
            double u = rng.NextDouble();
            w[i] = decay switch
            {
                "steep" => (float)Math.Exp(-6 * u),
                "slow" => (float)Math.Exp(-0.02 * u),
                _ => (float)Math.Exp(-Math.Exp(-0.5) / (1 + Math.Exp(-(8 * u - 4)))),
            };
        }

        var kk = Rnd.F(count, seed + 4);
        var a = new float[count];
        var b = new float[count];
        for (long row = 0; row < count / N; row++)
        {
            double norm = 0;
            for (int j = 0; j < N; j++)
            {
                norm += kk[row * N + j] * kk[row * N + j];
            }

            float inv = (float)(1 / Math.Sqrt(norm + 1e-12));
            for (int j = 0; j < N; j++)
            {
                float x = kk[row * N + j] * inv;
                a[row * N + j] = -x;
                b[row * N + j] = x * (float)(1 / (1 + Math.Exp(-(4 * rng.NextDouble() - 2))));
            }
        }

        return
        [
            (inputs[0], Rnd.F(count, seed + 1, amp)), (inputs[1], w), (inputs[2], Rnd.F(count, seed + 2, amp)),
            (inputs[3], Rnd.F(count, seed + 3, amp)), (inputs[4], a), (inputs[5], b),
        ];
    }
}
