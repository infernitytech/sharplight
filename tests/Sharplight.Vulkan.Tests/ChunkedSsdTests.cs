using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// The chunked SSD form of the Mamba-2 selective scan (the delta-rule chunk kernels with <c>SSD</c>: no delta correction,
/// dt softplus / dt_min in the prep kernel, B / C groups, the D skip) against the CPU oracle. Batches long enough for the chunked
/// form (64-row chunks, partial last chunks, several chunks per step) alternate with short batches of the token-by-token
/// <c>ssm_scan</c>, so the state is handed back and forth; single and multi-sequence (long and short runs in one step, a slot
/// that starts over), f32 and 16-bit states (rounded after every chunk by the chunked form, after every row by the oracle).
/// </summary>
public sealed class ChunkedSsdTests
{
    private const int Slots = 3;

    // (H, P, N, G): granite-4.0-h / Nemotron-H-like heads (P 64, N 128), P = 80 (Nemotron-H Nano: 16-column blocks), small
    // heads, one group; sliced = x, B and C as strided views of one row (as in the models' in_proj split).
    [Theory]
    [InlineData(4, 64, 128, 2, false, 1f, "f32")]
    [InlineData(48, 64, 128, 1, true, 0.2f, "f32")]
    [InlineData(4, 64, 128, 2, true, 0.02f, "f32")]
    [InlineData(6, 32, 64, 3, true, 1f, "f32")]
    [InlineData(4, 80, 128, 1, true, 0.2f, "f32")]
    [InlineData(2, 16, 16, 1, false, 1f, "f32")]
    [InlineData(4, 64, 128, 2, true, 0.2f, "bf16")]
    [InlineData(6, 32, 64, 3, false, 1f, "f16")]
    // granite-4.0-h-tiny-like magnitudes: dt bias down to -12 without dt_min (dt ~ 1e-5, so U = dt x lies below the f16 normal
    // range unless scaled; the state then hardly decays), x / B / C up to ~20 (conv biases of 20).
    [InlineData(48, 64, 128, 1, true, 1f, "f32", -10f, 40f)]
    [InlineData(4, 64, 128, 2, false, 1f, "f32", -10f, 20f)]
    public void ChunkedMatchesCpu(int h, int p, int n, int groups, bool sliced, float aScale, string stateType, float dtOffset = 0f, float amp = 0.5f)
    {
        Gpu.Require();
        var (g, inputs) = Build(h, p, n, groups, sliced, aScale, DataType.Get(stateType), dtMin: dtOffset < 0 ? 0f : 0.001f);
        int[] chunks = [150, 1, 64, 3, 63, 200, 1];
        var steps = chunks.Select((c, i) => new Step(c, 0, Inputs(inputs, c, h, p, n, groups, sliced, 100 * i, dtOffset, amp))).ToList();
        var (atol, rtol) = Tolerance(stateType);
        // x B C products ~6000x larger than in the other cases, with a state that hardly decays: outputs that cancel to ~0.1-1 carry an
        // absolute error up to ~1e-3, the same for the token-by-token GPU scan (9e-4 with SHARPLIGHT_SSM_CHUNK=0) as for the chunked form.
        atol = dtOffset < 0 ? Math.Max(atol, 2e-3) : atol;
        Diff.Check("SelectiveScan.chunked", g, steps, atol: atol, rtol: rtol, maxTokens: 256,
            what: $"H={h} P={p} N={n} G={groups} sliced={sliced} aScale={aScale} state={stateType} dtOffset={dtOffset} amp={amp}");
    }

    [Theory]
    [InlineData(4, 64, 128, 2, "f32")]
    [InlineData(48, 64, 128, 1, "f32")]
    [InlineData(4, 64, 128, 2, "bf16")]
    [InlineData(6, 32, 64, 3, "f16")]
    [InlineData(4, 64, 256, 2, "f32")]
    [InlineData(4, 64, 256, 2, "bf16")]
    public void ChunkedMultiSequenceMatchesCpu(int h, int p, int n, int groups, string stateType)
    {
        Gpu.Require();
        var (single, inputs) = Build(h, p, n, groups, sliced: true, aScale: 0.2f, DataType.Get(stateType));
        var g = MultiSequence.Transform(single, Slots).Graph;
        Value In(string name) => g.Inputs.Single(v => v.Name == name);

        // Long runs (chunked form) next to short ones (token by token) in one step; slot 0 starts over at step 3.
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 70), (1, 5) },
            new[] { (0, 1), (1, 1), (2, 130) },
            new[] { (0, 64), (1, 100), (2, 1) },
            new[] { (0, 65), (2, 2) },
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

            var data = Inputs(inputs, rows, h, p, n, groups, sliced: true, seed: 100 * si)
                .Select(x => (In(x.V.Name), x.Data))
                .Append((In(MultiSequence.RowsInput), seqRows))
                .Append((In("sequence_runs"), runs));
            steps.Add(new Step(rows, 0, [.. data]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        var (atol, rtol) = Tolerance(stateType);
        Diff.Check("SelectiveScan.chunked.multi", g, steps, atol: atol, rtol: rtol, maxTokens: 256,
            what: $"H={h} P={p} N={n} G={groups} state={stateType}");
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
        const int H = 4, P = 64, N = 128, Groups = 2, Rows = 256;
        var (g, inputs) = Build(H, P, N, Groups, sliced: false, aScale: 0.2f, DataType.Get(stateType));
        var all = Inputs(inputs, Rows, H, P, N, Groups, sliced: false, seed: 7);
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
        Assert.Equal(whole, Outputs([64, 128, 64]));
        Assert.Equal(whole, Outputs([192, 64]));
    }

    /// <summary>
    /// Long single runs whose heads leave multiprocessors idle take the segmented state pass (#423: the run's chunks in segments
    /// that run in parallel, then the incoming states' part added to the later segments' outputs and the final state folded): from
    /// a fresh state and from a carried one, next to unsegmented chunked and token-by-token batches. A 16-bit state keeps the
    /// sequential pass (it is rounded after every chunk), and so do runs next to other runs.
    /// </summary>
    [Theory]
    [InlineData(8, 64, 128, 2, 0.02f, "f32")]
    [InlineData(6, 32, 64, 3, 0.2f, "f32")]
    [InlineData(2, 16, 32, 1, 1f, "f32")]
    [InlineData(8, 64, 128, 2, 0.2f, "bf16")]
    // granite-4.0-h-tiny-like magnitudes (see ChunkedMatchesCpu): a state that hardly decays over the run.
    [InlineData(48, 64, 128, 1, 1f, "f32", -10f, 40f)]
    public void SegmentedLongRunsMatchCpu(int h, int p, int n, int groups, float aScale, string stateType, float dtOffset = 0f, float amp = 0.5f)
    {
        Gpu.Require();
        var (g, inputs) = Build(h, p, n, groups, sliced: true, aScale, DataType.Get(stateType), dtMin: dtOffset < 0 ? 0f : 0.001f);
        int[] chunks = [1500, 1, 1100, 70, 1, 2049];
        var steps = chunks.Select((c, i) => new Step(c, 0, Inputs(inputs, c, h, p, n, groups, true, 100 * i, dtOffset, amp))).ToList();
        var (atol, rtol) = Tolerance(stateType);
        // Outputs of RMS ~1e3 after 2000 rows of a state that hardly decays: both forms carry an absolute error up to ~2e-2 against
        // float64, the CPU oracle as much (RMS ~2e-3; the segmented one slightly below the sequential pass, benchmarks §224;
        // SegmentedScanMatchesFloat64Reference, #1157).
        atol = dtOffset < 0 ? 4e-2 : atol;
        Diff.Check("SelectiveScan.segmented", g, steps, atol: atol, rtol: rtol, maxTokens: 2049,
            what: $"H={h} P={p} N={n} G={groups} aScale={aScale} state={stateType}");
    }

    /// <summary>The segmented state pass in the multi-sequence form: a single long run (from 2048 rows on Vulkan) segments, two runs in one step do not.</summary>
    [Fact]
    public void SegmentedMultiSequenceMatchesCpu()
    {
        Gpu.Require();
        const int H = 8, P = 64, N = 128, Groups = 2;
        var (single, inputs) = Build(H, P, N, Groups, sliced: true, aScale: 0.02f, DataType.F32);
        var g = MultiSequence.Transform(single, Slots).Graph;
        Value In(string name) => g.Inputs.Single(v => v.Name == name);
        var script = new List<(int Slot, int Tokens)[]>
        {
            new[] { (0, 2100) },
            new[] { (0, 1), (1, 1100) },
            new[] { (1, 2050) },
            new[] { (0, 1), (1, 1) },
        };
        var length = new int[Slots];
        var steps = new List<Step>();
        foreach (var (step, si) in script.Select((x, i) => (x, i)))
        {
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

            var data = Inputs(inputs, rows, H, P, N, Groups, sliced: true, seed: 100 * si)
                .Select(x => (In(x.V.Name), x.Data))
                .Append((In(MultiSequence.RowsInput), seqRows))
                .Append((In("sequence_runs"), runs));
            steps.Add(new Step(rows, 0, [.. data]) { Symbols = new Dictionary<string, long> { [WellKnown.RunSymbol] = step.Length } });
        }

        var (atol, rtol) = Tolerance("f32");
        Diff.Check("SelectiveScan.segmented.multi", g, steps, atol: atol, rtol: rtol, maxTokens: 2100, what: $"H={H} P={P} N={N}");
    }

    /// <summary>The token-by-token scan (chunked form switched off by the missing f16 matrices) on the same long batches.</summary>
    [Fact]
    public void SequentialFallbackMatchesCpu()
    {
        Gpu.Require();
        var (g, inputs) = Build(4, 64, 128, 2, sliced: true, aScale: 1f, DataType.F32);
        int[] chunks = [150, 1, 64];
        var steps = chunks.Select((c, i) => new Step(c, 0, Inputs(inputs, c, 4, 64, 128, 2, true, 100 * i))).ToList();
        Diff.Check("SelectiveScan.sequential", g, steps, atol: 2e-4, rtol: 2e-3, maxTokens: 256,
            disabledFeatures: new HashSet<string> { DeviceFeatures.MatrixF16 });
    }

    /// <summary>
    /// The token-by-token scan against a float64 scan of the same inputs, next to the CPU oracle's own distance from it (#783). Small dt'
    /// put the decay exp(dt' A) within ~1e-5 of 1, where the Apple GPUs' exp was off by a consistent ulp or so: the state, which then hardly
    /// decays, summed that over the rows (relative RMS 4e-5 after 4700 rows, 24x the CPU's), which the CPU tolerances above caught as
    /// outputs 5-20 % past their bound. The kernel now applies the decay as fma(S, expm1(dt' A), S).
    /// </summary>
    [Theory]
    [InlineData(8, 0.02f, 0f, 0.5f)]
    [InlineData(8, 1f, -10f, 40f)]
    public void SequentialScanMatchesFloat64Reference(int h, float aScale, float dtOffset, float amp)
    {
        Gpu.Require();
        foreach (var (si, gpuRms, cpuRms, _, _) in AgainstFloat64(h, 2, aScale, dtOffset, amp, [1500, 1, 600], new HashSet<string> { DeviceFeatures.MatrixF16 }))
        {
            Assert.True(cpuRms < 1e-5, $"step {si}: CPU oracle relative RMS {cpuRms:E2} against float64");
            Assert.True(gpuRms <= 2 * cpuRms + 1e-7, $"step {si}: GPU relative RMS {gpuRms:E2} against float64, CPU {cpuRms:E2}");
        }
    }

    /// <summary>
    /// Runs the scan of <see cref="Build"/> (P = 64, N = 128, sliced inputs) over the row <paramref name="chunks"/> on the GPU and the CPU oracle and
    /// returns per step both outputs' relative RMS and largest absolute distance from a float64 scan of the same inputs.
    /// </summary>
    private static List<(int Step, double GpuRms, double CpuRms, double GpuMax, double CpuMax)> AgainstFloat64(int h, int groups, float aScale, float dtOffset,
        float amp, int[] chunks, IReadOnlySet<string>? disabledFeatures = null)
    {
        const int P = 64, N = 128;
        float dtMin = dtOffset < 0 ? 0f : 0.001f;
        var (g, inputs) = Build(h, P, N, groups, sliced: true, aScale, DataType.F32, dtMin);
        var steps = chunks.Select((c, i) => new Step(c, 0, Inputs(inputs, c, h, P, N, groups, true, 100 * i, dtOffset, amp))).ToList();
        var gpu = Diff.RunVulkan(g, steps, maxTokens: chunks.Max(), disabledFeatures: disabledFeatures);
        var cpu = Diff.RunCpu(g, steps, maxTokens: chunks.Max());
        // Build's weights in RandW order (seeds from 1000): dt bias, A, D.
        float[] dtb = Rnd.F(h, 1000, 1f), a = Rnd.F(h, 1001, 1f), d = Rnd.F(h, 1002, 1f);
        int width = h * P + 2 * groups * N;
        var state = new double[h * P * N];
        var result = new List<(int, double, double, double, double)>();
        for (int si = 0; si < steps.Count; si++)
        {
            int rows = chunks[si];
            var x = (float[])steps[si].Inputs[0].Data;
            var dt = (float[])steps[si].Inputs[1].Data;
            var reference = new double[rows * h * P];
            Parallel.For(0, h, head =>
            {
                int group = head / (h / groups);
                double decayRate = -aScale * (Math.Abs(a[head]) + 0.1);
                for (int t = 0; t < rows; t++)
                {
                    double v = dt[t * h + head] + (double)dtb[head];
                    double s = Math.Max(v > 20 ? v : Math.Log(1 + Math.Exp(v)), dtMin);
                    double decay = Math.Exp(s * decayRate);
                    int row = t * width, bo = row + h * P + group * N, co = row + h * P + (groups + group) * N;
                    for (int p = 0; p < P; p++)
                    {
                        double xp = x[row + head * P + p], sum = 0;
                        int so = (head * P + p) * N;
                        for (int k = 0; k < N; k++)
                        {
                            state[so + k] = state[so + k] * decay + x[bo + k] * s * xp;
                            sum += state[so + k] * x[co + k];
                        }

                        reference[(t * h + head) * P + p] = sum + d[head] * xp;
                    }
                }
            });
            double gpuErr = 0, cpuErr = 0, norm = 0, gpuMax = 0, cpuMax = 0;
            for (int i = 0; i < reference.Length; i++)
            {
                double dg = gpu[si][i] - reference[i], dc = cpu[si][i] - reference[i];
                gpuErr += dg * dg;
                cpuErr += dc * dc;
                norm += reference[i] * reference[i];
                gpuMax = Math.Max(gpuMax, Math.Abs(dg));
                cpuMax = Math.Max(cpuMax, Math.Abs(dc));
            }

            result.Add((si, Math.Sqrt(gpuErr / norm), Math.Sqrt(cpuErr / norm), gpuMax, cpuMax));
        }

        return result;
    }

    /// <summary>
    /// SegmentedLongRunsMatchCpu's granite-4.0-h-tiny-like case (a state that hardly decays over 4700 rows) against a float64 scan (#1157): the
    /// GPU's chunked / segmented passes and the CPU oracle. The oracle's decay exp(dt A), within ~1e-5 of 1, went through the Cephes exp after
    /// #1019, about an ulp off there, which the state summed to 5x the GPU's float64 distance (relative RMS 5.3e-6, outputs off by 0.1) and
    /// past the 4e-2 bound of the CPU comparison; it now applies the decay as row + row·expm1(dt A) as the GPU's ssm_scan does (#783).
    /// </summary>
    [Fact]
    public void SegmentedScanMatchesFloat64Reference()
    {
        Gpu.Require();
        foreach (var (si, gpuRms, cpuRms, _, _) in AgainstFloat64(48, 1, 1f, -10f, 40f, [1500, 1, 1100, 70, 1, 2049]))
        {
            Assert.True(cpuRms < 3e-6, $"step {si}: CPU oracle relative RMS {cpuRms:E2} against float64");
            Assert.True(gpuRms <= 2 * cpuRms + 1e-7, $"step {si}: GPU relative RMS {gpuRms:E2} against float64, CPU {cpuRms:E2}");
        }
    }

    /// <summary>
    /// The chunked form's precision (two-part f16 products, about f32) or the 16-bit state rounding, whichever is wider. The SSM state
    /// is not normalized (unlike the delta rule's unit keys), so bf16 rounded every 64 rows instead of every row moves outputs that
    /// cancel to ~0.1 by up to 3e-2.
    /// </summary>
    private static (double Atol, double Rtol) Tolerance(string stateType) => stateType switch
    {
        "f32" => (5e-5, 5e-4),
        "f16" => (2e-2, 5e-2),
        _ => (5e-2, 5e-2),
    };

    private static (ComputeGraph Graph, Value[] Inputs) Build(int h, int p, int n, int groups, bool sliced, float aScale, DataType stateType, float dtMin = 0.001f)
    {
        var tg = new TG();
        int width = h * p + 2 * groups * n;
        var xi = tg.InF("x", TG.T, sliced ? width : h * p);
        var dti = tg.InF("dt", TG.T, h);
        var bi = tg.InF("b", TG.T, groups * n);
        var ci = tg.InF("c", TG.T, groups * n);
        Value xv, bv, cv;
        if (sliced)
        {
            xv = tg.B.Reshape(tg.B.Slice(xi, 1, 0, h * p), 0, h, p);
            bv = tg.B.Reshape(tg.B.Slice(xi, 1, h * p, groups * n), 0, groups, n);
            cv = tg.B.Reshape(tg.B.Slice(xi, 1, h * p + groups * n, groups * n), 0, groups, n);
        }
        else
        {
            xv = tg.B.Reshape(xi, 0, h, p);
            bv = tg.B.Reshape(bi, 0, groups, n);
            cv = tg.B.Reshape(ci, 0, groups, n);
        }

        var dtb = tg.RandW("dtb", DataType.F32, 1f, h);
        var a = tg.RandW("A", DataType.F32, 1f, h);
        var d = tg.RandW("D", DataType.F32, 1f, h);
        var st = tg.State("ssm", stateType, StateKind.Recurrent, h, p, n);
        // A < 0: A' = -aScale (|A| + 0.1); aScale sets how fast the state decays (1: within a few rows, 0.02: over the chunks).
        var negative = tg.B.Scale(tg.B.Unary("Abs", a), -aScale, -0.1f * aScale);
        tg.B.Output("y", tg.B.Emit("SelectiveScan", [xv, dti, dtb, negative, bv, cv, d, st], Attributes.From(("dt_min", dtMin)), writes: [st])[0]);
        return (tg.B.Build(), sliced ? [xi, dti] : [xi, dti, bi, ci]);
    }

    /// <summary>Random inputs: x, B, C in [-amp, amp], raw dt in [-2, 2] + dtOffset.</summary>
    private static (Value V, Array Data)[] Inputs(Value[] inputs, int rows, int h, int p, int n, int groups, bool sliced, int seed,
        float dtOffset = 0f, float amp = 0.5f)
    {
        int width = sliced ? h * p + 2 * groups * n : h * p;
        var list = new List<(Value, Array)>
        {
            (inputs[0], Rnd.F((long)rows * width, seed + 1, amp)),
            (inputs[1], Rnd.F((long)rows * h, seed + 2, 2f).Select(x => x + dtOffset).ToArray()),
        };
        if (!sliced)
        {
            list.Add((inputs[2], Rnd.F((long)rows * groups * n, seed + 3, amp)));
            list.Add((inputs[3], Rnd.F((long)rows * groups * n, seed + 4, amp)));
        }

        return [.. list];
    }
}
