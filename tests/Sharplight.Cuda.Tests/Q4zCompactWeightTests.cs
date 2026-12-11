using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Tests;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The compact device layout of Q4Z_G32 matrices (<see cref="WeightRepack.Q4zG32Compact"/>, <see cref="ShaderTypes.Q4Z_G32C"/>, #2344): 148-byte
/// blocks of 8 groups { u8 qs[4][16]; f16 d[8]; u8 z[4]; u8 qs[4][16] } instead of 8 · 20 bytes. Every CUDA reader decodes the same values, so a
/// layer over compact matrices must equal bit for bit the same layer over the stored blocks at every row count (the int-dot matvec, the K-quant
/// decode GEMM and its dual / multi-output forms, the int8 MMA GEMM's raw ring, gemm_cm2).
/// </summary>
public sealed class Q4zCompactWeightTests
{
    private const int Hidden = 1024;
    // 1536-value rows of 6 · 148 bytes: rows start at alternating 8-byte offsets of a 16-byte chunk (the raw ring's per-row offsets).
    private const int Ffn = 1536;

    [Fact]
    public void BlocksKeepEveryValue()
    {
        const int K = 768;
        const int Rows = 3;
        var src = Rnd.WeightBytes(DataType.Q4Z_G32, Rows * K, 17, 0.05f);
        long rowBytes = WeightRepacker.RowBytes(WeightRepack.Q4zG32Compact, K);
        Assert.Equal(DataType.Q4Z_G32.ByteSize(K), rowBytes);
        long compactRow = WeightRepacker.RepackedRowBytes(WeightRepack.Q4zG32Compact, K);
        Assert.Equal(ShaderTypes.Q4Z_G32C.ByteSize(K), compactRow);
        Assert.Equal(K / 256 * 148, compactRow);
        var dst = new byte[WeightRepacker.RepackedBytes(WeightRepack.Q4zG32Compact, K, src.Length)];
        Assert.Equal(Rows * compactRow, dst.Length);
        WeightRepacker.Apply(WeightRepack.Q4zG32Compact, K, src, dst);
        for (int r = 0; r < Rows; r++)
        {
            for (int i = 0; i < K; i++)
            {
                float expected = StoredValue(src.AsSpan((int)(r * rowBytes), (int)rowBytes), i);
                float actual = CompactValue(dst.AsSpan((int)(r * compactRow), (int)compactRow), i);
                Assert.True(BitConverter.SingleToInt32Bits(expected) == BitConverter.SingleToInt32Bits(actual), $"row {r} value {i}: {actual} vs {expected}");
            }
        }

        // A zero point that is not an integer code cannot be stored in 4 bits.
        var bad = (byte[])src.Clone();
        BitConverter.TryWriteBytes(bad.AsSpan(2, 2), (Half)2.5f);
        Assert.Throws<InvalidDataException>(() => WeightRepacker.Apply(WeightRepack.Q4zG32Compact, K, bad, dst));
        // [17408 → 5120] (Qwen3.8-27B's down projection): 7.5 % fewer bytes.
        long stored = 5120 * DataType.Q4Z_G32.ByteSize(17408);
        Assert.Equal(0.075, 1 - (double)WeightRepacker.RepackedBytes(WeightRepack.Q4zG32Compact, 17408, stored) / stored, 3);
    }

    /// <summary>
    /// The placement's resident size follows the lowering's choice: compact for a Q4Z_G32 matrix with integer zero points that only MatMuls
    /// read, on a target that compiles CUDA C++; the stored size with another reader, without integer zero points, with streamed weights, at
    /// K % 256 != 0 or on another target.
    /// </summary>
    [Fact]
    public void ResidentBytesFollowTheLoweringsRepack()
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, 512);
        Value W(string name, long k, bool integerZero = true)
        {
            tg.Weights[name] = new WeightInfo
            {
                Name = name, Type = DataType.Q4Z_G32, Shape = new Shape(256, k), Source = new MemSource(Rnd.WeightBytes(DataType.Q4Z_G32, 256 * k, 5, 0.05f)),
                IntegerZero = integerZero,
            };
            return tg.B.Weight(name);
        }

        var shared = W("shared", 512);
        tg.B.Output("y", tg.B.Add(tg.B.Add(tg.B.MatMul(x, W("w", 512)), tg.B.MatMul(x, shared)), tg.B.MatMul(x, W("float zero", 512, integerZero: false))));
        tg.B.Output("rows", tg.B.Gather(shared, tg.In("ids", DataType.I32, TG.T)));
        tg.B.Output("z", tg.B.MatMul(tg.InF("x2", TG.T, 288), W("odd", 288)));
        var graph = tg.B.Build();
        var compile = new CompileOptions { MaxTokens = 4, ContextLength = 4 };
        long Resident(string name, bool cuda, CompileOptions options)
        {
            var weight = tg.Weights[name];
            var readers = graph.Nodes.Where(n => n.Inputs.Any(v => v.Weight == weight)).ToList();
            return GraphLowerer.ResidentWeightBytes(weight, readers, new HashSet<string>(), 100 * 1024, cuda, options);
        }

        Assert.Equal(256 * 2 * 148, Resident("w", true, compile));
        Assert.Equal(tg.Weights["w"].ByteSize, Resident("w", false, compile));
        Assert.Equal(tg.Weights["w"].ByteSize, Resident("w", true, new CompileOptions { MaxTokens = 4, ContextLength = 4, StreamWeights = true }));
        Assert.Equal(tg.Weights["shared"].ByteSize, Resident("shared", true, compile));
        Assert.Equal(tg.Weights["float zero"].ByteSize, Resident("float zero", true, compile));
        Assert.Equal(tg.Weights["odd"].ByteSize, Resident("odd", true, compile));
    }

    /// <summary>
    /// <paramref name="kernels"/>: "native" (the device's defaults), "generated" (the hand-written GEMMs and the int-dot matvec off: the f32
    /// matvec and the skinny GEMM read the compact blocks through <c>load8</c>, gemm_cm2 through its f16 decode) or "int8" (the hand-written
    /// GEMMs off, Q4Z_G32 named an int8 GEMM format: the generated int8 GEMM, <c>mmq.slang</c>).
    /// </summary>
    [Theory]
    [InlineData(1, "native")]
    [InlineData(3, "native")]
    [InlineData(8, "native")]
    [InlineData(16, "native")]
    [InlineData(24, "native")]
    [InlineData(32, "native")]
    [InlineData(48, "native")]
    [InlineData(64, "native")]
    [InlineData(96, "native")]
    [InlineData(300, "native")]
    [InlineData(1, "generated")]
    [InlineData(6, "generated")]
    [InlineData(40, "generated")]
    [InlineData(300, "generated")]
    [InlineData(40, "int8")]
    [InlineData(300, "int8")]
    [InlineData(16, "wide")]
    [InlineData(64, "wide")]
    public void CompactMatricesMatchTheStoredBlocks(int rows, string kernels)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        Assert.SkipUnless(Shaders.DiagnosticSwitches.Q4zCompact, "SHARPLIGHT_Q4Z_COMPACT=0.");
        var info = provider.GetDevices()[0];
        IComputeDevice Open()
        {
            var options = new DeviceOptions();
            if (kernels is not ("native" or "wide"))
            {
                options.DisabledFeatures.Add(DeviceFeatures.NativeGemmKQuant);
                options.DisabledFeatures.Add(DeviceFeatures.NativeGemmInt8);
            }

            if (kernels == "generated")
            {
                options.DisabledFeatures.Add(DeviceFeatures.IntDot);
            }

            return provider.OpenDevice(info, options);
        }

        // "wide": the K-quant decode GEMM on Qwen3-8B's hidden size and a [4096 → 8192] gate / up, whose dual form and K split 2 down
        // [8192 → 4096] stream 16 superblocks per block over grids of 128 blocks or more: superblock-pair copies (KQ_SS 2, #2430) on the RTX 4090
        // (not on compute capability 12.x, #2851: single windows there).
        var (hidden, ffn) = kernels == "wide" ? (4096, 8192) : (Hidden, Ffn);
        var launches = new List<string>();
        var compact = Run(Open(), rows, compact: true, launches, int8: kernels == "int8", width: hidden, ffnRows: ffn);
        var stored = Run(Open(), rows, compact: false, int8: kernels == "int8", width: hidden, ffnRows: ffn);
        if (kernels == "int8")
        {
            Assert.Contains(launches, l => l.Contains("q4z_g32c", StringComparison.Ordinal) && l.Contains(" mmq ", StringComparison.Ordinal));
        }

        for (int o = 0; o < compact.Length; o++)
        {
            for (int i = 0; i < compact[o].Length; i++)
            {
                Assert.True(BitConverter.SingleToInt32Bits(compact[o][i]) == BitConverter.SingleToInt32Bits(stored[o][i]),
                    $"output {o} [{i}] at {rows} rows: {compact[o][i]} (compact) vs {stored[o][i]} (stored blocks); launches: {string.Join(", ", launches)}");
            }
        }

        var cpuProvider = new Cpu.CpuProvider();
        var cpu = Run(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, compact: false, width: hidden, ffnRows: ffn);
        for (int o = 0; o < cpu.Length; o++)
        {
            double scale = cpu[o].Max(MathF.Abs);
            for (int i = 0; i < cpu[o].Length; i++)
            {
                Assert.True(Math.Abs(cpu[o][i] - compact[o][i]) <= 3e-2 * scale, $"output {o} [{i}] at {rows} rows: {compact[o][i]} vs the CPU's {cpu[o][i]}");
            }
        }
    }

    // Value i of a Q4Z_G32 row: (q - z) * d of its 20-byte block.
    private static float StoredValue(ReadOnlySpan<byte> row, int i)
    {
        var b = row.Slice(i / 32 * 20, 20);
        int l = i % 32, q = (b[4 + l % 16] >> (l >= 16 ? 4 : 0)) & 0xF;
        return (q - (float)BitConverter.ToHalf(b.Slice(2, 2))) * (float)BitConverter.ToHalf(b[..2]);
    }

    // Value i of a Q4Z_G32C row, from the layout's description (independent of the repacker's code).
    private static float CompactValue(ReadOnlySpan<byte> row, int i)
    {
        var b = row.Slice(i / 256 * 148, 148);
        int g = i % 256 / 32, l = i % 32;
        int codes = g < 4 ? 16 * g : 84 + 16 * (g - 4);
        int q = (b[codes + l % 16] >> (l >= 16 ? 4 : 0)) & 0xF;
        int z = (b[80 + g / 2] >> (4 * (g % 2))) & 0xF;
        return (q - (float)z) * (float)BitConverter.ToHalf(b.Slice(64 + 2 * g, 2));
    }

    /// <summary>
    /// Outputs q, k, v, the SiLU-gated hidden row and down of one layer over Q4Z_G32 matrices with integer zero points. With
    /// <paramref name="compact"/> false every matrix is also gathered from (another reader), which keeps its stored blocks. <paramref name="width"/>:
    /// the model width, <paramref name="ffnRows"/>: gate / up rows.
    /// </summary>
    private static float[][] Run(IComputeDevice device, int rows, bool compact, List<string>? launches = null, bool int8 = false, int width = Hidden,
        int ffnRows = Ffn)
    {
        using (device)
        {
            var tg = new TG("cuda-q4z-compact");
            var ids = tg.In("ids", DataType.I32, TG.T);
            Value W(string name, long n, long k, int seed)
            {
                tg.Weights[name] = new WeightInfo
                {
                    Name = name, Type = DataType.Q4Z_G32, Shape = new Shape(n, k), Source = new MemSource(Rnd.WeightBytes(DataType.Q4Z_G32, n * k, seed, 0.05f)),
                    IntegerZero = true,
                };
                var w = tg.B.Weight(name);
                if (!compact)
                {
                    tg.B.Output("rows " + name, tg.B.Gather(w, ids));
                }

                return w;
            }

            var x = tg.B.RmsNorm(tg.InF("x", TG.T, width), tg.W("norm", DataType.F32, new Shape(width), Rnd.WeightBytes(DataType.F32, width, 60, 1f)), 1e-6f);
            tg.B.Output("q", tg.B.MatMul(x, W("wq", 1024, width, 71)));
            tg.B.Output("k", tg.B.MatMul(x, W("wk", 256, width, 72)));
            tg.B.Output("v", tg.B.MatMul(x, W("wv", 256, width, 73)));
            var hidden = tg.B.Mul(tg.B.Silu(tg.B.MatMul(x, W("gate", ffnRows, width, 75))), tg.B.MatMul(x, W("up", ffnRows, width, 76)));
            tg.B.Output("hidden", hidden);
            tg.B.Output("down", tg.B.MatMul(hidden, W("down", width, ffnRows, 77)));
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions
                {
                    MaxTokens = 512, ContextLength = 512,
                    MatMulKernels = int8 ? new MatMulKernelOptions { Int8GemmFormats = new HashSet<DataType> { DataType.Q4Z_G32 } } : null,
                },
                DeviceReserveBytes = 0,
            });
            var input = new float[rows * width];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = MathF.Sin(i * 0.37f) + 0.3f * MathF.Cos(i * 0.011f);
            }

            model.SetInput(graph.Inputs.Single(v => v.Name == "x"), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            model.SetInput(graph.Inputs.Single(v => v.Name == "ids"), new byte[rows * 4]);
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            if (cuda.Length > 0)
            {
                // Every matrix in the layout the run asks for.
                var layouts = cuda.SelectMany(s => s.Buffers).Where(b => b.Weight?.Type == DataType.Q4Z_G32).Select(b => b.Repack).ToList();
                Assert.Equal(6, layouts.Count);
                Assert.All(layouts, r => Assert.Equal(compact ? WeightRepack.Q4zG32Compact : WeightRepack.None, r));
            }

            foreach (var segment in cuda)
            {
                segment.Profile = launches is not null;
                segment.ResetProfile();
            }

            model.Run(parameters);
            foreach (var segment in cuda)
            {
                launches?.AddRange(segment.ProfileData.Keys);
                segment.Profile = false;
            }

            string[] names = ["q", "k", "v", "hidden", "down"];
            int[] widths = [1024, 256, 256, ffnRows, width];
            var outputs = new float[names.Length][];
            for (int i = 0; i < names.Length; i++)
            {
                outputs[i] = new float[rows * widths[i]];
                model.GetOutput<float>(names[i], outputs[i]);
            }

            return outputs;
        }
    }
}
