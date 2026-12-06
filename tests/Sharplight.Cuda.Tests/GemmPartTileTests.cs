using System.Globalization;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// gemm_cm2's part-filled token tiles (#791, <c>GEMM_SKIP</c>): a batch whose last 128-row token tile is part-filled runs the kernel that
/// skips the fragments and activation rows past the batch; every other row count the plain kernel. Rows are independent, so the rows a
/// part-filled batch shares with the whole-tile batch of the same token tiles (same tile, same K split) must come out bit for bit the same.
/// The shapes keep the split equal for both batches on any GPU: few K steps cap it (split-K form), many column tiles over few K steps give
/// none (unsplit form).
/// </summary>
public sealed class GemmPartTileTests
{
    /// <summary>
    /// Lowered without a device for CUDA (NVRTC) and SPIR-V (slangc), a Q6_K [12288 → 4096] matmul: batches of up to 256 rows add three
    /// split-K gemm_cm2 kernels to those of up to 128 rows (one token tile): the plain kernel for 256 rows and the part-filled tile kernel
    /// (<c>GEMM_SKIP</c>) for 129-224 rows (its deeper K split) and for 225-255 (the split of 256 rows); every kernel compiles. SPIR-V has no
    /// part-filled tile kernel (#1761: slower on NVIDIA Vulkan), so its 129-256 rows add only the plain kernel of 256 rows' split.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PartFilledTileKernelsCompile(bool cuda)
    {
        Assert.SkipWhen(cuda && NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");
        var compiler = cuda ? new SlangCompiler(new NvrtcTranslator(120)) : new SlangCompiler();
        List<CompiledKernel> Lower(int maxTokens)
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, 12288);
            var y = tg.B.MatMul(x, tg.RandW("w", DataType.Q6_K, 0.05f, 4096, 12288));
            tg.B.Output("y", y);
            var graph = tg.B.Build();
            var segment = new GraphSegment { Graph = graph, Index = 0, Nodes = graph.Nodes, Inputs = [x], Outputs = [y], DeviceSlot = 0 };
            var program = GraphLowerer.Lower(segment, compiler, new LoweringOptions
            {
                Target = cuda ? ShaderTarget.Ptx : ShaderTarget.SpirV,
                Features = new HashSet<string> { DeviceFeatures.MatrixF16, DeviceFeatures.Float16, DeviceFeatures.SubgroupOps },
                MaxSharedMemory = 49152,
                ComputeUnits = 170,
                Compile = new CompileOptions { MaxTokens = maxTokens },
            });
            foreach (var kernel in program.Launches.SelectMany(l => l.Variants).Select(v => v.Kernel).Distinct())
            {
                Assert.NotEmpty(kernel.Code);
            }

            return [.. program.Launches.Where(l => l.Name.Contains("split-k", StringComparison.Ordinal) && !l.Name.Contains("reduce", StringComparison.Ordinal))
                .SelectMany(l => l.Variants).Select(v => v.Kernel).Where(k => k.EntryPoint == "gemm_cm2").Distinct()];
        }

        var oneTile = Lower(128);
        var twoTiles = Lower(256);
        Assert.Equal(oneTile.Count + (cuda ? 3 : 1), twoTiles.Count);
    }

    [Theory]
    [InlineData(1024, 1024, "bf16")]
    [InlineData(1024, 1024, "q6_k")]
    [InlineData(256, 24576, "bf16")]
    [InlineData(256, 24576, "q4_k")]
    public void PartFilledTilesMatchWholeTilesBitForBit(int k, int n, string format)
    {
        var type = format switch
        {
            "q6_k" => DataType.Q6_K,
            "q4_k" => DataType.Q4_K,
            _ => DataType.BF16,
        };
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        // gemm_cm2 instead of the hand-written GEMMs and the library GEMM.
        var options = new DeviceOptions();
        options.DisabledFeatures.UnionWith([DeviceFeatures.NativeGemmF16, DeviceFeatures.LibraryGemm, DeviceFeatures.NativeGemmInt8,
            DeviceFeatures.NativeGemmKQuant]);
        using var device = provider.OpenDevice(info, options);

        const int Whole = 256;
        var random = new Random(791);
        var x = new float[(long)Whole * k];
        for (long i = 0; i < x.Length; i++)
        {
            x[i] = (float)(random.NextDouble() * 4 - 2);
        }

        var tg = new TG("cuda-gemm-part-tile");
        var input = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(input, tg.RandW("w", type, 0.05f, n, k)));
        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Whole, ContextLength = Whole },
            DeviceReserveBytes = 0,
        });

        var launches = new List<string>();
        float[] Run(int rows)
        {
            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(x.AsSpan(0, rows * k)));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            launches.AddRange(cuda.SelectMany(c => c.ProfileData.Keys.Select(key => $"T={rows}: {key.Trim(' ', '|')}")));
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var y = new float[(long)rows * n];
            model.GetOutput<float>("y", y);
            return y;
        }

        var whole = Run(Whole);
        foreach (int rows in new[] { 129, 144, 150, 176, 200, 240, 255 })
        {
            var part = Run(rows);
            int differing = 0;
            for (long i = 0; i < part.Length; i++)
            {
                if (BitConverter.SingleToUInt32Bits(part[i]) != BitConverter.SingleToUInt32Bits(whole[i]))
                {
                    differing++;
                }
            }

            Assert.True(differing == 0, string.Create(CultureInfo.InvariantCulture,
                $"[{k} -> {n}] {type}: {differing} of {part.Length} outputs at {rows} rows differ from the {Whole}-row batch's"));
        }

        TestContext.Current.SendDiagnosticMessage(string.Join(" | ", launches.Where(l => l.Contains("matmul", StringComparison.Ordinal)).Distinct()));
        // Every batch ran the product on gemm_cm2 (besides the f16 copy of x, its row ranges and a split-K reduction).
        foreach (int rows in new[] { 129, 144, 150, 176, 200, 240, 255, Whole })
        {
            Assert.Contains(launches, l => l.StartsWith($"T={rows}: ", StringComparison.Ordinal) && l.Contains(" gemm_cm2 ", StringComparison.Ordinal));
        }

        Assert.DoesNotContain(launches, l => l.Contains("native", StringComparison.Ordinal) || l.Contains("mmq", StringComparison.Ordinal));
    }
}
