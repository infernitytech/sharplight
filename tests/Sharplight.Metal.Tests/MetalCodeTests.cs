using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// The Metal provider's code generation, which needs no Mac: the shared kernels compile to MSL with their threadgroup size, and the
/// compile-only device of a Metal profile lowers a transformer block and compiles every kernel of it.
/// </summary>
public sealed class MetalCodeTests
{
    [Theory]
    [InlineData(5ul, 2ul, false)]   // timeout
    [InlineData(5ul, 8ul, false)]   // out of memory
    [InlineData(0ul, 0ul, false)]   // never committed
    [InlineData(5ul, 4ul, true)]    // access revoked
    [InlineData(5ul, 11ul, true)]   // device removed
    public void FailedCommandBuffersMapToProviderNeutralExceptions(ulong status, ulong code, bool lost)
    {
        var device = new DeviceInfo { Provider = "metal", Index = 0, Name = "M1", Kind = DeviceKind.IntegratedGpu };
        var failure = MetalPendingWork.Failure(device, status, code, "text");
        Assert.Contains("text", failure.Message);
        Assert.Equal(lost ? typeof(DeviceLostException) : typeof(DeviceExecutionException), failure.GetType());
        if (failure is DeviceLostException deviceLost)
        {
            Assert.Same(device, deviceLost.Info);
        }
    }

    [Fact]
    public void SamplingKernelCompilesToMsl()
    {
        var macros = new Dictionary<string, string> { ["V"] = "1000", ["WG"] = "256", ["NC"] = "1024", ["VEC"] = "1" };
        var source = MetalKernelSource.Parse(new SlangCompiler().CompileLibrary("sample.slang", "sample", ShaderTarget.Metal, macros, null, TestContext.Current.CancellationToken));
        Assert.Equal(256u, source.Threads);
    }

    /// <summary>
    /// The IQ4_NL / IQ4_XS int-dot matvec and split-K matvec compile to MSL (#1277), with Metal's codebook lookup (#1299): one local-array
    /// entry per call (<c>iq4_code</c>, <c>iq4_value</c>), not the packed words picked by selects, which made both kernels compute-bound on the M6.
    /// </summary>
    [Theory]
    [InlineData("mmvq.slang", "mmvq", 23)]
    [InlineData("mmvq.slang", "mmvq", 20)]
    [InlineData("matmul.slang", "matvec_sk", 23)]
    public void Iq4KernelsCompileToMsl(string file, string entry, int format)
    {
        var macros = new Dictionary<string, string>
        {
            ["WFMT"] = format.ToString(System.Globalization.CultureInfo.InvariantCulture), ["K"] = "1024", ["N"] = "256", ["Y_STRIDE"] = "256",
            ["ROW_BYTES"] = (format == 23 ? 1024 / 256 * 136 : 1024 / 32 * 18) + "ull", ["X_STRIDE"] = "1024", ["SG"] = "32",
        };
        if (entry == "mmvq")
        {
            foreach (var (name, value) in new[] { ("MQ_COLS", "2"), ("MQ_ROWS", "1"), ("MQ_SG", "2"), ("MQ_LPR", "32"), ("DUAL", "0"), ("KERNEL_MMVQ", "1") })
            {
                macros[name] = value;
            }
        }

        var source = MetalKernelSource.Parse(new SlangCompiler().CompileLibrary(file, entry, ShaderTarget.Metal, macros, null, TestContext.Current.CancellationToken));

        Assert.Contains("[[kernel]]", source.Source);
        Assert.Contains(entry == "mmvq" ? "iq4_code" : "iq4_value", source.Source);
        Assert.DoesNotContain("3215890561", source.Source);
        Assert.DoesNotContain("bfad9881", source.Source, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>
    /// The multi-sequence token-parallel conv (#1910) compiles to MSL with its subgroup search over the run table (ballot count and
    /// lane reads of the entries) and with the binary search of devices without subgroup operations; also with the fused state
    /// writes of #1927 (arrival counter, the last workgroup writes the states).
    /// </summary>
    [Theory]
    [InlineData(true, false)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    public void MultiSequenceConvTokensCompilesToMsl(bool subgroup, bool stateFused)
    {
        var macros = new Dictionary<string, string>
        {
            ["C"] = "768", ["KS"] = "4", ["XS"] = "768", ["ACT_SILU"] = "1", ["HAS_BIAS"] = "0", ["MULTI_SEQ"] = "1", ["TOK"] = "8",
            ["CONV_SUBGROUP"] = subgroup ? "1" : "0",
        };
        if (stateFused)
        {
            macros["CONV_ARRIVALS"] = "1";
            macros["STATE_FUSED"] = "1";
            macros["CONV_GROUPS"] = "6";
        }

        var source = MetalKernelSource.Parse(new SlangCompiler().CompileLibrary("recurrent.slang", "conv1d_tokens", ShaderTarget.Metal, macros, null,
            TestContext.Current.CancellationToken));

        Assert.Contains("[[kernel]]", source.Source);
        Assert.Equal(subgroup, source.Source.Contains("simd_", StringComparison.Ordinal));
    }

    [Fact]
    public void LibraryKernelCompilesToMslWithItsThreadgroupSize()
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>
        {
            ["D"] = "64", ["R1"] = "1", ["S0"] = "64", ["S1"] = "64", ["EPS"] = "1e-6", ["MODE"] = "0", ["HAS_W"] = "1", ["SG"] = "32", ["ROWS_PER_WG"] = "4",
        };
        var kernel = compiler.CompileLibrary("norm.slang", "main", ShaderTarget.Metal, macros, null, TestContext.Current.CancellationToken);

        var source = MetalKernelSource.Parse(kernel);

        Assert.Equal(128u, source.Threads);
        Assert.Equal((128u, 1u, 1u), (source.ThreadsX, source.ThreadsY, source.ThreadsZ));
        Assert.Contains("[[kernel]]", source.Source);
        Assert.Contains("[[buffer(0)]]", source.Source);
        Assert.Contains("simd_sum", source.Source);
        Assert.StartsWith("main", source.Function);
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task ProfileDeviceCompilesEveryKernelOfATransformerBlock(bool simdgroupMatrix, bool tensorOps)
    {
        var provider = new MetalProvider();
        var profile = Profile(simdgroupMatrix, tensorOps);
        Assert.True(provider.CanCompileFor(profile));

        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(profile, Workload), TestContext.Current.CancellationToken);

        Assert.Equal("metal", provider.PortableCodeFormat);
        Assert.Equal("metal", portable.Format);
        Assert.Equal("metal", portable.Provider);
        Assert.NotEmpty(portable.Entries);
        // MSL for every kernel, and a metallib (same hash) for some where the Metal toolchain is installed (macOS with Xcode).
        Assert.All(portable.Entries.Keys, key => Assert.True(key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)
            || (key.StartsWith(MetalLibraries.KeyPrefix, StringComparison.Ordinal) && portable.Entries.ContainsKey(SlangCompiler.KernelKeyPrefix + key[MetalLibraries.KeyPrefix.Length..])), key));
        if (MetalToolchain.Default is null)
        {
            Assert.DoesNotContain(portable.Entries.Keys, key => key.StartsWith(MetalLibraries.KeyPrefix, StringComparison.Ordinal));
        }

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        Assert.All(sources, source => Assert.StartsWith(SlangCompiler.MetalThreadsHeader, source));
        // The prefill matmuls take the 8x8 subgroup-matrix GEMM exactly when the profile has simdgroup matrices, and multiply on Metal 4
        // tensor operations (matmul2d, compiled at language version 4.0) exactly when it also has matrix_tensor_ops.
        var gemms = sources.Where(source => source.Contains("gemm_sg", StringComparison.Ordinal)).ToList();
        Assert.Equal(simdgroupMatrix, gemms.Count > 0);
        Assert.All(gemms, source => Assert.Equal(tensorOps, source.Contains("mpp::tensor_ops::matmul2d", StringComparison.Ordinal)));
        Assert.All(gemms, source => Assert.Equal(tensorOps, MetalTensorOps.Uses(source)));
        Assert.All(gemms, source => Assert.Equal(!tensorOps, source.Contains("simdgroup_multiply_accumulate", StringComparison.Ordinal)));
        Assert.Equal(tensorOps, sources.Any(MetalTensorOps.Uses));
        if (!tensorOps)
        {
            // Without tensor operations the simdgroup form stages through one buffer (SG_DB=0, #915): 128 x 32 tiles stage 4096 + 1024
            // halves per K step, 64 x 64 tiles 2048 + 2048 (two buffers would double both).
            Assert.All(gemms, source => Assert.Contains(StagingSizes(source), new[] { (4096, 1024), (2048, 2048) }));
        }
    }

    /// <summary>
    /// The offline toolchain is found where an installed Xcode has the Metal compiler even when <c>xcode-select</c> points at the Command
    /// Line Tools (#1235): Find retries <c>xcrun</c> with <c>DEVELOPER_DIR</c> set to the Xcode's developer directory, and the compiles
    /// use the same environment.
    /// </summary>
    [Fact]
    public void ToolchainFallsBackToAnInstalledXcode()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        Assert.SkipUnless(DiagnosticSwitches.Metallibs, "SHARPLIGHT_MTL_METALLIB=0.");
        Assert.SkipWhen(!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("DEVELOPER_DIR")), "DEVELOPER_DIR is set; the fallback only runs without it.");
        string? xcode = MetalToolchain.XcodeDeveloperDirectories().FirstOrDefault(HasMetal);
        Assert.SkipWhen(xcode is null && MetalToolchain.Default is null, "No installed Xcode has the Metal toolchain.");

        var toolchain = MetalToolchain.Default;
        Assert.True(toolchain is not null, MetalToolchain.MissingReason);
        Assert.Equal("", MetalToolchain.MissingReason);
        var library = toolchain.Compile("kernel void k(device float* a [[buffer(0)]]) { a[0] = 1.0f; }", out string? error, TestContext.Current.CancellationToken);
        Assert.True(library is { Length: > 0 }, error);
    }

    private static bool HasMetal(string developerDirectory)
    {
        var start = new System.Diagnostics.ProcessStartInfo("xcrun", ["-sdk", "macosx", "-f", "metal"])
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        start.Environment["DEVELOPER_DIR"] = developerDirectory;
        using var process = System.Diagnostics.Process.Start(start)!;
        process.StandardOutput.ReadToEnd();
        process.StandardError.ReadToEnd();
        process.WaitForExit();
        return process.ExitCode == 0;
    }

    /// <summary>
    /// The workgroup FFT of Dft (#1022) compiles to MSL: Whisper's 400-point one-sided spectrum (radices 4, 4, 5, 5), an 840-point complex
    /// transform (4, 2, 3, 5, 7) and vocoders' 1024- and 2048-point inverses with real output (2048 fills the 32 KiB of threadgroup memory,
    /// #1172), with the row in threadgroup memory and the double-f32
    /// products on fma.
    /// </summary>
    [Fact]
    public async Task ProfileDeviceCompilesTheDftFft()
    {
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(true), DftWorkload), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal))
            .Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).Where(source => source.Contains("fma(", StringComparison.Ordinal)).ToList();
        Assert.Equal(4, sources.Count);
        Assert.All(sources, source => Assert.Contains("threadgroup", source));
    }

    private static void DftWorkload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        using var model = CompiledModel.Compile(BuildDfts(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For },
            DeviceReserveBytes = 0,
        });
    }

    /// <summary>Dfts the workgroup FFT takes: a one-sided 400-point spectrum, an 840-point complex transform, 1024- and 2048-point inverses with real output.</summary>
    private static ComputeGraph BuildDfts()
    {
        var tg = new TG("dft-fft");
        var frames = tg.InF("frames", TG.T, 400, 1);
        var complex = tg.InF("complex", TG.T, 840, 2);
        var spectrum = tg.InF("spectrum", TG.T, 513, 2);
        var wide = tg.InF("wide", TG.T, 1025, 2);
        tg.B.Output("bins", tg.B.Emit1("Dft", [frames], Attributes.From(("length", 400L), ("out_bins", 201L))));
        tg.B.Output("transform", tg.B.Emit1("Dft", [complex], Attributes.From(("length", 840L), ("out_bins", 840L))));
        tg.B.Output("signal", tg.B.Emit1("Dft", [spectrum], Attributes.From(("length", 1024L), ("out_bins", 1024L), ("inverse", true), ("real_output", true))));
        tg.B.Output("wide_signal", tg.B.Emit1("Dft", [wide], Attributes.From(("length", 2048L), ("out_bins", 2048L), ("inverse", true), ("real_output", true))));
        return tg.B.Build();
    }

    /// <summary>
    /// NeighborhoodAttention2D (#1280) compiles to MSL on the compile-only device: one kernel per (grid, kernel, dilation, head size), the window and tile
    /// table a buffer, nothing gathered; the tiled form (#1152) stages its windows' keys and values in threadgroup memory (DiNAT's 11 x 11 window with
    /// dilation 1 and 3 on a 40 x 40 grid, heads of 32).
    /// </summary>
    [Fact]
    public async Task ProfileDeviceCompilesNeighborhoodAttention()
    {
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(true), NeighborhoodWorkload), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal))
            .Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        Assert.Equal(2, sources.Count(source => source.Contains("exp(", StringComparison.Ordinal) && source.Contains("threadgroup", StringComparison.Ordinal)));
    }

    private static void NeighborhoodWorkload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        var tg = new TG("natten");
        var q = tg.InF("q", 1600, 64);
        var k = tg.InF("k", 1600, 64);
        var v = tg.InF("v", 1600, 64);
        var rpb = tg.InF("rpb", 2, 21, 21);
        foreach (long dilation in new long[] { 1, 3 })
        {
            tg.B.Output($"y{dilation}", tg.B.Emit1("NeighborhoodAttention2D", [q, k, v, rpb], Attributes.From(("height", 40L), ("width", 40L), ("kernel", 11L),
                ("dilation", dilation), ("heads", 2L))));
        }

        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For },
            DeviceReserveBytes = 0,
        });
    }

    private static (int A, int B) StagingSizes(string source)
    {
        static int Size(string source, string name)
            => int.Parse(System.Text.RegularExpressions.Regex.Match(source, $@"threadgroup array<half, int\((\d+)\)> {name}_").Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture);
        return (Size(source, "sgA"), Size(source, "sgB"));
    }

    [Theory]
    [InlineData(100, 1)]    // partial token tile, output widths that are not multiples of 128, no K split
    [InlineData(70, 4096)]  // two token tiles of a long K: split-K partials and their reduction
    public void TensorOpsGemmMatchesTheSimdgroupMatrixGemm(int rows, int longK)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixTensorOps), "The device has no Metal 4 tensor operations on matrix units.");

        var simdgroup = new DeviceOptions();
        simdgroup.DisabledFeatures.Add(DeviceFeatures.MatrixTensorOps);
        var expected = RunMatMuls(provider.OpenDevice(info, simdgroup), rows, longK, out var expectedSources);
        var actual = RunMatMuls(provider.OpenDevice(info), rows, longK, out var actualSources);

        Assert.DoesNotContain(expectedSources, MetalTensorOps.Uses);
        Assert.Contains(actualSources, source => source.Contains("gemm_sg", StringComparison.Ordinal) && MetalTensorOps.Uses(source));
        foreach (var name in expected.Keys)
        {
            float[] e = expected[name], a = actual[name];
            Assert.Equal(e.Length, a.Length);
            double scale = Math.Sqrt(e.Average(v => (double)v * v));
            Assert.True(scale > 0.1, $"{name}: rms {scale}");
            for (int i = 0; i < e.Length; i++)
            {
                // Both multiply f16 copies of the rows with f32 sums; only the summation order differs.
                Assert.True(Math.Abs(e[i] - a[i]) <= 2e-3 * scale, $"{name}[{i}] (row {i / (e.Length / rows)}): {a[i]} vs {e[i]} (rms {scale})");
            }
        }
    }

    /// <summary>
    /// The fused split-K <c>gemm_sg</c> (#1436, splitk.slang <c>SPLITK_FINISH</c>: coherent partial stores, the last workgroup of each
    /// tile reduces) against the partial launch + <c>splitk_reduce</c> it replaces (taken without <see cref="DeviceFeatures.CoherentDeviceMemory"/>):
    /// bit-identical over repeated runs (same slice order), on the tensor-operation and the simdgroup-matrix forms, partial token and
    /// column tiles included. The tensor-operation form fuses only with <c>SHARPLIGHT_GEMM_SG_SPLITK_FUSED=1</c> (slower there, so off by
    /// default; the switch is read once per process), so its cases skip without it.
    /// </summary>
    [Theory]
    [InlineData(70, true)]
    [InlineData(70, false)]
    [InlineData(100, true)]
    [InlineData(100, false)]
    public void FusedSplitKSmallMatrixGemmIsBitIdenticalToTheReductionLaunch(int rows, bool tensorOps)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.CoherentDeviceMemory), "The device has no coherent device memory (macOS 15+).");
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixF16Small), "The device has no simdgroup matrices.");
        Assert.SkipWhen(tensorOps && !info.Features.Contains(DeviceFeatures.MatrixTensorOps), "The device has no Metal 4 tensor operations on matrix units.");
        Assert.SkipWhen(tensorOps && Sharplight.Shaders.DiagnosticSwitches.SmallMatrixSplitKFused is not true,
            "The tensor-operation gemm_sg fuses its split-K reduction only with SHARPLIGHT_GEMM_SG_SPLITK_FUSED=1.");
        Assert.SkipWhen(Sharplight.Shaders.DiagnosticSwitches.SmallMatrixSplitKFused is false, "SHARPLIGHT_GEMM_SG_SPLITK_FUSED=0 keeps the reduction launch.");

        DeviceOptions Options(bool coherent)
        {
            var options = new DeviceOptions();
            if (!tensorOps)
            {
                options.DisabledFeatures.Add(DeviceFeatures.MatrixTensorOps);
            }

            if (!coherent)
            {
                options.DisabledFeatures.Add(DeviceFeatures.CoherentDeviceMemory);
            }

            return options;
        }

        var expected = RunMatMuls(provider.OpenDevice(info, Options(false)), rows, 4096, out var expectedSources);
        Assert.Contains(expectedSources, source => source.Contains("splitk_reduce", StringComparison.Ordinal));
        for (int run = 0; run < 3; run++)
        {
            var actual = RunMatMuls(provider.OpenDevice(info, Options(true)), rows, 4096, out var actualSources);
            Assert.DoesNotContain(actualSources, source => source.Contains("splitk_reduce", StringComparison.Ordinal));
            Assert.Contains(actualSources, source => source.Contains("gemm_sg", StringComparison.Ordinal) && source.Contains("coherent(device)", StringComparison.Ordinal));
            foreach (var name in expected.Keys)
            {
                float[] e = expected[name], a = actual[name];
                Assert.Equal(e.Length, a.Length);
                for (int i = 0; i < e.Length; i++)
                {
                    Assert.True(BitConverter.SingleToInt32Bits(e[i]) == BitConverter.SingleToInt32Bits(a[i]),
                        $"run {run}, {name}[{i}] (row {i / (e.Length / rows)}): {a[i]} vs {e[i]}");
                }
            }
        }
    }

    /// <summary>
    /// The grouped expert GEMM's tensor-op form (<c>moe_gemm_cm</c> <c>MOE_TM</c>, #855): matmul2d products and a store that scatters
    /// each element to its item row by its tile coordinates, against the 8x8 simdgroup-matrix form, on both item tiles (32 and 64), for
    /// expert widths that are and are not multiples of the 128-row tile and partial item tiles.
    /// </summary>
    [Theory]
    [InlineData(300, 128)]  // 600 items over 8 experts: 64-item tiles on 8 SIMD-groups
    [InlineData(80, 200)]   // 160 items: 32-item tiles on 4 SIMD-groups, an expert width that is not a multiple of 128
    public void TensorOpsExpertGemmMatchesTheSimdgroupMatrixForm(int rows, int width)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixTensorOps), "The device has no Metal 4 tensor operations on matrix units.");

        var simdgroup = new DeviceOptions();
        simdgroup.DisabledFeatures.Add(DeviceFeatures.MatrixTensorOps);
        var expected = RunExperts(provider.OpenDevice(info, simdgroup), rows, width, out var expectedSources);
        var actual = RunExperts(provider.OpenDevice(info), rows, width, out var actualSources);

        Assert.Contains(expectedSources, source => source.Contains("moe_gemm_cm", StringComparison.Ordinal) && !MetalTensorOps.Uses(source));
        Assert.Contains(actualSources, source => source.Contains("moe_gemm_cm", StringComparison.Ordinal) && MetalTensorOps.Uses(source));
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Sqrt(expected.Average(v => (double)v * v));
        Assert.True(scale > 0.1, $"rms {scale}");
        for (int i = 0; i < expected.Length; i++)
        {
            // Both multiply the same f16 rows with f32 sums; only the summation order differs.
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-3 * scale, $"y[{i}] (item {i / width}): {actual[i]} vs {expected[i]} (rms {scale})");
        }
    }

    /// <summary>
    /// A routed-expert block on the grouped expert GEMM's tensor-op form (#1141): gate and up (separate matrices, or the two halves of one
    /// fused matrix) run as one dual <c>moe_gemm_cm</c> launch that stores SiLU(gate)·up, and the down projection stores its product times
    /// the router weight; against the simdgroup-matrix form, which runs gate and up as two GEMMs and the activation on its own. The dual
    /// launch stores SiLU(gate)·up as the down projection's expert-sorted f16 rows (#1423), so the down projection skips its gather. 300 tokens
    /// (600 items over 8 experts) take the 64-item tiles, 60 tokens the 32-item ones; the 160-wide gate / up experts end in a partial 64-column tile of the dual form.
    /// </summary>
    [Theory]
    [InlineData(300, false)]
    [InlineData(60, false)]
    [InlineData(300, true)]
    [InlineData(60, true)]
    public void TensorOpsExpertBlockFusesGateUpAndRouterWeights(int rows, bool halves)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixTensorOps), "The device has no Metal 4 tensor operations on matrix units.");

        var simdgroup = new DeviceOptions();
        simdgroup.DisabledFeatures.Add(DeviceFeatures.MatrixTensorOps);
        var expected = RunExpertBlock(provider.OpenDevice(info, simdgroup), rows, halves, out var expectedSources);
        var actual = RunExpertBlock(provider.OpenDevice(info), rows, halves, out var actualSources);

        // Calls of the prelude's dual step and coordinate helper (the prelude defines both in every tensor-op kernel).
        static bool Calls(string source, string helper) => System.Text.RegularExpressions.Regex.IsMatch(source, helper + @"<\d");
        Assert.DoesNotContain(expectedSources, source => Calls(source, "sl_moe_tm_step2"));
        Assert.Contains(actualSources, source => source.Contains("moe_gemm_cm", StringComparison.Ordinal) && Calls(source, "sl_moe_tm_step2"));
        // The down projection's epilogue store (by tile coordinates) without the dual step.
        Assert.Contains(actualSources, source => source.Contains("moe_gemm_cm", StringComparison.Ordinal) && Calls(source, "sl_moe_tm_coord")
                                                 && !Calls(source, "sl_moe_tm_step2"));
        // The dual launch's sorted f16 store (MOE_Y16, #1423): the down projection reads the expert-sorted rows it writes.
        Assert.Contains(actualSources, source => source.Contains("moe_gemm_cm", StringComparison.Ordinal) && Calls(source, "sl_moe_tm_step2")
                                                 && source.Contains("y16", StringComparison.Ordinal));
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Sqrt(expected.Average(v => (double)v * v));
        Assert.True(scale > 0.01, $"rms {scale}");
        for (int i = 0; i < expected.Length; i++)
        {
            // The same f16 rows and f32 sums in another order; the activation's f16 copy for the down projection may round differently.
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-2 * scale, $"y[{i}] (token {i / 256}): {actual[i]} vs {expected[i]} (rms {scale})");
        }
    }

    /// <summary>
    /// Runs a routed-expert block (8 experts, hidden 256, expert width 160, 2 slots): q4_K gate / up (two matrices, or the halves of one),
    /// SiLU·Mul, q8_0 down, router weights and the slot sum.
    /// </summary>
    private static float[] RunExpertBlock(IComputeDevice device, int rows, bool halves, out List<string> sources)
    {
        using (device)
        {
            const int Hidden = 256, Experts = 8, Width = 160, Slots = 2;
            var tg = new TG("metal-expert-block");
            var x = tg.InF("x", TG.T, Hidden);
            var ids = tg.In("ids", DataType.I32, TG.T, Slots);
            var weights = tg.InF("weights", TG.T, Slots, 1);
            Value act;
            if (halves)
            {
                var gateUp = tg.B.Emit1("MatMulId", [x, tg.RandW("gate_up", DataType.Q4_K, 0.1f, Experts, 2 * Width, Hidden), ids]);
                act = tg.B.Mul(tg.B.Silu(tg.B.Slice(gateUp, 2, 0, Width)), tg.B.Slice(gateUp, 2, Width, Width));
            }
            else
            {
                var gate = tg.B.Emit1("MatMulId", [x, tg.RandW("gate", DataType.Q4_K, 0.1f, Experts, Width, Hidden), ids]);
                var up = tg.B.Emit1("MatMulId", [x, tg.RandW("up", DataType.Q4_K, 0.1f, Experts, Width, Hidden), ids]);
                act = tg.B.Mul(tg.B.Silu(gate), up);
            }

            var down = tg.B.Emit1("MatMulId", [act, tg.RandW("down", DataType.Q8_0, 0.1f, Experts, Hidden, Width), ids]);
            tg.B.Output("y", tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, weights), 0, 2, 1)]));
            var graph = tg.B.Build();
            var compiled = new System.Collections.Concurrent.ConcurrentBag<string>();
            ((MetalDevice)device).InvalidSourceFor = kernel =>
            {
                compiled.Add(System.Text.Encoding.UTF8.GetString(kernel.Code));
                return false;
            };
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 320, ContextLength = 512 },
                DeviceReserveBytes = 0,
            });
            var data = new float[rows * Hidden];
            for (int i = 0; i < data.Length; i++)
            {
                data[i] = MathF.Sin(i * 0.37f);
            }

            var route = new int[rows * Slots];
            var routeWeights = new float[rows * Slots];
            for (int t = 0; t < rows; t++)
            {
                route[Slots * t] = t % 5 == 4 ? (t * 3) % Experts : 0;
                route[Slots * t + 1] = 1 + (t * 7) % (Experts - 1);
                routeWeights[Slots * t] = 0.25f + 0.5f * (t % 3);
                routeWeights[Slots * t + 1] = 0.75f - 0.125f * (t % 4);
            }

            model.SetInput(graph.Inputs[0], System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
            model.SetInput(graph.Inputs[1], System.Runtime.InteropServices.MemoryMarshal.AsBytes(route.AsSpan()));
            model.SetInput(graph.Inputs[2], System.Runtime.InteropServices.MemoryMarshal.AsBytes(routeWeights.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            model.Run(parameters);
            var values = new float[rows * Hidden];
            model.GetOutput<float>("y", values);
            sources = [.. compiled];
            return values;
        }
    }

    /// <summary>
    /// The grouped expert GEMM's 8x8 simdgroup form (<c>moe_gemm_cm</c> <c>MOE_FRAG8</c>, #892) stages contiguous fragments and runs 64 x 64
    /// item tiles once experts average more than 160 items, 32 x 128 below: every output sums its K steps and 8x8 products in the same
    /// order in both, so the rows of a small batch (32-item tiles) come out bit-identical as the first rows of a large one (64-item tiles).
    /// </summary>
    [Fact]
    public void SimdgroupExpertGemmTilesAreRowInvariant()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_MOE_TILE") is not null, "SHARPLIGHT_MOE_TILE fixes the item tile.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixF16Small), "The device has no simdgroup matrices.");

        var simdgroup = new DeviceOptions();
        simdgroup.DisabledFeatures.Add(DeviceFeatures.MatrixTensorOps);
        const int Width = 200; // not a multiple of the 64- and 128-row weight tiles
        // 100 rows: 200 items over 8 experts (32-item tiles); 700 rows: 1400 items, 175 per expert (64-item tiles).
        var small = RunExperts(provider.OpenDevice(info, simdgroup), 100, Width, out var smallSources, maxTokens: 700);
        var large = RunExperts(provider.OpenDevice(info, simdgroup), 700, Width, out _, maxTokens: 700);

        Assert.Contains(smallSources, source => source.Contains("moe_gemm_cm", StringComparison.Ordinal) && !MetalTensorOps.Uses(source));
        double scale = Math.Sqrt(small.Average(v => (double)v * v));
        Assert.True(scale > 0.1, $"rms {scale}");
        for (int i = 0; i < small.Length; i++)
        {
            Assert.True(BitConverter.SingleToInt32Bits(small[i]) == BitConverter.SingleToInt32Bits(large[i]), $"y[{i}] (item {i / Width}): {large[i]} vs {small[i]}");
        }
    }

    [Theory]
    [InlineData(MatrixPrecision.Strict)]
    [InlineData(MatrixPrecision.Fast)]
    public async Task StrictConvolutionTakesTheSplitHalfFormOnSimdgroupMatrices(MatrixPrecision precision)
    {
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true), (device, artifacts, _) =>
        {
            using var model = CompiledModel.Compile(BuildConvolution(DataType.F32), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For, MatrixPrecision = precision },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        // conv_cm's split f16 form (CONV_FRAG8, PARTS 4): products on 8x8 simdgroup matrices, accumulated in SIMT code.
        var conv = Assert.Single(sources, source => source.Contains("conv_cm", StringComparison.Ordinal));
        Assert.Contains("simdgroup_multiply_accumulate", conv);
        Assert.Contains("simdgroup_barrier", conv);
    }

    /// <summary>
    /// f32 matmuls with constant weights on Apple GPUs (#263): fast matrix precision takes gemm_cm2's split-f16 form on 8x8 simdgroup
    /// matrices (<c>GEMM_FRAG8</c>, one f16 product per multiply-add; 1.2-1.4x the f32 SIMT GEMM on the M6), whose step sums each lane
    /// reads from its fragment elements into f32 registers, in every variant (32- and 64-token tiles, split-K partials) within Metal's
    /// 32 KiB of threadgroup memory. Strict precision (three products) and f16 weights under full precision (two) keep the f32 SIMT GEMM
    /// by default, which is faster there (<c>SHARPLIGHT_GEMM_SPLIT_FRAG8=1</c> takes them too; their kernels:
    /// <see cref="SplitHalfGemmFormsCompileOnSimdgroupMatrices"/>).
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Fast, "f32", true)]
    [InlineData(MatrixPrecision.Strict, "f32", false)]
    [InlineData(MatrixPrecision.Full, "f16", false)]
    public async Task FastMatMulTakesTheSplitHalfFormOnSimdgroupMatrices(MatrixPrecision precision, string weightType, bool splitForm)
    {
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_GEMM_SPLIT_FRAG8") is not null, "SHARPLIGHT_GEMM_SPLIT_FRAG8 changes the default forms.");
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true), (device, artifacts, _) =>
        {
            var tg = new TG("metal-split-gemm");
            var x = tg.InF("x", TG.T, 1024);
            // A wide output and a long K (split-K partials and their reduction); grids too small for the GEMM (SmallCoopGrid) would keep the SIMT GEMM.
            var y = tg.B.MatMul(x, tg.RandW("w", DataType.Get(weightType), 0.03f, 2048, 1024));
            tg.B.Output("y", y);
            tg.B.Output("z", tg.B.MatMul(y, tg.RandW("u", DataType.Get(weightType), 0.03f, 1024, 2048)));
            using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 512, ContextLength = 512, CacheFor = artifacts.For, MatrixPrecision = precision },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        var gemms = sources.Where(source => source.Contains("gemm_cm2", StringComparison.Ordinal)).ToList();
        Assert.Equal(splitForm, gemms.Count > 0);
        Assert.All(gemms, AssertFragmentSplitGemm);
        // The f32 SIMT GEMM serves the products the split form does not (only the matvec rows and the split-K reduction run outside gemm_cm2).
        bool simt = sources.Any(source => System.Text.RegularExpressions.Regex.IsMatch(source, @"\bvoid (gemm|gemm_wide|gemm_sg)\b"));
        Assert.Equal(!splitForm, simt);
    }

    /// <summary>
    /// Large products of two activations (bmm, #1000) under fast matrix precision take the split-f16 GEMM on 8x8 fragments: both operands
    /// scaled to f16 per call (<c>split_strided</c>), then gemm_cm2's single-product <c>GEMM_FRAG8</c> form (64-token tiles, within 32 KiB)
    /// instead of the f32 SIMT bmm, unless the output is narrow or short (M·N / (M + N) under 192: the split passes would cost more than the
    /// product saves). Strict precision keeps the SIMT bmm (three f16 products lose to Apple's f32 rate, #263), with or without Metal 4
    /// tensor operations.
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Fast, false, 1024, 256, 1024, true)]
    [InlineData(MatrixPrecision.Fast, true, 1024, 256, 1024, true)]
    [InlineData(MatrixPrecision.Fast, false, 4096, 512, 256, true)]
    [InlineData(MatrixPrecision.Fast, false, 8192, 512, 128, false)]
    [InlineData(MatrixPrecision.Fast, false, 64, 512, 8192, false)]
    [InlineData(MatrixPrecision.Strict, false, 1024, 256, 1024, false)]
    [InlineData(MatrixPrecision.Strict, true, 1024, 256, 1024, false)]
    public async Task FastBmmTakesTheSplitHalfFormOnSimdgroupMatrices(MatrixPrecision precision, bool tensorOps, int rows, int k, int columns, bool splitForm)
    {
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_GEMM_SPLIT_FRAG8") is not null, "SHARPLIGHT_GEMM_SPLIT_FRAG8 changes the default forms.");
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true, tensorOps: tensorOps), (device, artifacts, _) =>
        {
            var tg = new TG("metal-split-bmm");
            // A transposed as in RAFT's correlation volume.
            var a = tg.InF("a", 1, k, rows);
            var b = tg.InF("b", 1, k, columns);
            tg.B.Output("y", tg.B.Emit1("BatchMatMul", [a, b], Attributes.From(("trans_a", true), ("alpha", 0.0625f))));
            using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 1, CacheFor = artifacts.For, MatrixPrecision = precision },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        var gemms = sources.Where(source => source.Contains("gemm_cm2", StringComparison.Ordinal)).ToList();
        Assert.Equal(splitForm, gemms.Count > 0);
        Assert.All(gemms, AssertFragmentSplitGemm);
        Assert.Equal(splitForm, sources.Any(source => source.Contains("split_strided", StringComparison.Ordinal)));
        Assert.Equal(!splitForm, sources.Any(source => System.Text.RegularExpressions.Regex.IsMatch(source, @"\bvoid bmm\b")));
    }

    /// <summary>
    /// f32-accurate matmuls on Apple GPUs with Metal 4 tensor operations take <c>gemm_sg</c>'s split-f16 form (<c>GEMM_TM</c> 2 with
    /// <c>GEMM_SPLIT</c>) instead of the f32 SIMT GEMM: f32 weights under strict precision with three <c>matmul2d</c> products per K step
    /// (#1318), f16 / bf16 weights under full precision with two on the whole weights (<c>SPLIT_W16</c>, #999), no W row scales there,
    /// within Metal's 32 KiB of threadgroup memory, for the unsplit GEMM and its split-K partials.
    /// </summary>
    [Theory]
    [InlineData(MatrixPrecision.Strict, "f32", 3)]
    [InlineData(MatrixPrecision.Full, "f32", 3)]
    [InlineData(MatrixPrecision.Full, "f16", 2)]
    [InlineData(MatrixPrecision.Full, "bf16", 2)]
    public async Task SplitHalfMatMulTakesTheTensorOpsForm(MatrixPrecision precision, string weightType, int products)
    {
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_GEMM_SPLIT_TM") == "0", "SHARPLIGHT_GEMM_SPLIT_TM=0 disables the form.");
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true, tensorOps: true), (device, artifacts, _) =>
        {
            var tg = new TG("metal-split-tm");
            var x = tg.InF("x", TG.T, 1024);
            // [1024→2048] fills the device at 512 rows; [2048→256] splits K at every row count.
            var y = tg.B.MatMul(x, tg.RandW("w", DataType.Get(weightType), 0.03f, 2048, 1024));
            tg.B.Output("y", y);
            tg.B.Output("z", tg.B.MatMul(y, tg.RandW("u", DataType.Get(weightType), 0.03f, 256, 2048)));
            using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 512, ContextLength = 512, CacheFor = artifacts.For, MatrixPrecision = precision },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        var gemms = sources.Where(source => source.Contains("gemm_sg", StringComparison.Ordinal)).ToList();
        // The unsplit GEMM and the split-K partials.
        Assert.True(gemms.Count > 1, $"{gemms.Count} gemm_sg kernels");
        Assert.All(gemms, source =>
        {
            Assert.True(MetalTensorOps.Uses(source));
            Assert.Equal(products, System.Text.RegularExpressions.Regex.Matches(source, @"\bsl_tm2_step<").Count);
            Assert.Equal(products == 3, source.Contains("sg_load_w_split", StringComparison.Ordinal));
            Assert.InRange(ThreadgroupBytes(source), 4096, 32768);
        });
        // Neither the f32 SIMT GEMM nor gemm_cm2 serves these products (the matvecs and the split-K reduction run outside gemm_sg).
        Assert.DoesNotContain(sources, source => System.Text.RegularExpressions.Regex.IsMatch(source, @"\bvoid (gemm|gemm_wide|gemm_cm2)\b"));
    }

    /// <summary>
    /// Every form of gemm_cm2's split-f16 GEMM on 8x8 fragments (#263) as the lowering builds it: three products on split f32 weights,
    /// two on whole f16 / bf16 weights (full precision), one (fast precision, 64-value K blocks); 32- and 64-token tiles, split-K partials.
    /// </summary>
    [Theory]
    [InlineData("strict", 64, 1)]
    [InlineData("strict", 32, 1)]
    [InlineData("strict", 64, 3)]
    [InlineData("f16", 64, 1)]
    [InlineData("bf16", 32, 2)]
    [InlineData("fast", 64, 1)]
    [InlineData("fast", 32, 4)]
    public void SplitHalfGemmFormsCompileOnSimdgroupMatrices(string form, int tileRows, int splitK)
    {
        const int K = 1024;
        const int N = 2048;
        bool fast = form == "fast";
        bool whole = form is "f16" or "bf16";
        // Gemm2Macros' layouts (warps M, warps N, fragments M, fragments N): 32-value K blocks except for the single product.
        int[] layout = (tileRows, fast) switch { (64, _) => [2, 4, 2, 2], (32, false) => [1, 4, 2, 2], _ => [2, 4, 1, 2] };
        var macros = new Dictionary<string, string>
        {
            ["WFMT"] = form == "f16" ? "1" : form == "bf16" ? "2" : "0",
            ["K"] = $"{K}", ["N"] = $"{N}", ["X_STRIDE"] = $"{K}", ["Y_STRIDE"] = $"{N}", ["ROW_BYTES"] = $"{(whole ? 2 : 4) * K}ull",
            ["GEMM_SPLIT"] = "1", ["GEMM_FRAG8"] = "1",
            ["WARPS_M"] = $"{layout[0]}", ["WARPS_N"] = $"{layout[1]}", ["FRAG_M"] = $"{layout[2]}", ["FRAG_N"] = $"{layout[3]}", ["GBK"] = fast ? "64" : "32",
        };
        if (whole)
        {
            macros["SPLIT_W16"] = "1";
        }

        if (fast)
        {
            macros["SPLIT_PARTS"] = "1";
        }

        if (splitK > 1)
        {
            macros["SPLITK"] = $"{splitK}";
        }

        var source = MetalKernelSource.Parse(new SlangCompiler().CompileLibrary("matmul.slang", "gemm_cm2", ShaderTarget.Metal, macros, null, TestContext.Current.CancellationToken));
        Assert.Equal((uint)(layout[0] * layout[1] * 32), source.Threads);
        AssertFragmentSplitGemm(source.Source);
    }

    /// <summary>The products of an MSL gemm_cm2 kernel run on 8x8 simdgroup matrices read per lane, within 32 KiB of threadgroup memory.</summary>
    private static void AssertFragmentSplitGemm(string source)
    {
        Assert.Contains("simdgroup_multiply_accumulate", source);
        Assert.Contains("thread_elements", source);
        Assert.InRange(ThreadgroupBytes(source), 8192, 32768);
    }

    /// <summary>Threadgroup memory an MSL kernel declares (its <c>threadgroup array&lt;T, int(n)&gt;</c> variables).</summary>
    private static int ThreadgroupBytes(string source)
    {
        int bytes = 0;
        foreach (System.Text.RegularExpressions.Match m in System.Text.RegularExpressions.Regex.Matches(source, @"threadgroup array<(\w+), int\((\d+)\)>"))
        {
            int size = m.Groups[1].Value switch { "half" or "short" or "ushort" => 2, "uint4" or "float4" or "int4" => 16, "uint2" or "float2" => 8, "uchar" or "char" => 1, _ => 4 };
            bytes += size * int.Parse(m.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture);
        }

        return bytes;
    }

    /// <summary>
    /// Causal prompt rows over a KV cache (#656): head sizes up to 512 (Gemma 4's 256 sliding / 512 global layers) take <c>fm</c>, the flash
    /// kernel on 8x8 simdgroup matrices that fits Metal's 32 KiB of threadgroup memory (<c>fa</c>'s tiles need 48 KiB at head size 256, so
    /// such heads ran the per-(head, query) kernel before); profiles without simdgroup matrices keep the per-(head, query) kernel. With Metal 4
    /// tensor operations (#854) <c>fm</c> multiplies on <c>matmul2d</c> instead (no per-lane fragment access), above head size 256 with the
    /// queries read from an f16 copy in device memory, f16 caches read in place and quantized caches converted to f16 first (#910); the kernel
    /// reading K / V from device memory splits the score product's reduction over its SIMD-groups (#1217).
    /// </summary>
    [Theory]
    [InlineData(128, "f16", true, false)]
    [InlineData(256, "q8_0", true, false)]
    [InlineData(512, "q8_0", true, false)]
    [InlineData(512, "f16", true, false)]
    [InlineData(256, "q8_0", false, false)]
    [InlineData(128, "f16", true, true)]
    [InlineData(256, "q8_0", true, true)]
    [InlineData(512, "q8_0", true, true)]
    [InlineData(512, "f16", true, true)]
    public async Task CausalPromptAttentionTakesTheFragmentFlashKernel(int headSize, string cacheType, bool simdgroupMatrix, bool tensorOps)
    {
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix, tensorOps), (device, artifacts, _) =>
        {
            var tg = new TG("metal-cached-attention");
            var q = tg.InF("q", TG.T, 8, headSize);
            var k = tg.InF("k", TG.T, 4, headSize);
            var v = tg.InF("v", TG.T, 4, headSize);
            var kc = tg.State("kc", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), 4, headSize);
            var vc = tg.State("vc", DataType.Get(cacheType), StateKind.ValueCache, Dim.Sym("ctx"), 4, headSize);
            tg.B.CacheWrite(kc, k);
            tg.B.CacheWrite(vc, v);
            tg.B.RuntimeScalar("n_past");
            tg.B.Output("o", tg.B.Emit1("CachedAttention", [q, kc, vc], Attributes.From(("scale", 1f / MathF.Sqrt(headSize)), ("offset", "n_past"), ("window", 1024))));
            using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 512, ContextLength = 4096, CacheFor = artifacts.For },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        // MSL only: where the Metal toolchain is installed the set also holds each kernel's metallib, whose symbol table names fm_kv16 (#1254).
        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        var flash = sources.Where(source => source.Contains("thread_elements", StringComparison.Ordinal)).ToList();
        var tensor = sources.Where(source => source.Contains("sl_fmt_pv(", StringComparison.Ordinal)).ToList();
        Assert.Equal(simdgroupMatrix && !tensorOps, flash.Count > 0);
        Assert.All(flash, source => Assert.Contains("simdgroup_multiply_accumulate", source));
        Assert.Equal(tensorOps, tensor.Count > 0);
        if (!tensorOps)
        {
            return;
        }

        // The prelude defines every helper once, so a helper is called where its name occurs more often (#910). An f16 cache: one kernel whose
        // products read K / V from the cache. Quantized: a staged kernel (the staged score product up to head size 256, above it the f16 query
        // copy) for steps of several runs, and for single runs a conversion pass (fm_kv16) plus a kernel reading its f16 copy.
        static bool Calls(string source, string helper) => source.Split(helper + "(").Length > 2;
        bool f16 = cacheType == "f16";
        var direct = tensor.Where(source => Calls(source, "sl_fmt_pv_vd")).ToList();
        var staged = tensor.Where(source => Calls(source, "sl_fmt_pv")).ToList();
        Assert.Single(direct);
        Assert.Equal(f16 ? 0 : 1, staged.Count);
        Assert.Equal(f16 ? 0 : 1, sources.Count(source => source.Contains("fm_kv16", StringComparison.Ordinal)));
        // The kernel reading K / V from device memory splits its score product's reduction over the SIMD-groups (#1217, FMT_QKS).
        Assert.All(direct, source => Assert.Equal(headSize <= 256, Calls(source, "sl_fmt_qk_split_tq")));
        Assert.All(direct, source => Assert.Equal(headSize > 256, Calls(source, "sl_fmt_qk_split")));
        Assert.All(direct, source => Assert.False(Calls(source, "sl_fmt_qk_kd") || Calls(source, "sl_fmt_qk_dd")));
        Assert.All(staged, source => Assert.Equal(headSize <= 256, Calls(source, "sl_fmt_qk")));
        Assert.All(staged, source => Assert.Equal(headSize > 256, Calls(source, "sl_fmt_qk_devh")));
        // #2277: the softmax moves a row's reference only when one any-lane test finds a score past its headroom, and 32 staged queries
        // take 64-key tiles where the sliced scores fit beside them (head sizes up to 128; 32 keys at 256, 64 with device queries at 512).
        Assert.All(tensor, source => Assert.Contains("simd_any(", source));
        Assert.All(direct, source => Assert.Contains($"threadgroup array<array<half, int({(headSize == 256 ? 32 : 64)})>, int(32)> fmP", source));
    }

    /// <summary>
    /// Causal prompt rows at head sizes up to 128 with tensor operations (#2425): beside the threadgroup form (shorter steps, steps of several
    /// runs) <c>fm</c> has its register form (attention.slang <c>FMT_REG</c>: every SIMD-group alone on 16 rows, <c>matmul2d</c> per SIMD-group
    /// on cooperative input tensors, no threadgroup memory), over an f16 cache itself or the f16 copy of a quantized one. Wider heads and
    /// sliding windows have none.
    /// </summary>
    [Theory]
    [InlineData(128, "f16", 0, true)]
    [InlineData(64, "f16", 0, true)]
    [InlineData(128, "q8_0", 0, true)]
    [InlineData(256, "f16", 0, false)]
    [InlineData(128, "f16", 1024, false)]
    public async Task CausalPromptAttentionHasARegisterFormUpToHeadSize128(int headSize, string cacheType, int window, bool expected)
    {
        Assert.SkipUnless(Sharplight.Shaders.DiagnosticSwitches.AttentionFrag8FlashRegisters && Sharplight.Shaders.DiagnosticSwitches.AttentionFrag8FlashTensorOps
            && Sharplight.Shaders.DiagnosticSwitches.AttentionFrag8FlashTensorDeviceKv && Sharplight.Shaders.DiagnosticSwitches.AttentionFrag8FlashTensorConvertKv
            && Sharplight.Shaders.DiagnosticSwitches.AttentionFrag8FlashTensorConfig is null, "attention toggles change the kernel choice");
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true, tensorOps: true), (device, artifacts, _) =>
        {
            var tg = new TG("metal-register-attention");
            var q = tg.InF("q", TG.T, 8, headSize);
            var k = tg.InF("k", TG.T, 4, headSize);
            var v = tg.InF("v", TG.T, 4, headSize);
            var kc = tg.State("kc", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), 4, headSize);
            var vc = tg.State("vc", DataType.Get(cacheType), StateKind.ValueCache, Dim.Sym("ctx"), 4, headSize);
            tg.B.CacheWrite(kc, k);
            tg.B.CacheWrite(vc, v);
            tg.B.RuntimeScalar("n_past");
            var attributes = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(headSize)), ("offset", "n_past") };
            if (window > 0)
            {
                attributes.Add(("window", window));
            }

            tg.B.Output("o", tg.B.Emit1("CachedAttention", [q, kc, vc], Attributes.From([.. attributes])));
            using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 512, ContextLength = 4096, CacheFor = artifacts.For },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        // The prelude defines the helper once: the kernel that calls it names it twice.
        var register = sources.Where(source => source.Split("sl_fmr_run(").Length > 2).ToList();
        Assert.Equal(expected ? 1 : 0, register.Count);
        // The threadgroup form stays for the other steps.
        Assert.Contains(sources, source => source.Contains("sl_fmt_pv(", StringComparison.Ordinal));
        Assert.All(register, source =>
        {
            Assert.Contains("execution_simdgroup>", source);
            Assert.DoesNotContain("threadgroup array", source);
        });
    }

    /// <summary>
    /// Cached attention with a lookahead input (#1258, the multimodal decode graph of Gemma 3 / 4, which a loaded projector serves every request
    /// with): passes without rows that look ahead (text prompts) take the same kernels as the attention without the input, <c>fm</c> included.
    /// Before, the plain passes kept the lookahead in their plan, which ruled out <c>fm</c>: every text prompt ran the per-(head, query) kernel
    /// in the sliding-window layers (Gemma 4 12B on the M6: 3.0 → 5.2 s per 1,422-row prompt step).
    /// </summary>
    [Theory]
    [InlineData(256, "q8_0", false)]
    [InlineData(256, "f16", true)]
    [InlineData(512, "q8_0", true)]
    public async Task LookaheadAttentionKeepsThePlainFlashKernelsForTextPasses(int headSize, string cacheType, bool tensorOps)
    {
        var plain = await FlashSources(lookahead: false);
        var look = await FlashSources(lookahead: true);
        Assert.NotEmpty(plain);
        Assert.Subset(look, plain);

        async Task<HashSet<string>> FlashSources(bool lookahead)
        {
            var provider = new MetalProvider();
            var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true, tensorOps), (device, artifacts, _) =>
            {
                var tg = new TG("metal-lookahead-attention");
                var q = tg.InF("q", TG.T, 8, headSize);
                var k = tg.InF("k", TG.T, 4, headSize);
                var v = tg.InF("v", TG.T, 4, headSize);
                var kc = tg.State("kc", DataType.Get(cacheType), StateKind.KeyCache, Dim.Sym("ctx"), 4, headSize);
                var vc = tg.State("vc", DataType.Get(cacheType), StateKind.ValueCache, Dim.Sym("ctx"), 4, headSize);
                tg.B.CacheWrite(kc, k);
                tg.B.CacheWrite(vc, v);
                tg.B.RuntimeScalar("n_past");
                var attrs = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(headSize)), ("offset", "n_past"), ("window", 1024) };
                Value[] inputs = [q, kc, vc];
                if (lookahead)
                {
                    attrs.Add(("lookahead", true));
                    inputs = [q, kc, vc, tg.B.Input("look", InputRole.AttentionLookahead, DataType.I32, new Shape(Dim.Sym(WellKnown.LookaheadSymbol)))];
                }

                tg.B.Output("o", tg.B.Emit1("CachedAttention", inputs, Attributes.From([.. attrs])));
                using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Compile = new CompileOptions { MaxTokens = 512, ContextLength = 4096, CacheFor = artifacts.For },
                    DeviceReserveBytes = 0,
                });
            }), TestContext.Current.CancellationToken);

            return portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal))
                .Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span))
                .Where(source => source.Contains("thread_elements", StringComparison.Ordinal) || source.Contains("sl_fmt_pv(", StringComparison.Ordinal))
                .ToHashSet(StringComparer.Ordinal);
        }
    }

    /// <summary>
    /// K-quant matmuls on Metal (#816): single rows take the f32 matvec like Q8_0's (exact single-row activations), so row-invariant
    /// (speculative verification) rows of 4-8-row steps leave the integer-dot matvec, which Apple's compiler makes 10-30x slower from 4
    /// columns. Plain compiles keep 2-row steps on it (one <c>mmvq</c> bucket); <c>ExactSingleRowActivations = false</c> brings back
    /// single rows on it and with them every row-invariant bucket (1, 2, 4 and 8 columns). Since #794 a row-invariant compile also holds
    /// the plain form for steps that are no speculative verification (prompt chunks, plain decode rows; <c>RowInvariantSteps</c>), so it
    /// carries the plain compile's <c>mmvq</c> kernels too; the count is of the ones only the row-invariant form adds (with
    /// <c>ExactSingleRowActivations = false</c> one of its four buckets is a kernel the plain form has as well).
    /// </summary>
    [Theory]
    [InlineData("q4_k", 0, null, 1)]
    [InlineData("q6_k", 0, null, 1)]
    [InlineData("q4_k", 4, null, 0)]
    [InlineData("q4_k", 8, null, 0)]
    [InlineData("q6_k", 8, null, 0)]
    [InlineData("q4_k", 8, false, 3)]
    public async Task RowInvariantKQuantRowsLeaveTheIntDotMatvec(string format, int invariantRows, bool? exactSingleRows, int intDotKernels)
    {
        var compiled = await IntDotSources(invariantRows);
        var plain = invariantRows == 0 ? compiled : await IntDotSources(0);
        // The plain form's kernels are all there (#794), the row-invariant form adds intDotKernels.
        Assert.Subset(compiled, plain);
        Assert.Equal(intDotKernels, invariantRows == 0 ? compiled.Count : compiled.Except(plain).Count());

        async Task<HashSet<string>> IntDotSources(int rows)
        {
            var provider = new MetalProvider();
            var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true), (device, artifacts, _) =>
            {
                var tg = new TG();
                var x = tg.InF("x", TG.T, 4096);
                tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(format), 0.1f, 4096, 4096)));
                using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Compile = new CompileOptions
                    {
                        MaxTokens = 8, ContextLength = 16, CacheFor = artifacts.For, RowInvariantRows = rows, ExactSingleRowActivations = exactSingleRows,
                    },
                    DeviceReserveBytes = 0,
                });
            }), TestContext.Current.CancellationToken);

            return [.. portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal))
                .Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span))
                .Where(source => System.Text.RegularExpressions.Regex.IsMatch(source, @"\bmmvq\("))];
        }
    }

    /// <summary>
    /// Metal decode steps of 3-8 rows run the few-row MMA kernel <c>matvec_mma</c> (#825; f32 8x8 simdgroup matrices) for single matmuls and
    /// gate / up pairs, but only where the device has simdgroup matrices and K is a multiple of 64; otherwise they keep the f32 matvec. Kernels
    /// are counted per compiled source: a pair whose fused launches serve every row count of the compile (here up to 8 rows) compiles its dual
    /// form only — since #2487 the lowering leaves out the members' own products, which never ran there (#2548; before, their single form
    /// was compiled too and never launched).
    /// </summary>
    [Theory]
    [InlineData("q4_k", 4096, false, true, 1)]
    [InlineData("q4_k", 4096, true, true, 1)]
    [InlineData("q4_0", 3840, false, true, 1)]
    [InlineData("f16", 4128, false, true, 0)]
    [InlineData("q4_k", 4096, false, false, 0)]
    public async Task FewRowStepsRunTheMmaKernel(string format, int k, bool dual, bool simdgroupMatrix, int mmaKernels)
    {
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix), (device, artifacts, _) =>
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, k);
            var y = tg.B.MatMul(x, tg.RandW("w", DataType.Get(format), 0.1f, 2048, k));
            if (dual)
            {
                y = tg.B.Mul(tg.B.Silu(y), tg.B.MatMul(x, tg.RandW("w2", DataType.Get(format), 0.1f, 2048, k)));
            }

            tg.B.Output("y", y);
            using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 8, ContextLength = 16, CacheFor = artifacts.For },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span));
        Assert.Equal(mmaKernels, sources.Count(source => System.Text.RegularExpressions.Regex.IsMatch(source, @"\bmatvec_mma\(")));
    }

    /// <summary>
    /// Metal steps of 9-16 rows run the two-tile form of the few-row MMA kernel (#907, <c>MM_RT</c> 2) as their own launch: a compile for up to
    /// 16 rows has one more <c>matvec_mma</c> source per matrix form than one for up to 8 (single matrices 1 → 2, pairs' dual form 1 → 2), none
    /// where the device has no simdgroup matrices. A pair compiles its members' own one- and two-tile forms only where rows above the fused
    /// launches' 16 exist (32 rows: 4 sources; up to 16 rows the separate products are not lowered since #2487, #2548).
    /// </summary>
    [Theory]
    [InlineData(false, true, 8, 1)]
    [InlineData(false, true, 16, 2)]
    [InlineData(true, true, 8, 1)]
    [InlineData(true, true, 16, 2)]
    [InlineData(true, true, 32, 4)]
    [InlineData(false, false, 16, 0)]
    public async Task NineToSixteenRowStepsRunTheTwoTileMmaKernel(bool dual, bool simdgroupMatrix, int maxTokens, int mmaKernels)
    {
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix), (device, artifacts, _) =>
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, 4096);
            var y = tg.B.MatMul(x, tg.RandW("w", DataType.Q4_K, 0.1f, 2048, 4096));
            if (dual)
            {
                y = tg.B.Mul(tg.B.Silu(y), tg.B.MatMul(x, tg.RandW("w2", DataType.Q4_K, 0.1f, 2048, 4096)));
            }

            tg.B.Output("y", y);
            using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = maxTokens, ContextLength = 32, CacheFor = artifacts.For },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span));
        Assert.Equal(mmaKernels, sources.Count(source => System.Text.RegularExpressions.Regex.IsMatch(source, @"\bmatvec_mma\(")));
    }

    /// <summary>
    /// Plain Metal steps of 3 rows of Q4_0 weights run the f32 split-K single-row kernel with 4 columns (#904, the row-invariant buckets'
    /// kernel; <c>GraphLowerer.MetalPlainMatvecRows</c>; 4 rows take the few-row MMA kernel since #949) ahead of the few-row MMA kernel: one more <c>matvec_sk</c> source than the K-quants,
    /// which keep 3-8 rows on the MMA kernel, and none for 2 columns (2-row steps stay on the int-dot matvec).
    /// </summary>
    [Theory]
    [InlineData("q4_0", 3840, 3)]
    [InlineData("q4_k", 3840, 2)]
    public async Task FewRowQ4_0StepsRunTheSingleRowLayout(string format, int k, int splitKKernels)
    {
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true), (device, artifacts, _) =>
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, k);
            tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Get(format), 0.1f, 2048, k)));
            using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 8, ContextLength = 16, CacheFor = artifacts.For },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        Assert.Equal(splitKKernels, sources.Count(source => System.Text.RegularExpressions.Regex.IsMatch(source, @"\bmatvec_sk\(")));
        Assert.Equal(1, sources.Count(source => System.Text.RegularExpressions.Regex.IsMatch(source, @"\bmatvec_mma\(")));
    }

    /// <summary>
    /// The single-row matvec layout is chosen per Apple GPU family (#1051, #1104, <see cref="MetalMatvecTuning"/>): family 10 (M5 / M6, measured
    /// on the M6) takes Q4_0 half-block steps, NVFP4 sub-block steps (#1311), IQ2 / IQ3 sub-block steps (#1298) and 8 SIMD-groups per row from K = 2048, family 7 (M1, measured
    /// on an M1 Pro) llama.cpp's rows-per-SIMD-group <c>matvec_nr</c> for every format, families 8-9 keep the layout of before until measured. So the known profiles'
    /// single-row matvec kernels of a Q4_0 [3840 → 2048] matmul differ between apple7, apple9 and apple10, and only apple7 compiles
    /// <c>matvec_nr</c>, in plain and row-invariant compiles alike.
    /// </summary>
    [Fact]
    public async Task SingleRowMatvecLayoutFollowsTheGpuFamily()
    {
        Assert.Equal(MatvecTuning.Default, MetalMatvecTuning.FamilyDefault(8));
        Assert.Equal(MatvecTuning.Default, MetalMatvecTuning.FamilyDefault(9));
        var m1 = MetalMatvecTuning.FamilyDefault(7);
        Assert.True(m1.RowsPerSubgroupFor(DataType.Q4_0));
        Assert.True(m1.RowsPerSubgroupFor(DataType.Q6_K));
        Assert.Equal(4, m1.RowsPerSubgroup);
        Assert.Equal(2, m1.RowsPerSubgroupSubgroups);
        Assert.Equal(0, m1.Q4HalfSteps);
        Assert.False(m1.Fp4SubBlockSteps);
        Assert.False(m1.GridSubBlockSteps);
        Assert.Equal(0, m1.GroupRunSteps);
        Assert.Equal(0, m1.KQuantRunSteps);
        Assert.Equal(0, m1.GroupByteSteps);
        Assert.Null(m1.SplitKSubgroups);
        var m6 = MetalMatvecTuning.FamilyDefault(10);
        Assert.Equal(2, m6.Q4HalfSteps);
        Assert.True(m6.Fp4SubBlockSteps);
        Assert.True(m6.GridSubBlockSteps);
        Assert.Equal(3, m6.GroupRunSteps);
        Assert.Equal(3, m6.KQuantRunSteps);
        Assert.Equal(2, m6.GroupByteSteps);
        Assert.Equal(8, m6.SplitKSubgroups);
        Assert.Equal(2048, m6.SplitKSubgroupsMinK);
        Assert.Empty(m6.RowsPerSubgroupFormats);

        var provider = new MetalProvider();
        async Task<string> SingleRowKernel(string family, int rowInvariantRows = 0)
        {
            var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(provider.CreateKnownProfile(family), (device, artifacts, _) =>
            {
                var tg = new TG();
                var x = tg.InF("x", TG.T, 3840);
                tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", DataType.Q4_0, 0.1f, 2048, 3840)));
                using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Compile = new CompileOptions { MaxTokens = Math.Max(1, rowInvariantRows), ContextLength = 16, CacheFor = artifacts.For, RowInvariantRows = rowInvariantRows },
                    DeviceReserveBytes = 0,
                });
            }), TestContext.Current.CancellationToken);
            var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal))
                .Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span))
                .Where(source => System.Text.RegularExpressions.Regex.IsMatch(source, @"\bmatvec_(sk|nr)\(")).Order(StringComparer.Ordinal).ToList();
            Assert.NotEmpty(sources);
            return string.Join("\n----\n", sources);
        }

        static bool RowsPerSimdgroup(string sources) => System.Text.RegularExpressions.Regex.IsMatch(sources, @"\bmatvec_nr\(");
        string apple7 = await SingleRowKernel("apple7");
        string apple9 = await SingleRowKernel("apple9");
        string apple10 = await SingleRowKernel("apple10");
        Assert.True(RowsPerSimdgroup(apple7));
        Assert.False(RowsPerSimdgroup(apple9));
        Assert.False(RowsPerSimdgroup(apple10));
        Assert.NotEqual(apple9, apple10);
        Assert.True(RowsPerSimdgroup(await SingleRowKernel("apple7", rowInvariantRows: 4)));
        Assert.False(RowsPerSimdgroup(await SingleRowKernel("apple9", rowInvariantRows: 4)));
    }

    /// <summary>
    /// Long rows on Metal (#569): <c>topk_rows_sg</c> keeps its threadgroups at 256 threads, below the pipeline limits the M1 reported for its
    /// 1024-thread form (576, 448 at k = 513); k beyond that takes the portable <c>topk_rows</c>.
    /// </summary>
    [Theory]
    [InlineData(24000, 300)]
    [InlineData(30000, 513)]
    [InlineData(24000, 100)]
    [InlineData(8400, 200)]
    public async Task LongRowTopKStaysWithin256Threads(int n, int k)
    {
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true), (device, artifacts, _) =>
        {
            var tg = new TG();
            var x = tg.InF("x", TG.T, n);
            var outs = tg.B.Emit("TopK", [x], Attributes.From(("k", (long)k), ("axis", -1L), ("largest", true)));
            tg.B.Output("v", outs[0]);
            tg.B.Output("i", outs[1]);
            using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 4, ContextLength = 16, CacheFor = artifacts.For },
                DeviceReserveBytes = 0,
            });
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        var topk = Assert.Single(sources, source => source.Contains("topk_rows", StringComparison.Ordinal));
        Assert.Equal(k <= 256, topk.Contains("topk_rows_sg", StringComparison.Ordinal));
        var threads = topk[SlangCompiler.MetalThreadsHeader.Length..topk.IndexOf('\n')].Split(' ').Select(int.Parse).Aggregate(1, (a, b) => a * b);
        Assert.True(threads <= 256, $"{threads} threads");
    }

    /// <summary>The product input statistics kernel (<c>input_stats.slang</c>, #569: Metal collects them too) compiles to MSL.</summary>
    [Theory]
    [InlineData(0)]
    [InlineData(8)]
    public void InputStatisticsKernelCompilesToMsl(int experts)
    {
        var compiler = new SlangCompiler();
        var macros = new Dictionary<string, string>
        {
            ["K"] = "256", ["X_STRIDE"] = "256", ["MIN_ROWS"] = "16", ["EXPERTS"] = $"{experts}", ["SLOTS"] = "2", ["X_PER_SLOT"] = "1", ["IDS_STRIDE"] = "2",
        };
        var kernel = compiler.CompileLibrary("input_stats.slang", "input_stats", ShaderTarget.Metal, macros, null, TestContext.Current.CancellationToken);

        var source = MetalKernelSource.Parse(kernel);

        Assert.Equal(64u, source.Threads);
        Assert.Contains("[[kernel]]", source.Source);
    }

    [Fact]
    public async Task SimdgroupMatrixGemmsReadRowRangedHalfCopies()
    {
        // gemm_sg and the 8x8 grouped expert GEMM read row-ranged f16 copies of their activations (to_f16_ranged, the ranged
        // moe_gather_x16), so rows beyond f16's range stay finite (#312); their row scales are undone after (f16_range_unscale,
        // splitk_reduce with X_RS) or in the expert GEMM's store.
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(simdgroupMatrix: true), (device, artifacts, _) =>
        {
            foreach (var graph in new[] { BuildBlock(), BuildExperts() })
            {
                using var model = CompiledModel.Compile(graph, new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Compile = new CompileOptions { MaxTokens = 640, ContextLength = 1024, CacheFor = artifacts.For },
                    DeviceReserveBytes = 0,
                });
            }
        }), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)).Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        Assert.Contains(sources, source => source.Contains("to_f16_ranged", StringComparison.Ordinal));
        Assert.Contains(sources, source => source.Contains("f16_range_unscale", StringComparison.Ordinal));
        Assert.Contains(sources, source => source.Contains("gemm_sg", StringComparison.Ordinal) && source.Contains("simdgroup_multiply_accumulate", StringComparison.Ordinal));
        Assert.Contains(sources, source => source.Contains("moe_gather_x16", StringComparison.Ordinal));
        // Two item tiles of the 8x8 form (32 x 128 and 64 x 64, #892), both with contiguous 8x8 fragments (rows of 8 halves).
        var experts = sources.Where(source => source.Contains("moe_gemm_cm", StringComparison.Ordinal)).ToList();
        Assert.Equal(2, experts.Count);
        Assert.All(experts, source => Assert.Contains("gRowInverse", source));
    }

    [Fact]
    public void ProviderIsUnavailableOffMacOS()
    {
        Assert.SkipWhen(OperatingSystem.IsMacOS(), "Runs off macOS.");
        var provider = new MetalProvider();
        Assert.False(provider.CheckAvailability().IsAvailable);
        Assert.Empty(provider.GetDevices());
    }

    [Fact]
    public void MetallibsComeFromTheStoredSetsOrTheCompilerNextToTheirMsl()
    {
        Assert.SkipWhen(DiagnosticSwitches.FastMath, "Metallibs are not used with fast math.");
        var descriptor = new Dictionary<string, string>
        {
            [ArtifactDescriptorKeys.Provider] = "metal",
            [ArtifactDescriptorKeys.Tier] = ArtifactTiers.Code,
            [ArtifactDescriptorKeys.Kind] = MetalCodeGenerator.CodeKind,
            [ArtifactDescriptorKeys.Target] = "metal",
        };
        var msl = new Dictionary<string, ReadOnlyMemory<byte>>
        {
            ["kernel/a"] = "A"u8.ToArray(),
            ["kernel/b"] = "B"u8.ToArray(),
            ["kernel/c"] = "C"u8.ToArray(),
        };
        var portable = new PortableCodeSet("metal", descriptor, msl, reusedEntries: 1);
        var stored = new Dictionary<string, ReadOnlyMemory<byte>> { ["metallib/a"] = new byte[] { 1 } };
        var compiled = new List<string>();
        var log = new List<string>();
        byte[]? Compile(string source, out string? error, CancellationToken cancellationToken)
        {
            lock (compiled)
            {
                compiled.Add(source);
            }

            error = source == "C" ? "rejected" : null;
            return source == "C" ? null : [2];
        }

        var withLibraries = MetalLibraries.AddTo(portable, key => stored.TryGetValue(key, out var data) ? data : (ReadOnlyMemory<byte>?)null, Compile, log.Add, TestContext.Current.CancellationToken);

        Assert.Equal(["kernel/a", "kernel/b", "kernel/c", "metallib/a", "metallib/b"], withLibraries.Entries.Keys.Order(StringComparer.Ordinal));
        Assert.Equal([1], withLibraries.Entries["metallib/a"].ToArray());
        Assert.Equal([2], withLibraries.Entries["metallib/b"].ToArray());
        Assert.Equal(["B", "C"], compiled.Order(StringComparer.Ordinal));
        Assert.Equal(2, withLibraries.ReusedEntries);
        Assert.Contains(log, line => line.Contains("kernel/c", StringComparison.Ordinal) && line.Contains("rejected", StringComparison.Ordinal));
        Assert.Equal(withLibraries.Id, portable.Id);

        // Without a toolchain only the stored metallibs join the set.
        var storedOnly = MetalLibraries.AddTo(portable, key => stored.TryGetValue(key, out var data) ? data : (ReadOnlyMemory<byte>?)null, null, null, TestContext.Current.CancellationToken);
        Assert.Equal(["kernel/a", "kernel/b", "kernel/c", "metallib/a"], storedOnly.Entries.Keys.Order(StringComparer.Ordinal));

        // The device stage looks metallibs up per kernel: none for a kernel without one (#669: an empty one was passed to Metal).
        Assert.Null(MetalLibraries.Find(storedOnly, "kernel/b"));
        Assert.Null(MetalLibraries.Find(portable, "kernel/a"));
        Assert.Equal([1], MetalLibraries.Find(storedOnly, "kernel/a")?.ToArray());
    }

    /// <summary>
    /// An older Xcode's compiler (the GitHub macos-15 runner's, #1385) does not know <c>-std=metal4.0</c>: that error is told apart from a
    /// kernel's own, so the toolchain stops trying the tensor-operations kernels after the first.
    /// </summary>
    [Fact]
    public void AnUnknownLanguageVersionIsToldApartFromKernelErrors()
    {
        const string Unknown = "error: invalid value 'metal4.0' in '-std=metal4.0'\nnote: use 'ios-metal1.0' for 'Metal 1.0 (iOS)' standard";
        Assert.True(MetalToolchain.RejectsLanguageVersion(Unknown, "-std=metal4.0"));
        Assert.False(MetalToolchain.RejectsLanguageVersion(Unknown, "-std=metal3.2"));
        Assert.False(MetalToolchain.RejectsLanguageVersion("program_source:3:5: error: use of undeclared identifier 'x'", "-std=metal4.0"));
    }

    /// <summary>
    /// MSL 3.2's cross-threadgroup accesses (#934's <c>SL_METAL_COHERENT</c>: <c>coherent(device)</c> pointers, device-scope fences) are
    /// rejected at the macOS 13 deployment target's default language version, so such kernels compile with <c>-std=metal3.2</c> at macOS 15
    /// (#1233), tensor-operations kernels at 4.0 / macOS 26, every other kernel at <see cref="MetalToolchain.DeploymentTarget"/>.
    /// </summary>
    [Fact]
    public void CoherentDeviceKernelsCompileAtMetal32()
    {
        Assert.True(MetalToolchain.UsesCoherentDevice(CoherentKernel));
        Assert.True(MetalToolchain.UsesCoherentDevice("atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);"));
        Assert.False(MetalToolchain.UsesCoherentDevice("kernel void k(device float* p [[buffer(0)]]) { p[0] = 1; }"));
        Assert.Equal(["-c", "-fno-fast-math", "-std=metal3.2", "-mmacosx-version-min=15.0", "-w"], MetalToolchain.CompilerArguments(CoherentKernel));
        Assert.Equal(["-c", "-fno-fast-math", $"-mmacosx-version-min={MetalToolchain.DeploymentTarget}", "-w"], MetalToolchain.CompilerArguments("kernel void k() {}"));
        Assert.Contains("-std=metal4.0", MetalToolchain.CompilerArguments("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n" + CoherentKernel));

        var toolchain = MetalToolchain.Default;
        Assert.SkipWhen(toolchain is null, $"No Metal toolchain: {MetalToolchain.MissingReason}");
        byte[]? library = toolchain.Compile(CoherentKernel, out string? error, TestContext.Current.CancellationToken);
        Assert.True(library is { Length: > 0 }, error);
    }

    /// <summary>
    /// On a profile with coherent device memory (macOS 15+, #934) the batched decode attention merges its key ranges in the kernel
    /// (<c>DEC_FUSED_COMBINE</c>); where the Metal toolchain is installed, that kernel gets a metallib like every other (#1233).
    /// </summary>
    [Fact]
    public async Task FusedDecodeCombineGetsAMetallib()
    {
        var profile = Profile(true, coherentDeviceMemory: true);

        var portable = await new MetalProvider().CompilePortableAsync(new PortableCompilationRequest(profile, CachedAttentionWorkload), TestContext.Current.CancellationToken);

        var coherent = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal)
            && MetalToolchain.UsesCoherentDevice(System.Text.Encoding.UTF8.GetString(e.Value.Span))).Select(e => e.Key).ToList();
        Assert.NotEmpty(coherent);
        Assert.SkipWhen(MetalToolchain.Default is null, $"No Metal toolchain: {MetalToolchain.MissingReason}");
        Assert.All(coherent, key => Assert.True(portable.Entries.ContainsKey(MetalLibraries.KeyPrefix + key[SlangCompiler.KernelKeyPrefix.Length..]), key));
    }

    // Batched decode over a KV cache with Qwen3-0.6B's attention shape (16 query heads on 8 KV heads of 128), the split-K decode kernel's case.
    private static void CachedAttentionWorkload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        const int D = 128, Hq = 16, Hkv = 8;
        var tg = new TG("metal-cached-attention");
        var qi = tg.InF("q", TG.T, Hq, D);
        var ki = tg.InF("k", TG.T, Hkv, D);
        var vi = tg.InF("v", TG.T, Hkv, D);
        var kc = tg.State("kc", DataType.F16, StateKind.KeyCache, Dim.Sym("ctx"), Hkv, D);
        var vc = tg.State("vc", DataType.F16, StateKind.ValueCache, Dim.Sym("ctx"), Hkv, D);
        tg.B.CacheWrite(kc, ki);
        tg.B.CacheWrite(vc, vi);
        tg.B.Output("o", tg.B.CachedAttention(qi, kc, vc, 1f / MathF.Sqrt(D)));
        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 16, ContextLength = 4096, CacheFor = artifacts.For },
            DeviceReserveBytes = 0,
        });
    }

    // The accesses common.slang's xwg_load_metal / xwg_store_metal / xwg_fence_metal emit (#934).
    private const string CoherentKernel = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void xwg(device float* p [[buffer(0)]], uint i [[thread_position_in_grid]])
        {
            float v = (*((coherent(device) device float*)(p + i)));
            (*((coherent(device) device float*)(p + i + 1)) = (v + 1));
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        """;

    [Fact]
    public async Task CompletingALoadsRecordingGivesThePortableStagesCode()
    {
        // sharplight --save (#670): the MSL a load recorded, completed through the provider-neutral hook, holds what the portable stage
        // stores (metallibs where the Metal toolchain is installed, the MSL alone elsewhere).
        var provider = new MetalProvider();
        var expected = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(true), Workload), TestContext.Current.CancellationToken);
        using var device = new MetalProfileDevice(Profile(true), new DeviceOptions());
        var artifacts = new CompilationArtifacts();
        Workload(device, artifacts, TestContext.Current.CancellationToken);
        int recorded = artifacts.PortableCodeFor(device).Entries.Count;

        int added = await artifacts.CompletePortableCodeAsync([provider], TestContext.Current.CancellationToken);

        var completed = artifacts.PortableCodeFor(device);
        Assert.Equal(recorded + added, completed.Entries.Count);
        Assert.Equal(expected.Entries.Keys.Order(StringComparer.Ordinal), completed.Entries.Keys.Order(StringComparer.Ordinal));
        Assert.Equal(expected.Id, completed.Id);
        Assert.Equal(MetalToolchain.Default is null ? 0 : added, completed.Entries.Keys.Count(key => key.StartsWith(MetalLibraries.KeyPrefix, StringComparison.Ordinal)));
    }

    [Fact]
    public void CodeTierHoldsTheMetallibs()
    {
        using var device = new MetalProfileDevice(Profile(false), new DeviceOptions());
        var code = Assert.Single(device.ArtifactTargets, t => t.Tier == ArtifactTiers.Code);
        Assert.True(code.Claims(SlangCompiler.KernelKeyPrefix + "abc"));
        Assert.True(code.Claims(MetalLibraries.KeyOf("abc")));
    }

    [Fact]
    public void ArchiveIsKeyedByGpuArchitectureAndOsBuild()
    {
        var info = new DeviceInfo { Provider = "metal", Index = 0, Name = "Apple M1 Pro", Kind = DeviceKind.IntegratedGpu, Driver = "15.3.1 (24D70)" };
        var target = MetalDevice.ArchiveTargetOf(info, "applegpu_g13s");
        Assert.Equal("applegpu_g13s", target.Descriptor[ArtifactDescriptorKeys.Device]);
        Assert.Equal("15.3.1 (24D70)", target.Descriptor[ArtifactDescriptorKeys.Driver]);

        // Another Mac with the same chip and OS build (the display name is informational).
        var sameChip = new Dictionary<string, string>(target.Descriptor) { [ArtifactDescriptorKeys.DeviceName] = "Apple M1 Pro (other machine)" };
        Assert.True(target.Matches(sameChip));
        // Another architecture of the same GPU family (M1 Max), another OS build (a Rapid Security Response), another kernel ABI.
        Assert.False(target.Matches(new Dictionary<string, string>(target.Descriptor) { [ArtifactDescriptorKeys.Device] = "applegpu_g13c" }));
        Assert.False(target.Matches(new Dictionary<string, string>(target.Descriptor) { [ArtifactDescriptorKeys.Driver] = "15.3.1 (24D70a)" }));
        Assert.False(target.Matches(new Dictionary<string, string>(target.Descriptor) { [ArtifactDescriptorKeys.KernelAbi] = "0" }));

        // Before macOS 14 there is no architecture name: the GPU name stands in for it.
        Assert.Equal("Apple M1 Pro", MetalDevice.ArchiveTargetOf(info, null).Descriptor[ArtifactDescriptorKeys.Device]);
    }

    [Fact]
    public void ProviderListsAMetal3DeviceOnMacOS()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        var availability = provider.CheckAvailability();
        Assert.True(availability.IsAvailable, availability.Reason);
        var info = Assert.Single(provider.GetDevices().Take(1));
        Assert.Equal("metal", info.Provider);
        Assert.Contains(DeviceFeatures.Float16, info.Features);
        Assert.Contains(DeviceFeatures.SubgroupOps, info.Features);
        using var device = provider.OpenDevice(info);
        Assert.True(device.GetMemoryInfo().Total > 0);
    }

    [Fact]
    public void DeviceKeepsItsBuffersInAResidencySetOnMacOS15()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOSVersionAtLeast(15), "Needs macOS 15 (MTLResidencySet).");
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_MTL_RESIDENCY_SET") == "0", "Residency sets are off.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        using var device = (MetalDevice)provider.OpenDevice(provider.GetDevices()[0]);
        // GitHub's macOS runners are VMs whose "Apple Paravirtual device" may refuse residency sets; the device then keeps
        // useResources, which the rest of the suite covers. On real Apple GPUs a missing set is a failure.
        Assert.SkipWhen(device.Residency is null && device.Info.Name.Contains("Paravirtual", StringComparison.OrdinalIgnoreCase),
            $"{device.Info.Name} has no residency sets: {device.NoResidencySetReason}");
        Assert.True(device.Residency is not null, $"{device.Info.Name}: no residency set ({device.NoResidencySetReason})");
        // Buffers are added on allocation, committed before the next execution and removed before they are released.
        var buffer = device.Allocate(1 << 20, "residency test");
        device.Residency!.CommitPending();
        device.Free(buffer);
    }

    [Fact]
    public void ResidencySetIsKeptResidentWhileASegmentUploadsAndAWhileAfter()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOSVersionAtLeast(15), "Needs macOS 15 (MTLResidencySet).");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        using var device = (MetalDevice)provider.OpenDevice(provider.GetDevices()[0]);
        Assert.SkipWhen(device.Residency is null, $"{device.Info.Name} has no residency set: {device.NoResidencySetReason}");
        var set = device.Residency!;
        var buffer = device.Allocate(1 << 20, "residency test");
        set.CommitPending();
        Assert.False(set.KeepsResident);
        // Two uploads at once (#2283): the timer runs until the last one has ended and its linger has passed.
        set.BeginKeepResident();
        set.BeginKeepResident();
        Assert.True(set.KeepsResident);
        set.EndKeepResident(lingerMs: 0);
        Thread.Sleep(600);
        Assert.True(set.KeepsResident);
        set.EndKeepResident(lingerMs: 1000);
        Thread.Sleep(500);
        Assert.True(set.KeepsResident);
        var stopped = System.Diagnostics.Stopwatch.StartNew();
        while (set.KeepsResident && stopped.ElapsedMilliseconds < 10_000)
        {
            Thread.Sleep(50);
        }

        Assert.False(set.KeepsResident);
        // A buffer removed, and the device disposed, during an upload: the timer stops with the set.
        set.BeginKeepResident();
        device.Free(buffer);
    }

    [Fact]
    public async Task DeviceStageArchiveServesThePipelinesOfLaterLoads()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        PortableCodeSet portable;
        DeviceCodeSet deviceCode;
        using (var device = provider.OpenDevice(info))
        {
            portable = await provider.CompilePortableAsync(new PortableCompilationRequest(device.CreateProfile(), Workload), TestContext.Current.CancellationToken);
            deviceCode = await provider.CompileDeviceSpecificAsync(device, portable, TestContext.Current.CancellationToken);
            // Kernels without a metallib compile their MSL; they are not refused metallibs (#669: an empty one was passed to Metal).
            Assert.Equal(0, ((MetalDevice)device).RejectedMetallibs);
        }

        Assert.False(deviceCode.IsEmpty);
        Assert.Equal(ArtifactTiers.Binary, ArtifactDescriptor.Get(deviceCode.Descriptor, ArtifactDescriptorKeys.Tier));
        Assert.Equal([MetalDevice.BinaryArchiveKey], deviceCode.Entries.Keys);

        using var loaded = (MetalDevice)provider.OpenDevice(info);
        Workload(loaded, new CompilationArtifacts(new MemoryStore([portable.ToArtifactSet(), deviceCode.ToArtifactSet()])), TestContext.Current.CancellationToken);
        Assert.Equal(0, loaded.RejectedDeviceCode);
        Assert.True(loaded.PipelinesFromArchive > 0, $"{loaded.PipelinesFromArchive} of {loaded.PipelinesCreated} pipelines from the archive");
        if (portable.Entries.Keys.Any(key => key.StartsWith(MetalLibraries.KeyPrefix, StringComparison.Ordinal)))
        {
            Assert.Equal(0, loaded.RejectedMetallibs);
            Assert.True(loaded.LibrariesFromMetallibs > 0, $"{loaded.LibrariesFromMetallibs} of {loaded.PipelinesCreated} libraries from metallibs");
        }
    }

    [Fact]
    public void PipelinesCompiledAtLoadAreStoredForTheNextProcess()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        string directory = Path.Combine(Path.GetTempPath(), $"sharplight-archive-{Guid.NewGuid():N}");
        try
        {
            var options = new DeviceOptions { KernelCacheDirectory = directory };
            // A model without a package (GGUF, graph built in code): the first device compiles, its disposal stores the pipelines,
            // one archive per compiled segment (#683).
            int compiled;
            MetalDevice first;
            using (first = (MetalDevice)provider.OpenDevice(info, options))
            {
                Workload(first, new CompilationArtifacts(), TestContext.Current.CancellationToken);
                compiled = first.PipelinesCreated;
                Assert.Equal(0, first.PipelinesFromStoredArchive);
            }

            // A segment whose pipelines all exist already (created for an earlier segment) has nothing to store.
            Assert.InRange(first.PipelinesStored, 1, first.StoredSegmentKeys.Distinct().Count());

            using var second = (MetalDevice)provider.OpenDevice(info, options);
            Workload(second, new CompilationArtifacts(), TestContext.Current.CancellationToken);
            Assert.Equal(0, second.RejectedDeviceCode);
            string counts = $"{second.PipelinesFromStoredArchive} of {second.PipelinesCreated} pipelines from the store ({compiled} compiled by the first device)";
            TestContext.Current.SendDiagnosticMessage(counts);
            Assert.True(second.PipelinesFromStoredArchive == second.PipelinesCreated && second.PipelinesCreated > 0, counts);
            // Everything was found: nothing is written again.
            second.FlushStoredArchive();
            Assert.Equal(0, second.StoredArchiveSaves);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task WrittenArchivesDeleteTheirMetalWorkDirectories()
    {
        // #1072: every archive a pipeline is added to makes Metal create a gpuarchiver-* directory it never deletes (the test hosts of a
        // few agents left ~2600 in 2 h). The archives the store recorder and the device stage write find and delete theirs.
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        Assert.SkipUnless(DiagnosticSwitches.StoreArchive, "The archive store is off (SHARPLIGHT_MTL_ARCHIVE_STORE=0).");
        string? folder = GpuArchiverWorkDirectories.Folder;
        Assert.NotNull(folder);
        var info = provider.GetDevices()[0];
        string directory = Path.Combine(Path.GetTempPath(), $"sharplight-archive-{Guid.NewGuid():N}");
        var present = WorkDirectoryNames(folder);
        try
        {
            MetalDevice device;
            using (device = (MetalDevice)provider.OpenDevice(info, new DeviceOptions { KernelCacheDirectory = directory }))
            {
                Workload(device, new CompilationArtifacts(), TestContext.Current.CancellationToken);
                var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(device.CreateProfile(), Workload), TestContext.Current.CancellationToken);
                await provider.CompileDeviceSpecificAsync(device, portable, TestContext.Current.CancellationToken);
            }

            // The store recorder's entries (one archive each) and the device stage's archive.
            int archives = device.PipelinesStored + 1;

            var log = device.ArchiveWorkDirectories;
            TestContext.Current.SendDiagnosticMessage(
                $"{archives} archives written, {log.Deleted.Count} work directories deleted, {log.Unattributed} not attributed, {log.Undeleted} not deleted ({folder})");
            Assert.Equal(0, log.Undeleted);
            // Metal of macOS 27 creates one work directory per written archive; the GitHub macos-15 runner's (paravirtual device) created
            // none in 9 runs (#1385). Nothing found and nothing new left in the folder means this Metal makes none: nothing to delete.
            // A directory Metal made that the tracker missed stays in the folder, so that case still fails below.
            Assert.SkipWhen(
                log.Deleted.Count + log.Unattributed == 0 && WorkDirectoryNames(folder).IsSubsetOf(present),
                $"This Metal created no gpuarchiver work directory for the {archives} archives written ({Environment.OSVersion}).");
            // Another process creating one in the same moment leaves an archive's directory unattributed (rare); most are found.
            Assert.Equal(archives, log.Deleted.Count + log.Unattributed);
            Assert.True(log.Deleted.Count > 0, "no work directory was found");
            foreach (string deleted in log.Deleted)
            {
                Assert.Equal(folder, Path.GetDirectoryName(deleted));
                Assert.StartsWith("gpuarchiver-", Path.GetFileName(deleted), StringComparison.Ordinal);
                Assert.False(Directory.Exists(deleted), deleted);
            }
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static HashSet<string> WorkDirectoryNames(string folder) =>
        Directory.Exists(folder)
            ? [.. Directory.EnumerateDirectories(folder, "gpuarchiver-*").Select(Path.GetFileName).OfType<string>()]
            : [];

    [Fact]
    public void ADamagedStoredArchiveIsRejectedAndReplaced()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        string directory = Path.Combine(Path.GetTempPath(), $"sharplight-archive-{Guid.NewGuid():N}");
        try
        {
            var options = new DeviceOptions { KernelCacheDirectory = directory };
            string[] keys;
            FileCompilationCache store;
            using (var device = (MetalDevice)provider.OpenDevice(info, options))
            {
                store = device.ArtifactStore!.EntriesFor(device.ArtifactTargets.Single(t => t.Kind == MetalDevice.BinaryArchiveKind));
                Workload(device, new CompilationArtifacts(), TestContext.Current.CancellationToken);
                device.FlushStoredArchive();
                keys = [.. device.StoredSegmentKeys.Distinct().Where(key => store.TryGet(key, out _))];
            }

            Assert.NotEmpty(keys);

            byte[] damaged = [1, 2, 3, 4, 5, 6, 7, 8];
            foreach (string key in keys)
            {
                store.Put(key, damaged);
            }

            // The shared archive of #655 is deleted when a device opens the store.
            store.Put(MetalDevice.BinaryArchiveKey, damaged);
            using (var device = (MetalDevice)provider.OpenDevice(info, options))
            {
                Workload(device, new CompilationArtifacts(), TestContext.Current.CancellationToken);
                Assert.False(store.TryGet(MetalDevice.BinaryArchiveKey, out _));
                Assert.Equal(keys.Length, device.RejectedDeviceCode);
                Assert.Equal(0, device.PipelinesFromStoredArchive);
                device.FlushStoredArchive();
                Assert.True(device.StoredArchiveSaves > 0, "the archives were not written again");
            }

            using var next = (MetalDevice)provider.OpenDevice(info, options);
            Workload(next, new CompilationArtifacts(), TestContext.Current.CancellationToken);
            Assert.Equal(0, next.RejectedDeviceCode);
            Assert.True(next.PipelinesFromStoredArchive == next.PipelinesCreated, $"{next.PipelinesFromStoredArchive} of {next.PipelinesCreated} pipelines from the store");
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task PrecompiledMetallibsReplaceTheSourceCompileAtLoad()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        Assert.SkipWhen(MetalToolchain.Default is null, $"No metallibs: {MetalToolchain.MissingReason}");
        Assert.SkipUnless(MetalLibraries.UsedAtLoad, "Metallibs are off (SHARPLIGHT_MTL_METALLIB=0 or fast math).");
        var info = provider.GetDevices()[0];
        PortableCodeSet portable;
        using (var device = provider.OpenDevice(info))
        {
            portable = await provider.CompilePortableAsync(new PortableCompilationRequest(device.CreateProfile(), Workload), TestContext.Current.CancellationToken);
        }

        int kernels = portable.Entries.Keys.Count(key => key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal));
        int metallibs = portable.Entries.Keys.Count(key => key.StartsWith(MetalLibraries.KeyPrefix, StringComparison.Ordinal));
        Assert.True(metallibs == kernels, $"{metallibs} metallibs for {kernels} kernels");

        var expected = RunBlock((MetalDevice)provider.OpenDevice(info), null, out _);
        var loaded = (MetalDevice)provider.OpenDevice(info);
        var actual = RunBlock(loaded, null, out _, new CompilationArtifacts(new MemoryStore([portable.ToArtifactSet()])));

        Assert.Equal(0, loaded.RejectedMetallibs);
        Assert.True(loaded.LibrariesFromMetallibs == loaded.PipelinesCreated, $"{loaded.LibrariesFromMetallibs} of {loaded.PipelinesCreated} libraries from metallibs");
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5 + 1e-4 * Math.Abs(expected[i]), $"y[{i}]: {actual[i]} vs {expected[i]}");
        }
    }

    [Fact]
    public void FailingPipelineFallsBackToThePortableKernels()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.MatrixF16Small), "The device has no simdgroup matrices (no gemm_sg).");

        var expected = RunBlock((MetalDevice)provider.OpenDevice(info), null, out _);
        // Every gemm_sg pipeline gets invalid MSL: Metal rejects it twice, and the segment is compiled again with the SIMT kernels.
        var actual = RunBlock((MetalDevice)provider.OpenDevice(info), kernel => kernel.EntryPoint == "gemm_sg", out int fallbacks);

        Assert.Equal(1, fallbacks);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-2 + 2e-2 * Math.Abs(expected[i]), $"y[{i}]: {actual[i]} vs {expected[i]}");
        }
    }

    [Theory]
    [InlineData(5ul, 2ul, false)]   // MTLCommandBufferStatusError, timeout
    [InlineData(5ul, 4ul, true)]    // access revoked
    public void FailedCommandBufferOfARealExecutionSurfacesAsADeviceException(ulong status, ulong code, bool lost)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        using var device = (MetalDevice)provider.OpenDevice(provider.GetDevices()[0]);
        var graph = BuildBlock();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256 },
            DeviceReserveBytes = 0,
        });
        const int Rows = 4;
        var input = new float[Rows * 256];
        input.AsSpan().Fill(0.25f);
        var parameters = new RunParameters();
        parameters.Symbols["T"] = Rows;
        var output = new float[Rows * 256];
        void Run()
        {
            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            model.Run(parameters);
            model.GetOutput<float>("y", output);
        }

        Run();
        // Asynchronous submission returns once committed: the failure surfaces at the next wait (the output read here).
        device.CommandBufferFailure = () => (status, code);
        var failure = Record.Exception(Run);
        Assert.NotNull(failure);
        Assert.Equal(lost ? typeof(DeviceLostException) : typeof(DeviceExecutionException), failure.GetType());
        Assert.Contains($"status {status}, error {code}", failure.Message);
        device.CommandBufferFailure = null;
        if (!lost)
        {
            // An execution failure leaves the device usable: the next execution runs.
            Run();
            Assert.All(output, value => Assert.True(float.IsFinite(value)));
        }
    }

    [Fact]
    public void QueryMemoryTakesTheSmallerOfTheWorkingSetLeftAndTheHostsFreeMemory()
    {
        const long WorkingSet = 12L << 30;
        Assert.Equal(new DeviceMemoryInfo(WorkingSet, WorkingSet, 2L << 30, 0, true) { StableAvailable = 10L << 30 }, MetalProvider.Memory(WorkingSet, 2L << 30, 20L << 30));
        Assert.Equal((5L << 30), MetalProvider.Memory(WorkingSet, 2L << 30, 5L << 30).Available);
        // The stable figure leaves the host's free pages out (#1263): what a load may place, whatever the moment's free memory.
        Assert.Equal(10L << 30, MetalProvider.Memory(WorkingSet, 2L << 30, 5L << 30).StableAvailable);
        Assert.Equal(10L << 30, MetalProvider.Memory(WorkingSet, 2L << 30, 5L << 30).PlanningAvailable);
        Assert.Equal(0, MetalProvider.Memory(WorkingSet, 13L << 30, 5L << 30).StableAvailable);
        Assert.Equal(0, MetalProvider.Memory(WorkingSet, 13L << 30, 5L << 30).Available);
        Assert.Equal(WorkingSet, MetalProvider.Memory(WorkingSet, 0, 64L << 30).Capacity);
    }

    [Fact]
    public void OpenedDeviceMemoryIsBoundedByTheHostsFreeMemory()
    {
        const long WorkingSet = 12L << 30;
        // The host has more free memory than the budget leaves: the budget bounds it.
        var roomy = MetalDevice.Memory(WorkingSet, WorkingSet, 1L << 30, 2L << 30, 20L << 30);
        Assert.Equal(new DeviceMemoryInfo(WorkingSet, WorkingSet, 2L << 30, 1L << 30, true) { StableAvailable = 10L << 30 }, roomy);
        // Other processes hold most of the RAM: available = the host's free memory, budget = what we hold plus it.
        var busy = MetalDevice.Memory(WorkingSet, WorkingSet, 1L << 30, 2L << 30, 5L << 30);
        Assert.Equal(5L << 30, busy.Available);
        Assert.Equal(7L << 30, busy.Budget);
        // The stable budget is the working set less our usage; the capacity counts it, not the host's free pages (#1263).
        Assert.Equal(10L << 30, busy.StableAvailable);
        Assert.Equal(11L << 30, busy.Capacity);
        Assert.True(busy.IsExact);
        // A configured budget (--gpu-mem) below both stays the bound; over-allocation gives 0, never a negative figure.
        Assert.Equal(1L << 30, MetalDevice.Memory(WorkingSet, 3L << 30, 0, 2L << 30, 5L << 30).Available);
        Assert.Equal(0, MetalDevice.Memory(WorkingSet, WorkingSet, 0, 13L << 30, 5L << 30).Available);
        // Without the host's figure: the configured budget, as an estimate.
        Assert.Equal(new DeviceMemoryInfo(WorkingSet, WorkingSet, 2L << 30, 1L << 30, false), MetalDevice.Memory(WorkingSet, WorkingSet, 1L << 30, 2L << 30, null));
    }

    [Fact]
    public void OpenedDeviceReportsTheHostBoundAndPlacesOnTheWorkingSet()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        using var device = provider.OpenDevice(info);
        var opened = device.GetMemoryInfo();
        var query = Assert.NotNull(provider.QueryMemory(info));
        Assert.True(opened.IsExact);
        // Both read the same host pages within moments of each other; other processes move them by a few MiB at most.
        Assert.InRange(opened.Available, query.Available - (256L << 20), query.Available + (256L << 20));
        Assert.True(device.AvailableMemory >= opened.Available);
        Assert.Equal(Math.Max(0, opened.Total - opened.Usage), device.AvailableMemory);
        TestContext.Current.SendDiagnosticMessage($"QueryMemory: {query}; opened device: {opened}; placement figure {device.AvailableMemory >> 20} MiB");
    }

    [Fact]
    public void QueryMemoryReadsTheSystemDeviceWithoutOpeningIt()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var info = provider.GetDevices()[0];
        var memory = Assert.NotNull(provider.QueryMemory(info));
        Assert.Equal(info.TotalMemory, memory.Total);
        Assert.Equal(0, memory.UsedByUs);
        Assert.True(memory.IsExact);
        Assert.InRange(memory.Available, 1, memory.Total);
        Assert.Null(provider.QueryMemory(info with { Provider = "cpu" }));
        using var device = provider.OpenDevice(info);
        Assert.Equal(device.GetMemoryInfo().Total, memory.Total);
        TestContext.Current.SendDiagnosticMessage($"QueryMemory: {memory}; opened device: {device.GetMemoryInfo()}");
    }

    /// <summary>Runs the MLP block on 16 rows and returns its softmax output and the device's pipeline fallbacks.</summary>
    private static float[] RunBlock(MetalDevice device, Func<CompiledKernel, bool>? invalidSource, out int fallbacks, CompilationArtifacts? artifacts = null)
    {
        using (device)
        {
            device.InvalidSourceFor = invalidSource;
            var graph = BuildBlock();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts is null ? null : artifacts.For },
                DeviceReserveBytes = 0,
            });
            const int Rows = 16;
            var input = new float[Rows * 256];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = MathF.Sin(i * 0.37f);
            }

            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = Rows;
            model.Run(parameters);
            var output = new float[Rows * 256];
            model.GetOutput<float>("y", output);
            fallbacks = device.PipelineFallbacks;
            return output;
        }
    }

    /// <summary>
    /// Runs matmuls of <paramref name="rows"/> rows over q4_0, q4_K, q8_0 and f16 weights whose output widths are not all multiples of the
    /// 128-row tile (and one over K = <paramref name="longK"/> when it is above 1) and returns their outputs and the device's MSL sources.
    /// </summary>
    private static Dictionary<string, float[]> RunMatMuls(IComputeDevice device, int rows, int longK, out List<string> sources)
    {
        using (device)
        {
            const int Hidden = 512;
            var tg = new TG("metal-gemm");
            var x = tg.InF("x", TG.T, Hidden);
            // NVFP4 / NVFP4_GS (#1369): the tensor-op form stages their tiles 16 values at a time from packed halves (SG_W16), the
            // simdgroup form through load8.
            var widths = new (string Name, DataType Type, int N)[]
            {
                ("q4_0", DataType.Q4_0, 200), ("q4_k", DataType.Q4_K, 384), ("q8_0", DataType.Q8_0, 136), ("f16", DataType.F16, 256),
                ("nvfp4", DataType.NVFP4, 200), ("nvfp4_gs", DataType.NVFP4_GS, 136),
            };
            foreach (var (name, type, n) in widths)
            {
                tg.B.Output(name, tg.B.MatMul(x, tg.RandW(name, type, 0.3f, n, Hidden)));
            }

            if (longK > 1)
            {
                var wide = tg.InF("wide", TG.T, longK);
                tg.B.Output("long", tg.B.MatMul(wide, tg.RandW("long", DataType.Q4_K, 0.05f, 256, longK)));
            }

            var graph = tg.B.Build();
            var compiled = new System.Collections.Concurrent.ConcurrentBag<string>();
            ((MetalDevice)device).InvalidSourceFor = kernel =>
            {
                compiled.Add(System.Text.Encoding.UTF8.GetString(kernel.Code));
                return false;
            };
            {
                using var model = CompiledModel.Compile(graph, new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Compile = new CompileOptions { MaxTokens = 128, ContextLength = 256 },
                    DeviceReserveBytes = 0,
                });
                foreach (var input in graph.Inputs)
                {
                    int width = (int)input.Shape[1].Fixed;
                    var data = new float[rows * width];
                    for (int i = 0; i < data.Length; i++)
                    {
                        data[i] = MathF.Sin(i * 0.37f + width);
                    }

                    model.SetInput(input, System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
                }

                var parameters = new RunParameters();
                parameters.Symbols["T"] = rows;
                model.Run(parameters);
                var outputs = new Dictionary<string, float[]>();
                foreach (var (name, output) in graph.Outputs)
                {
                    var values = new float[rows * (int)output.Shape[1].Fixed];
                    model.GetOutput<float>(name, values);
                    outputs[name] = values;
                }

                sources = [.. compiled];
                return outputs;
            }
        }
    }

    /// <summary>Runs 8 q4_K experts [<paramref name="width"/> x 256] over <paramref name="rows"/> token rows routed to 2 experts each.</summary>
    private static float[] RunExperts(IComputeDevice device, int rows, int width, out List<string> sources, int maxTokens = 320)
    {
        using (device)
        {
            const int Hidden = 256;
            const int Experts = 8;
            var tg = new TG("metal-experts-run");
            var x = tg.InF("x", TG.T, Hidden);
            var ids = tg.In("ids", DataType.I32, TG.T, 2);
            tg.B.Output("y", tg.B.Emit1("MatMulId", [x, tg.RandW("experts", DataType.Q4_K, 0.3f, Experts, width, Hidden), ids]));
            var graph = tg.B.Build();
            var compiled = new System.Collections.Concurrent.ConcurrentBag<string>();
            ((MetalDevice)device).InvalidSourceFor = kernel =>
            {
                compiled.Add(System.Text.Encoding.UTF8.GetString(kernel.Code));
                return false;
            };
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = maxTokens, ContextLength = Math.Max(512, maxTokens) },
                DeviceReserveBytes = 0,
            });
            var data = new float[rows * Hidden];
            for (int i = 0; i < data.Length; i++)
            {
                data[i] = MathF.Sin(i * 0.37f);
            }

            // Skewed routing: expert 0 sees most rows (several full tiles), the others partial tiles.
            var route = new int[rows * 2];
            for (int t = 0; t < rows; t++)
            {
                route[2 * t] = t % 5 == 4 ? (t * 3) % Experts : 0;
                route[2 * t + 1] = 1 + (t * 7) % (Experts - 1);
            }

            model.SetInput(graph.Inputs[0], System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
            model.SetInput(graph.Inputs[1], System.Runtime.InteropServices.MemoryMarshal.AsBytes(route.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            model.Run(parameters);
            var values = new float[rows * 2 * width];
            model.GetOutput<float>("y", values);
            sources = [.. compiled];
            return values;
        }
    }

    /// <summary>The profile of an Apple GPU as the provider reports it.</summary>
    /// <summary>
    /// #1147: on tensor-operation devices (M5 / M6) the per-head gated RmsNorm before a bf16 output projection writes the GEMM's row-ranged
    /// f16 copy at prefill sizes (an atomic max on the reader row's flag) and <c>f16_range_fixup</c> (<c>FIXUP_FROM_HALF</c>) follows it: both
    /// compile to MSL.
    /// </summary>
    [Fact]
    public async Task ProfileDeviceCompilesTheGatedNormRangedCopy()
    {
        var provider = new MetalProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(true, tensorOps: true), GatedNormWorkload), TestContext.Current.CancellationToken);

        var sources = portable.Entries.Where(e => e.Key.StartsWith(SlangCompiler.KernelKeyPrefix, StringComparison.Ordinal))
            .Select(e => System.Text.Encoding.UTF8.GetString(e.Value.Span)).ToList();
        Assert.Contains(sources, source => source.Contains("f16_range_fixup", StringComparison.Ordinal));
        Assert.Contains(sources, source => source.Contains("atomic_fetch_max", StringComparison.Ordinal));
    }

    private static void GatedNormWorkload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        const int Heads = 4, HeadDim = 128;
        var tg = new TG("metal-gated-norm");
        var b = tg.B;
        var x = tg.InF("x", TG.T, Heads * HeadDim);
        var z = tg.InF("z", TG.T, Heads * HeadDim);
        var normed = b.RmsNorm(b.Reshape(x, 0, Heads, HeadDim), tg.RandW("nw", DataType.F32, 1f, HeadDim), 1e-6f);
        var gated = b.Mul(normed, b.Silu(b.Reshape(z, 0, Heads, HeadDim)));
        b.Output("y", b.MatMul(b.Reshape(gated, 0, (long)Heads * HeadDim), tg.RandW("wo", DataType.BF16, 0.05f, 256, Heads * HeadDim)));
        using var model = CompiledModel.Compile(b.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 256, ContextLength = 256, CacheFor = artifacts.For, MatrixPrecision = MatrixPrecision.Reduced },
            DeviceReserveBytes = 0,
        });
    }

    private static DeviceProfile Profile(bool simdgroupMatrix, bool tensorOps = false, bool coherentDeviceMemory = false) => new()
    {
        Provider = "metal",
        Name = "Apple GPU (profile)",
        Vendor = "Apple",
        Kind = DeviceKind.IntegratedGpu,
        CodeTarget = "metal",
        SubgroupSize = 32,
        MaxSharedMemory = 32768,
        Features = simdgroupMatrix
            ? [DeviceFeatures.Float16, DeviceFeatures.SubgroupOps, DeviceFeatures.MatrixF16Small, DeviceFeatures.IntDot, .. tensorOps ? new[] { DeviceFeatures.MatrixTensorOps } : [],
                .. coherentDeviceMemory ? new[] { DeviceFeatures.CoherentDeviceMemory } : []]
            : [DeviceFeatures.Float16, DeviceFeatures.SubgroupOps],
        ConcurrentWorkgroups = 64,
    };

    private static void Workload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        foreach (var (graph, reduced) in new[] { (BuildBlock(), false), (BuildAttention(), true), (BuildExperts(), false), (BuildConvolution(), true) })
        {
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For, MatrixPrecision = reduced ? MatrixPrecision.Reduced : MatrixPrecision.Strict },
                DeviceReserveBytes = 0,
            });
        }
    }

    /// <summary>
    /// A 3x3 convolution of 64 to 128 channels on a 32 x 32 map (the implicit GEMM <c>conv_cm</c>: f16 weights with reduced precision,
    /// f32 weights in the split f16 form).
    /// </summary>
    private static ComputeGraph BuildConvolution(DataType? weightType = null)
    {
        var tg = new TG("metal-conv");
        var x = tg.InF("x", Dim.Of(1), 64, 32, 32);
        var attributes = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { 1, 1, 1, 1 }), ("dilations", new long[] { 1, 1 }), ("groups", 1L));
        tg.B.Output("y", tg.B.Emit1("Conv", [x, tg.RandW("w", weightType ?? DataType.F16, 0.1f, 128, 64, 3, 3)], attributes));
        return tg.B.Build();
    }

    /// <summary>An expert-indexed matmul over 8 Q4_K experts, 2 slots per token (the grouped GEMM above the matvec rows).</summary>
    private static ComputeGraph BuildExperts()
    {
        var tg = new TG("metal-experts");
        var x = tg.InF("x", TG.T, 256);
        var ids = tg.In("ids", DataType.I32, TG.T, 2);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, tg.RandW("experts", DataType.Q4_K, 0.3f, 8, 128, 256), ids]));
        return tg.B.Build();
    }

    /// <summary>
    /// Bidirectional attention of the token rows over 64 keys, compiled with reduced precision allowed (f16 products): the flash
    /// kernel <c>fa</c>, on 8x8 fragments with simdgroup matrices.
    /// </summary>
    private static ComputeGraph BuildAttention()
    {
        const int Heads = 4;
        const int HeadSize = 64;
        var tg = new TG("metal-attention");
        var q = tg.InF("q", TG.T, Heads, HeadSize);
        var k = tg.InF("k", Dim.Of(64), Heads, HeadSize);
        var v = tg.InF("v", Dim.Of(64), Heads, HeadSize);
        tg.B.Output("o", tg.B.Emit1("Attention", [q, k, v], Attributes.From(("scale", 0.125f))));
        return tg.B.Build();
    }

    /// <summary>A pre-norm MLP block over f16, q8_0, q4_K and q6_K weights, with a softmax and a GELU.</summary>
    private static ComputeGraph BuildBlock()
    {
        const int Hidden = 256;
        const int Ffn = 512;
        var tg = new TG("metal-block");
        var x = tg.InF("x", TG.T, Hidden);
        var norm = tg.B.Emit1("RmsNorm", [x, tg.RandW("norm", DataType.F32, 1f, Hidden)], Attributes.From(("eps", 1e-6f)));
        var gate = tg.B.MatMul(norm, tg.RandW("gate", DataType.Q4_K, 0.3f, Ffn, Hidden));
        var up = tg.B.MatMul(norm, tg.RandW("up", DataType.F16, 0.3f, Ffn, Hidden));
        var hidden = tg.B.Mul(tg.B.Silu(gate), up);
        var down = tg.B.MatMul(hidden, tg.RandW("down", DataType.Q6_K, 0.3f, Hidden, Ffn));
        var mixed = tg.B.MatMul(tg.B.Add(down, x), tg.RandW("out", DataType.Q8_0, 0.3f, Hidden, Hidden));
        tg.B.Output("y", tg.B.Emit1("Softmax", [mixed], Attributes.From(("scale", 1f))));
        tg.B.Output("g", tg.B.Unary("Gelu", mixed));
        return tg.B.Build();
    }
}
