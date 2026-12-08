using System.Text;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders;
using Sharplight.Tensors;
using Sharplight.Tests;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The CUDA provider's code generation, which needs NVRTC but no GPU: the shared kernels compile to CUDA C++ with their block size, NVRTC
/// turns them into PTX, and the compile-only device of a CUDA profile lowers a transformer block, attention, experts and a convolution
/// and compiles every kernel of them. These run on CI machines without a GPU (the runtime package's NVRTC only).
/// </summary>
public sealed class CudaCodeTests
{
    [Fact]
    public void LibraryKernelCompilesToCudaWithItsBlockSize()
    {
        var compiler = new SlangCompiler();
        var kernel = compiler.CompileLibrary("norm.slang", "main", ShaderTarget.CudaSource, NormMacros(), null, TestContext.Current.CancellationToken);

        string source = Encoding.UTF8.GetString(kernel.Code);

        Assert.StartsWith(SlangCompiler.CudaThreadsHeader + "128 1 1\n", source);
        Assert.Contains("__global__", source);
    }

    [Fact]
    public void LargeBlocksGetLaunchBoundsOfTheirSize()
    {
        const string Source = "extern \"C\" __global__ void main(float* x)\n{\n}\n";
        const string Bounded = "extern \"C\" __global__ __launch_bounds__(128, 1) void main(float* x)\n{\n}\n";

        // #107: without the bound ptxas may allocate registers for fewer threads than the block the kernel is launched with.
        Assert.Contains("__global__ __launch_bounds__(1024) void main", NvrtcTranslator.WithMaxThreads(Source, 1024));
        Assert.Equal(Source, NvrtcTranslator.WithMaxThreads(Source, 256));
        Assert.Equal(Bounded, NvrtcTranslator.WithMaxThreads(Bounded, 1024));
    }

    [Fact]
    public void TensorMapHeaderParsesPerMap()
    {
        var maps = CudaTensorMapSpec.ParseList("0 2 4096,1024 4224 128,128;1 3 4096,128,96 4096,540672 128,64,1");

        Assert.Equal(2, maps.Length);
        Assert.Equal(0, maps[0].Pointer);
        Assert.Equal([4096UL, 1024UL], maps[0].Dims);
        Assert.Equal([4224UL], maps[0].Strides);
        Assert.Equal([128U, 128U], maps[0].Box);
        Assert.Equal(1, maps[1].Pointer);
        Assert.Equal([4096UL, 540672UL], maps[1].Strides);
        Assert.Equal([128U, 64U, 1U], maps[1].Box);
        Assert.Throws<FormatException>(() => CudaTensorMapSpec.ParseList("0 2 4096 4224 128,128"));
        Assert.Equal(128, maps[0].Swizzle);
    }

    /// <summary>An optional sixth field picks unswizzled boxes (0), the 64-byte swizzle (64) or the default 128-byte one (128); anything else is malformed.</summary>
    [Fact]
    public void TensorMapHeaderParsesSwizzle()
    {
        var maps = CudaTensorMapSpec.ParseList("0 2 5152,2048 5152 160,128 0;1 2 2304,4096 2304 160,128 128;2 3 2048,128,17 2048,295424 64,128,1 64");

        Assert.Equal(0, maps[0].Swizzle);
        Assert.Equal([160U, 128U], maps[0].Box);
        Assert.Equal(128, maps[1].Swizzle);
        Assert.Equal(64, maps[2].Swizzle);
        Assert.Throws<FormatException>(() => CudaTensorMapSpec.ParseList("0 2 5152,2048 5152 160,128 32"));
    }

    [Fact]
    public void LibraryKernelCompilesToPtxThroughNvrtc()
    {
        RequireNvrtc();
        var compiler = new SlangCompiler(new NvrtcTranslator(75));
        var kernel = compiler.CompileLibrary("norm.slang", "main", ShaderTarget.Ptx, NormMacros(), null, TestContext.Current.CancellationToken);

        var ptx = CudaPtx.Parse(kernel.Code, "norm");

        Assert.Equal((128u, 1u, 1u), (ptx.ThreadsX, ptx.ThreadsY, ptx.ThreadsZ));
        Assert.Contains(".target sm_75", Encoding.UTF8.GetString(ptx.Code));
        Assert.StartsWith("main", ptx.Function);
    }

    [Theory]
    [InlineData(120, true)]
    [InlineData(89, false)]
    public void MarkedKernelCarriesNvrtcMachineCodeOnComputeCapability12(int computeCapability, bool expected)
    {
        RequireNvrtc();
        Assert.SkipWhen(Environment.GetEnvironmentVariable("SHARPLIGHT_CUDA_NVRTC_SASS") is { Length: > 0 }, "SHARPLIGHT_CUDA_NVRTC_SASS overrides the marker.");
        string source = SlangCompiler.CudaThreadsHeader + "64 1 1\n#define SL_NVRTC_SASS 1\nextern \"C\" __global__ void k(float* y) { y[threadIdx.x] *= 2.0f; }\n";
        var translator = new NvrtcTranslator(computeCapability);

        var ptx = CudaPtx.Parse(translator.Translate("marked.cu", "k", Encoding.UTF8.GetBytes(source)), "marked");
        var plain = CudaPtx.Parse(translator.Translate("plain.cu", "k", Encoding.UTF8.GetBytes(source.Replace("#define SL_NVRTC_SASS 1\n", "", StringComparison.Ordinal))), "plain");

        Assert.Equal(expected, ptx.Cubin is not null);
        Assert.Equal(expected ? computeCapability : 0, ptx.CubinCapability);
        Assert.Null(plain.Cubin);
        Assert.Equal("k", ptx.Function);
        Assert.Equal((64u, 1u, 1u), (ptx.ThreadsX, ptx.ThreadsY, ptx.ThreadsZ));
        if (expected)
        {
            // An ELF image (the cubin), next to the PTX of the same kernel.
            Assert.Equal((byte)0x7f, ptx.Cubin![0]);
            Assert.Equal("ELF"u8.ToArray(), ptx.Cubin[1..4]);
            Assert.Contains(".entry k", Encoding.UTF8.GetString(ptx.Code));
        }
    }

    [Theory]
    [InlineData(75)]
    [InlineData(89)]
    [InlineData(120)]
    public async Task ProfileDeviceCompilesEveryKernelOfAWorkload(int computeCapability)
    {
        RequireNvrtc();
        var provider = new CudaProvider();
        var profile = Profile(computeCapability);
        Assert.True(provider.CanCompileFor(profile));

        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(profile, Workload), TestContext.Current.CancellationToken);

        Assert.Equal("ptx", provider.PortableCodeFormat);
        Assert.Equal(profile.CodeTarget, portable.Format);
        Assert.Equal("cuda", portable.Provider);
        Assert.NotEmpty(portable.Entries);
        Assert.All(portable.Entries.Keys, key => Assert.StartsWith(SlangCompiler.KernelKeyPrefix, key));
        Assert.All(portable.Entries.Values, code => Assert.Contains($".target sm_{computeCapability}", Encoding.UTF8.GetString(code.Span)));
    }

    /// <summary>
    /// The workgroup FFT of Dft (#1022) compiles to PTX through NVRTC: one kernel per transform (Whisper's 400-point spectrum, an 840-point complex transform, 1024- and 2048-point inverses with real output,
    /// a 3072-point complex transform that fills the 48 KiB of static shared memory, #1172), with
    /// the double-f32 products on fused multiply-adds (<c>fma.rn.f32</c>: a TwoProduct with a separately rounded product would lose its error term).
    /// </summary>
    [Fact]
    public async Task ProfileDeviceCompilesTheDftFft()
    {
        RequireNvrtc();
        var provider = new CudaProvider();
        var portable = await provider.CompilePortableAsync(new PortableCompilationRequest(Profile(89), DftWorkload), TestContext.Current.CancellationToken);

        var fft = portable.Entries.Values.Select(code => Encoding.UTF8.GetString(code.Span)).Where(ptx => ptx.Contains(".shared", StringComparison.Ordinal)).ToList();
        Assert.Equal(5, fft.Count);
        Assert.All(fft, ptx => Assert.Contains("fma.rn.f32", ptx));
    }

    private static void DftWorkload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
    {
        var tg = new TG("dft-fft");
        var frames = tg.InF("frames", TG.T, 400, 1);
        var complex = tg.InF("complex", TG.T, 840, 2);
        var spectrum = tg.InF("spectrum", TG.T, 513, 2);
        var wide = tg.InF("wide", TG.T, 1025, 2);
        var widest = tg.InF("widest", TG.T, 3072, 2);
        tg.B.Output("bins", tg.B.Emit1("Dft", [frames], Attributes.From(("length", 400L), ("out_bins", 201L))));
        tg.B.Output("transform", tg.B.Emit1("Dft", [complex], Attributes.From(("length", 840L), ("out_bins", 840L))));
        tg.B.Output("signal", tg.B.Emit1("Dft", [spectrum], Attributes.From(("length", 1024L), ("out_bins", 1024L), ("inverse", true), ("real_output", true))));
        tg.B.Output("wide_signal", tg.B.Emit1("Dft", [wide], Attributes.From(("length", 2048L), ("out_bins", 2048L), ("inverse", true), ("real_output", true))));
        tg.B.Output("widest_transform", tg.B.Emit1("Dft", [widest], Attributes.From(("length", 3072L), ("out_bins", 3072L))));
        using var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256, CacheFor = artifacts.For },
            DeviceReserveBytes = 0,
        });
    }

    /// <summary>
    /// The offline device stage (#250): one pass gives the same PTX as the portable stage and an <c>sm_XY</c> cubin from NVRTC for every
    /// kernel, matched on the architecture; stored PTX without its cubin is translated again, stored pairs are reused.
    /// </summary>
    [Theory]
    [InlineData(75)]
    [InlineData(89)]
    [InlineData(120)]
    public async Task ProfileDeviceCompilesArchitectureCubinsForEveryKernel(int computeCapability)
    {
        RequireNvrtc();
        var provider = new CudaProvider();
        var profile = Profile(computeCapability);
        var noStore = new DeviceOptions { UseCompilationCache = false };
        Assert.True(((IOfflineDeviceCodeCompiler)provider).CanCompileDeviceCodeFor(profile));
        var portableOnly = await provider.CompilePortableAsync(new PortableCompilationRequest(profile, Workload) { DeviceOptions = noStore },
            TestContext.Current.CancellationToken);

        var sets = await ((IOfflineDeviceCodeCompiler)provider).CompileWithDeviceCodeAsync(new PortableCompilationRequest(profile, Workload) { DeviceOptions = noStore },
            TestContext.Current.CancellationToken);

        Assert.Equal(portableOnly.Id, sets.Portable.Id);
        Assert.Equal(portableOnly.Entries.Keys.Order(StringComparer.Ordinal), sets.Portable.Entries.Keys.Order(StringComparer.Ordinal));
        var device = sets.DeviceCode;
        Assert.Equal(ArtifactTiers.Binary, ArtifactDescriptor.Get(device.Descriptor, ArtifactDescriptorKeys.Tier));
        Assert.Equal(CudaCodeGenerator.ArchCubinKind, device.Kind);
        Assert.Equal($"sm_{computeCapability}", ArtifactDescriptor.Get(device.Descriptor, ArtifactDescriptorKeys.Target));
        Assert.StartsWith("nvrtc-", ArtifactDescriptor.Get(device.Descriptor, ArtifactDescriptorKeys.Compiler));
        var kernels = sets.Portable.Entries.Where(e => !LibraryKernel.TryParse(e.Value.Span, out _, out _))
            .Select(e => CudaCodeGenerator.ArchCubinKeyPrefix + e.Key[SlangCompiler.KernelKeyPrefix.Length..]).Order(StringComparer.Ordinal);
        Assert.Equal(kernels, device.Entries.Keys.Order(StringComparer.Ordinal));
        Assert.All(device.Entries.Values, cubin => Assert.True(cubin.Span.StartsWith((ReadOnlySpan<byte>)[0x7f, (byte)'E', (byte)'L', (byte)'F'])));
        // A live device of that compute capability (and no other) consults the set.
        Assert.True(CudaCodeGenerator.CreateArchCubinTarget("cuda", computeCapability, null).Matches(device.Descriptor));
        Assert.False(CudaCodeGenerator.CreateArchCubinTarget("cuda", computeCapability == 89 ? 86 : 89, null).Matches(device.Descriptor));

        // PTX stored alone is compiled again for its cubins; PTX stored with them is reused as it is.
        var again = await ((IOfflineDeviceCodeCompiler)provider).CompileWithDeviceCodeAsync(new PortableCompilationRequest(profile, Workload)
        {
            DeviceOptions = noStore,
            Stored = new MemoryStore([portableOnly.ToArtifactSet()]),
        }, TestContext.Current.CancellationToken);
        Assert.Equal(device.Entries.Keys.Order(StringComparer.Ordinal), again.DeviceCode.Entries.Keys.Order(StringComparer.Ordinal));
        var reused = await ((IOfflineDeviceCodeCompiler)provider).CompileWithDeviceCodeAsync(new PortableCompilationRequest(profile, Workload)
        {
            DeviceOptions = noStore,
            Stored = new MemoryStore([sets.Portable.ToArtifactSet(), device.ToArtifactSet()]),
        }, TestContext.Current.CancellationToken);
        Assert.Equal(sets.Portable.Entries.Count, reused.Portable.ReusedEntries);
        Assert.Equal(device.Entries.Keys.Order(StringComparer.Ordinal), reused.DeviceCode.Entries.Keys.Order(StringComparer.Ordinal));
    }

    [Fact]
    public async Task DisabledKernelBinariesGiveNoArchitectureCubins()
    {
        RequireNvrtc();
        var provider = new CudaProvider();
        var options = new DeviceOptions { UseCompilationCache = false };
        options.DisabledFeatures.Add(DeviceFeatures.KernelBinaries);

        var sets = await ((IOfflineDeviceCodeCompiler)provider).CompileWithDeviceCodeAsync(new PortableCompilationRequest(Profile(89), Workload) { DeviceOptions = options },
            TestContext.Current.CancellationToken);

        Assert.NotEmpty(sets.Portable.Entries);
        Assert.True(sets.DeviceCode.IsEmpty);
    }

    [Fact]
    public void ProviderListsTheDriversDevices()
    {
        var provider = new CudaProvider();
        var availability = provider.CheckAvailability();
        Assert.SkipUnless(availability.IsAvailable, "No CUDA device: " + availability.Reason);

        var info = provider.GetDevices()[0];
        Assert.Equal("cuda", info.Provider);
        Assert.Equal("NVIDIA", info.Vendor);
        Assert.Contains(DeviceFeatures.Float16, info.Features);
        Assert.Contains(DeviceFeatures.SubgroupOps, info.Features);
        Assert.True(info.Capabilities.ContainsKey("compute_capability"));
        using var device = provider.OpenDevice(info);
        var memory = device.GetMemoryInfo();
        Assert.True(memory.Total > 0 && memory.IsExact);
    }

    [Fact]
    public async Task DeviceStageCubinsServeTheKernelsOfLaterLoads()
    {
        RequireNvrtc();
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        var noStore = new DeviceOptions { UseCompilationCache = false };
        PortableCodeSet portable;
        DeviceCodeSet deviceCode;
        using (var device = provider.OpenDevice(info, noStore))
        {
            portable = await provider.CompilePortableAsync(new PortableCompilationRequest(device.CreateProfile()!, Workload), TestContext.Current.CancellationToken);
            deviceCode = await provider.CompileDeviceSpecificAsync(device, portable, TestContext.Current.CancellationToken);
        }

        Assert.False(deviceCode.IsEmpty);
        Assert.Equal(ArtifactTiers.Binary, ArtifactDescriptor.Get(deviceCode.Descriptor, ArtifactDescriptorKeys.Tier));
        Assert.Equal(portable.Entries.Count, deviceCode.Entries.Count);
        Assert.All(deviceCode.Entries.Keys, key => Assert.StartsWith(CudaDevice.CubinKeyPrefix, key));

        using var loaded = (CudaDevice)provider.OpenDevice(info, noStore);
        Workload(loaded, new CompilationArtifacts(new MemoryStore([portable.ToArtifactSet(), deviceCode.ToArtifactSet()])), TestContext.Current.CancellationToken);
        Assert.Equal(0, loaded.CubinsLinked);
        Assert.True(loaded.CubinsFromCache > 0);
    }

    [Fact]
    public void BlockMatchesTheCpu()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var cpuProvider = new Cpu.CpuProvider();

        var expected = RunBlock(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]));
        var actual = RunBlock(provider.OpenDevice(provider.GetDevices()[0]));

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-2 + 2e-2 * Math.Abs(expected[i]), $"y[{i}]: {actual[i]} vs {expected[i]}");
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LibraryGemmMatchesTheCpu(bool swiglu)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.LibraryGemm), "cuBLASLt is not installed (Sharplight.Cuda.Blas or SHARPLIGHT_CUDA_BLAS_DIR).");
        var cpuProvider = new Cpu.CpuProvider();

        // 300 rows (library from 256) of a bf16 projection (stored as f16 for the library); x is rounded to f16 as for the generated GEMMs.
        // The hand-written f16 GEMM is preferred over the library where both exist: switch it off to reach the library.
        var libraryOnly = new DeviceOptions();
        libraryOnly.DisabledFeatures.Add(DeviceFeatures.NativeGemmF16);
        // With the SiLU·mul pair both products are library GEMMs of one hazard batch; the second and third runs replay a captured graph,
        // whose batch lanes must not run them at once on the shared cuBLASLt workspace (#606).
        var expected = RunProjection(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), 300, swiglu);
        var actual = RunProjection(provider.OpenDevice(info, libraryOnly), 300, swiglu, runs: 3);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 3e-2 + 1e-2 * Math.Abs(expected[i]), $"y[{i}]: {actual[i]} vs {expected[i]}");
        }

        // The library launch ran: the same rows without the feature give the generated GEMM's results, which sum in another order.
        var withoutLibrary = new DeviceOptions();
        withoutLibrary.DisabledFeatures.Add(DeviceFeatures.LibraryGemm);
        withoutLibrary.DisabledFeatures.Add(DeviceFeatures.NativeGemmF16);
        var kernels = RunProjection(provider.OpenDevice(info, withoutLibrary), 300, swiglu);
        Assert.NotEqual(kernels, actual);
    }

    /// <summary>
    /// Two compiled models with library GEMMs on one device, run from two threads at once: their segments run side by side on their own
    /// streams (different sharing scopes), so each needs a cuBLASLt workspace of its own (#607). Long, narrow products (K = 16384 into 256
    /// columns on 256 rows: a few output tiles) make cuBLASLt split K through the workspace; every concurrent run must equal the model's run alone.
    /// </summary>
    [Fact]
    public void LibraryGemmsOfTwoModelsRunConcurrently()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.LibraryGemm), "cuBLASLt is not installed (Sharplight.Cuda.Blas or SHARPLIGHT_CUDA_BLAS_DIR).");
        var libraryOnly = new DeviceOptions();
        libraryOnly.DisabledFeatures.Add(DeviceFeatures.NativeGemmF16);
        using var device = provider.OpenDevice(info, libraryOnly);

        const int Rows = 256;
        const int K = 16384;
        const int N = 256;
        // Products per run (one chain of library GEMMs in the captured step), so that the two models' GEMMs overlap often.
        const int Products = 8;
        var models = new (CompiledModel Model, float[] Expected)[2];
        try
        {
            for (int m = 0; m < models.Length; m++)
            {
                var tg = new TG($"cuda-library-gemm-{m}");
                var x = tg.InF("x", TG.T, K);
                for (int p = 0; p < Products; p++)
                {
                    tg.B.Output("y" + p, tg.B.MatMul(x, tg.RandW($"w{m}.{p}", DataType.F16, 0.05f, N, K)));
                }

                var graph = tg.B.Build();
                var model = CompiledModel.Compile(graph, new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows },
                    DeviceReserveBytes = 0,
                });
                var input = new float[Rows * K];
                for (int i = 0; i < input.Length; i++)
                {
                    input[i] = MathF.Sin(i * (0.37f + 0.11f * m));
                }

                model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
                models[m] = (model, RunOnce(model));
            }

            Assert.NotEqual(models[0].Expected, models[1].Expected);
            var errors = new System.Collections.Concurrent.ConcurrentQueue<string>();
            var threads = models.Select((entry, m) => new Thread(() =>
            {
                try
                {
                    for (int run = 0; run < 300; run++)
                    {
                        var actual = RunOnce(entry.Model);
                        int differing = actual.Where((v, i) => v != entry.Expected[i]).Count();
                        if (differing > 0)
                        {
                            errors.Enqueue($"model {m}, run {run}: {differing} of {actual.Length} outputs differ from the model's run alone");
                        }
                    }
                }
                catch (Exception e)
                {
                    errors.Enqueue($"model {m}: {e}");
                }
            })).ToArray();
            foreach (var thread in threads)
            {
                thread.Start();
            }

            foreach (var thread in threads)
            {
                thread.Join();
            }

            Assert.Empty(errors);
        }
        finally
        {
            foreach (var entry in models)
            {
                entry.Model?.Dispose();
            }
        }

        static float[] RunOnce(CompiledModel model)
        {
            var parameters = new RunParameters();
            parameters.Symbols["T"] = Rows;
            model.Run(parameters);
            var output = new float[Products * Rows * N];
            for (int p = 0; p < Products; p++)
            {
                model.GetOutput<float>("y" + p, output.AsSpan(p * Rows * N, Rows * N));
            }

            return output;
        }
    }

    [Theory]
    [InlineData(300, false)]
    [InlineData(700, false)]
    [InlineData(300, true)]
    [InlineData(700, true)]
    public void NativeF16GemmMatchesTheCpu(int rows, bool swiglu)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16), "The GPU has no hand-written f16 GEMM (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        // Rows from 256 run the hand-written GEMM (single, or dual with the SiLU·mul epilogue) on the f16 copies of x and W.
        var expected = RunProjection(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, swiglu);
        var actual = RunProjection(provider.OpenDevice(info), rows, out string[] launches, swiglu);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 3e-2 + 1e-2 * Math.Abs(expected[i]), $"y[{i}]: {actual[i]} vs {expected[i]}");
        }

        // The hand-written launch ran. (Its stream-K walk on few tiles, #559, can sum in the generated GEMMs' split-K order, so equal
        // outputs do not tell the two apart.)
        Assert.Contains(launches, l => l.Contains("gemm_f16_native", StringComparison.Ordinal));
    }

    /// <summary>
    /// The prompt tiles of the hand-written f16 GEMM with tensor copies (<c>H_TMA</c>) against the asynchronous copies and the generated
    /// GEMMs: single and dual (SiLU·mul) products, batches that end inside a token tile, below and above a wave of blocks.
    /// </summary>
    [Theory]
    [InlineData(70, false)]
    [InlineData(130, true)]
    [InlineData(300, false)]
    [InlineData(700, true)]
    [InlineData(1500, false)]
    [InlineData(2048, true)]
    public void NativeF16TensorCopiesMatchTheOtherForms(int rows, bool swiglu)
    {
        var (provider, info) = NativeF16TensorCopyDevice();
        var actual = RunProjection(provider.OpenDevice(info), rows, swiglu);
        double scale = actual.Max(MathF.Abs);
        foreach (string[] features in new string[][] { [DeviceFeatures.TensorCopies], [DeviceFeatures.NativeGemmF16, DeviceFeatures.LibraryGemm] })
        {
            var options = new DeviceOptions();
            options.DisabledFeatures.UnionWith(features);
            var reference = RunProjection(provider.OpenDevice(info, options), rows, swiglu);
            for (int i = 0; i < reference.Length; i++)
            {
                Assert.True(Math.Abs(reference[i] - actual[i]) <= 1e-4 * scale, $"y[{i}]: {actual[i]} vs {reference[i]} without {string.Join(", ", features)}");
            }
        }
    }

    /// <summary>As <see cref="NativeF16TensorCopiesMatchTheOtherForms"/> for q / k / v groups and single matrices with a bias store (two and three members, member widths on 128- and 256-row tiles).</summary>
    [Theory]
    [InlineData(1100, new[] { 2048, 256, 256 }, true)]
    [InlineData(1100, new[] { 2048, 256, 256 }, false)]
    [InlineData(300, new[] { 2048, 512 }, false)]
    [InlineData(700, new[] { 1152, 128, 128 }, false)]
    [InlineData(1500, new[] { 2560 }, true)]
    public void NativeF16TensorCopiesMatchTheOtherFormsWithSeveralOutputs(int rows, int[] widths, bool bias)
    {
        var (provider, info) = NativeF16TensorCopyDevice();
        var actual = RunBiasProjections(provider.OpenDevice(info), rows, widths, 2048, bias);
        foreach (string[] features in new string[][] { [DeviceFeatures.TensorCopies], [DeviceFeatures.NativeGemmF16, DeviceFeatures.LibraryGemm] })
        {
            var options = new DeviceOptions();
            options.DisabledFeatures.UnionWith(features);
            var reference = RunBiasProjections(provider.OpenDevice(info, options), rows, widths, 2048, bias);
            for (int o = 0; o < widths.Length; o++)
            {
                double scale = actual[o].Max(MathF.Abs);
                for (int i = 0; i < actual[o].Length; i++)
                {
                    Assert.True(Math.Abs(reference[o][i] - actual[o][i]) <= 1e-4 * scale,
                        $"y{o}[{i}]: {actual[o][i]} vs {reference[o][i]} without {string.Join(", ", features)}");
                }
            }
        }
    }

    /// <summary>
    /// The entries of the CUDA C++ kernels have no preprocessor directive between <c>extern "C"</c> and the opening brace, where
    /// <see cref="NvrtcTranslator.WaitForPrevious"/> inserts the wait for the previous launch: a brace per branch would leave the other
    /// branches without it (#500: gemm_f16_native's asynchronous copies read their inputs too early). The f16 GEMM gets that wait, so its
    /// source, comments included, must not look like one that waits itself.
    /// </summary>
    [Fact]
    public void KernelEntriesTakeTheWaitForThePreviousLaunch()
    {
        var assembly = typeof(SlangCompiler).Assembly;
        string[] kernels = [.. assembly.GetManifestResourceNames().Where(n => n.EndsWith(".cu", StringComparison.Ordinal))];
        Assert.NotEmpty(kernels);
        bool f16 = false;
        foreach (string kernel in kernels)
        {
            using var reader = new System.IO.StreamReader(assembly.GetManifestResourceStream(kernel)!);
            string source = reader.ReadToEnd();
            foreach (System.Text.RegularExpressions.Match entry in System.Text.RegularExpressions.Regex.Matches(source, @"extern\s+""C""\s+__global__[^{;]*\{"))
            {
                Assert.False(entry.Value.Contains("\n#", StringComparison.Ordinal), $"{kernel}: directive inside a kernel entry");
            }

            if (kernel.EndsWith("gemm_f16_native.cu", StringComparison.Ordinal))
            {
                f16 = true;
                Assert.True(NvrtcTranslator.WaitForPrevious(ref source));
                Assert.Contains("asm volatile(\"griddepcontrol.wait;", source, StringComparison.Ordinal);
            }
        }

        Assert.True(f16);
    }

    /// <summary>
    /// The dual f16 GEMM with tensor copies (<c>H_TMA</c>) at Gemma 4 26B-A4B's dense MLP (gate / up [2816 -> 2112] x 2 on BF16 weights,
    /// GELU (tanh) · up, 512 rows) gives the same bits run after run while another model's launches share the SMs: two models on two
    /// threads, each run compared with the model's first run. The kernel used to release a ring stage to the next tensor copy without the
    /// proxy fence after its fragment loads, so where other kernels slowed the loads (the model's experts beside its dense MLP) a copy now
    /// and then landed first and a warp multiplied the next K step's values: whole 16 x 32 output fragments wrong, prompt logits that
    /// differed from run to run (#1438).
    /// </summary>
    [Fact]
    public void NativeF16TensorCopiesRepeatBitForBitBesideOtherLaunches()
    {
        var (provider, info) = NativeF16TensorCopyDevice();
        using var device = provider.OpenDevice(info);
        const int Rows = 512;
        const int K = 2816;
        const int N = 2112;
        // Dual products per run (one chain in the captured step), so that the two models' launches overlap often.
        const int Products = 4;
        const int Norms = 8;
        var models = new (CompiledModel Model, float[] Expected)[2];
        try
        {
            for (int m = 0; m < models.Length; m++)
            {
                var tg = new TG($"cuda-f16-tma-repeat-{m}");
                var x = tg.InF("x", TG.T, K);
                // An independent branch the step runs beside the dual products, as the expert branch's row norms beside the dense MLP:
                // a chain of RMS norms (small blocks that share the SMs with the GEMM's persistent blocks).
                var z = tg.InF("z", TG.T, K);
                for (int p = 0; p < Products; p++)
                {
                    var gate = tg.B.MatMul(x, tg.RandW($"gate{m}.{p}", DataType.BF16, 0.05f, N, K));
                    var up = tg.B.MatMul(x, tg.RandW($"up{m}.{p}", DataType.BF16, 0.05f, N, K));
                    tg.B.Output("y" + p, tg.B.Mul(tg.B.Unary("GeluTanh", gate), up));
                    for (int r = 0; r < Norms; r++)
                    {
                        z = tg.B.RmsNorm(tg.B.Scale(z, 1.5f, 0.25f), tg.RandW($"n{m}.{p}.{r}", DataType.F32, 1f, K), 1e-6f);
                    }

                    tg.B.Output("v" + p, z);
                }

                var graph = tg.B.Build();
                var model = CompiledModel.Compile(graph, new PlacementOptions
                {
                    Devices = [new DeviceSlot { Device = device }],
                    Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows },
                    DeviceReserveBytes = 0,
                });
                var input = new float[Rows * K];
                for (int i = 0; i < input.Length; i++)
                {
                    input[i] = MathF.Sin(i * (0.37f + 0.11f * m));
                }

                model.SetInput(graph.Inputs[0], System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
                model.SetInput(graph.Inputs[1], System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
                models[m] = (model, RunOnce(model));
            }

            // The products ran on the hand-written GEMM (its profile label), not on a fallback.
            var segments = models[0].Model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in segments)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            RunOnce(models[0].Model);
            Assert.Contains(segments.SelectMany(s => s.ProfileData.Keys), l => l.Contains("gemm_f16_native", StringComparison.Ordinal));
            foreach (var segment in segments)
            {
                segment.Profile = false;
            }

            var errors = new System.Collections.Concurrent.ConcurrentQueue<string>();
            var threads = models.Select((entry, m) => new Thread(() =>
            {
                try
                {
                    for (int run = 0; run < 200; run++)
                    {
                        var actual = RunOnce(entry.Model);
                        int differing = actual.Where((v, i) => v != entry.Expected[i]).Count();
                        if (differing > 0)
                        {
                            errors.Enqueue($"model {m}, run {run}: {differing} of {actual.Length} outputs differ from the model's first run");
                        }
                    }
                }
                catch (Exception e)
                {
                    errors.Enqueue($"model {m}: {e}");
                }
            })).ToArray();
            foreach (var thread in threads)
            {
                thread.Start();
            }

            foreach (var thread in threads)
            {
                thread.Join();
            }

            Assert.Empty(errors);
        }
        finally
        {
            foreach (var entry in models)
            {
                entry.Model?.Dispose();
            }
        }

        static float[] RunOnce(CompiledModel model)
        {
            var parameters = new RunParameters();
            parameters.Symbols["T"] = Rows;
            model.Run(parameters);
            var output = new float[Products * Rows * N];
            for (int p = 0; p < Products; p++)
            {
                model.GetOutput<float>("y" + p, output.AsSpan(p * Rows * N, Rows * N));
            }

            return output;
        }
    }

    private static (CudaProvider Provider, DeviceInfo Info) NativeF16TensorCopyDevice()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16) && info.Features.Contains(DeviceFeatures.TensorCopies),
            "The GPU has no hand-written f16 GEMM with tensor copies (compute capability below 9.0).");
        return (provider, info);
    }

    [Theory]
    [InlineData(40, false)]
    [InlineData(64, true)]
    [InlineData(100, false)]
    [InlineData(300, false)]
    [InlineData(100, true)]
    [InlineData(700, true)]
    [InlineData(1500, false)]
    [InlineData(1500, true)]
    public void NativeFp8GemmMatchesTheCpu(int rows, bool swiglu)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmFp8), "The GPU has no hand-written FP8 GEMM (compute capability below 8.9).");
        var cpuProvider = new Cpu.CpuProvider();

        // From 32 rows the hand-written GEMM serves (its decode form, 64-row weight tiles, at 40 and 64 rows; 64-row tiles at 100 rows, 128-row tiles at 700 dual and 1500 for these shapes on
        // 82 SMs; the 128-row tiles take the tensor-copy form where the GPU has it, and a dual pair there takes its single GEMMs' 64-row
        // tiles at 700 rows, #144), reading the
        // 128-row weight groups and the dense scale copy of the E4M3 activations. The activations are values that the per-128 E4M3
        // quantization represents exactly, so the CPU's f32 product differs by the summation order only.
        var expected = RunProjection(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, swiglu, DataType.F8E4M3_B128);
        var actual = RunProjection(provider.OpenDevice(info, F32Scales()), rows, swiglu, DataType.F8E4M3_B128);
        double scale = expected.Max(MathF.Abs);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-3 * scale, $"y[{i}]: {actual[i]} vs {expected[i]}");
        }

        // The generated fp8 GEMM on the same layout (feature off: the split rows of the phase-2 kernels) gives the same products
        // within the accumulation order.
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmFp8);
        var reference = RunProjection(provider.OpenDevice(info, generated), rows, swiglu, DataType.F8E4M3_B128);
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(Math.Abs(reference[i] - actual[i]) <= 1e-4 * scale, $"y[{i}]: {actual[i]} vs the generated GEMM's {reference[i]}");
        }

        // The warp-specialized form with tensor copies (128-row tiles, from compute capability 9.0) sums like the per-thread copies'
        // kernel: bit for bit the same results.
        if (info.Features.Contains(DeviceFeatures.TensorCopies))
        {
            var copies = new DeviceOptions();
            copies.DisabledFeatures.Add(DeviceFeatures.TensorCopies);
            Assert.Equal(RunProjection(provider.OpenDevice(info, copies), rows, swiglu, DataType.F8E4M3_B128), actual);
        }
    }

    [Theory]
    [InlineData(16)]
    [InlineData(40)]
    [InlineData(150)]
    [InlineData(700)]
    public void NativeMoeGemmMatchesTheCpu(int tokens)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmMoe), "The GPU has no hand-written grouped MXFP4 GEMM (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        // A gpt-oss-style expert block on MXFP4 experts: 8 routed rows per expert on average (the 32-row decode tiles, 128-row dual
        // tiles at four stages), 20 (the short 64-row tiles, two blocks per
        // SM; the skew gives some experts more than one), 75 / 350 (one to three 128-row tiles, the last partial), the fused gate / up halves with bias rows and SiLU·mul in the dual store (192 outputs: a partial column tile),
        // the down product with bias and router weight in its store, K = 576 (nine 64-value steps).
        var expected = RunExpertBlock(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), tokens);
        var actual = RunExpertBlock(provider.OpenDevice(info), tokens);
        double scale = expected.Max(MathF.Abs);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-2 * scale, $"y[{i}]: {actual[i]} vs {expected[i]}");
        }

        // The generated grouped GEMM (gemm_cm2) decodes the same halves and sums the same 16-value MMAs in the same order: the same
        // outputs. At up to 12 items per expert it is the expert-grouped skinny GEMM instead, which sums K in four interleaved parts:
        // the same products in another order.
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmMoe);
        var reference = RunExpertBlock(provider.OpenDevice(info, generated), tokens);
        double tolerance = tokens * 4 <= 12 * 8 ? 2e-3 : 1e-5;
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(Math.Abs(reference[i] - actual[i]) <= tolerance * scale, $"y[{i}]: {actual[i]} vs the generated GEMM's {reference[i]}");
        }
    }

    /// <summary>
    /// Q4Z_G128 experts at prompt sizes on the expert-grouped int8 MMA GEMM (<c>gemm_mmq_native.cu</c> MQN_MOE, #1455): hidden size 768,
    /// expert size 512 (both multiples of 256), the fused gate / up halves with bias rows and the biased down product, and the separate
    /// gate / up matrices without biases. 64 tokens: 32 items per expert on average (the int8 GEMM's first step size with 8 experts),
    /// 300 / 1,000: several 128-row routing tiles for the low experts, partial tiles for the others. x and the gated products are
    /// quantized to q8_1 rows (as the dense int8 GEMMs), hence the CPU tolerance of the f16 forms.
    /// </summary>
    [Theory]
    [InlineData(64, false)]
    [InlineData(300, false)]
    [InlineData(1000, false)]
    [InlineData(64, true)]
    [InlineData(1000, true)]
    public void NativeQ4zMoeInt8GemmMatchesTheCpu(int tokens, bool separate)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        // The int8 form is the default where the int8 GEMM is preferred (GeForce Ada) and, for Q4Z_G128 experts, on GeForce Blackwell (#1581).
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmMoe) && (info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred)
            || (info.Features.Contains(DeviceFeatures.NativeGemmInt8) && info.Features.Contains(DeviceFeatures.HalfRateF32Accumulation))),
            "The GPU does not take the int8 MMA GEMM for Q4Z_G128 experts by default (GeForce Ada / Blackwell).");
        var cpuProvider = new Cpu.CpuProvider();

        var expected = RunExpertBlock(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), tokens, DataType.Q4Z_G128, separate, 768, 512);
        var launches = new List<string>();
        var actual = RunExpertBlock(provider.OpenDevice(info), tokens, DataType.Q4Z_G128, separate, 768, 512, launches);
        Assert.True(launches.Count(l => l.Contains("native mmq", StringComparison.Ordinal)) >= 2,
            $"the expert products did not run the int8 MMA GEMM: {string.Join(", ", launches)}");
        // The gate / up launch stores the down projection's q8_1 rows (no quantize launch over its f32 rows).
        Assert.True(launches.Any(l => l.Contains("native mmq +q8", StringComparison.Ordinal)), string.Join(" | ", launches));
        double scale = expected.Max(MathF.Abs);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-2 * scale, $"y[{i}]: {actual[i]} vs {expected[i]}");
        }
    }

    /// <summary>
    /// K-quant (GGUF Q4_K / Q5_K) and Q4Z_G32 experts at prompt sizes on the expert-grouped int8 MMA GEMM (#1580): they have no
    /// hand-written grouped f16 GEMM, so the int8 launches take over batches of gemm_cm2 (its 128-row routing tiles) from the first
    /// count above the per-item matvec and the skinny GEMM (20 tokens: 10 items per expert). Q6_K (#1641) on its own raw ring, alone and
    /// as the down projection after Q4_K gate / up ("Q4_K+Q6_K", as in GGUF Q4_K_M checkpoints). Shapes and tolerance as
    /// <see cref="NativeQ4zMoeInt8GemmMatchesTheCpu"/>.
    /// </summary>
    [Theory]
    [InlineData("Q4_K", 20, false)]
    [InlineData("Q4_K", 64, false)]
    [InlineData("Q4_K", 1000, false)]
    [InlineData("Q4_K", 300, true)]
    [InlineData("Q5_K", 300, false)]
    [InlineData("Q5_K", 1000, true)]
    [InlineData("Q4Z_G32", 300, true)]
    [InlineData("Q6_K", 300, false)]
    [InlineData("Q4_K+Q6_K", 64, true)]
    [InlineData("Q4_K+Q6_K", 1000, true)]
    [InlineData("Q4_K+Q6_K", 300, false)]
    public void NativeKQuantMoeInt8GemmMatchesTheCpu(string format, int tokens, bool separate)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        // The int8 form is the default where the int8 GEMM is preferred (GeForce Ada) and on GeForce Blackwell (int8 GEMM, half-rate f32
        // accumulation; #1684).
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred)
            || (info.Features.Contains(DeviceFeatures.NativeGemmInt8) && info.Features.Contains(DeviceFeatures.HalfRateF32Accumulation)),
            "The GPU does not take the int8 MMA GEMM for K-quant experts by default (GeForce Ada / Blackwell).");
        // "Q4_K+Q6_K": gate / up Q4_K, down Q6_K, as GGUF Q4_K_M MoE checkpoints keep half their down projections (#1641).
        string[] formats = format.Split('+');
        static DataType Parse(string f) => f switch { "Q4_K" => DataType.Q4_K, "Q5_K" => DataType.Q5_K, "Q6_K" => DataType.Q6_K, _ => DataType.Q4Z_G32 };
        var type = Parse(formats[0]);
        var downType = Parse(formats[^1]);
        var cpuProvider = new Cpu.CpuProvider();

        var expected = RunExpertBlock(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), tokens, type, separate, 768, 512, downType: downType);
        var launches = new List<string>();
        var actual = RunExpertBlock(provider.OpenDevice(info), tokens, type, separate, 768, 512, launches, downType);
        // The down projection's own format on the int8 GEMM (Q6_K: not gemm_cm2).
        Assert.True(launches.Any(l => l.Contains($"[8x512→768] {downType.Name} ", StringComparison.Ordinal) && l.Contains("native mmq", StringComparison.Ordinal)),
            string.Join(" | ", launches));
        Assert.True(launches.Count(l => l.Contains("native mmq", StringComparison.Ordinal)) >= 2,
            $"the expert products did not run the int8 MMA GEMM: {string.Join(", ", launches)}");
        Assert.True(launches.Any(l => l.Contains("native mmq +q8", StringComparison.Ordinal)), string.Join(" | ", launches));
        // One routing for the block: the separate up product (the dual gate / up launch's partner) tiles as the dual launch did, so
        // neither it nor the down projection routes again (#1684).
        Assert.True(launches.Count(l => l.StartsWith("moe-route", StringComparison.Ordinal)) == 1, string.Join(" | ", launches));
        double scale = expected.Max(MathF.Abs);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-2 * scale, $"y[{i}]: {actual[i]} vs {expected[i]}");
        }
    }

    /// <summary>
    /// Batched decode of K-quant experts (#1642, #1658): up to <c>IntDotBeforeInt8Items</c> (80 items but at most 1.25 per expert, at least
    /// half the expert count) the per-item int-dot matvec serves the step, from the next item count the expert-grouped int8 MMA GEMM, never
    /// the skinny GEMM's staged path (which took up to one item per expert before #1642). 4 slots: 64 experts at 20 tokens (80 items, the
    /// matvec's last count) and 21 / 24 / 32 tokens (1.3 / 1.5 / 2 items per expert), 128 experts at 21 tokens (0.66 per expert); separate
    /// gate / up and the fused gate_up halves.
    /// </summary>
    [Theory]
    [InlineData("Q4_K", 20, true, 64, false)]
    [InlineData("Q4_K", 21, true, 64, true)]
    [InlineData("Q4_K", 24, false, 64, true)]
    [InlineData("Q5_K", 32, true, 64, true)]
    [InlineData("Q4_K+Q6_K", 21, true, 128, true)]
    public void KQuantMoeDecodeAboveTheMatvecTakesTheInt8Gemm(string format, int tokens, bool separate, int experts, bool int8)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred), "The GPU does not prefer the int8 MMA GEMM (GeForce Ada).");
        string[] formats = format.Split('+');
        static DataType Parse(string f) => f switch { "Q4_K" => DataType.Q4_K, "Q5_K" => DataType.Q5_K, _ => DataType.Q6_K };
        var type = Parse(formats[0]);
        var downType = Parse(formats[^1]);
        var cpuProvider = new Cpu.CpuProvider();

        var expected = RunExpertBlock(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), tokens, type, separate, 768, 512, downType: downType, experts: experts);
        var launches = new List<string>();
        var actual = RunExpertBlock(provider.OpenDevice(info), tokens, type, separate, 768, 512, launches, downType, experts: experts);
        if (int8)
        {
            Assert.True(launches.Count(l => l.Contains("native mmq", StringComparison.Ordinal)) >= 2,
                $"the expert products did not run the int8 MMA GEMM: {string.Join(" | ", launches)}");
        }
        else
        {
            Assert.DoesNotContain(launches, l => l.Contains("native mmq", StringComparison.Ordinal));
            Assert.True(launches.Count(l => l.Contains("int-dot", StringComparison.Ordinal)) >= 2,
                $"the expert products did not run the per-item matvec: {string.Join(" | ", launches)}");
        }

        Assert.DoesNotContain(launches, l => l.Contains("skinny", StringComparison.Ordinal));
        double scale = expected.Max(MathF.Abs);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-2 * scale, $"y[{i}]: {actual[i]} vs {expected[i]}");
        }
    }

    /// <summary>
    /// <see cref="NativeMoeGemmMatchesTheCpu"/> on Q4Z_G128 experts (GPTQ / AWQ int4 with zero points, #1447): the fused gate / up halves
    /// with bias rows and the biased down product (K = 640 and 384: five and three 128-value groups, so the K steps alternate between
    /// the two slots of the d / z ring), and the separate gate / up matrices of Qwen3-MoE checkpoints without biases. 16 tokens: 8 items
    /// per expert (32-row tiles), 40 and more: 64-row tiles. The generated grouped GEMMs (gemm_cm2, the skinny GEMM up to 12 items per
    /// expert) decode the same halves.
    /// </summary>
    [Theory]
    [InlineData(16, false)]
    [InlineData(40, false)]
    [InlineData(150, false)]
    [InlineData(700, false)]
    [InlineData(16, true)]
    [InlineData(150, true)]
    [InlineData(700, true)]
    public void NativeQ4zMoeGemmMatchesTheCpu(int tokens, bool separate)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmMoe), "The GPU has no hand-written grouped GEMM (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        var expected = RunExpertBlock(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), tokens, DataType.Q4Z_G128, separate);
        var actual = RunExpertBlock(provider.OpenDevice(info), tokens, DataType.Q4Z_G128, separate);
        double scale = expected.Max(MathF.Abs);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-2 * scale, $"y[{i}]: {actual[i]} vs {expected[i]}");
        }

        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmMoe);
        var reference = RunExpertBlock(provider.OpenDevice(info, generated), tokens, DataType.Q4Z_G128, separate);
        double tolerance = tokens * 4 <= 12 * 8 ? 2e-3 : 1e-5;
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(Math.Abs(reference[i] - actual[i]) <= tolerance * scale, $"y[{i}]: {actual[i]} vs the generated GEMM's {reference[i]}");
        }
    }

    [Theory]
    [InlineData(16)]
    [InlineData(32)]
    [InlineData(48)]
    [InlineData(64)]
    public void NativeFp8MultiGemmMatchesTheCpu(int rows)
    {
        AssertMultiGemmMatchesTheCpu(rows, [512, 128, 128], 1024, 256);
    }

    /// <summary>
    /// The tensor-copy form's multi-output launch at prompt sizes (128-row token tiles): two members of 10,240 and 6,144 outputs over
    /// K = 5,120 (a gated attention's q / gate projection) and three members of q / k / v widths.
    /// </summary>
    [Theory]
    [InlineData(300, new[] { 10240, 6144 }, 5120)]
    [InlineData(300, new[] { 1280, 768 }, 1024)]
    [InlineData(300, new[] { 1024, 256, 256 }, 1024)]
    public void NativeFp8MultiGemmPromptRowsMatchTheCpu(int rows, int[] widths, int k)
    {
        AssertMultiGemmMatchesTheCpu(rows, widths, k, 512);
    }

    /// <summary>
    /// The tensor-copy FP8 GEMM gives the same bits on every run of one compiled step: the two-member multi-output launch of a gated
    /// attention's q / gate projection (10,240 + 6,144 outputs, K = 5,120, 128 x 128 scale blocks) at 512 rows, on activations that differ
    /// per row and K block.
    /// Its computing warps used to release a stage without the proxy fence before the next tensor copy into it, and a few percent of
    /// the launches then read one 16-byte row of the next K block's codes (benchmarks.md section 93).
    /// </summary>
    [Fact]
    public void NativeFp8MultiGemmRepeatsBitForBit()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmFp8) && info.Features.Contains(DeviceFeatures.TensorCopies),
            "The GPU has no FP8 GEMM with tensor copies (compute capability below 9.0).");
        const int rows = 512, k = 5120, runs = 300;
        int[] widths = [10240, 6144];
        using var device = provider.OpenDevice(info);
        var tg = new TG("cuda-multi-gemm-repeat");
        var x = tg.InF("x", TG.T, k);
        for (int o = 0; o < widths.Length; o++)
        {
            // 128 x 128 scale blocks (every block's scale shared by a 128-row group, F8N_WUNI): the form whose shorter promotion raced.
            var raw = Rnd.WeightBytes(DataType.F8E4M3_B128, (long)widths[o] * k, 40 + o, 0.05f);
            long rowBytes = k / 128 * 132;
            for (long r = 0; r < widths[o]; r++)
            {
                for (long b = 0; b < k / 128; b++)
                {
                    Array.Copy(raw, r / 128 * 128 * rowBytes + b * 132, raw, r * rowBytes + b * 132, 4);
                }
            }

            string name = "w" + o;
            tg.Weights[name] = new WeightInfo { Name = name, Type = DataType.F8E4M3_B128, Shape = new Shape(widths[o], k), Source = new MemSource(raw), ScaleRowBlock = 128 };
            tg.B.Output("y" + o, tg.B.MatMul(x, tg.B.Weight(name)));
        }

        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = rows, ContextLength = rows },
            DeviceReserveBytes = 0,
        });
        var input = new float[rows * k];
        var random = new Random(7);
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = (float)(random.NextDouble() * 2 - 1);
        }

        model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        var first = new float[widths.Length][];
        var again = new float[widths.Length][];
        for (int o = 0; o < widths.Length; o++)
        {
            first[o] = new float[rows * widths[o]];
            again[o] = new float[rows * widths[o]];
        }

        model.Run(parameters);
        for (int o = 0; o < widths.Length; o++)
        {
            model.GetOutput<float>("y" + o, first[o]);
        }

        int differing = 0;
        for (int run = 1; run < runs; run++)
        {
            model.Run(parameters);
            bool same = true;
            for (int o = 0; o < widths.Length; o++)
            {
                model.GetOutput<float>("y" + o, again[o]);
                same &= first[o].AsSpan().SequenceEqual(again[o]);
            }

            differing += same ? 0 : 1;
        }

        Assert.Equal(0, differing);
    }

    /// <summary>
    /// Device options for the FP8 GEMM's f32-scale path, which the CPU references model: the block-scaled mode (the default where the device
    /// has <see cref="DeviceFeatures.BlockScaledFp8"/>) requantizes the weights to power-of-two scales and is checked by the Vulkan.Tests
    /// class <c>Fp8BlockScaledTests</c> against its own reference.
    /// </summary>
    private static DeviceOptions F32Scales()
    {
        var options = new DeviceOptions();
        options.DisabledFeatures.Add(DeviceFeatures.BlockScaledFp8);
        return options;
    }

    private static void AssertMultiGemmMatchesTheCpu(int rows, int[] widths, int k, int maxTokens)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmFp8), "The GPU has no hand-written FP8 GEMM (compute capability below 8.9).");
        var cpuProvider = new Cpu.CpuProvider();

        // Three FP8 projections of the same activations (q / k / v: 512 + 128 + 128 outputs) at decode sizes run as one multi-output
        // launch of the hand-written GEMM's decode form (32-row token tiles up to 32 rows), each 64-row weight tile in one member's
        // matrix and stored to its output.
        var expected = RunMultiProjection(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, widths, k, maxTokens);
        var actual = RunMultiProjection(provider.OpenDevice(info, F32Scales()), rows, widths, k, maxTokens);
        // The same launch again gives the same bits (the tile walk, the copies and the stores do not race).
        for (int run = 0; run < 3; run++)
        {
            var again = RunMultiProjection(provider.OpenDevice(info, F32Scales()), rows, widths, k, maxTokens);
            for (int o = 0; o < actual.Length; o++)
            {
                Assert.Equal(actual[o], again[o]);
            }
        }

        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmFp8);
        var reference = RunMultiProjection(provider.OpenDevice(info, generated), rows, widths, k, maxTokens);
        for (int o = 0; o < expected.Length; o++)
        {
            double scale = expected[o].Max(MathF.Abs);
            for (int i = 0; i < expected[o].Length; i++)
            {
                Assert.True(Math.Abs(expected[o][i] - actual[o][i]) <= 1e-3 * scale, $"y{o}[{i}]: {actual[o][i]} vs {expected[o][i]}");
                // Below 17 rows the generated path is the skinny GEMM on f16 activations, not E4M3 ones.
                Assert.True(rows < 17 || Math.Abs(reference[o][i] - actual[o][i]) <= 1e-4 * scale, $"y{o}[{i}]: {actual[o][i]} vs the generated GEMM's {reference[o][i]}");
            }
        }
    }

    [Theory]
    [InlineData(40, false)]
    [InlineData(64, false)]
    [InlineData(40, true)]
    [InlineData(64, true)]
    public void NativeF16DecodeGemmMatchesTheCpu(int rows, bool multi)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16), "The GPU has no hand-written f16 GEMM (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        // bf16 projections with bias rows at decode sizes (one projection, or q / k / v: 2048 + 256 + 256 outputs) run on the decode form
        // of the hand-written f16 GEMM (no K split; the multi-output form's weight tiles each in one member's matrix), the bias in the store.
        int[] widths = multi ? [2048, 256, 256] : [2560];
        var expected = RunBiasProjections(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, widths);
        var actual = RunBiasProjections(provider.OpenDevice(info), rows, widths);
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmF16);
        var reference = RunBiasProjections(provider.OpenDevice(info, generated), rows, widths);
        for (int o = 0; o < expected.Length; o++)
        {
            double scale = expected[o].Max(MathF.Abs);
            for (int i = 0; i < expected[o].Length; i++)
            {
                Assert.True(Math.Abs(expected[o][i] - actual[o][i]) <= 2e-3 * scale, $"y{o}[{i}]: {actual[o][i]} vs {expected[o][i]}");
                Assert.True(Math.Abs(reference[o][i] - actual[o][i]) <= 1e-4 * scale, $"y{o}[{i}]: {actual[o][i]} vs the generated GEMM's {reference[o][i]}");
            }
        }
    }

    /// <summary>
    /// The narrow form of the hand-written f16 GEMM (#1283): prompt batches of narrow bf16 products (96 outputs, as Qwen3.8's merged β / α
    /// product, or 40, which ends inside a 32-row weight tile) that gemm_cm2 would split over K run on the decode form's 64 x 32 tiles with
    /// no K split, the bias in the store; batches that end inside a token tile included.
    /// </summary>
    [Theory]
    [InlineData(2048, 96, true)]
    [InlineData(2000, 96, false)]
    [InlineData(2000, 40, true)]
    public void NativeF16NarrowGemmMatchesTheCpu(int rows, int width, bool bias)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16), "The GPU has no hand-written f16 GEMM (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        int[] widths = [width];
        var expected = RunBiasProjections(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, widths, maxTokens: 2048, bias: bias);
        var launches = new List<string>();
        var actual = RunBiasProjections(provider.OpenDevice(info), rows, widths, maxTokens: 2048, bias: bias, launches: launches);
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmF16);
        var reference = RunBiasProjections(provider.OpenDevice(info, generated), rows, widths, maxTokens: 2048, bias: bias);
        Assert.Contains(launches, l => l.Contains("native narrow", StringComparison.Ordinal));
        Assert.DoesNotContain(launches, l => l.Contains("split-k", StringComparison.Ordinal));
        double scale = expected[0].Max(MathF.Abs);
        for (int i = 0; i < expected[0].Length; i++)
        {
            Assert.True(Math.Abs(expected[0][i] - actual[0][i]) <= 2e-3 * scale, $"y[{i}]: {actual[0][i]} vs {expected[0][i]}");
            Assert.True(Math.Abs(reference[0][i] - actual[0][i]) <= 1e-4 * scale, $"y[{i}]: {actual[0][i]} vs the generated GEMM's {reference[0][i]}");
        }
    }

    /// <summary>
    /// Odd output widths (#1857): GLiNER's token-level scorer ends in a [2048 → 3] (+ bias) f16 product, whose rows of 3 floats the narrow
    /// form's 8-byte pair stores cannot address ("misaligned address", device lost). Odd widths stay on gemm_cm2 at every batch size, and
    /// the results match the CPU and the generated GEMM.
    /// </summary>
    [Theory]
    [InlineData(2048, 3, true)]
    [InlineData(1000, 3, true)]
    [InlineData(128, 5, false)]
    [InlineData(48, 3, true)]
    public void NativeF16GemmLeavesOddWidthsToTheGeneratedGemm(int rows, int width, bool bias)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16), "The GPU has no hand-written f16 GEMM (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        int[] widths = [width];
        var expected = RunBiasProjections(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, widths, maxTokens: 2048, bias: bias, k: 2048, weightType: DataType.F16);
        var launches = new List<string>();
        var actual = RunBiasProjections(provider.OpenDevice(info), rows, widths, maxTokens: 2048, bias: bias, launches: launches, k: 2048, weightType: DataType.F16);
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmF16);
        var reference = RunBiasProjections(provider.OpenDevice(info, generated), rows, widths, maxTokens: 2048, bias: bias, k: 2048, weightType: DataType.F16);
        Assert.DoesNotContain(launches, l => l.Contains(" native", StringComparison.Ordinal));
        double scale = expected[0].Max(MathF.Abs);
        for (int i = 0; i < expected[0].Length; i++)
        {
            Assert.True(Math.Abs(expected[0][i] - actual[0][i]) <= 2e-3 * scale, $"y[{i}]: {actual[0][i]} vs {expected[0][i]}");
            Assert.True(Math.Abs(reference[0][i] - actual[0][i]) <= 1e-4 * scale, $"y[{i}]: {actual[0][i]} vs the generated GEMM's {reference[0][i]}");
        }
    }

    /// <summary>
    /// The narrow form's accuracy (#1349) at the MoE router's shape (Qwen3-30B-A3B's [2048 → 128] f16 router at 1,024-2,048-row prompt
    /// steps), Qwen3.8's β / α [5120 → 96] and [1024 → 32]: x and W hold values that f16 (and bf16) represent exactly, so every product
    /// is exact and the GPU forms differ from the exact sums only by their f32 accumulation. The narrow form (K chunks of its tensor-core
    /// accumulator) and gemm_cm2's split-K (the generated GEMM) both stay within accumulation rounding of the double-precision sums, and
    /// the narrow form's rms error is at most split-K's. With <paramref name="normed"/> x comes from an RmsNorm (a row-ranged f16 copy on
    /// the producer side, rows past 2^15 scaled, as the router's input) and the two forms are compared against each other only.
    /// [5120 → 96] runs at 2,560 rows (#1821): at 2,048 its 96 narrow blocks (80 K steps) tie with split-K's 128 tiles · 80 / SMs + 24 on
    /// 170-188 SMs (RTX 5090 23.9 vs 24.3 µs), so the estimate picks split-K on the 188-SM RTX PRO 6000; at 2,560 rows split-K is
    /// 124 / 99 / 92 steps on 128 / 170 / 188 SMs and the narrow form runs on all of them (RTX 5090 24.1 vs 25.2 µs).
    /// </summary>
    [Theory]
    [InlineData(2048, 2048, 128, false)]
    [InlineData(1024, 2048, 128, false)]
    [InlineData(2000, 2048, 128, false)]
    [InlineData(2560, 5120, 96, false)]
    [InlineData(1024, 1024, 32, false)]
    [InlineData(2048, 2048, 128, true)]
    public void NativeF16NarrowRouterGemmMatchesExactSums(int rows, int K, int N, bool normed)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmF16), "The GPU has no hand-written f16 GEMM (compute capability below 8.0).");
        var rnd = new Random(1349);
        // x: normal values rounded to f16; W: normal values rounded to bf16 (at least 2^-12 in magnitude, so f16 holds them exactly too).
        double Normal() => Math.Sqrt(-2 * Math.Log(1 - rnd.NextDouble())) * Math.Cos(2 * Math.PI * rnd.NextDouble());
        var x = new float[rows * K];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (float)(Half)(2 * Normal());
        }

        if (normed)
        {
            // A spike in a few rows that the norm's gain (1024 at column 7) carries past 2^15, so those rows of its f16 copy are scaled.
            for (int t = 5; t < rows; t += 97)
            {
                x[t * K + 7] = 1000f;
            }
        }

        var w = new float[N * K];
        for (int i = 0; i < w.Length; i++)
        {
            float v = BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits((float)(0.02 * Normal())) & 0xFFFF0000u);
            w[i] = MathF.Abs(v) < 1f / 4096 ? MathF.CopySign(1f / 4096, v) : v;
        }

        var launches = new List<string>();
        var narrow = RunRouterProjection(provider.OpenDevice(info), x, w, rows, K, N, normed, launches);
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmF16);
        var splitLaunches = new List<string>();
        var split = RunRouterProjection(provider.OpenDevice(info, generated), x, w, rows, K, N, normed, splitLaunches);
        Assert.Contains(launches, l => l.Contains("native narrow", StringComparison.Ordinal));
        Assert.DoesNotContain(splitLaunches, l => l.Contains("native", StringComparison.Ordinal));
        if (normed)
        {
            // Same f16 copy of x, same products: the forms differ by accumulation order only.
            for (int i = 0; i < narrow.Length; i++)
            {
                double magnitude = Math.Max(Math.Abs(split[i]), 1.0);
                Assert.True(Math.Abs(narrow[i] - split[i]) <= 1e-5 * magnitude * Math.Sqrt(K), $"y[{i}]: narrow {narrow[i]} vs split-K {split[i]}");
            }

            return;
        }

        double narrowWorst = 0, splitWorst = 0, narrowSquares = 0, splitSquares = 0;
        for (int t = 0; t < rows; t++)
        {
            for (int n = 0; n < N; n++)
            {
                double exact = 0, l1 = 0;
                for (int k = 0; k < K; k++)
                {
                    double product = (double)x[t * K + k] * w[n * K + k];
                    exact += product;
                    l1 += Math.Abs(product);
                }

                // Accumulation rounding: each f32 addition errs by at most half an ulp of the running sum (bounded by the L1 sum).
                double narrowError = Math.Abs(narrow[t * N + n] - exact) / l1, splitError = Math.Abs(split[t * N + n] - exact) / l1;
                narrowWorst = Math.Max(narrowWorst, narrowError);
                splitWorst = Math.Max(splitWorst, splitError);
                narrowSquares += narrowError * narrowError;
                splitSquares += splitError * splitError;
                Assert.True(narrowError <= 1e-5, $"y[{t}, {n}]: narrow {narrow[t * N + n]} vs exact {exact} (L1 {l1})");
                Assert.True(splitError <= 1e-5, $"y[{t}, {n}]: split-K {split[t * N + n]} vs exact {exact} (L1 {l1})");
            }
        }

        int differ = 0;
        for (int i = 0; i < narrow.Length; i++)
        {
            differ += narrow[i] != split[i] ? 1 : 0;
        }

        double narrowRms = Math.Sqrt(narrowSquares / (rows * N)), splitRms = Math.Sqrt(splitSquares / (rows * N));
        TestContext.Current.SendDiagnosticMessage(
            $"[{K} -> {N}] x {rows} rows, {differ} differ from split-K, |y - exact| / L1: narrow max {narrowWorst:E2} rms {narrowRms:E2}, " +
            $"split-K max {splitWorst:E2} rms {splitRms:E2}");
        // One tensor-core accumulator over the whole K (before #1349) drifts to 5-15x split-K's rms error; the K chunks keep it at most there.
        Assert.True(narrowRms <= 1.05 * splitRms, $"narrow rms error {narrowRms:E2} vs split-K {splitRms:E2}");
    }

    /// <summary>
    /// y = x · Wᵀ (or RmsNorm(x) · Wᵀ with <paramref name="normed"/>, a gain of 8, 1024 at column 7) for bf16 weights [<paramref name="n"/>, <paramref name="k"/>]
    /// holding <paramref name="w"/> on <paramref name="rows"/> rows of <paramref name="x"/>; the profiled launch labels go to <paramref name="launches"/>.
    /// </summary>
    private static float[] RunRouterProjection(IComputeDevice device, float[] x, float[] w, int rows, int k, int n, bool normed, List<string> launches)
    {
        using (device)
        {
            var tg = new TG("cuda-f16-router-gemm");
            var input = tg.InF("x", TG.T, k);
            var bf16 = new byte[w.Length * 2];
            for (int i = 0; i < w.Length; i++)
            {
                ushort bits = (ushort)(BitConverter.SingleToUInt32Bits(w[i]) >> 16);
                bf16[2 * i] = (byte)bits;
                bf16[2 * i + 1] = (byte)(bits >> 8);
            }

            var gain = Enumerable.Repeat(8f, k).ToArray();
            gain[7] = 1024f;
            var source = normed ? tg.B.RmsNorm(input, tg.WF("gain", gain, k), 1e-6f) : input;
            tg.B.Output("y", tg.B.MatMul(source, tg.W("w", DataType.BF16, new Shape(n, k), bf16)));
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = Math.Max(rows, 2048), ContextLength = Math.Max(rows, 2048) },
                DeviceReserveBytes = 0,
            });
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
            foreach (var segment in cuda)
            {
                launches.AddRange(segment.ProfileData.Keys);
                segment.Profile = false;
            }

            var y = new float[rows * n];
            model.GetOutput<float>("y", y);
            return y;
        }
    }

    [Theory]
    [InlineData("q4_k", 9, false)]
    [InlineData("q4_k", 32, false)]
    [InlineData("q4_k", 64, false)]
    [InlineData("q4_k", 40, true)]
    [InlineData("q5_k", 17, false)]
    [InlineData("q5_k", 40, false)]
    [InlineData("q6_k", 12, false)]
    [InlineData("q6_k", 33, false)]
    [InlineData("q6_k", 64, false)]
    [InlineData("q6_k", 20, true)]
    [InlineData("q4z_g128", 9, false)]
    [InlineData("q4z_g128", 16, false)]
    [InlineData("q4z_g128", 32, false)]
    [InlineData("q4z_g128", 16, true)]
    [InlineData("q4z_g128", 32, true)]
    [InlineData("q4z_g32", 9, false)]
    [InlineData("q4z_g32", 20, false)]
    [InlineData("q4z_g32", 32, false)]
    [InlineData("q4z_g32", 16, true)]
    [InlineData("q4z_g32", 32, true)]
    public void NativeKQuantDecodeGemmMatchesTheCpu(string format, int rows, bool multi)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmKQuant), "The GPU has no hand-written K-quant GEMM (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        // K-quant projections with bias rows at decode sizes (9-64 rows: one or two token tiles, with a K split) on the hand-written
        // K-quant decode GEMM: K = 1280 (five superblocks; Q6_K rows of 1050 bytes, so its blocks start at any even byte) and 336
        // outputs (a partial weight tile), or q / k / v of 256 + 128 + 80 outputs on its multi-output form. Q4Z_G128 (GPTQ / AWQ int4, #1448):
        // rows of 680 bytes, so the 68-byte blocks start at any multiple of 4, with random integer zero points. Q4Z_G32 (AWQ / compressed-tensors
        // int4, #1652): rows of 800 bytes, eight 20-byte blocks per K step. Both Q4Z formats up to 32 rows (Blackwell's int8 MMA GEMM takes
        // them from 33, #1652 / #1943).
        var type = DataType.Get(format);
        int[] widths = multi ? [256, 128, 80] : [336];
        // The CPU's integer dots quantize the activations to 8 bits below 32 rows: the reference dequantizes into f32 products instead.
        var exact = new DeviceOptions();
        exact.DisabledFeatures.Add(DeviceFeatures.IntDot);
        var expected = RunKQuantProjections(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0], exact), rows, type, widths);
        var launches = new List<string>();
        var actual = RunKQuantProjections(provider.OpenDevice(info), rows, type, widths, launches);
        Assert.Contains(launches, l => l.Contains("native kquant decode", StringComparison.Ordinal));
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeGemmKQuant);
        var reference = RunKQuantProjections(provider.OpenDevice(info, generated), rows, type, widths);
        for (int o = 0; o < widths.Length; o++)
        {
            double scale = expected[o].Max(MathF.Abs);
            for (int i = 0; i < expected[o].Length; i++)
            {
                // Both GPU paths dequantize the weights to f16 and read the f16 copy of x.
                Assert.True(Math.Abs(expected[o][i] - actual[o][i]) <= 3e-3 * scale, $"y{o}[{i}]: {actual[o][i]} vs {expected[o][i]}");
                Assert.True(Math.Abs(reference[o][i] - actual[o][i]) <= 1e-3 * scale, $"y{o}[{i}]: {actual[o][i]} vs the generated GEMM's {reference[o][i]}");
            }
        }
    }

    /// <summary>
    /// The hand-written K-quant decode GEMM's 128- and 256-row weight tiles (#2191, <c>KQ_FN</c>): 12288 outputs fill no round of 64-row
    /// tiles on 82-188 SMs, so the tiling rule takes 128 (RTX PRO 6000, RTX 4090 / 5090) or 256 rows (RTX PRO 4500); the multi-output form
    /// with members of 8192 + 2048 + 2048 rows (multiples of both). Same bounds as <see cref="NativeKQuantDecodeGemmMatchesTheCpu"/>.
    /// </summary>
    [Theory]
    [InlineData("q4z_g32", 16, false)]
    [InlineData("q4z_g32", 32, true)]
    [InlineData("q4z_g128", 16, true)]
    [InlineData("q4_k", 12, false)]
    [InlineData("q6_k", 16, false)]
    public void NativeKQuantDecodeGemmWideTilesMatchTheCpu(string format, int rows, bool multi)
        => KQuantProjectionsMatchTheCpu(format, rows, multi ? [8192, 2048, 2048] : [12288], 1280);

    /// <summary>
    /// The hand-written K-quant decode GEMM's pair copies of Q4Z weights (#2055, <c>KQ_SS</c> 2: one 272- / 320-byte window per row and
    /// superblock pair, the K split cut at pairs): K = 2560 (five pairs) and 24576 outputs, which fill no round of 128-row tiles on up
    /// to 192 SMs, so the rule takes 64-row tiles with pairs (a grid of at least the SMs); the multi-output form with members of 16384 +
    /// 4096 + 4096 rows. 9 rows: a partial token tile.
    /// </summary>
    [Theory]
    [InlineData("q4z_g128", 16, false)]
    [InlineData("q4z_g128", 9, true)]
    [InlineData("q4z_g32", 16, false)]
    [InlineData("q4z_g32", 32, true)]
    public void NativeKQuantDecodeGemmPairCopiesMatchTheCpu(string format, int rows, bool multi)
        => KQuantProjectionsMatchTheCpu(format, rows, multi ? [16384, 4096, 4096] : [24576], 2560);

    /// <summary>
    /// Decode batches on the int8 MMA GEMM's step-pair weight copies (<c>MQN_WPAIR</c>: one window per row and two K steps). Q4Z_G32
    /// (#2361; served from 49 rows on GeForce Ada, from 33 on Blackwell): K = 2560 (20 steps), 1024 outputs (8 column tiles, split 3-4 ways,
    /// so the splits start at odd steps, whose first step is copied alone), or q / k / v of 1024 + 256 + 208 outputs on the multi-output
    /// form; 49 rows: a partial 64-row token tile. Q4_K / Q5_K / Q4Z_G128 (#2405; a pair is one superblock, Q5_K's high bits in their two
    /// slots) from 65 rows on 128-row tiles, the same splits: 80 rows a partial tile. Against the CPU's f32 products (8-bit activations
    /// on the GPU).
    /// </summary>
    [Theory]
    [InlineData("q4z_g32", 49, false)]
    [InlineData("q4z_g32", 64, false)]
    [InlineData("q4z_g32", 64, true)]
    [InlineData("q4_k", 80, false)]
    [InlineData("q4_k", 128, true)]
    [InlineData("q5_k", 80, false)]
    [InlineData("q5_k", 128, true)]
    [InlineData("q4z_g128", 80, false)]
    public void NativeMmqPairCopiesMatchTheCpu(string format, int rows, bool multi)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmInt8), "The GPU does not take the int8 MMA GEMM for decode batches (GeForce Ada, Blackwell).");
        var type = DataType.Get(format);
        int[] widths = multi ? [1024, 256, 208] : [1024];
        const int k = 2560;
        var exact = new DeviceOptions();
        exact.DisabledFeatures.Add(DeviceFeatures.IntDot);
        var cpuProvider = new Cpu.CpuProvider();
        var expected = RunKQuantProjections(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0], exact), rows, type, widths, k: k);
        var launches = new List<string>();
        var actual = RunKQuantProjections(provider.OpenDevice(info), rows, type, widths, launches, k);
        Assert.Contains(launches, l => l.Contains("native mmq", StringComparison.Ordinal));
        Assert.DoesNotContain(launches, l => l.Contains("native kquant decode", StringComparison.Ordinal));
        for (int o = 0; o < widths.Length; o++)
        {
            double scale = expected[o].Max(MathF.Abs);
            for (int i = 0; i < expected[o].Length; i++)
            {
                Assert.True(Math.Abs(expected[o][i] - actual[o][i]) <= 2e-2 * scale, $"y{o}[{i}]: {actual[o][i]} vs {expected[o][i]}");
            }
        }
    }

    private static void KQuantProjectionsMatchTheCpu(string format, int rows, int[] widths, int k)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmKQuant), "The GPU has no hand-written K-quant GEMM (compute capability below 8.0).");
        var type = DataType.Get(format);
        var exact = new DeviceOptions();
        exact.DisabledFeatures.Add(DeviceFeatures.IntDot);
        var cpuProvider = new Cpu.CpuProvider();
        var expected = RunKQuantProjections(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0], exact), rows, type, widths, k: k);
        var launches = new List<string>();
        var actual = RunKQuantProjections(provider.OpenDevice(info), rows, type, widths, launches, k);
        Assert.Contains(launches, l => l.Contains("native kquant decode", StringComparison.Ordinal));
        for (int o = 0; o < widths.Length; o++)
        {
            double scale = expected[o].Max(MathF.Abs);
            for (int i = 0; i < expected[o].Length; i++)
            {
                Assert.True(Math.Abs(expected[o][i] - actual[o][i]) <= 3e-3 * scale, $"y{o}[{i}]: {actual[o][i]} vs {expected[o][i]}");
            }
        }
    }

    /// <summary>
    /// q / k / v projections of one K-quant format on the hand-written int8 MMA GEMM (<c>gemm_mmq_native.cu</c>, 65+ rows on Ada) run as
    /// one multi-output launch (MQN_MULTI), each member with the K split its own launch takes in the group. The widest member keeps its
    /// own split, so its product is bit-identical to the same projection compiled alone. The others are bit-identical where the group's
    /// split equals their own (K = 512: never split), and otherwise within the split's rounding. Every product is close to the
    /// CPU's. Biases (as for Qwen2) run after the multi-output launch.
    /// </summary>
    [Theory]
    [InlineData("q4_k", 100, 512, false)]
    [InlineData("q4_k", 300, 512, true)]
    [InlineData("q6_k", 200, 512, false)]
    [InlineData("q8_0", 160, 512, false)]
    [InlineData("q5_k", 512, 4096, false)]
    [InlineData("q4_k", 512, 4096, true)]
    [InlineData("q4_k", 130, 4096, false)]
    [InlineData("q4_k", 160, 4096, false)]
    [InlineData("q5_k", 150, 512, true)]
    [InlineData("iq4_xs", 300, 512, false)]
    [InlineData("iq4_xs", 512, 4096, true)]
    [InlineData("iq4_nl", 160, 512, false)]
    [InlineData("q4z_g32", 300, 512, false)]
    [InlineData("q4z_g32", 512, 4096, true)]
    [InlineData("q4z_g128", 160, 512, false)]
    public void NativeMmqMultiGemmMatchesItsMembers(string format, int rows, int k, bool bias)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        // Blackwell serves Q4_K / Q5_K / IQ4_NL / IQ4_XS / Q4Z from 65 rows on every SM count (96 above 128 SMs before #610).
        bool blackwellServes = info.Features.Contains(DeviceFeatures.NativeGemmInt8) && format is ("q4_k" or "q5_k" or "iq4_nl" or "iq4_xs" or "q4z_g32" or "q4z_g128")
            && rows >= 65;
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmInt8Preferred) || blackwellServes,
            "The GPU does not take the int8 MMA GEMM for this format and row count (GeForce Ada: all; Blackwell: Q4_K / Q5_K / IQ4 / Q4Z).");
        var type = DataType.Get(format);
        // q / k / v widths of a 4:1 grouped attention; the last member's width is not a multiple of the 128-row column tiles.
        int[] widths = k == 512 ? [1024, 256, 208] : [4096, 1024, 1024];
        var together = RunMmqProjections(provider.OpenDevice(info), rows, k, type, widths, bias, [0, 1, 2]);
        var cpuProvider = new Cpu.CpuProvider();
        var cpu = RunMmqProjections(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), rows, k, type, widths, bias, [0, 1, 2]);
        for (int o = 0; o < widths.Length; o++)
        {
            var alone = RunMmqProjections(provider.OpenDevice(info), rows, k, type, widths, bias, [o])[0];
            bool sameSplit = k == 512 || o == 0;
            double scale = cpu[o].Max(MathF.Abs);
            for (int i = 0; i < alone.Length; i++)
            {
                if (sameSplit)
                {
                    Assert.True(BitConverter.SingleToInt32Bits(alone[i]) == BitConverter.SingleToInt32Bits(together[o][i]),
                        $"y{o}[{i}]: {together[o][i]} vs {alone[i]} alone");
                }
                else
                {
                    Assert.True(Math.Abs(alone[i] - together[o][i]) <= 1e-5 * scale, $"y{o}[{i}]: {together[o][i]} vs {alone[i]} alone");
                }

                // 8-bit activations on the GPU against the CPU's products.
                Assert.True(Math.Abs(cpu[o][i] - together[o][i]) <= 2e-2 * scale, $"y{o}[{i}]: {together[o][i]} vs the CPU's {cpu[o][i]}");
            }
        }
    }

    /// <summary>
    /// The projections <paramref name="members"/> of <see cref="NativeMmqMultiGemmMatchesItsMembers"/> on one device (the same weights,
    /// bias rows and activations whichever members a graph holds).
    /// </summary>
    private static float[][] RunMmqProjections(IComputeDevice device, int rows, int k, DataType type, int[] widths, bool bias, int[] members)
    {
        using (device)
        {
            var tg = new TG("cuda-mmq-multi-gemm");
            // The projections read a norm's output (arena rows, so they share one q8_1 copy), as in an attention layer.
            var x = tg.B.RmsNorm(tg.InF("x", TG.T, k), tg.W("norm", DataType.F32, new Shape(k), Rnd.WeightBytes(DataType.F32, k, 60, 1f)), 1e-6f);
            foreach (int o in members)
            {
                var w = tg.W("w" + o, type, new Shape(widths[o], k), Rnd.WeightBytes(type, (long)widths[o] * k, 70 + o, 0.05f));
                var y = tg.B.MatMul(x, w);
                if (bias)
                {
                    y = tg.B.Add(y, tg.W("b" + o, DataType.F32, new Shape(widths[o]), Rnd.WeightBytes(DataType.F32, widths[o], 80 + o, 0.5f)));
                }

                tg.B.Output("y" + o, y);
            }

            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 512, ContextLength = 512 },
                DeviceReserveBytes = 0,
            });
            var input = new float[rows * k];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = MathF.Sin(i * 0.37f) + 0.3f * MathF.Cos(i * 0.011f);
            }

            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            model.Run(parameters);
            var outputs = new float[members.Length][];
            for (int i = 0; i < members.Length; i++)
            {
                outputs[i] = new float[rows * widths[members[i]]];
                model.GetOutput<float>("y" + members[i], outputs[i]);
            }

            return outputs;
        }
    }

    [Theory]
    [InlineData(64, 0, true)]
    [InlineData(64, 100, true)]
    [InlineData(128, 0, false)]
    [InlineData(256, 0, false)]
    [InlineData(256, 100, true)]
    [InlineData(512, 0, false)]
    [InlineData(512, 100, true)]
    [InlineData(128, 0, false, "q8_0")]
    [InlineData(256, 100, true, "q8_0")]
    [InlineData(512, 0, false, "q8_0")]
    [InlineData(512, 100, true, "q8_0")]
    [InlineData(512, 0, true, "f8e4m3_b32")]
    public void NativeAttentionMatchesTheCpu(int headSize, int window, bool sinks, string kvType = "f16")
    {
        var kv = DataType.Get(kvType);
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeAttention), "The GPU has no hand-written flash attention (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        // Prompt chunks of 150, 70 and 5 queries against the f16 cache of the earlier ones (8 query heads on 2 KV heads): partial query
        // and key tiles, the diagonal and, with a window, the tiles before it; the generated flash kernel serves the same attention
        // with the feature disabled.
        // q8_0 / f8e4m3_b32 caches (raw rows converted per tile, FN_KVQ8 / FN_KVF8): the CPU and the other kernels read the same quantized rows.
        var expected = RunCachedAttention(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), headSize, window, sinks, kv: kv);
        var actual = RunCachedAttention(provider.OpenDevice(info), headSize, window, sinks, kv: kv);
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeAttention);
        var reference = RunCachedAttention(provider.OpenDevice(info, generated), headSize, window, sinks, kv: kv);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 5e-3 + 5e-3 * Math.Abs(expected[i]), $"o[{i}]: {actual[i]} vs {expected[i]}");
            Assert.True(Math.Abs(reference[i] - actual[i]) <= 5e-3 + 5e-3 * Math.Abs(reference[i]), $"o[{i}]: {actual[i]} vs the generated kernel's {reference[i]}");
        }
    }

    [Theory]
    [InlineData(64, 0, true)]
    [InlineData(128, 0, false)]
    [InlineData(256, 100, true)]
    [InlineData(512, 0, false)]
    [InlineData(128, 0, false, "f8e4m3_b32")]
    public void NativeAttentionHalfPvSumsMatchF32Sums(int headSize, int window, bool sinks, string kvType = "f16")
    {
        var kv = DataType.Get(kvType);
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeAttention), "The GPU has no hand-written flash attention (compute capability below 8.0).");
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.HalfRateF32Accumulation), "The GPU runs f32-accumulating MMAs at full rate (no FN_PV16).");

        // On GeForce cards attn_prefill_native.cu sums P · V in f16 chunks of 32 keys (FN_PV16, #1548); without the feature in f32. The two
        // differ by the chunks' f16 rounding only: the f16-output class (docs/benchmarks/1548.md), far inside NativeAttentionMatchesTheCpu's bound.
        var actual = RunCachedAttention(provider.OpenDevice(info), headSize, window, sinks, kv: kv);
        var f32 = new DeviceOptions();
        f32.DisabledFeatures.Add(DeviceFeatures.HalfRateF32Accumulation);
        var reference = RunCachedAttention(provider.OpenDevice(info, f32), headSize, window, sinks, kv: kv);
        int differ = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(Math.Abs(reference[i] - actual[i]) <= 2e-3 + 2e-3 * Math.Abs(reference[i]), $"o[{i}]: {actual[i]} vs the f32 sums' {reference[i]}");
            differ += actual[i] != reference[i] ? 1 : 0;
        }

        Assert.True(differ > 0, "The f16 chunks changed no output: FN_PV16 did not run.");
    }

    [Theory]
    [InlineData(64, 0, true)]
    [InlineData(128, 0, false)]
    [InlineData(256, 100, true)]
    public void NativeAttentionHalfPvSumsOfLargeValuesStayFinite(int headSize, int window, bool sinks)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeAttention), "The GPU has no hand-written flash attention (compute capability below 8.0).");
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.HalfRateF32Accumulation), "The GPU runs f32-accumulating MMAs at full rate (no FN_PV16).");

        // Values up to 40,000 (an f16 cache holds up to 65,504): an f16 chunk of 32 keys overflows from ~2,000 on, which gave NaN outputs
        // until #2456. The blocks whose accumulators turned non-finite run their key loop again with the chunks' probabilities times 2^-5.
        const float amplitude = 40000f;
        var actual = RunCachedAttention(provider.OpenDevice(info), headSize, window, sinks, valueAmplitude: amplitude);
        var f32 = new DeviceOptions();
        f32.DisabledFeatures.Add(DeviceFeatures.HalfRateF32Accumulation);
        var reference = RunCachedAttention(provider.OpenDevice(info, f32), headSize, window, sinks, valueAmplitude: amplitude);
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]) && Math.Abs(reference[i] - actual[i]) <= 2e-3 * amplitude,
                $"o[{i}]: {actual[i]} vs the f32 sums' {reference[i]}");
        }
    }

    [Theory]
    [InlineData(false, 32, 2048)]
    [InlineData(true, 32, 2048)]
    [InlineData(false, 40, 2048)]
    [InlineData(true, 40, 2048)]
    [InlineData(false, 16, 2560)]
    [InlineData(false, 16, 2048)]
    public void NativeAttentionTailSplitMatchesTheGeneratedKernel(bool sinks, int heads, int rows)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeAttention), "The GPU has no hand-written flash attention (compute capability below 8.0).");

        // Two passes (head size 128) of a short grid whose last wave the tail split of attn_prefill_native.cu divides in the second pass.
        // The lowering takes it where the last wave leaves enough SMs idle (TailSplitModel): 32 and 16 heads x 2,048 rows on 82 SMs, 40 x 2,048
        // on 188, 16 x 2,560 on 128 (not on 82: gate -1.3 %, benchmarks §242.6). The generated flash kernel serves the same attention with the
        // feature disabled.
        int[] chunks = [rows, rows];
        var actual = RunCachedAttention(provider.OpenDevice(info), 128, 0, sinks, heads, 8, chunks);
        var generated = new DeviceOptions();
        generated.DisabledFeatures.Add(DeviceFeatures.NativeAttention);
        var reference = RunCachedAttention(provider.OpenDevice(info, generated), 128, 0, sinks, heads, 8, chunks);
        for (int i = 0; i < reference.Length; i++)
        {
            // The second pass, the one that splits, averages over so many keys that its outputs are a few 1e-4 (and agree to 2.6e-5).
            double tolerance = i < reference.Length / 2 ? 5e-3 + 5e-3 * Math.Abs(reference[i]) : 6e-5;
            Assert.True(Math.Abs(reference[i] - actual[i]) <= tolerance, $"o[{i}]: {actual[i]} vs the generated kernel's {reference[i]}");
        }
    }

    /// <summary>Per-head sink logits of the attention tests (repeated over the heads).</summary>
    private static readonly float[] SinkLogits = [1.5f, -2f, 0.7f, 4f, 0f, -1f, 2.5f, 0.3f];

    /// <summary>
    /// Causal attention of <see cref="NativeAttentionMatchesTheCpu"/>: prompt chunks (default 150, 70 and 5 rows of 8 query heads on 2 KV
    /// heads) written to <paramref name="kv"/> caches (default f16) and attended, the outputs of all chunks concatenated. The values are a
    /// sine of amplitude <paramref name="valueAmplitude"/>.
    /// </summary>
    private static float[] RunCachedAttention(IComputeDevice device, int headSize, int window, bool sinks, int hq = 8, int hkv = 2, int[]? passes = null,
        DataType? kv = null, float valueAmplitude = 1f)
    {
        kv ??= DataType.F16;
        int[] chunks = passes ?? [150, 70, 5];
        int total = chunks.Sum();
        int maxRows = Math.Max(256, chunks.Max());
        using (device)
        {
            var tg = new TG("cuda-native-attention");
            var qi = tg.InF("q", TG.T, hq, headSize);
            var ki = tg.InF("k", TG.T, hkv, headSize);
            var vi = tg.InF("v", TG.T, hkv, headSize);
            var kc = tg.State("kc", kv, StateKind.KeyCache, Dim.Sym("ctx"), hkv, headSize);
            var vc = tg.State("vc", kv, StateKind.ValueCache, Dim.Sym("ctx"), hkv, headSize);
            tg.B.CacheWrite(kc, ki);
            tg.B.CacheWrite(vc, vi);
            tg.B.RuntimeScalar("n_past");
            var attrs = new List<(string, object)> { ("scale", 1f / MathF.Sqrt(headSize)), ("offset", "n_past") };
            if (window > 0)
            {
                attrs.Add(("window", window));
            }

            Value[] inputs = [qi, kc, vc];
            if (sinks)
            {
                attrs.Add(("sinks", true));
                inputs = [.. inputs, tg.WF("sinks", [.. Enumerable.Range(0, hq).Select(h => SinkLogits[h % SinkLogits.Length])], hq)];
            }

            tg.B.Output("o", tg.B.Emit1("CachedAttention", inputs, Attributes.From([.. attrs])));
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = maxRows, ContextLength = Math.Max(256, total) },
                DeviceReserveBytes = 0,
            });
            float[] Values(int count, float step, float amplitude) => [.. Enumerable.Range(0, count).Select(i => amplitude * MathF.Sin(i * step))];
            var q = Values(total * hq * headSize, 0.37f, 2f);
            var k = Values(total * hkv * headSize, 0.53f, 2f);
            var v = Values(total * hkv * headSize, 0.71f, valueAmplitude);
            var output = new float[total * hq * headSize];
            int past = 0;
            foreach (int c in chunks)
            {
                model.SetInput<float>(qi, q.AsSpan(past * hq * headSize, c * hq * headSize));
                model.SetInput<float>(ki, k.AsSpan(past * hkv * headSize, c * hkv * headSize));
                model.SetInput<float>(vi, v.AsSpan(past * hkv * headSize, c * hkv * headSize));
                var parameters = new RunParameters();
                parameters.Symbols["T"] = c;
                parameters.Scalars["n_past"] = past;
                model.Run(parameters);
                model.GetOutput<float>("o", output.AsSpan(past * hq * headSize, c * hq * headSize));
                past += c;
            }

            return output;
        }
    }

    /// <summary>
    /// The routed-expert block of <see cref="NativeMoeGemmMatchesTheCpu"/> on <paramref name="tokens"/> tokens (8 MXFP4 experts, 4 slots,
    /// hidden size 576, expert size 192): silu(gate + b) · (up + b) of the fused gate / up product, then the down product plus its
    /// bias times the router weight, summed over the slots. Q4Z_G128 experts (<paramref name="type"/>): hidden size 640, expert size 384;
    /// <paramref name="separate"/>: silu(gate) · up of two expert matrices and the down product without biases (Qwen3-MoE).
    /// </summary>
    private static float[] RunExpertBlock(IComputeDevice device, int tokens, DataType? type = null, bool separate = false, int hidden = 0, int expertSize = 0,
        List<string>? launches = null, DataType? downType = null, int experts = 8)
    {
        var wt = type ?? DataType.MXFP4;
        var dt = downType ?? wt;
        const int S = 4;
        int E = experts;
        int K = hidden > 0 ? hidden : wt == DataType.MXFP4 ? 576 : 640, H = expertSize > 0 ? expertSize : wt == DataType.MXFP4 ? 192 : 384;
        using (device)
        {
            var tg = new TG("cuda-native-moe");
            var x = tg.InF("x", TG.T, K);
            var ids = tg.In("ids", DataType.I32, TG.T, S);
            var weights = tg.InF("weights", TG.T, S, 1);
            Value Bias(string name, int n) => tg.B.Emit1("GatherAxis", [tg.RandW(name, DataType.F32, 0.5f, E, n), ids], Attributes.From(("axis", 0L)));
            Value down;
            if (separate)
            {
                var gate = tg.B.Emit1("MatMulId", [x, tg.RandW("gate", wt, 0.1f, E, H, K), ids]);
                var up = tg.B.Emit1("MatMulId", [x, tg.RandW("up", wt, 0.1f, E, H, K), ids]);
                down = tg.B.Emit1("MatMulId", [tg.B.Mul(tg.B.Silu(gate), up), tg.RandW("down", dt, 0.1f, E, K, H), ids]);
            }
            else
            {
                var gateUp = tg.B.Add(tg.B.Emit1("MatMulId", [x, tg.RandW("gate_up", wt, 0.1f, E, 2 * H, K), ids]), Bias("gate_up_b", 2 * H));
                var act = tg.B.Mul(tg.B.Silu(tg.B.Slice(gateUp, 2, 0, H)), tg.B.Slice(gateUp, 2, H, H));
                down = tg.B.Add(tg.B.Emit1("MatMulId", [act, tg.RandW("down", dt, 0.1f, E, K, H), ids]), Bias("down_b", K));
            }

            tg.B.Output("y", tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, weights), 0, 2, 1)]));
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 1024, ContextLength = 1024 },
                DeviceReserveBytes = 0,
            });
            var input = new float[tokens * K];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = MathF.Sin(i * 0.37f);
            }

            // Distinct experts per token, skewed toward the low experts so that some see several tiles.
            var routes = new int[tokens * S];
            var gates = new float[tokens * S];
            var rng = new Random(tokens);
            for (int t = 0; t < tokens; t++)
            {
                var chosen = Enumerable.Range(0, E).OrderBy(e => rng.NextDouble() * (1 + e * 0.3)).Take(S).ToArray();
                for (int s = 0; s < S; s++)
                {
                    routes[t * S + s] = chosen[s];
                    gates[t * S + s] = 0.1f + 0.2f * s;
                }
            }

            model.SetInput<float>(x, input);
            model.SetInput<int>(ids, routes);
            model.SetInput<float>(weights, gates);
            var parameters = new RunParameters();
            parameters.Symbols["T"] = tokens;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = launches is not null;
                segment.ResetProfile();
            }

            model.Run(parameters);
            foreach (var segment in cuda)
            {
                // One entry per launch (labels repeat, e.g. the routings of one block).
                launches?.AddRange(segment.ProfileData.SelectMany(p => Enumerable.Repeat(p.Key, p.Value.Count)));
                segment.Profile = false;
            }

            var output = new float[tokens * K];
            model.GetOutput<float>("y", output);
            return output;
        }
    }

    /// <summary>
    /// Two gpt-oss-style expert blocks on one routing, the second reading the RmsNorm of the first's sum, with every seventh token's
    /// activations 300 times larger: the first block's gated products of those tokens reach past 2^15, so the gate / up GEMM's sorted
    /// f16 store (the down projection's expert-sorted rows) flags their rows and <c>moe_range_fixup</c> stores them scaled; the second
    /// block's products are all small, and the fix-up must clear the scale words the first block left on its rows. 50 tokens: one
    /// fix-up workgroup (256 rows); 300: five. A row the fix-up skips keeps f16 infinities, a row scaled twice or left with a stale
    /// word is off by its power-of-two factor.
    /// </summary>
    [Theory]
    [InlineData(50)]
    [InlineData(300)]
    public void NativeMoeSortedStoreScalesLargeRows(int tokens)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        Assert.SkipUnless(info.Features.Contains(DeviceFeatures.NativeGemmMoe), "The GPU has no hand-written grouped MXFP4 GEMM (compute capability below 8.0).");
        var cpuProvider = new Cpu.CpuProvider();

        var expected = RunExpertBlocks(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0]), tokens);
        var actual = RunExpertBlocks(provider.OpenDevice(info), tokens);
        foreach (var (name, want) in expected)
        {
            var got = actual[name];
            double scale = want.Max(MathF.Abs);
            for (int i = 0; i < want.Length; i++)
            {
                Assert.True(Math.Abs(want[i] - got[i]) <= 2e-2 * scale, $"{name}[{i}]: {got[i]} vs {want[i]} (scale {scale})");
            }
        }
    }

    private static Dictionary<string, float[]> RunExpertBlocks(IComputeDevice device, int tokens)
    {
        const int E = 8, S = 4, K = 576, H = 192;
        using (device)
        {
            var tg = new TG("cuda-native-moe-large");
            var x = tg.InF("x", TG.T, K);
            var ids = tg.In("ids", DataType.I32, TG.T, S);
            var weights = tg.InF("weights", TG.T, S, 1);
            Value Block(string name, Value input)
            {
                var gateUp = tg.B.Emit1("MatMulId", [input, tg.RandW(name + "gate_up", DataType.MXFP4, 0.1f, E, 2 * H, K), ids]);
                var act = tg.B.Mul(tg.B.Silu(tg.B.Slice(gateUp, 2, 0, H)), tg.B.Slice(gateUp, 2, H, H));
                var down = tg.B.Emit1("MatMulId", [act, tg.RandW(name + "down", DataType.MXFP4, 0.1f, E, K, H), ids]);
                return tg.B.Reshape(tg.B.Emit1("ReduceSum", [tg.B.Permute(tg.B.Mul(down, weights), 0, 2, 1)]), 0, K);
            }

            var first = Block("b1.", x);
            var norm = tg.B.Emit1("RmsNorm", [first, tg.RandW("norm", DataType.F32, 1f, K)], Attributes.From(("eps", 1e-6f)));
            tg.B.Output("y1", first);
            tg.B.Output("y2", Block("b2.", norm));
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 1024, ContextLength = 1024 },
                DeviceReserveBytes = 0,
            });
            var input = new float[tokens * K];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = MathF.Sin(i * 0.37f) * (i / K % 7 == 0 ? 300f : 1f);
            }

            var routes = new int[tokens * S];
            var gates = new float[tokens * S];
            var rng = new Random(tokens);
            for (int t = 0; t < tokens; t++)
            {
                var chosen = Enumerable.Range(0, E).OrderBy(e => rng.NextDouble() * (1 + e * 0.3)).Take(S).ToArray();
                for (int s = 0; s < S; s++)
                {
                    routes[t * S + s] = chosen[s];
                    gates[t * S + s] = 0.1f + 0.2f * s;
                }
            }

            model.SetInput<float>(x, input);
            model.SetInput<int>(ids, routes);
            model.SetInput<float>(weights, gates);
            var parameters = new RunParameters();
            parameters.Symbols["T"] = tokens;
            model.Run(parameters);
            var outputs = new Dictionary<string, float[]>();
            foreach (string name in new[] { "y1", "y2" })
            {
                var output = new float[tokens * K];
                model.GetOutput<float>(name, output);
                outputs[name] = output;
            }

            return outputs;
        }
    }

    /// <summary>
    /// y0, y1, y2 = x · W0ᵀ, x · W1ᵀ, x · W2ᵀ with FP8 weights [512 / 128 / 128, 1024] (a q / k / v group) on <paramref name="rows"/> rows,
    /// with activations the per-128 E4M3 quantization represents exactly (as <see cref="RunProjection(IComputeDevice, int, bool, DataType?, int)"/>).
    /// </summary>
    private static float[][] RunMultiProjection(IComputeDevice device, int rows, int[] widths, int k, int maxTokens)
    {
        using (device)
        {
            var tg = new TG("cuda-multi-gemm");
            var x = tg.InF("x", TG.T, k);
            for (int o = 0; o < widths.Length; o++)
            {
                tg.B.Output("y" + o, tg.B.MatMul(x, tg.RandW("w" + o, DataType.F8E4M3_B128, 0.05f, widths[o], k)));
            }

            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = maxTokens, ContextLength = maxTokens },
                DeviceReserveBytes = 0,
            });
            var input = new float[rows * k];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = (i % 5 - 2) * 0.5f;
            }

            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            model.Run(parameters);
            var outputs = new float[widths.Length][];
            for (int o = 0; o < widths.Length; o++)
            {
                outputs[o] = new float[rows * widths[o]];
                model.GetOutput<float>("y" + o, outputs[o]);
            }

            return outputs;
        }
    }

    /// <summary>
    /// y_o = x · W_oᵀ + b_o for bf16 (or <paramref name="weightType"/>) weights [<paramref name="widths"/>[o], <paramref name="k"/>] and f32 bias rows of the same activations (the
    /// projections of <see cref="NativeF16DecodeGemmMatchesTheCpu"/>) on <paramref name="rows"/> rows.
    /// </summary>
    private static float[][] RunBiasProjections(IComputeDevice device, int rows, int[] widths, int maxTokens = 256, bool bias = true, List<string>? launches = null,
        int k = 2880, DataType? weightType = null)
    {
        using (device)
        {
            var tg = new TG("cuda-f16-decode-gemm");
            var x = tg.InF("x", TG.T, k);
            for (int o = 0; o < widths.Length; o++)
            {
                var y = tg.B.MatMul(x, tg.RandW("w" + o, weightType ?? DataType.BF16, 0.05f, widths[o], k));
                tg.B.Output("y" + o, bias ? tg.B.Add(y, tg.RandW("b" + o, DataType.F32, 0.5f, widths[o])) : y);
            }

            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = maxTokens, ContextLength = maxTokens },
                DeviceReserveBytes = 0,
            });
            var input = new float[rows * k];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = (i % 7 - 3) * 0.25f;
            }

            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            CudaSegment[] cuda = launches is null ? [] : [.. model.Segments.OfType<CudaSegment>()];
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            foreach (var segment in cuda)
            {
                launches!.AddRange(segment.ProfileData.Keys);
                segment.Profile = false;
            }

            var outputs = new float[widths.Length][];
            for (int o = 0; o < widths.Length; o++)
            {
                outputs[o] = new float[rows * widths[o]];
                model.GetOutput<float>("y" + o, outputs[o]);
            }

            return outputs;
        }
    }

    [Theory]
    [InlineData(9, "q4_k", false, 4096)]
    [InlineData(12, "q4_k", false, 4096)]
    [InlineData(16, "q4_k", false, 4096)]
    [InlineData(24, "q4_k", false, 4096)]
    [InlineData(40, "q4_k", false, 4096)]
    [InlineData(64, "q4_k", false, 4096)]
    [InlineData(20, "q6_k", true, 1000)]
    [InlineData(64, "q5_k", true, 1000)]
    [InlineData(5, "q4_k", false, 4096)]
    [InlineData(8, "q4_k", false, 4096)]
    [InlineData(6, "q5_k", false, 4096)]
    [InlineData(7, "q6_k", true, 4096)]
    [InlineData(16, "q4z_g128", false, 1000)]
    [InlineData(32, "q4z_g128", false, 4096)]
    public void KQuantGatedProjectionMatchesTheCpu(int rows, string format, bool gelu, int n)
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        var info = provider.GetDevices()[0];
        var cpuProvider = new Cpu.CpuProvider();

        // silu(x · Wgᵀ) · (x · Wuᵀ) (or gelu_tanh) with K-quant weights [n, 512] past the matvec: the skinny GEMM's dual form leaves these
        // batches to the K-quant decode GEMM's dual form (the product in its store); 1000 outputs end in a partial 32-output tile.
        // 5-8 rows: on Ada the hand-written K-quant GEMM where it applies (#601), else the int-dot matvec (8-bit activations, #620;
        // SHARPLIGHT_CUDA_KQ_SKINNY=0 forces it), whose error the per-output bound does not allow for random activations. Those rows take
        // exactly representable activations under the same bound and random ones under a relative RMS bound, as KQuantDecodeGemmTests (#1063).
        // Q4Z_G128 (GPTQ / AWQ int4) takes the same dual form from 9 rows (#1448); on Blackwell the int8 GEMM serves it from 33 rows (#1943).
        var type = DataType.Get(format);
        var exact = new DeviceOptions();
        exact.DisabledFeatures.Add(DeviceFeatures.IntDot);
        var random = new float[rows * 512];
        for (int i = 0; i < random.Length; i++)
        {
            random[i] = MathF.Sin(i * 0.37f);
        }

        const int IntDotRows = 8;
        var input = rows <= IntDotRows ? Array.ConvertAll(Rnd.ExactInt8(rows * 512, 11), v => v * 0.25f) : random;
        var expected = RunGatedKQuant(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0], exact), rows, type, gelu, n, input);
        var actual = RunGatedKQuant(provider.OpenDevice(info), rows, type, gelu, n, input);
        double scale = expected.Max(MathF.Abs);
        Assert.True(scale > 0);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 3e-3 * scale, $"y[{i}]: {actual[i]} vs {expected[i]} (scale {scale})");
        }

        if (rows > IntDotRows)
        {
            return;
        }

        // Random activations: the int-dot matvec's error is proportional to the weight rows' norms, not to each output, so only the relative
        // RMS error over all outputs is bounded (the f16 GEMMs stay far below it).
        expected = RunGatedKQuant(cpuProvider.OpenDevice(cpuProvider.GetDevices()[0], exact), rows, type, gelu, n, random);
        actual = RunGatedKQuant(provider.OpenDevice(info), rows, type, gelu, n, random);
        double error = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = (double)actual[i] - expected[i];
            error += d * d;
            norm += (double)expected[i] * expected[i];
        }

        double rms = Math.Sqrt(error / norm);
        TestContext.Current.TestOutputHelper?.WriteLine($"rows={rows}: relative RMS error {rms:E2} of random activations");
        Assert.True(rms <= 1e-2, $"relative RMS error {rms:E2} of random activations (bound 1.0E-2)");
    }

    /// <summary>
    /// silu(x · Wgᵀ) · (x · Wuᵀ) (<paramref name="gelu"/>: gelu_tanh) for weights [<paramref name="n"/>, 512] of <paramref name="type"/> on
    /// <paramref name="rows"/> rows of <paramref name="input"/>.
    /// </summary>
    private static float[] RunGatedKQuant(IComputeDevice device, int rows, DataType type, bool gelu, int n, float[] input)
    {
        using (device)
        {
            var tg = new TG("cuda-kquant-gated");
            var x = tg.InF("x", TG.T, 512);
            var gate = tg.B.MatMul(x, tg.RandW("wg", type, 0.05f, n, 512));
            var y = tg.B.Mul(gelu ? tg.B.Unary("GeluTanh", gate) : tg.B.Silu(gate), tg.B.MatMul(x, tg.RandW("wu", type, 0.05f, n, 512)));
            tg.B.Output("y", y);
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 256, ContextLength = 256 },
                DeviceReserveBytes = 0,
            });
            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            model.Run(parameters);
            var output = new float[rows * n];
            model.GetOutput<float>("y", output);
            return output;
        }
    }

    /// <summary>
    /// y_o = x · W_oᵀ + b_o for K-quant weights [<paramref name="widths"/>[o], 1280] of <paramref name="type"/> and f32 bias rows of the same
    /// activations on <paramref name="rows"/> rows.
    /// </summary>
    private static float[][] RunKQuantProjections(IComputeDevice device, int rows, DataType type, int[] widths, List<string>? launches = null, int k = 1280)
    {
        using (device)
        {
            var tg = new TG("cuda-kquant-decode-gemm");
            var x = tg.InF("x", TG.T, k);
            for (int o = 0; o < widths.Length; o++)
            {
                var y = tg.B.MatMul(x, tg.RandW("w" + o, type, 0.05f, widths[o], k));
                tg.B.Output("y" + o, tg.B.Add(y, tg.RandW("b" + o, DataType.F32, 0.5f, widths[o])));
            }

            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 256, ContextLength = 256 },
                DeviceReserveBytes = 0,
            });
            var input = new float[rows * k];
            for (int i = 0; i < input.Length; i++)
            {
                input[i] = MathF.Sin(i * 0.37f);
            }

            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            CudaSegment[] cuda = launches is null ? [] : [.. model.Segments.OfType<CudaSegment>()];
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            foreach (var segment in cuda)
            {
                launches!.AddRange(segment.ProfileData.Keys);
                segment.Profile = false;
            }

            var outputs = new float[widths.Length][];
            for (int o = 0; o < widths.Length; o++)
            {
                outputs[o] = new float[rows * widths[o]];
                model.GetOutput<float>("y" + o, outputs[o]);
            }

            return outputs;
        }
    }

    /// <summary>
    /// y = x · Wᵀ with W [512, 1024] (bf16, or <paramref name="weightType"/>) on <paramref name="rows"/> rows, or with
    /// <paramref name="swiglu"/> the gated pair silu(x · Wgᵀ) · (x · Wuᵀ).
    /// </summary>
    // runs: runs of the same step (from the second, a captured graph where the device has launch graphs); every run's output must be equal.
    private static float[] RunProjection(IComputeDevice device, int rows, bool swiglu = false, DataType? weightType = null, int runs = 1)
        => RunProjection(device, rows, out _, swiglu, weightType, runs);

    /// <summary>As above; <paramref name="launches"/> are the profile labels of the launches of a CUDA segment's run (else empty).</summary>
    private static float[] RunProjection(IComputeDevice device, int rows, out string[] launches, bool swiglu = false, DataType? weightType = null, int runs = 1)
    {
        using (device)
        {
            var tg = new TG("cuda-library-gemm");
            var x = tg.InF("x", TG.T, 1024);
            var y = tg.B.MatMul(x, tg.RandW("w", weightType ?? DataType.BF16, 0.05f, 512, 1024));
            if (swiglu)
            {
                y = tg.B.Mul(tg.B.Silu(y), tg.B.MatMul(x, tg.RandW("w2", weightType ?? DataType.BF16, 0.05f, 512, 1024)));
            }

            tg.B.Output("y", y);
            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 2048, ContextLength = 2048 },
                DeviceReserveBytes = 0,
            });
            var input = new float[rows * 1024];
            for (int i = 0; i < input.Length; i++)
            {
                // FP8 weights: -1, -0.5, 0, 0.5, 1, a 1 in every 128 values, which E4M3 with a per-128 scale represents exactly.
                input[i] = weightType is null ? MathF.Sin(i * 0.37f) : (i % 5 - 2) * 0.5f;
            }

            model.SetInput(graph.Inputs.Single(), System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            var cuda = model.Segments.OfType<CudaSegment>().ToArray();
            foreach (var segment in cuda)
            {
                segment.Profile = true;
                segment.ResetProfile();
            }

            model.Run(parameters);
            launches = [.. cuda.SelectMany(c => c.ProfileData.Keys)];
            foreach (var segment in cuda)
            {
                segment.Profile = false;
            }

            var output = new float[rows * 512];
            model.GetOutput<float>("y", output);
            for (int run = 1; run < runs; run++)
            {
                model.Run(parameters);
                var again = new float[rows * 512];
                model.GetOutput<float>("y", again);
                Assert.Equal(output, again);
            }

            return output;
        }
    }

    private static void RequireNvrtc() => Assert.SkipWhen(NvrtcTranslator.NvrtcVersion is null, "NVRTC is not installed (Sharplight.Cuda.Runtime).");

    private static Dictionary<string, string> NormMacros() => new()
    {
        ["D"] = "64", ["R1"] = "1", ["S0"] = "64", ["S1"] = "64", ["EPS"] = "1e-6", ["MODE"] = "0", ["HAS_W"] = "1", ["SG"] = "32", ["ROWS_PER_WG"] = "4",
    };

    /// <summary>Runs the MLP block on 16 rows and returns its softmax output.</summary>
    private static float[] RunBlock(IComputeDevice device)
    {
        using (device)
        {
            var graph = BuildBlock();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 256 },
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
            return output;
        }
    }

    /// <summary>The profile of an NVIDIA GPU of the given compute capability as the provider reports it (with CUDA's static shared memory limit, or <paramref name="maxSharedMemory"/>), plus the <paramref name="driverFeatures"/> a recent driver adds.</summary>
    internal static DeviceProfile Profile(int computeCapability, long maxSharedMemory = 48 * 1024, params string[] driverFeatures) => new()
    {
        Provider = "cuda",
        Name = $"NVIDIA GPU sm_{computeCapability} (profile)",
        Vendor = "NVIDIA",
        Kind = DeviceKind.DiscreteGpu,
        CodeTarget = CudaCodeGenerator.CodeTargetOf(computeCapability),
        SubgroupSize = 32,
        MaxSharedMemory = maxSharedMemory,
        Features = [.. CudaDeviceProperties.FeaturesFor(computeCapability), .. driverFeatures],
    };

    internal static void Workload(IComputeDevice device, CompilationArtifacts artifacts, CancellationToken cancellationToken)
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

    /// <summary>A 3x3 convolution of 64 to 128 channels on a 32 x 32 map, compiled with reduced precision.</summary>
    private static ComputeGraph BuildConvolution()
    {
        var tg = new TG("cuda-conv");
        var x = tg.InF("x", Dim.Of(1), 64, 32, 32);
        var attributes = Attributes.From(("strides", new long[] { 1, 1 }), ("pads", new long[] { 1, 1, 1, 1 }), ("dilations", new long[] { 1, 1 }), ("groups", 1L));
        tg.B.Output("y", tg.B.Emit1("Conv", [x, tg.RandW("w", DataType.F16, 0.1f, 128, 64, 3, 3)], attributes));
        return tg.B.Build();
    }

    /// <summary>An expert-indexed matmul over 8 Q4_K experts, 2 slots per token.</summary>
    private static ComputeGraph BuildExperts()
    {
        var tg = new TG("cuda-experts");
        var x = tg.InF("x", TG.T, 256);
        var ids = tg.In("ids", DataType.I32, TG.T, 2);
        tg.B.Output("y", tg.B.Emit1("MatMulId", [x, tg.RandW("experts", DataType.Q4_K, 0.3f, 8, 128, 256), ids]));
        return tg.B.Build();
    }

    /// <summary>Bidirectional attention of the token rows over 64 keys, compiled with reduced precision allowed.</summary>
    private static ComputeGraph BuildAttention()
    {
        const int Heads = 4;
        const int HeadSize = 64;
        var tg = new TG("cuda-attention");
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
        var tg = new TG("cuda-block");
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
