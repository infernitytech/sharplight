using System.Diagnostics;
using Sharplight.Cpu;
using Sharplight.Cuda;
using Sharplight.Graph;
using Sharplight.Import.HuggingFace;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Vulkan;

namespace Sharplight.Families.Tests;

/// <summary>
/// AQLM weights kept codebook-quantized (#186): the importer gives every AQLM module a <see cref="WeightInfo.Codebook"/>, and its products
/// run as <see cref="StandardOps.CodebookMatMul"/>. Per module, the codebook product must agree with the dense product on the importer's
/// dequantized weight (the fallback, bit-identical to aqlm's reference) on the CPU and on the GPU under test (Vulkan, or CUDA / CPU
/// with <c>SHARPLIGHT_TEST_PROVIDER</c>), for one and for several activation rows: the kernels apply the scale after the dot product and do
/// not round the codebook sums, so they differ from the dense weight by at most half an ulp of f16 / bf16 per weight. End to end,
/// BlackSamorez's TinyLlama-1.1B-Chat AQLM 2-bit 1x16 keeps the dense path's perplexity and greedy text. Skips when the checkpoints are absent
/// (tools/mk-tiny-aqlm.py writes the synthetic ones into ~/models/hf/quant/aqlm-synth).
/// </summary>
public sealed class AqlmCodebookTests(ITestOutputHelper output)
{
    private static readonly string Quant = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/hf/quant");

    private const string TinyLlama = "aqlm/TinyLlama-1.1B-AQLM-2Bit-1x16";

    /// <summary>
    /// Perplexity of <see cref="DequantizedCheckpointParityTests"/>' text on the dense (dequantized) path: <c>SHARPLIGHT_AQLM_DENSE=1</c>,
    /// CUDA on an RTX PRO 4500 (the CPU gives 26.125).
    /// </summary>
    private const double DensePerplexity = 26.126;

    /// <summary>Activation rows up to which the GPU runs codebook.slang's row-exact product; more rows take the decoded panel.</summary>
    private const int GpuSingleRows = 8;

    public static TheoryData<string, string> Modules() => new()
    {
        { "aqlm-synth/aqlm-1x8-g8", "" },
        { "aqlm-synth/aqlm-2x8-g8", "" },
        { "aqlm-synth/aqlm-4x6-og2", "" },
        { "aqlm-synth/aqlm-8x8-g8", "" },
        { "aqlm-synth/aqlm-1x10-bf16", "" },
        { TinyLlama, "layers.0." },
        { TinyLlama, "layers.21." },
    };

    [Theory]
    [MemberData(nameof(Modules))]
    public void CodebookProductsMatchDenseProducts(string checkpoint, string prefix)
    {
        string dir = Path.Combine(Quant, checkpoint);
        if (!Directory.Exists(dir))
        {
            Assert.Skip("checkpoint not present");
        }

        string? staged = null;
        if (!File.Exists(Path.Combine(dir, "tokenizer.json")))
        {
            // The synthetic checkpoints have no tokenizer: open them next to TinyLlama's (the products don't use it).
            string tokenizer = Path.Combine(Quant, TinyLlama, "tokenizer.json");
            if (!File.Exists(tokenizer))
            {
                Assert.Skip("the synthetic checkpoints need TinyLlama's tokenizer.json");
            }

            staged = Directory.CreateTempSubdirectory("aqlm-").FullName;
            foreach (string file in Directory.GetFiles(dir))
            {
                File.CreateSymbolicLink(Path.Combine(staged, Path.GetFileName(file)), file);
            }

            File.Copy(tokenizer, Path.Combine(staged, "tokenizer.json"));
            dir = staged;
        }

        var source = HuggingFaceImporter.Open(dir);
        try
        {
            var modules = source.Weights.Values.Where(w => w.Codebook is not null && w.Name.StartsWith(prefix, StringComparison.Ordinal)).ToList();
            Assert.NotEmpty(modules);
            var gpu = OpenGpu();
            try
            {
                foreach (var w in modules)
                {
                    // Half an ulp of the codebook type per weight, a few times over.
                    double bound = w.Codebook!.Codebooks.Type == DataType.BF16 ? 1e-2 : 2e-3;
                    // One product per module runs every tile size of the GPU kernel (1..8 rows per workgroup); from 9 rows the GPU (24 on the CPU)
                    // multiplies a decoded panel with the dense GEMMs (#519), whose forms change with the rows.
                    int[] rowCounts = ReferenceEquals(w, modules[0]) ? [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 24, 40, 70, 130, 260] : [1, 13, 130];
                    foreach (int rows in rowCounts)
                    {
                        var values = Activations(w, rows);
                        var (codebook, dense) = Products(w, values, Cpu, exactDense: true);
                        double cpuError = RelativeError(codebook, dense);
                        string line = $"{w.Name} [{w.Shape}] T={rows}: CPU {cpuError:E2}";
                        Assert.True(cpuError < bound, line);
                        if (gpu is not null)
                        {
                            var (gpuCodebook, gpuDense) = Products(w, values, gpu, exactDense: false);
                            double gpuError = RelativeError(gpuCodebook, dense);
                            double denseError = RelativeError(gpuDense, dense);
                            line += $", {gpu.Info.Name} {gpuError:E2} (its dense path {denseError:E2})";
                            Assert.True(gpuError < Math.Max(bound, 2 * denseError), line);
                            if (rows > GpuSingleRows)
                            {
                                // The panel holds the dense weight's f16 values: only the choice of GEMM may differ from the dense product's.
                                double panelError = RelativeError(gpuCodebook, gpuDense);
                                line += $", from its dense path {panelError:E2}";
                                Assert.True(panelError < 2 * Math.Max(denseError, 1e-6), line);
                            }

                            if (ReferenceEquals(w, modules[0]) && rows is > 1 and <= GpuSingleRows)
                            {
                                int k = values.Length / rows;
                                int n = gpuCodebook.Length / rows;
                                for (int t = 0; t < rows; t++)
                                {
                                    var (single, _) = Products(w, values[(t * k)..((t + 1) * k)], gpu, exactDense: false);
                                    Assert.True(single.AsSpan().SequenceEqual(gpuCodebook.AsSpan(t * n, n)), $"{line}: row {t} differs from its single-row product");
                                }
                            }
                        }

                        output.WriteLine(line);
                    }
                }
            }
            finally
            {
                gpu?.Dispose();
            }
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }

            if (staged is not null)
            {
                Directory.Delete(staged, recursive: true);
            }
        }
    }

    /// <summary>
    /// The fused forms of the decoded panels (#635) on TinyLlama's first layer: a row norm read by the q / k / v projections and by the
    /// gate / up pair of the SwiGLU FFN. From 9 rows the codebook products run on the panels as the dense weights run (the norm's f16
    /// copy, q / k / v as one multi-output GEMM, gate / up as one dual GEMM with SiLU · mul in its store); the panels hold the dense
    /// weights' f16 values, so every output equals the dense graph's up to the choice of GEMM. On CUDA, the fused launches ran, and at
    /// 65-128 rows the GEMMs decoded the codes in their weight tile loads instead of reading the panels (#1321), with the panels' values:
    /// every output equals the dense graph's bit for bit there (the same GEMM launches on the same f16 values).
    /// </summary>
    [Fact]
    public void FusedPanelFormsMatchTheDensePath()
    {
        string dir = Path.Combine(Quant, TinyLlama);
        if (!Directory.Exists(dir))
        {
            Assert.Skip("checkpoint not present");
        }

        var source = HuggingFaceImporter.Open(dir);
        try
        {
            var modules = source.Weights.Values.Where(w => w.Codebook is not null && w.Name.StartsWith("layers.0.", StringComparison.Ordinal)).ToList();
            WeightInfo Module(string part) => modules.SingleOrDefault(w => w.Name.Contains(part, StringComparison.Ordinal))
                ?? throw new InvalidOperationException($"no {part} among {string.Join(", ", modules.Select(w => w.Name))}");
            WeightInfo[] weights = [Module("attention.q."), Module("attention.k."), Module("attention.v."), Module("mlp.gate."), Module("mlp.up.")];
            var gpu = OpenGpu();
            if (gpu is null)
            {
                Assert.Skip("no GPU");
            }

            try
            {
                foreach (int rows in new[] { 9, 40, 100, 130, 260 })
                {
                    var values = Activations(weights[0], rows);
                    var codebook = Block(weights, values, gpu, codebook: true, out var launches);
                    var dense = Block(weights, values, gpu, codebook: false, out _);
                    for (int i = 0; i < codebook.Length; i++)
                    {
                        double error = RelativeError(codebook[i], dense[i]);
                        int equal = codebook[i].Zip(dense[i], (a, b) => a == b).Count(e => e);
                        output.WriteLine($"T={rows} output {i}: {error:E2} from the dense graph, {equal} of {codebook[i].Length} values equal");
                        Assert.True(error < 1e-5, $"T={rows} output {i}: {error:E2} from the dense graph");
                        if (Provider() is CudaProvider && rows == 100)
                        {
                            Assert.Equal(codebook[i].Length, equal);
                        }
                    }

                    output.WriteLine($"T={rows}: {string.Join(" | ", launches.Where(l => l.Contains("multi", StringComparison.Ordinal) || l.Contains("matmul2", StringComparison.Ordinal)))}");
                    if (Provider() is CudaProvider && rows == 100)
                    {
                        // #1321: q / k / v, gate / up decode in the GEMMs' tile loads; no panel is decoded.
                        Assert.Contains(launches, l => l.StartsWith("matmul2", StringComparison.Ordinal) && l.Contains("tile-decode", StringComparison.Ordinal));
                        Assert.Contains(launches, l => l.StartsWith("matmul [", StringComparison.Ordinal) && l.Contains('+', StringComparison.Ordinal)
                            && l.Contains("tile-decode", StringComparison.Ordinal));
                        Assert.DoesNotContain(launches, l => l.StartsWith("codebook-decode", StringComparison.Ordinal));
                    }

                    if (Provider() is CudaProvider && rows >= 130)
                    {
                        Assert.Contains(launches, l => l.StartsWith("matmul2", StringComparison.Ordinal) && l.Contains("codebook panel", StringComparison.Ordinal));
                        // The multi-output GEMM's label lists the members' widths ([2048→2048+256+256]; the profile drops the label's second word).
                        Assert.Contains(launches, l => l.StartsWith("matmul [", StringComparison.Ordinal) && l.Contains('+', StringComparison.Ordinal));
                        Assert.DoesNotContain(launches, l => l.Contains("to_f16", StringComparison.Ordinal));
                    }
                }
            }
            finally
            {
                gpu.Dispose();
            }
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    /// <summary>
    /// RmsNorm(x) read by q / k / v (<paramref name="weights"/>[0..2]) and SiLU(gate) · up ([3], [4]) on <paramref name="device"/>, with the
    /// codebook products or the dense fallback weights; returns q, k, v and the FFN product, and the profile labels of the run's launches.
    /// </summary>
    private static float[][] Block(WeightInfo[] weights, float[] values, IComputeDevice device, bool codebook, out string[] launches)
    {
        var lookup = new Dictionary<string, WeightInfo>();
        foreach (var w in weights)
        {
            lookup[w.Name] = codebook ? w : new WeightInfo { Name = w.Name, Type = w.Type, Shape = w.Shape, Source = w.Source };
        }

        var b = new GraphBuilder("aqlm-block", name => lookup.GetValueOrDefault(name));
        long k = weights[0].Shape[1].Fixed;
        int rows = (int)(values.Length / k);
        var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(Dim.Sym("T"), k));
        var h = b.RmsNorm(x, null, 1e-5f);
        var products = weights.Select(w => codebook ? b.MatMul(h, b.Weight(w.Name)) : b.Emit1("MatMul", [h, b.Weight(w.Name)])).ToArray();
        Assert.All(products, p => Assert.Equal(codebook ? "CodebookMatMul" : "MatMul", p.Producer!.Op.Name));
        b.Output("q", products[0]);
        b.Output("k", products[1]);
        b.Output("v", products[2]);
        b.Output("ffn", b.Mul(b.Silu(products[3]), products[4]));
        var graph = b.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 260, ContextLength = 260 },
            DeviceReserveBytes = 0,
        });
        model.SetInput(graph.Inputs.Single(v => v.Name == "x"), values.AsSpan());
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        var profiled = model.Segments.OfType<IProfiledSegment>().ToArray();
        foreach (var segment in profiled)
        {
            segment.Profile = true;
            segment.ResetProfile();
        }

        model.Run(parameters);
        launches = [.. profiled.SelectMany(s => s.ProfileData.Keys)];
        foreach (var segment in profiled)
        {
            segment.Profile = false;
        }

        string[] names = ["q", "k", "v", "ffn"];
        var results = new float[names.Length][];
        for (int i = 0; i < names.Length; i++)
        {
            long width = (i < 3 ? weights[i] : weights[3]).Shape[0].Fixed;
            results[i] = new float[rows * width];
            model.GetOutput<float>(names[i], results[i]);
        }

        return results;
    }

    [Fact]
    public void TinyLlamaKeepsTheDensePerplexity()
    {
        string dir = Path.Combine(Quant, TinyLlama);
        if (!Directory.Exists(dir))
        {
            Assert.Skip("checkpoint not present");
        }

        var provider = Provider();
        if (!provider.CheckAvailability().IsAvailable)
        {
            Assert.Skip($"{provider.Name} is not available");
        }

        var devices = provider.GetDevices();
        var device = Gpu(devices) ?? devices[0];
        var slot = new DeviceSlot { Device = provider.OpenDevice(device) };
        try
        {
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = dir, Devices = [slot], ContextLength = 512, MaxBatchTokens = 64 }, cancellationToken: TestContext.Current.CancellationToken));
            var graph = model.Definition.Graph(WellKnown.DecodeGraph);
            var weights = graph.Weights.Select(v => v.Weight!).Distinct().ToList();
            int codebookProducts = graph.Nodes.Count(n => n.Op.Name == "CodebookMatMul");
            output.WriteLine($"decode graph: {codebookProducts} codebook products, weights {weights.Sum(w => w.ByteSize) / 1e6:F1} MB "
                + $"(dense AQLM weights would be {model.Definition.Weights.Values.Where(w => w.Codebook is not null).Sum(w => w.ByteSize) / 1e6:F1} MB, "
                + $"codebook form {model.Definition.Weights.Values.Where(w => w.Codebook is not null).Sum(w => w.Codebook!.ByteSize) / 1e6:F1} MB)");

            var ids = model.Tokenizer.Encode(DequantizedCheckpointParityTests.ParityText, addSpecial: true, parseSpecial: false);
            double nll = 0;
            Stopwatch clock;
            float[] last;
            using (var session = model.CreateSession(WellKnown.DecodeGraph))
            {
                float[] logits = [.. session.Process(ids.AsSpan(0, 1))];
                clock = Stopwatch.StartNew();
                for (int i = 1; i < ids.Length; i++)
                {
                    nll -= LogSoftmax(logits, ids[i]);
                    logits = [.. session.Process(ids.AsSpan(i, 1))];
                }

                clock.Stop();
                last = logits;
            }

            // The same text as one prompt (decoded panels): the last row's logits must be those of the single-row steps.
            using (var prompted = model.CreateSession(WellKnown.DecodeGraph))
            {
                float[] prefilled = [.. prompted.Process(ids)];
                double squares = prefilled.Zip(last, (a, b) => (double)(a - b) * (a - b)).Sum();
                double rms = Math.Sqrt(squares / prefilled.Length);
                output.WriteLine($"prompt of {ids.Length} tokens: last logits {rms:E2} RMS from single-row steps");
                Assert.True(rms < 0.1, $"prompt logits {rms:E2} RMS from single-row steps");
            }

            double perplexity = Math.Exp(nll / (ids.Length - 1));
            using var greedy = model.CreateSession(WellKnown.DecodeGraph);
            var prompt = model.Tokenizer.Encode("The capital of France is", addSpecial: true, parseSpecial: false);
            float[] next = [.. greedy.Process(prompt)];
            var generated = new List<int>();
            for (int step = 0; step < 8; step++)
            {
                int token = Array.IndexOf(next, next.Max());
                generated.Add(token);
                next = [.. greedy.Process([token])];
            }

            string continuation = model.Tokenizer.Decode([.. generated]);
            output.WriteLine($"{provider.Name}: perplexity {perplexity:F3} (dense path {DensePerplexity:F2}), {(ids.Length - 1) / clock.Elapsed.TotalSeconds:F1} tokens/s "
                + $"teacher-forced one by one, {codebookProducts} codebook products; greedy: The capital of France is{continuation}");
            Assert.InRange(perplexity / DensePerplexity, 0.995, 1.005);
            Assert.StartsWith("Paris", continuation.TrimStart(), StringComparison.Ordinal);
        }
        finally
        {
            slot.Device.Dispose();
        }
    }

    private static readonly Lazy<IComputeDevice> s_cpu = new(() =>
    {
        var provider = new CpuProvider();
        return provider.OpenDevice(provider.GetDevices()[0]);
    });

    private static IComputeDevice Cpu => s_cpu.Value;

    private static IExecutionProvider Provider() => Environment.GetEnvironmentVariable("SHARPLIGHT_TEST_PROVIDER")?.ToLowerInvariant() switch
    {
        CudaProvider.ProviderName => new CudaProvider(),
        CpuProvider.ProviderName => new CpuProvider(),
        _ => new VulkanProvider(),
    };

    /// <summary>The GPU under test, or null (none available, or the CPU provider is under test).</summary>
    private static IComputeDevice? OpenGpu()
    {
        var provider = Provider();
        if (provider is CpuProvider || !provider.CheckAvailability().IsAvailable)
        {
            return null;
        }

        var devices = provider.GetDevices();
        var device = Gpu(devices);
        return device is null ? null : provider.OpenDevice(device);
    }

    /// <summary>The first discrete GPU, else an integrated one (RADV with the NVIDIA driver hidden), else null.</summary>
    private static DeviceInfo? Gpu(IReadOnlyList<DeviceInfo> devices) =>
        devices.FirstOrDefault(d => d.Kind == DeviceKind.DiscreteGpu) ?? devices.FirstOrDefault(d => d.Kind == DeviceKind.IntegratedGpu);

    /// <summary>
    /// The codebook product and the dense product of <paramref name="weight"/> with the same activations <paramref name="values"/>
    /// (T rows) on <paramref name="device"/>; <paramref name="exactDense"/> keeps the CPU's f32 activations (no integer dots).
    /// </summary>
    private static (float[] Codebook, float[] Dense) Products(WeightInfo weight, float[] values, IComputeDevice device, bool exactDense)
    {
        var dense = new WeightInfo { Name = weight.Name + ".dense", Type = weight.Type, Shape = weight.Shape, Source = weight.Source };
        var lookup = new Dictionary<string, WeightInfo> { [weight.Name] = weight, [dense.Name] = dense };
        var b = new GraphBuilder("aqlm", name => lookup.GetValueOrDefault(name));
        long k = weight.Shape[1].Fixed;
        long n = weight.Shape[0].Fixed;
        int rows = (int)(values.Length / k);
        var x = b.Input("x", InputRole.Other, DataType.F32, new Shape(Dim.Sym("T"), k));
        var viaCodebook = b.MatMul(x, b.Weight(weight.Name));
        Assert.Equal("CodebookMatMul", viaCodebook.Producer!.Op.Name);
        b.Output("codebook", viaCodebook);
        b.Output("dense", b.Emit1("MatMul", [x, b.Weight(dense.Name)]));
        var graph = b.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions
            {
                MaxTokens = 260,
                ContextLength = 260,
                DisabledFeatures = exactDense ? new HashSet<string> { DeviceFeatures.IntDot } : new HashSet<string>(),
            },
            DeviceReserveBytes = 0,
        });
        model.SetInput(graph.Inputs.Single(v => v.Name == "x"), values.AsSpan());
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        model.Run(parameters);
        var codebook = new float[rows * n];
        var plain = new float[rows * n];
        model.GetOutput<float>("codebook", codebook);
        model.GetOutput<float>("dense", plain);
        return (codebook, plain);
    }

    private static float[] Activations(WeightInfo weight, int rows)
    {
        var random = new Random(186 + rows);
        var values = new float[rows * weight.Shape[1].Fixed];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = (float)(random.NextDouble() * 2 - 1);
        }

        return values;
    }

    /// <summary>Largest |a - b| over the largest |b|.</summary>
    private static double RelativeError(float[] a, float[] b)
    {
        double max = 0;
        double scale = 0;
        for (int i = 0; i < a.Length; i++)
        {
            max = Math.Max(max, Math.Abs(a[i] - b[i]));
            scale = Math.Max(scale, Math.Abs(b[i]));
        }

        return max / Math.Max(scale, 1e-30);
    }

    private static double LogSoftmax(float[] logits, int token)
    {
        float max = logits.Max();
        double sum = 0;
        foreach (float value in logits)
        {
            sum += Math.Exp(value - max);
        }

        return logits[token] - max - Math.Log(sum);
    }
}
