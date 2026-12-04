using System.Diagnostics;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// Prompt GEMM throughput on the Metal device (#788): Llama-3.1-8B's matmul shapes at 512 rows, timed by wall clock over repeated runs of
/// a graph holding only that product (plus the f16 copy of x). Explicit: run with
/// <c>-method "*GemmThroughputTests*" -explicit only -showLiveOutput</c>; compare kernel variants interleaved, the M6's speed drifts.
/// </summary>
public sealed class GemmThroughputTests(ITestOutputHelper output)
{
    public static TheoryData<string, int, int, int> Shapes => new()
    {
        { "q4_k", 14336, 4096, 512 },  // gate / up
        { "q4_k", 4096, 14336, 512 },  // ffn_down
        { "q6_k", 4096, 14336, 512 },  // ffn_down (Q4_K_M's q6_k layers)
        { "q4_k", 4096, 4096, 512 },   // q / o
        { "q8_0", 4096, 4096, 512 },
        { "q8_0", 5120, 1280, 1500 },   // Whisper large-v3 encoder fc1 (one 30 s window, #1260)
        { "q8_0", 1280, 5120, 1500 },   // fc2
        { "q8_0", 1280, 1280, 1500 },   // q / k / v / o
        { "q4_0", 15360, 3840, 512 },  // Gemma 4 12B QAT ffn
        { "q4_k", 14336, 4096, 72 },   // partial tiles, batched prompts
        { "q4_k", 14336, 4096, 160 },
        { "q4_k", 4096, 4096, 200 },
        { "q4_k", 14336, 4096, 2048 },
        { "q4_k", 10240, 2560, 2048 },  // Gemma 4 E4B gate / up (#1310)
        { "q4_k", 2560, 10240, 2048 },  // E4B ffn_down
        { "q6_k", 2560, 10240, 2048 },
        { "q8_0", 10240, 2560, 2048 },
        { "q4_k", 2048, 2560, 2048 },   // E4B q
        { "q4_k", 2560, 2048, 2048 },   // E4B attn_out (#1317)
        { "nvfp4", 10240, 2560, 2048 }, // E4B NVFP4 GGUF gate / up (#1369)
        { "nvfp4", 2560, 10240, 2048 }, // E4B NVFP4 ffn_down
        { "nvfp4", 2048, 2560, 2048 },
        { "nvfp4_gs", 10240, 2560, 2048 }, // E4B NVFP4 safetensors (global scale per row) gate / up
        { "f16", 10240, 2560, 2048 },   // E4B gate / up shape without dequantization (#1317)
        { "f32", 256, 2560, 2048 },     // E4B per-layer-embedding gate (f32 weights, strict precision: split-f16 on tensor operations, #1318)
        { "f32", 2560, 256, 2048 },     // E4B per-layer-embedding projection
        { "f32", 256, 2560, 512 },
        { "f32", 2560, 256, 512 },
        { "f32", 2560, 256, 64 },
        { "f32", 256, 2560, 64 },
        { "f32", 2560, 256, 16 },
        { "f32", 256, 2560, 16 },
        { "f32", 256, 2560, 128 },
        { "f32", 2560, 256, 128 },
        { "f32", 4096, 4096, 512 },
        { "f16_full", 4096, 4096, 512 },  // f16 / bf16 weights under full precision: two-product split form on tensor operations (#999)
        { "f16_full", 10240, 2560, 2048 },
        { "f16_full", 2560, 10240, 2048 },
        { "f16_full", 2560, 256, 512 },
        { "f16_full", 2560, 256, 64 },
        { "f16_full", 256, 2560, 128 },
        { "bf16_full", 4096, 4096, 512 },
        { "bf16_full", 2560, 10240, 2048 },
    };

    [Theory(Explicit = true)]
    [MemberData(nameof(Shapes))]
    public void GemmThroughput(string format, int n, int k, int rows)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var provider = new MetalProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No usable Metal device.");
        var type = format switch { "q4_k" => DataType.Q4_K, "q6_k" => DataType.Q6_K, "q8_0" => DataType.Q8_0, "q4_0" => DataType.Q4_0, "nvfp4" => DataType.NVFP4, "nvfp4_gs" => DataType.NVFP4_GS, "f32" => DataType.F32, "bf16_full" => DataType.BF16, _ => DataType.F16 };
        using var device = provider.OpenDevice(provider.GetDevices()[0]);
        var tg = new TG("gemm-bench");
        var x = tg.InF("x", TG.T, k);
        tg.B.Output("y", tg.B.MatMul(x, tg.RandW("w", type, 0.05f, n, k)));
        var graph = tg.B.Build();
        using var model = CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = rows, ContextLength = 256, MatrixPrecision = format.EndsWith("_full", StringComparison.Ordinal) ? MatrixPrecision.Full : MatrixPrecision.Strict },
            DeviceReserveBytes = 0,
        });
        var data = new float[rows * k];
        for (int i = 0; i < data.Length; i++)
        {
            data[i] = MathF.Sin(i * 0.37f);
        }

        model.SetInput(graph.Inputs[0], System.Runtime.InteropServices.MemoryMarshal.AsBytes(data.AsSpan()));
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        var y = new float[rows * n];
        int runs = Environment.GetEnvironmentVariable("SHARPLIGHT_BENCH_RUNS") is { } r ? int.Parse(r, System.Globalization.CultureInfo.InvariantCulture) : 20;
        for (int i = 0; i < 5; i++)
        {
            model.Run(parameters);
        }

        model.GetOutput<float>("y", y);
        var best = double.MaxValue;
        var total = 0.0;
        for (int i = 0; i < runs; i++)
        {
            var sw = Stopwatch.StartNew();
            model.Run(parameters);
            model.GetOutput<float>("y", y);
            double ms = sw.Elapsed.TotalMilliseconds;
            best = Math.Min(best, ms);
            total += ms;
        }

        double flops = 2.0 * rows * n * k;
        double checksum = 0;
        for (int i = 0; i < y.Length; i += 97)
        {
            checksum += y[i];
        }

        output.WriteLine($"{format} [{k}->{n}] T={rows}: best {best:F2} ms ({flops / best / 1e9:F2} TFLOPS), mean {total / runs:F2} ms, checksum {checksum:G9}");

        // With SHARPLIGHT_MTL_PROFILE=1 every launch runs alone: its fastest GPU time, without the output copy of the wall-clock number (#1317).
        foreach (var segment in model.Segments.OfType<IProfiledSegment>())
        {
            foreach (var (name, v) in segment.ProfileData.OrderByDescending(kv => kv.Value.Ms))
            {
                output.WriteLine($"  gpu min {v.MinMs:F3} ms ({flops / v.MinMs / 1e9:F2} TFLOPS if the GEMM) {name}");
            }
        }
    }
}
