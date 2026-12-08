using System.Runtime.InteropServices;
using Sharplight.Cpu;
using Sharplight.Graph;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Tests;
using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// Quantized Hugging Face checkpoints made by the quantization libraries themselves (tests/Sharplight.Families.Tests/tools/
/// mk_tiny_quantized.py: llm-compressor, AutoAWQ, bitsandbytes, GPTQ packed following gptqmodel) and small real Hub checkpoints,
/// each with the library's own dequantization of its weights (hf_quant_reference.py, <c>sharplight-reference/</c>): every converted
/// weight is read back through a Gather graph on the CPU and on the GPU under test (Vulkan, or the provider
/// <c>SHARPLIGHT_TEST_PROVIDER</c> names, tests/Shared/TestGpu.cs), put back into the checkpoint's column order (act-order
/// weights are stored sorted by group) and rounded to the dtype the library dequantizes to; it must equal the library's values bit
/// for bit (for the formats documented to decode to BF16 at load, HQQ with axis 0: the library's values rounded to
/// BF16), and it must have kept the expected quantized type. Skips when the
/// checkpoints are absent.
/// </summary>
public sealed class QuantizedImportTests(ITestOutputHelper output)
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    /// <summary>Checkpoint directory (under ~/models/hf/quant) and the type its linear weights must convert to.</summary>
    public static TheoryData<string, string> Checkpoints() => new()
    {
        { "tiny/tiny-llama-ct-nvfp4a16", "nvfp4_gs" },
        { "tiny/tiny-llama-ct-mxfp4a16", "mxfp4" },
        { "tiny/tiny-llama-ct-w4a16-g128", "q4z_g128" },
        { "tiny/tiny-llama-ct-w4a16-actorder", "q4z_g128" },
        { "tiny/tiny-llama-ct-w4a16-asym-g32", "q4z_g32" },
        { "tiny/tiny-llama-ct-w8a16-channel", "q8z_g128" },
        { "tiny/tiny-llama-ct-w8a8-int", "q8z_g128" },
        { "tiny/tiny-llama-awq-gemm", "q4z_g128" },
        { "tiny/tiny-llama-awq-gemv", "q4z_g128" },
        { "tiny/tiny-llama-bnb-nf4", "nf4_b64" },
        { "tiny/tiny-llama-bnb-nf4-double", "nf4_b64" },
        { "tiny/tiny-llama-bnb-fp4", "fp4_b64" },
        { "tiny/tiny-llama-bnb-int8", "q8a_g32" },
        { "tiny/tiny-llama-gptq-4bit-g128-sym", "q4z_g128" },
        { "tiny/tiny-llama-gptq-4bit-g128-actorder", "q4z_g128" },
        { "tiny/tiny-llama-gptq-4bit-g32-v2", "q4z_g32" },
        { "tiny/tiny-llama-gptq-3bit-g128", "q4z_g128" },
        { "tiny/tiny-llama-gptq-8bit-channel", "q8z_g128" },
        { "tiny/tiny-llama-quark-mxfp4", "mxfp4" },
        { "tiny/tiny-llama-mlx-4bit-g64", "q4_1_g64" },
        { "tiny/tiny-llama-mlx-4bit-g32", "q4_1" },
        { "tiny/tiny-llama-mlx-8bit-g64", "q8_1_g64" },
        { "NVFP4_Qwen3-0.6B-FP4", "nvfp4_gs" },
        { "mgoin_Qwen3-0.6B-NVFP4", "nvfp4_gs" },
    };

    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void DequantizesLikeTheLibraryOnCpu(string checkpoint, string type) => Check(output, checkpoint, type, vulkan: false);

    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void DequantizesLikeTheLibraryOnVulkan(string checkpoint, string type) => Check(output, checkpoint, type, vulkan: true);

    /// <summary>
    /// MLX checkpoints whose <c>model.layers.0.mlp.down_proj</c> has a few rows of tiny weights (mk_tiny_quantized.py
    /// <c>small_rows</c>, #2408), so some of its BF16 scales are no f16 values: that weight keeps its codes as bytes behind the bf16 scales
    /// and biases (<c>q8_1b_g64</c>; #2279 at 8 bits, #2408 at 4 bits instead of BF16 for the whole weight). The other weights keep their
    /// f16 forms.
    /// </summary>
    public static TheoryData<string, string, string> SmallScaleCheckpoints() => new()
    {
        { "tiny/tiny-llama-mlx-4bit-g64-small-scales", "q4_1_g64", "q8_1b_g64" },
        { "tiny/tiny-llama-mlx-8bit-g64-small-scales", "q8_1_g64", "q8_1b_g64" },
    };

    [Theory]
    [MemberData(nameof(SmallScaleCheckpoints))]
    public void SmallBf16ScalesDequantizeLikeTheLibraryOnCpu(string checkpoint, string type, string smallType) =>
        Check(output, checkpoint, type, vulkan: false, typeOf: SmallScaleType(smallType));

    [Theory]
    [MemberData(nameof(SmallScaleCheckpoints))]
    public void SmallBf16ScalesDequantizeLikeTheLibraryOnVulkan(string checkpoint, string type, string smallType) =>
        Check(output, checkpoint, type, vulkan: true, typeOf: SmallScaleType(smallType));

    private static Dictionary<string, string> SmallScaleType(string type) => new() { ["model.layers.0.mlp.down_proj.weight"] = type };

    /// <summary>Converts the weights of one checkpoint and compares them with the library's dequantization (see the class summary).</summary>
    /// <param name="output">The test output.</param>
    /// <param name="checkpoint">Checkpoint directory under ~/models/hf/quant.</param>
    /// <param name="type">The type the linear weights must convert to.</param>
    /// <param name="vulkan">Decode on Vulkan instead of the CPU.</param>
    /// <param name="tolerance">0: bit for bit. Else the largest absolute difference allowed (torchao int4 with f16-rounded biases, #522),
    /// plus one BF16 ulp of the value against a BF16 reference; against an F32 reference the mean difference must also stay below that of
    /// decoding the formula to BF16.</param>
    /// <param name="typeOf">Weights (by name) that must convert to another type than <paramref name="type"/>.</param>
    internal static void Check(ITestOutputHelper output, string checkpoint, string type, bool vulkan, double tolerance = 0,
        IReadOnlyDictionary<string, string>? typeOf = null)
    {
        string directory = Path.Combine(Home, "models", "hf", "quant", checkpoint);
        string referenceDirectory = Path.Combine(directory, "sharplight-reference");
        Assert.SkipUnless(Directory.Exists(referenceDirectory), $"{referenceDirectory} not present");
        var device = OpenDevice(vulkan);
        Assert.SkipWhen(device is null, "provider not available");

        using var config = HfConfig.Load(directory);
        using var model = SafetensorsCheckpoint.Open(directory);
        using var reference = SafetensorsCheckpoint.Open(referenceDirectory);
        var resolved = HfQuantizedWeights.Resolve(config, model.Tensors);
        int checkedWeights = 0;
        foreach (var (name, expected) in reference.Tensors)
        {
            if (!name.StartsWith("dequant.", StringComparison.Ordinal))
            {
                continue;
            }

            string weightName = name["dequant.".Length..] + ".weight";
            var weight = resolved[weightName].ToWeightInfo();
            Assert.Equal(DataType.Get(typeOf?.GetValueOrDefault(weightName) ?? type), weight.Type);
            float[] actual = Decode(weight, device!);
            float[] library = WeightValues.ReadFloats(expected.ToWeightInfo());
            Assert.Equal(library.Length, actual.Length);
            long columns = weight.Shape[-1].Fixed;
            int mismatches = 0;
            string first = "";
            double maxError = 0, sumError = 0, sumBf16Error = 0;
            for (long i = 0; i < actual.LongLength; i++)
            {
                long row = i / columns;
                long column = weight.InputOrder is { } order ? row * columns + order[i % columns] : i;
                float value = Round(actual[i], expected.DType);
                // Formats decoded to BF16 at load (HQQ with axis 0) are the library's values rounded to BF16.
                float want = weight.Type == DataType.BF16 ? Round(library[column], "BF16") : library[column];
                double error = Math.Abs((double)value - want);
                maxError = Math.Max(maxError, error);
                sumError += error;
                sumBf16Error += Math.Abs((double)Round(library[column], "BF16") - library[column]);
                // Against a BF16 reference our value is rounded to BF16 too: a value near a rounding midpoint may land one BF16 ulp away.
                double allowed = tolerance + (expected.DType == "BF16" && want != 0 ? Math.ScaleB(1, Math.ILogB(want) - 7) : 0);
                if (tolerance > 0 ? error > allowed
                    : BitConverter.SingleToInt32Bits(value) != BitConverter.SingleToInt32Bits(want) && !(value == 0 && want == 0))
                {
                    if (mismatches++ == 0)
                    {
                        first = $"[{row}, {column % columns}] {value:R} (f32 {actual[i]:R}), library {want:R}";
                    }
                }
            }

            Assert.True(mismatches == 0, $"{checkpoint} {weightName} ({weight.Type}): {mismatches} values differ from the library's {expected.DType} dequantization, first {first}");
            if (tolerance > 0)
            {
                output.WriteLine($"{weightName}: max error {maxError:E2}, mean {sumError / actual.Length:E2} (BF16 decoding {sumBf16Error / actual.Length:E2})");
                if (expected.DType == "F32")
                {
                    Assert.True(sumError < sumBf16Error, $"{checkpoint} {weightName}: mean error {sumError / actual.Length:E2} is not below BF16 decoding's {sumBf16Error / actual.Length:E2}");
                }
            }

            checkedWeights++;
        }

        output.WriteLine($"{checkpoint}: {checkedWeights} weights {(tolerance > 0 ? $"within {tolerance:E1}" : "bit-exact")} ({type})");
        Assert.True(checkedWeights > 0, "the reference holds no dequantized weights");
    }

    /// <summary><paramref name="value"/> rounded to the library's dtype, as the library's f16/bf16 dequantization rounds it.</summary>
    private static float Round(float value, string dtype) => dtype switch
    {
        "F16" => (float)(Half)value,
        "BF16" => BFloat16.Round(value),
        _ => value,
    };

    /// <summary>The GPU under test (Vulkan unless <c>SHARPLIGHT_TEST_PROVIDER</c> names another), opened once per process.</summary>
    private static readonly Lazy<IComputeDevice?> s_gpu = new(() => TestGpu.Open().Device);

    private static IComputeDevice? OpenDevice(bool vulkan)
    {
        if (vulkan)
        {
            return s_gpu.Value;
        }

        IExecutionProvider provider = new CpuProvider();
        return provider.CheckAvailability().IsAvailable ? provider.OpenDevice(provider.GetDevices()[0]) : null;
    }

    /// <summary>Every row of <paramref name="weight"/> in f32, gathered by the device's own weight decoder.</summary>
    private static float[] Decode(WeightInfo weight, IComputeDevice device)
    {
        long rows = weight.Shape[0].Fixed;
        long columns = weight.Shape[-1].Fixed;
        var builder = new GraphBuilder("dequantize", name => name == weight.Name ? weight : null);
        var indices = builder.Input("rows", InputRole.Other, DataType.I32, new Shape([Dim.Sym("T")]));
        builder.Output("y", builder.Gather(builder.Weight(weight.Name), indices));
        using var compiled = CompiledModel.Compile(builder.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = rows, ContextLength = 16 },
            DeviceReserveBytes = 0,
        });
        int[] all = [.. Enumerable.Range(0, (int)rows)];
        compiled.SetInput(indices, MemoryMarshal.AsBytes(all.AsSpan()));
        var parameters = new RunParameters();
        parameters.Symbols["T"] = rows;
        parameters.Scalars["n_past"] = 0;
        compiled.Run(parameters);
        var result = new float[rows * columns];
        compiled.GetOutput<float>("y", result);
        return result;
    }
}
