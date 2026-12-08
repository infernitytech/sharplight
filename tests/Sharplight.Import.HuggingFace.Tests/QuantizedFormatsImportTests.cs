using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// The quantized formats of the second and third quantization rounds (tests/Sharplight.Families.Tests/tools/mk_tiny_quantized_formats.py /
/// mk_tiny_quantized_formats3.py, references from hf_quant_reference_formats.py / hf_quant_reference_formats3.py; act-order Marlin and AWQ
/// exllama from vLLM 0.11's Marlin and ExLlama kernels, hf_quant_reference_marlin.py / hf_quant_reference_exllama.py), checked like <see cref="QuantizedImportTests"/>: every converted weight against
/// the library's own dequantization, bit for bit, on the CPU and on Vulkan, with the expected quantized type. Skips when the
/// checkpoints are absent.
/// </summary>
public sealed class QuantizedFormatsImportTests(ITestOutputHelper output)
{
    /// <summary>Checkpoint directory (under ~/models/hf/quant) and the type its linear weights must convert to.</summary>
    public static TheoryData<string, string> Checkpoints() => new()
    {
        { "tiny/tiny-llama-mlx-2bit-g64", "q4_1_g64" },
        { "tiny/tiny-llama-mlx-3bit-g64", "q4_1_g64" },
        { "tiny/tiny-llama-mlx-5bit-g64", "q5_1" },
        { "tiny/tiny-llama-mlx-6bit-g64", "q6_1_g64" },
        { "tiny/tiny-llama-mlx-mxfp4", "mxfp4" },
        { "tiny/tiny-llama-mlx-nvfp4", "nvfp4" },
        { "tiny/tiny-llama-mlx-mxfp8", "f8e4m3_b32" },
        { "tiny/tiny-llama-autoround-gptq-4bit-sym", "q4z_g128" },
        { "tiny/tiny-llama-autoround-gptq-4bit-asym-g32", "q4z_g32" },
        { "tiny/tiny-llama-autoround-gptq-2bit-g64", "q4z_g32" },
        { "tiny/tiny-llama-autoround-awq-4bit", "q4z_g128" },
        { "tiny/tiny-llama-eetq-int8", "q8z_g128" },
        { "tiny/tiny-llama-hqq-4bit-g64", "q4z_g32" },
        { "tiny/tiny-llama-hqq-8bit-g128", "q8z_g128" },
        { "tiny/tiny-llama-hqq-3bit-g64", "q4z_g32" },
        { "tiny/tiny-llama-hqq-2bit-g32", "q4z_g32" },
        { "tiny/tiny-llama-hqq-1bit-g64", "q4z_g32" },
        { "tiny/tiny-llama-hqq-4bit-g64-axis0", "bf16" },
        { "tiny/tiny-llama-awq-gemv-fast", "q4_1" },
        { "tiny/tiny-llama-awq-gemv-fast-g64", "q4_1_g64" },
        { "tiny/tiny-llama-awq-marlin", "q4z_g128" },
        { "tiny/tiny-llama-gptq-marlin-4bit-g128", "q4z_g128" },
        { "tiny/tiny-llama-gptq-marlin-4bit-g64", "q4z_g32" },
        { "tiny/tiny-llama-gptq-marlin-8bit-channel", "q8z_g128" },
        { "tiny/tiny-llama-gptq-marlin-4bit-g128-actorder", "q4z_g128" },
        { "tiny/tiny-llama-gptq-marlin-8bit-g128-actorder", "q8z_g128" },
        { "tiny/tiny-llama-awq-exllama", "q4z_g128" },
        { "tiny/tiny-llama-awq-exllama-repacked", "q4z_g128" },
        { "tiny/tiny-llama-quark-int4-g128", "q4z_g128" },
        { "tiny/tiny-llama-quark-int4-g64-sym", "q4z_g32" },
        { "tiny/tiny-llama-quark-int4-g128-f32scale", "bf16" },
        { "tiny/tiny-llama-quark-int8-channel", "q8z_g128" },
        { "tiny/tiny-llama-quark-mxfp6-e3m2", "f8e4m3_b32" },
        { "tiny/tiny-llama-quark-mxfp6-e2m3", "f8e4m3_b32" },
        { "tiny/tiny-llama-quark-mx-fp6-e3m2", "f8e4m3_b32" },
        { "tiny/tiny-llama-torchao-int8wo", "q8z_g128" },
        { "tiny/tiny-llama-torchao-int8wo-g128", "q8z_g128" },
        { "tiny/tiny-llama-torchao-float8wo", "f8e4m3_b128" },
        { "tiny/tiny-llama-torchao-int4-g32", "q4_1" },
        { "tiny/tiny-llama-torchao-int4-g64", "q4_1_g64" },
        { "tiny/tiny-llama-torchao-int4-g128", "q4_1" },
        { "tiny/tiny-llama-torchao-int4-tile-g32", "q4_1" },
        { "tiny/tiny-llama-torchao-int4-tile-g64", "q4_1_g64" },
        { "tiny/tiny-llama-torchao-int4-tile-g128", "q4_1" },
        { "tiny/tiny-llama-torchao-int4-tile-hqq-g64", "q4_1_g64" },
        { "tiny/tiny-llama-torchao-int4-tile-prescale", "bf16" },
        { "tiny/tiny-llama-torchao-int4-f8dyn", "q4z_g128" },
        { "tiny/tiny-llama-torchao-int4-cpu-avx512-g128", "q4_1" },
        { "tiny/tiny-llama-torchao-int4-cpu-avx512-g32", "q4_1" },
        { "tiny/tiny-llama-torchao-int4-cpu-avx512-hqq-g64", "q4_1_g64" },
        { "tiny/tiny-llama-torchao-int4-cpu-avx512-prescale", "bf16" },
        { "tiny/tiny-llama-torchao-int4-cpu-avx2-g64", "q4_1_g64" },
        { "tiny/tiny-llama-torchao-int4-cpu-default-g128", "q4_1" },
        { "tiny/tiny-llama-torchao-intx-4bit-g32", "q4z_g32" },
        { "tiny/tiny-llama-torchao-intx-4bit-channel", "q4z_g128" },
        { "tiny/tiny-llama-torchao-intx-4bit-g128-hqq", "q4z_g128" },
        { "tiny/tiny-llama-torchao-intx-4bit-g16", "bf16" },
        { "tiny/tiny-llama-torchao-intx-3bit-g64-asym", "q4z_g32" },
        { "tiny/tiny-llama-torchao-intx-1bit-g32-asym", "q4z_g32" },
        { "tiny/tiny-llama-torchao-intx-6bit-g32-asym", "q8z_g32" },
        { "tiny/tiny-llama-torchao-intx-8bit-g128", "q8z_g128" },
        { "tiny/tiny-llama-torchao-intx-dyn8-4bit-g32", "q4z_g32" },
        { "tiny/tiny-llama-quanto-int8", "q8z_g128" },
        { "tiny/tiny-llama-quanto-int4", "q4_1" },
        { "tiny/tiny-llama-quanto-int2", "q4_1" },
        { "tiny/tiny-llama-quanto-float8", "f8e4m3_b128" },
    };

    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void DequantizesLikeTheLibraryOnCpu(string checkpoint, string type) => QuantizedImportTests.Check(output, checkpoint, type, vulkan: false, Tolerance(checkpoint));

    [Theory]
    [MemberData(nameof(Checkpoints))]
    public void DequantizesLikeTheLibraryOnVulkan(string checkpoint, string type) => QuantizedImportTests.Check(output, checkpoint, type, vulkan: true, Tolerance(checkpoint));

    /// <summary>
    /// torchao int4 in the default <c>plain</c> format and with HQQ qparams: q4_1 with the bias zero - 8 * scale rounded to f16 (#522), within
    /// half an f16 ulp of the bias of the formula in f32 (the biases stay below 0.25: 2^-14 measured, 2^-13 allowed); against the BF16 output
    /// of torchao's kernel (HQQ) also one BF16 ulp of the value.
    /// </summary>
    private static double Tolerance(string checkpoint) => checkpoint switch
    {
        "tiny/tiny-llama-torchao-int4-g32" or "tiny/tiny-llama-torchao-int4-g64" or "tiny/tiny-llama-torchao-int4-g128"
            or "tiny/tiny-llama-torchao-int4-tile-hqq-g64" or "tiny/tiny-llama-torchao-int4-cpu-avx512-hqq-g64" => 1.0 / 8192,
        _ => 0,
    };
}
