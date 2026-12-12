using Sharplight.Graph;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>Graph builders of diffusion denoisers (the transformers and U-Nets a sampler evaluates once per step).</summary>
internal static class DenoiserGraphs
{
    /// <summary>
    /// A graph builder for a denoiser's graph: its products of quantized weights keep f16 activations
    /// (<see cref="GraphBuilder.QuantizedMatMulActivations"/> off; #2558). The sampler feeds each step's error into the next, and the
    /// distilled few-step samplers amplify the first step's: MiniMax H3's int8 (q8_1) activations in the K-quant / Q8_0 prompt GEMMs on
    /// CUDA gave 2-6x the first evaluation's error of f16 activations, and text → video ended 4-5 dB further from diffusers (Q4_K 35.3 vs
    /// 39.6 dB, Q8_0 24.0 vs 29.1 dB) for 5-8 % less time per step (docs/benchmarks/2558.md). Products marked so take the f16 tensor-core
    /// GEMMs on dequantized weights, not the f32 kernels of <see cref="GraphBuilder.F32MatMulActivations"/>.
    /// <see cref="Runtime.PerformanceOptions.QuantizedDenoiserActivations"/> brings the int8 GEMMs back.
    /// </summary>
    /// <param name="name">Graph name.</param>
    /// <param name="weights">Canonical weight lookup.</param>
    /// <returns>The builder.</returns>
    public static GraphBuilder Builder(string name, Func<string, WeightInfo?> weights) => new(name, weights) { QuantizedMatMulActivations = false };
}
