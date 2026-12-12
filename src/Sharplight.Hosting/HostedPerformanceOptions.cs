using Sharplight.Runtime;

namespace Sharplight.Hosting;

/// <summary>
/// The hosting form of <see cref="PerformanceOptions"/> (#1966): overrides of the engine's performance defaults for a model or, under
/// <see cref="SharplightHostingOptions.Defaults"/>, for every model. A model's members override the defaults' member by member; a member
/// unset in both keeps the engine's default. JSON: <c>"performance": { "bf16ResidualStream": false, "fusedAttentionGate": false, "f16RerankerAttention": true, "bf16ConvWindows": true, "quantizedDenoiserActivations": true }</c>.
/// </summary>
public sealed class HostedPerformanceOptions
{
    /// <summary>bf16 residual stream between sublayers (<see cref="PerformanceOptions.Bf16ResidualStream"/>).</summary>
    public bool? Bf16ResidualStream { get; set; }

    /// <summary>bf16 SiLU·mul product of the NVFP4 gate / up GEMM (<see cref="PerformanceOptions.Bf16GatedActivations"/>).</summary>
    public bool? Bf16GatedActivations { get; set; }

    /// <summary>bf16 q / k / v projection outputs (<see cref="PerformanceOptions.Bf16ProjectionOutputs"/>).</summary>
    public bool? Bf16ProjectionOutputs { get; set; }

    /// <summary>Gated attention output in the prompt attention's epilogue (<see cref="PerformanceOptions.FusedAttentionGate"/>).</summary>
    public bool? FusedAttentionGate { get; set; }

    /// <summary>A reranker's attention in single f16 products (<see cref="PerformanceOptions.F16RerankerAttention"/>).</summary>
    public bool? F16RerankerAttention { get; set; }

    /// <summary>bf16 causal-convolution windows beside an f32 recurrent state (<see cref="PerformanceOptions.Bf16ConvWindows"/>).</summary>
    public bool? Bf16ConvWindows { get; set; }

    /// <summary>8-bit activations in a diffusion denoiser's quantized products (<see cref="PerformanceOptions.QuantizedDenoiserActivations"/>).</summary>
    public bool? QuantizedDenoiserActivations { get; set; }

    /// <summary>The engine's options: each member of <paramref name="model"/>, else of <paramref name="defaults"/>, else unset (the engine's default).</summary>
    /// <param name="model">The model's own settings, or null.</param>
    /// <param name="defaults">The host's defaults, or null.</param>
    /// <returns>The resolved options; <see cref="PerformanceOptions.Default"/> when nothing is set.</returns>
    internal static PerformanceOptions Resolve(HostedPerformanceOptions? model, HostedPerformanceOptions? defaults)
    {
        if (model is null && defaults is null)
        {
            return PerformanceOptions.Default;
        }

        return new PerformanceOptions
        {
            Bf16ResidualStream = model?.Bf16ResidualStream ?? defaults?.Bf16ResidualStream,
            Bf16GatedActivations = model?.Bf16GatedActivations ?? defaults?.Bf16GatedActivations,
            Bf16ProjectionOutputs = model?.Bf16ProjectionOutputs ?? defaults?.Bf16ProjectionOutputs,
            FusedAttentionGate = model?.FusedAttentionGate ?? defaults?.FusedAttentionGate,
            F16RerankerAttention = model?.F16RerankerAttention ?? defaults?.F16RerankerAttention,
            Bf16ConvWindows = model?.Bf16ConvWindows ?? defaults?.Bf16ConvWindows,
            QuantizedDenoiserActivations = model?.QuantizedDenoiserActivations ?? defaults?.QuantizedDenoiserActivations,
        };
    }
}
