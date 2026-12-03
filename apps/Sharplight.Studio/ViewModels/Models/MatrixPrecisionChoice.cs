using Sharplight.Runtime;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A choice of the precision of f32-weight matmul, convolution and attention products (<see cref="MatrixPrecision"/>).</summary>
/// <param name="Value">The precision.</param>
/// <param name="Name">Shown in the picker.</param>
/// <param name="Description">What the choice trades, for the tooltip.</param>
internal sealed record MatrixPrecisionChoice(MatrixPrecision Value, string Name, string Description)
{
    /// <summary>The choices, the engine's default first.</summary>
    public static IReadOnlyList<MatrixPrecisionChoice> All { get; } =
    [
        new(MatrixPrecision.Strict, "Strict (default)",
            "Products of f32 weights as accurate as f32 arithmetic, also on GPUs with f16 tensor cores."),
        new(MatrixPrecision.Fast, "Fast",
            "One f16 tensor-core product per multiply-add (TF32-class accuracy, about 1e-4 to 1e-3 relative): faster image, audio and ONNX models on GPUs."),
        new(MatrixPrecision.Full, "Full",
            "Strict, and products on f16 / bf16 weights keep f32-accurate activations too: slower, for checking a model against a float32 reference."),
        new(MatrixPrecision.Reduced, "Reduced (opt-in)",
            "Faster kernels at f16 precision where Strict keeps near-f32 accuracy (e.g. delta-rule products and state of Qwen3.5-style models). Answers may differ slightly."),
    ];
}
