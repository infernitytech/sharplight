using Sharplight.Tasks;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A choice of where a speech recognizer computes its log-mel features (<see cref="AudioFeatureExtraction"/>).</summary>
/// <param name="Value">The choice.</param>
/// <param name="Name">Shown in the picker.</param>
/// <param name="Description">What the choice does, for the tooltip.</param>
internal sealed record AudioFeaturesChoice(AudioFeatureExtraction Value, string Name, string Description)
{
    /// <summary>The choices, the engine's default first.</summary>
    public static IReadOnlyList<AudioFeaturesChoice> All { get; } =
    [
        new(AudioFeatureExtraction.Auto, "Automatic (default)",
            "On the GPU when the model runs on a CUDA device (faster there with the same accuracy), otherwise on the CPU."),
        new(AudioFeatureExtraction.Host, "CPU",
            "Always on the CPU in double precision, before the audio goes to the model's device."),
        new(AudioFeatureExtraction.Graph, "Model's device",
            "Always as a graph on the model's device (framing, window, DFT and mel filter bank); only the normalization over the whole recording stays on the CPU."),
    ];
}
