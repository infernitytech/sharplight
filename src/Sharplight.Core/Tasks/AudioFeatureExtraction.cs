namespace Sharplight.Tasks;

/// <summary>Where a speech recognizer computes its log-mel features (<see cref="TaskLoadOptions.AudioFeatureExtraction"/>).</summary>
public enum AudioFeatureExtraction
{
    /// <summary>On the host CPU in double precision (the default).</summary>
    Host,

    /// <summary>
    /// As a graph on the model's devices (framing, window, DFT, power, mel filter bank and logarithm); the dynamic-range clamp and the
    /// per-channel normalization, which need the whole recording, stay on the host. Models whose front end is not log-mel ignore it.
    /// </summary>
    Graph,
}
