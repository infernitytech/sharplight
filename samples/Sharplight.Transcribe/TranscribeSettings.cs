using Sharplight.Speech;

namespace Sharplight.Transcribe;

/// <summary>The parsed command line of <c>sharplight-transcribe</c>.</summary>
/// <param name="ModelPath">The model: an <c>.slm</c> package, a Hugging Face directory or a whisper.cpp <c>.bin</c> file.</param>
/// <param name="AudioPath">The WAV file to transcribe.</param>
/// <param name="UseCpu">Run on the CPU instead of a GPU.</param>
/// <param name="DeviceIndex">The device index within the provider, or null for the preferred one (discrete GPUs first).</param>
/// <param name="Recognition">The request settings.</param>
/// <param name="Format">The output format.</param>
/// <param name="Verbose">Print load and compile messages to standard error.</param>
/// <param name="Repeat">How often the file is transcribed (timing; only the last transcript is written).</param>
public sealed record TranscribeSettings(string ModelPath, string AudioPath, bool UseCpu, int? DeviceIndex, SpeechRecognitionOptions Recognition,
    TranscriptFormat Format, bool Verbose, int Repeat = 1)
{
    /// <summary>The GPU provider to run on (<c>--provider</c>), or <see langword="null"/> for the first available GPU provider.</summary>
    public string? ProviderName { get; init; }

    /// <summary>Where the model computes its log-mel features (<c>--audio-features</c>, <see cref="Tasks.TaskLoadOptions.AudioFeatureExtraction"/>).</summary>
    public Tasks.AudioFeatureExtraction AudioFeatureExtraction { get; init; } = Tasks.AudioFeatureExtraction.Auto;

    /// <summary>Prepare the recognizer as part of the load (<c>--warm-up</c>, <see cref="Tasks.TaskLoadOptions.WarmUp"/>).</summary>
    public bool WarmUp { get; init; } = true;
}
