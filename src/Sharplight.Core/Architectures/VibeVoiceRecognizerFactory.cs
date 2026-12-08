using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates the <see cref="ISpeechRecognizer"/> of VibeVoice-ASR models (built by <see cref="VibeVoiceAsrAdapter"/>).</summary>
internal sealed class VibeVoiceRecognizerFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechRecognition;

    /// <inheritdoc/>
    public Type ClientType => typeof(ISpeechRecognizer);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => VibeVoiceRecognizer.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new VibeVoiceRecognizer(model);

    /// <summary>
    /// The audio encoder graph and the language model's multimodal session <see cref="VibeVoiceRecognizer"/> compiles on its first request and keeps
    /// (<see cref="SpeechFootprints.AudioLanguage"/>; #2469).
    /// </summary>
    public ModelFootprint? EstimateFootprint(TaskModel model)
        => SpeechFootprints.AudioLanguage(model, VibeVoiceAsrAdapter.AudioEncoderRole, VibeVoiceAsrAdapter.EncodeGraph);
}
