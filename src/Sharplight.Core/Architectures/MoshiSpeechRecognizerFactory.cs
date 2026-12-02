using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates the <see cref="ISpeechRecognizer"/> of Kyutai's delayed-streams STT models (<see cref="MoshiAdapter"/> without a depformer).</summary>
internal sealed class MoshiSpeechRecognizerFactory : ITaskClientFactory
{
    private readonly IServiceProvider? _services;

    /// <summary>Creates the factory.</summary>
    /// <param name="services">The container the recognizers resolve a voice activity detector from, or <see langword="null"/> outside dependency injection.</param>
    public MoshiSpeechRecognizerFactory(IServiceProvider? services = null)
    {
        _services = services;
    }

    /// <inheritdoc/>
    public string Kind => ModelKinds.SpeechRecognition;

    /// <inheritdoc/>
    public Type ClientType => typeof(ISpeechRecognizer);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => MoshiSpeechRecognizer.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new MoshiSpeechRecognizer(model, _services);
}
