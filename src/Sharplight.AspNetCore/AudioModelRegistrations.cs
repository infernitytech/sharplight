using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// The audio-model registrations of <c>services.AddSharplightSpeechRecognizer(...)</c>: recognizers given directly and recognizers resolved from the container on first use; resolved
/// into the singleton <see cref="AudioApiOptions"/> on the first request.
/// </summary>
internal sealed class AudioModelRegistrations
{
    /// <summary>Recognizers given directly, by name.</summary>
    public Dictionary<string, ISpeechRecognizer> Recognizers { get; } = new(StringComparer.Ordinal);

    /// <summary>Recognizers resolved from the container, by name.</summary>
    public Dictionary<string, Func<IServiceProvider, ISpeechRecognizer>> Lazy { get; } = new(StringComparer.Ordinal);

    /// <summary>Synthesizers given directly, by name.</summary>
    public Dictionary<string, ISpeechSynthesizer> Synthesizers { get; } = new(StringComparer.Ordinal);

    /// <summary>Conversation models given directly, by name.</summary>
    public Dictionary<string, ISpeechConversation> Conversations { get; } = new(StringComparer.Ordinal);

    /// <summary>The default conversation model name.</summary>
    public string? DefaultConversation { get; set; }

    /// <summary>The default synthesizer name.</summary>
    public string? DefaultSynthesizer { get; set; }

    /// <summary>The default model name.</summary>
    public string? DefaultRecognizer { get; set; }

    /// <summary>The <c>configure</c> callbacks of the registrations, applied in order after the models are resolved.</summary>
    public List<Action<AudioApiOptions>> Configurations { get; } = [];

    /// <summary>Adds <paramref name="configure"/> to <see cref="Configurations"/> unless it is <see langword="null"/>.</summary>
    /// <param name="configure">The callback, or <see langword="null"/>.</param>
    public void Configure(Action<AudioApiOptions>? configure)
    {
        if (configure is not null)
        {
            Configurations.Add(configure);
        }
    }

    /// <summary>Resolves every registration.</summary>
    /// <param name="provider">The container.</param>
    public AudioApiOptions Resolve(IServiceProvider provider)
    {
        var models = new AudioApiOptions { DefaultRecognizer = DefaultRecognizer, DefaultSynthesizer = DefaultSynthesizer, DefaultConversation = DefaultConversation };
        foreach (var (name, conversation) in Conversations)
        {
            models.Conversations[name] = conversation;
        }

        foreach (var (name, synthesizer) in Synthesizers)
        {
            models.Synthesizers[name] = synthesizer;
        }

        foreach (var (name, recognizer) in Recognizers)
        {
            models.Recognizers[name] = recognizer;
        }

        foreach (var (name, resolve) in Lazy)
        {
            models.Recognizers[name] = resolve(provider);
        }

        foreach (var configure in Configurations)
        {
            configure(models);
        }

        return models;
    }
}
