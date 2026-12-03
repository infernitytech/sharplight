namespace Sharplight.Studio.Services.Runtime;

/// <summary>The voices a chat model speaks with in its own voice (<see cref="Models.ModelCapabilities.SpeechOutput"/>, MiniCPM-o 4.5; #1205).</summary>
/// <param name="DefaultVoice">The voice used when a request names none.</param>
/// <param name="Voices">Every voice: the built-in ones and the saved voices of the model's family (<see cref="Architecture"/>).</param>
/// <param name="Architecture">The family of the saved voices the model speaks with and makes from recordings, or null when it takes no voices from recordings.</param>
internal sealed record ChatOwnVoices(string DefaultVoice, IReadOnlyList<string> Voices, string? Architecture)
{
    /// <summary>The model takes voices from recordings (<see cref="ILoadedModel.CreateOwnVoiceAsync"/>).</summary>
    public bool CanCreate => Architecture is not null;
}
