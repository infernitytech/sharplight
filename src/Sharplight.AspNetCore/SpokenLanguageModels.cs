using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Speech;

namespace Sharplight.AspNetCore;

/// <summary>
/// The server's spoken-language identifier for recognizers that need a language (#2876: <see cref="ISpeechRecognizer.RequiresLanguage"/>, e.g. Canary, Nemotron, Cohere
/// Transcribe): requests without one (no <c>language</c>, or <c>auto</c>) to <c>/v1/audio/transcriptions</c> (upload and live WebSocket) and <c>/v1/realtime</c> run
/// with the language it identifies (<see cref="SpeechRecognizerExtensions.WithLanguageIdentifier"/>) instead of failing.
/// </summary>
internal static class SpokenLanguageModels
{
    /// <summary>
    /// <paramref name="recognizer"/> with the server's identifier attached when it needs a language and has none attached: the request context's
    /// <see cref="SharplightRequestContext.LanguageIdentificationModel"/> or <see cref="SharplightServerOptions.LanguageIdentificationModel"/> (a
    /// <c>spoken-language-identification</c> model of the host, leased as a companion of the recognizer without a second admission, or an
    /// <see cref="ISpokenLanguageIdentifier"/> registered under that key), else the container's unkeyed identifier. A model this server does not serve, or whose
    /// load fails, is skipped: the recognizer then fails requests without a language as before.
    /// </summary>
    /// <param name="http">The request.</param>
    /// <param name="recognizer">The recognizer.</param>
    /// <returns>The recognizer to use (never dispose a wrapper: it would dispose the recognizer) and the identifier's lease, to dispose after the request.</returns>
    public static async Task<(ISpeechRecognizer Recognizer, IDisposable? Lease)> AttachAsync(HttpContext http, ISpeechRecognizer recognizer)
    {
        if (!recognizer.RequiresLanguage || recognizer.GetService(typeof(ISpokenLanguageIdentifier)) is not null)
        {
            return (recognizer, null);
        }

        string? name = SharplightRequestFeature.Of(http)?.Context.LanguageIdentificationModel
            ?? http.RequestServices.GetService<SharplightServerContext>()?.Options.LanguageIdentificationModel;
        if (string.IsNullOrEmpty(name))
        {
            return http.RequestServices.GetService<ISpokenLanguageIdentifier>() is { } unkeyed ? (recognizer.WithLanguageIdentifier(unkeyed), null) : (recognizer, null);
        }

        try
        {
            if (await HostTaskModels.TryAcquireAsync<ISpokenLanguageIdentifier>(http, name, "spoken-language identification", admit: false) is { } hosted)
            {
                return (recognizer.WithLanguageIdentifier(hosted.Client), hosted.Lease);
            }

            if (http.RequestServices is IKeyedServiceProvider keyed && keyed.GetKeyedService(typeof(ISpokenLanguageIdentifier), name) is ISpokenLanguageIdentifier registered)
            {
                return (recognizer.WithLanguageIdentifier(registered), null);
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // Not served here, not a language identification model, or its load failed: requests without a language fail as before.
        }

        return (recognizer, null);
    }
}
