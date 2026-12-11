using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>Attaches a voice activity detector or a spoken-language identifier to a <see cref="ISpeechRecognizer"/>.</summary>
public static class SpeechRecognizerExtensions
{
    extension(ISpeechRecognizer recognizer)
    {
        /// <summary>
        /// The recognizer with <paramref name="detector"/> as the detector of <see cref="SpeechRecognitionOptions.VoiceActivity"/> (instead of the
        /// <see cref="IVoiceActivityDetector"/> of the recognizer's container). Disposing the result disposes the recognizer; the caller keeps owning the detector.
        /// </summary>
        /// <param name="detector">The detector (a client of kind <c>voice-activity</c>, e.g. Silero VAD).</param>
        public ISpeechRecognizer WithVoiceActivityDetector(IVoiceActivityDetector detector)
        {
            ArgumentNullException.ThrowIfNull(recognizer);
            ArgumentNullException.ThrowIfNull(detector);
            return new VoiceActivityDetectingRecognizer(recognizer, detector);
        }

        /// <summary>
        /// The recognizer with <paramref name="identifier"/> choosing the language of requests that name none (<see cref="SpeechRecognitionOptions.Language"/>
        /// unset or <c>auto</c>) on a model that needs one (<see cref="ISpeechRecognizer.RequiresLanguage"/>: Canary, Nemotron, Cohere Transcribe, ...): the
        /// identifier picks the most probable of the recognizer's <see cref="ISpeechRecognizer.SupportedLanguages"/> from the recording's start and the request
        /// runs with it, so the result reports the identified language. The result reports <see cref="ISpeechRecognizer.CanDetectLanguage"/> and so no longer
        /// requires a language. Requests with a language, translations and models that detect the language themselves go to the recognizer unchanged. A live
        /// transcription (<see cref="ISpeechRecognizer.TranscribeLiveAsync"/>) without a language holds its audio back until
        /// <see cref="LiveTranscriptionOptions.LanguageIdentificationWindow"/> of speech arrived (1 s by default), identifies the language from it and then
        /// transcribes the whole stream in that language, so its first update comes about that much later (#2876). Disposing the result disposes the
        /// recognizer; the caller keeps owning the identifier.
        /// </summary>
        /// <param name="identifier">The identifier (a client of kind <c>spoken-language-identification</c>, e.g. SpeechBrain's ECAPA VoxLingua107).</param>
        public ISpeechRecognizer WithLanguageIdentifier(ISpokenLanguageIdentifier identifier)
        {
            ArgumentNullException.ThrowIfNull(recognizer);
            ArgumentNullException.ThrowIfNull(identifier);
            return new LanguageIdentifyingRecognizer(recognizer, identifier);
        }
    }
}
