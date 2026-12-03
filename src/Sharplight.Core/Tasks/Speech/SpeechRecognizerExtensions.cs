using Sharplight.Audio;

namespace Sharplight.Speech;

/// <summary>Attaches a voice activity detector to a <see cref="ISpeechRecognizer"/>.</summary>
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
    }
}
