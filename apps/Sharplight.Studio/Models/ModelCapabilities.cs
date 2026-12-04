namespace Sharplight.Studio.Models;

/// <summary>What a model can do, as far as Sharplight runs it.</summary>
[Flags]
internal enum ModelCapabilities
{
    /// <summary>Nothing known.</summary>
    None = 0,

    /// <summary>Generates text with a chat template.</summary>
    Chat = 1,

    /// <summary>Has a vision tower the engine runs: images can be attached.</summary>
    Vision = 2,

    /// <summary>The chat template emits a reasoning (thinking) block.</summary>
    Reasoning = 4,

    /// <summary>The chat template renders tool definitions.</summary>
    Tools = 8,

    /// <summary>Produces embeddings.</summary>
    Embedding = 16,

    /// <summary>Has a multi-token-prediction draft head for self-speculative decoding.</summary>
    DraftHead = 32,

    /// <summary>
    /// A vision chat model that reads text from images: its metadata lists recognition tasks (<c>recognition.tasks</c>: GLM-OCR, GOT-OCR 2.0), so the
    /// Vision page offers it in OCR mode and it serves <see cref="Sharplight.Vision.ITextRecognizer"/>.
    /// </summary>
    TextRecognition = 64,

    /// <summary>
    /// Has a chat audio tower the engine runs (MiniCPM-o's audio GGUF beside the text GGUF, the <c>audio</c> auxiliary source): recordings (WAV) can be
    /// attached to chat messages.
    /// </summary>
    AudioInput = 128,

    /// <summary>
    /// Speaks its answers in its own voice (MiniCPM-o's TTS + token2wav companions, #1058; <see cref="Sharplight.Llm.Serving.Chat.ModelServiceOptions.SpeechOutput"/>):
    /// a chat request with a <see cref="Sharplight.Studio.Services.Runtime.ChatInput.Voice"/> gets the answer's audio from the generation itself (#1180), and the
    /// chat's read-aloud prefers it to the chosen speech-synthesis model. It speaks its own answers only, not arbitrary text.
    /// </summary>
    SpeechOutput = 256,

    /// <summary>
    /// Takes video: the engine can decode video files for the model (<see cref="Sharplight.Llm.Serving.Chat.ModelService.SupportsVideo"/>, a video-capable vision
    /// model such as Qwen's and a video decoder, the bundled FFmpeg), so video files can be attached to chat messages.
    /// </summary>
    VideoInput = 512,

    /// <summary>
    /// Holds a spoken conversation (#1193): hears recordings and speaks in its own voice (<see cref="AudioInput"/> and <see cref="SpeechOutput"/>: Qwen2.5-Omni), so
    /// it serves a turn-based <see cref="Sharplight.Speech.ISpeechConversation"/> (<see cref="Sharplight.Llm.Serving.Chat.ChatSpeechConversation"/>) and the Converse
    /// page offers it beside the speech-to-speech models.
    /// </summary>
    SpeechConversation = 1024,
}
