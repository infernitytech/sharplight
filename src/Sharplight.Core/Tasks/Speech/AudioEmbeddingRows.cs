namespace Sharplight.Speech;

/// <summary>The audio embedding rows of a recording: [<see cref="Rows"/>, <see cref="Width"/>] row-major, and the processor's placeholder groups.</summary>
/// <param name="Values">The rows.</param>
/// <param name="Rows">The row count.</param>
/// <param name="Width">The row width (the language model's embedding width).</param>
/// <param name="Groups">The rows of every <c>&lt;|audio_start|&gt;</c> … <c>&lt;|audio_end|&gt;</c> group of the prompt, in order (<see cref="PooledWhisperAudioLayout.PlaceholderGroups"/>).</param>
internal sealed record AudioEmbeddingRows(float[] Values, int Rows, int Width, int[] Groups);
