namespace Sharplight.Architectures;

/// <summary>
/// The rows a Qwen2.5-Omni talker generation starts from (<see cref="Qwen25OmniTalker.Input"/>), all of the thinker's width
/// (<see cref="Qwen25OmniTalker.EmbeddingSize"/>), before <c>thinker_to_talker_proj</c>.
/// </summary>
/// <param name="Prompt">
/// The prompt rows [P + 2, width]: per thinker prompt token its final hidden state plus its input embedding (media rows: the hidden state only), the voice's
/// text bos embedding, and the first reply row. The talker adds the <c>codec_pad</c> / <c>codec_bos</c> embeddings to the last two itself.
/// </param>
/// <param name="Reply">
/// The decode steps' reply rows [R, width], one per step: the reply rows after the first, the text eos embedding, the text pad embedding (the last row
/// repeats once they run out).
/// </param>
internal sealed record Qwen25OmniTalkerInput(float[] Prompt, float[] Reply);
