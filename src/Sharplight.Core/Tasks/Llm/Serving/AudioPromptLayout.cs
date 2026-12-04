using Sharplight.Models;

namespace Sharplight.Llm.Serving;

/// <summary>
/// The prompt layout of a model's chat audio input (<see cref="AudioPrompts"/>): each recording becomes <see cref="Begin"/> + <see cref="Row"/> × rows +
/// <see cref="End"/>, where the prompt held <see cref="Marker"/> (null: the empty group Begin + End, MiniCPM-o). Read from the definition's
/// <c>{arch}.audio.chat.*</c> keys (<see cref="From"/>); without them MiniCPM-o's layout.
/// </summary>
/// <param name="Begin">The token that opens a group.</param>
/// <param name="Row">The placeholder of one embedding row.</param>
/// <param name="End">The token that closes a group.</param>
/// <param name="Marker">What the chat template writes per recording, one or several special tokens (Gemma 4: <c>&lt;|audio|&gt;</c>; Qwen2.5-Omni: the whole group of one row); null: the empty group, written by flattening the turn.</param>
/// <param name="Causal">Whether the audio rows stay causal on a decoder with bidirectional media rows.</param>
/// <param name="StopToken">A token that also ends an answer to a prompt with audio, when the vocabulary has it.</param>
/// <param name="TemplateContext">Chat-template variables of a prompt with audio.</param>
/// <param name="Template">The chat template a prompt with audio renders with instead of the model's (MiniCPM-o 2.6: its remote code's
/// <c>default_tts_chat_template</c>, #847); null: the model's template.</param>
/// <param name="Chunked">One group per second of audio (<see cref="AudioPrompts.ChunkedPlaceholders"/>; MiniCPM-o 2.6's <c>chat</c> default
/// <c>chunk_input=True</c>, #847) instead of one per recording.</param>
internal sealed record AudioPromptLayout(string Begin, string Row, string End, string? Marker, bool Causal, string? StopToken,
    IReadOnlyDictionary<string, object?> TemplateContext, string? Template = null, bool Chunked = false)
{
    /// <summary>MiniCPM-o (openbmb's <c>MiniCPMO.chat</c>): <c>&lt;|audio_start|&gt;</c> + <c>&lt;unk&gt;</c> × rows + <c>&lt;|audio_end|&gt;</c>, <c>use_tts_template</c>.</summary>
    public static AudioPromptLayout MiniCpmo { get; } = new(AudioPrompts.AudioStart, AudioPrompts.RowPlaceholder, AudioPrompts.AudioEnd, null, false, "<|tts_eos|>",
        new Dictionary<string, object?>(StringComparer.Ordinal) { ["use_tts_template"] = true });

    /// <summary>
    /// The layout of a model source: keys <c>audio.chat.begin_token</c>, <c>audio.chat.row_token</c>, <c>audio.chat.end_token</c>, <c>audio.chat.marker</c>
    /// (optional) and <c>audio.chat.causal</c> (default false); <see cref="MiniCpmo"/> without <c>audio.chat.row_token</c>, with the optional
    /// <c>audio.chat.template</c> (<see cref="Template"/>) and <c>audio.chat.chunked</c> (<see cref="Chunked"/>) of MiniCPM-o 2.6.
    /// </summary>
    /// <param name="src">The model source (a definition's metadata).</param>
    public static AudioPromptLayout From(ModelSource src)
    {
        string row = src.Arch("audio.chat.row_token", "");
        if (row.Length == 0)
        {
            string template = src.Arch("audio.chat.template", "");
            bool chunked = src.Arch("audio.chat.chunked", false);
            return template.Length == 0 && !chunked ? MiniCpmo : MiniCpmo with { Template = template.Length == 0 ? null : template, Chunked = chunked };
        }

        string? marker = src.Arch("audio.chat.marker", "");
        return new AudioPromptLayout(src.Arch<string>("audio.chat.begin_token"), row, src.Arch<string>("audio.chat.end_token"),
            marker.Length == 0 ? null : marker, src.Arch("audio.chat.causal", false), null, new Dictionary<string, object?>(StringComparer.Ordinal));
    }
}
