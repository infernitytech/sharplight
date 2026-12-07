namespace Sharplight.Templating;

/// <summary>
/// The chat template of models prompted without roles (the "plain" conversation format of DeepSeek-OCR's remote code: <c>format_messages(...,
/// sft_format='plain')</c>): every message's content in order, stripped, with no role tags, separators or generation prompt; an image part is
/// the image token followed by a newline, in the order of the parts (<c>&lt;image&gt;\nFree OCR.</c>). Importers add it for checkpoints that
/// ship no template, so the chat layer does not fall back to its <c>User: … Assistant:</c> transcript, which such models do not read (#2137).
/// </summary>
internal static class PlainPromptTemplate
{
    /// <summary>The template with <paramref name="imageToken"/> as the image placeholder.</summary>
    /// <param name="imageToken">The vision tower's image token, e.g. <c>&lt;image&gt;</c>.</param>
    public static string For(string imageToken)
    {
        ArgumentException.ThrowIfNullOrEmpty(imageToken);
        string image = imageToken.Replace("\\", "\\\\", StringComparison.Ordinal).Replace("'", "\\'", StringComparison.Ordinal);
        return "{%- for message in messages -%}"
            + "{%- set ns = namespace(text='') -%}"
            + "{%- if message['content'] is string -%}{%- set ns.text = message['content'] -%}"
            + "{%- elif message['content'] is not none -%}{%- for item in message['content'] -%}"
            + "{%- if item['type'] == 'image' -%}{%- set ns.text = ns.text + '" + image + "\\n' -%}"
            + "{%- elif item['type'] == 'text' -%}{%- set ns.text = ns.text + item['text'] -%}{%- endif -%}"
            + "{%- endfor -%}{%- endif -%}"
            + "{{- ns.text | trim -}}"
            + "{%- endfor -%}";
    }
}
