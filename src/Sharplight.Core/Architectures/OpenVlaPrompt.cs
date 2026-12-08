using Sharplight.Tokenizers;

namespace Sharplight.Architectures;

/// <summary>
/// The prompt of OpenVLA-style models: the template (<see cref="OpenVlaAdapter.PromptTemplateKey"/>) with the instruction, encoded with the start
/// token, and the suffix token (<see cref="OpenVlaAdapter.PromptSuffixKey"/>, Llama's empty token 29871) appended unless the prompt ends with it, as
/// <c>predict_action</c> does.
/// </summary>
internal static class OpenVlaPrompt
{
    /// <summary>The prompt's tokens.</summary>
    /// <param name="tokenizer">The model's tokenizer.</param>
    /// <param name="template">The template with an <c>{instruction}</c> placeholder.</param>
    /// <param name="suffix">The suffix token, or -1.</param>
    /// <param name="instruction">The instruction.</param>
    /// <param name="parseSpecial">Whether the template's text names special tokens (Qwen's <c>&lt;|im_start|&gt;</c>, #1911), as transformers' tokenizers parse them.</param>
    public static int[] Tokens(ITokenizer tokenizer, string template, int suffix, string instruction, bool parseSpecial = false)
    {
        var tokens = new List<int>(tokenizer.Encode(template.Replace("{instruction}", instruction, StringComparison.Ordinal), addSpecial: true, parseSpecial: parseSpecial));
        if (suffix >= 0 && (tokens.Count == 0 || tokens[^1] != suffix))
        {
            tokens.Add(suffix);
        }

        return [.. tokens];
    }
}
