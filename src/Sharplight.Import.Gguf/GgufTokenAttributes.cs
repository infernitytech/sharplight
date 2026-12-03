using Sharplight.Models;

namespace Sharplight.Import.Gguf;

/// <summary>
/// GGUF files carry no per-token lstrip / rstrip attributes; llama.cpp sets them in <c>llama_vocab::impl::load</c> from the model name,
/// the pre-tokenizer and the architecture. This ports those rules so a GGUF-imported tokenizer splits around special tokens like llama.cpp
/// (and like the Hugging Face tokenizer the file was converted from) and writes them as
/// <see cref="CanonicalKeys.TokenizerLstripIds"/> / <see cref="CanonicalKeys.TokenizerRstripIds"/>.
/// </summary>
internal static class GgufTokenAttributes
{
    private const int TypeUnknown = 2;
    private const int TypeControl = 3;
    private const int TypeUserDefined = 4;

    /// <summary>Adds the strip ids llama.cpp derives for this file, unless the metadata already has them.</summary>
    /// <param name="md">Canonical metadata (tokenizer keys already translated; <c>general.*</c> passed through).</param>
    public static void AddStripIds(Dictionary<string, object> md)
    {
        if (md.ContainsKey(CanonicalKeys.TokenizerLstripIds) || md.ContainsKey(CanonicalKeys.TokenizerRstripIds)
            || md.GetValueOrDefault(CanonicalKeys.TokenizerTokens) is not string[] tokens)
        {
            return;
        }

        string name = (md.GetValueOrDefault("general.name") as string ?? "").ToLowerInvariant();
        string pre = md.GetValueOrDefault(CanonicalKeys.TokenizerPre) as string ?? "";
        string architecture = md.GetValueOrDefault("general.architecture") as string ?? "";
        int? Id(string token) => Array.IndexOf(tokens, token) is >= 0 and var id ? id : null;

        if (ContainsAny(pre, "jina-v2-de", "jina-v2-es", "jina-v2-code", "mmbert") || ContainsAny(architecture, "nomic-bert-moe", "jina-bert-v3"))
        {
            if (Id("<mask>") is int mask)
            {
                md[CanonicalKeys.TokenizerLstripIds] = new[] { mask };
            }
        }
        else if (ContainsAny(name, "phi-3", "phi3"))
        {
            // every special (control / user-defined / unknown) token and </s>, except <unk>, <s> and <|endoftext|>
            var rstrip = new SortedSet<int>();
            if (md.GetValueOrDefault(CanonicalKeys.TokenizerTokenTypes) is int[] types)
            {
                for (int i = 0; i < Math.Min(types.Length, tokens.Length); i++)
                {
                    if (types[i] is TypeUnknown or TypeControl or TypeUserDefined)
                    {
                        rstrip.Add(i);
                    }
                }
            }

            if (Id("</s>") is int eos)
            {
                rstrip.Add(eos);
            }

            foreach (string token in (string[])["<unk>", "<s>", "<|endoftext|>"])
            {
                if (Id(token) is int id)
                {
                    rstrip.Remove(id);
                }
            }

            if (rstrip.Count > 0)
            {
                md[CanonicalKeys.TokenizerRstripIds] = rstrip.ToArray();
            }
        }
        else if (name.Contains("modern-bert", StringComparison.Ordinal))
        {
            if (Id("[MASK]") is int mask)
            {
                md[CanonicalKeys.TokenizerLstripIds] = new[] { mask };
            }
        }
    }

    private static bool ContainsAny(string text, params ReadOnlySpan<string> parts)
    {
        foreach (string part in parts)
        {
            if (text.Contains(part, StringComparison.Ordinal))
            {
                return true;
            }
        }

        return false;
    }
}
