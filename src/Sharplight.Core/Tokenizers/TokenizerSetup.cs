namespace Sharplight.Tokenizers;

/// <summary>Constructor steps shared by the tokenizer implementations.</summary>
internal static class TokenizerSetup
{
    // The one well-known end name that is also ordinary text (an HTML closing tag) when the vocabulary types it normal.
    private const string TextTagName = "</s>";

    /// <summary>The <see cref="TokenType"/> of every token; missing or undefined entries count as <see cref="TokenType.Normal"/>.</summary>
    public static TokenType[] ResolveTypes(TokenizerData data)
    {
        var types = new TokenType[data.Tokens.Length];
        for (int i = 0; i < types.Length; i++)
        {
            bool declared = data.TokenTypes is { } declaredTypes && i < declaredTypes.Length && Enum.IsDefined((TokenType)declaredTypes[i]);
            types[i] = declared ? (TokenType)data.TokenTypes![i] : TokenType.Normal;
        }

        return types;
    }

    /// <summary>The id if it lies inside the vocabulary, otherwise null.</summary>
    public static int? ValidId(int? id, int vocabSize) => id is int v && v >= 0 && v < vocabSize ? v : null;

    /// <summary>
    /// End-of-generation ids, sorted: the ids declared by the data, the EOS id, and well-known end-of-turn token names of the vocabulary
    /// (llama.cpp's heuristic). Like llama.cpp, a well-known name counts also when the vocabulary types it as a normal token: Gemma 4 GGUFs
    /// declare <c>&lt;eos&gt;</c> (id 1) normal and only <c>&lt;turn|&gt;</c> as EOS, so a sampled <c>&lt;eos&gt;</c> did not end the answer
    /// and was written as the text "&lt;eos&gt;" (#2639). <c>&lt;/s&gt;</c> is the exception: a normal <c>&lt;/s&gt;</c> is an HTML closing tag
    /// (Gemma 4's vocabulary has one), so it ends generation only as a control or user-defined token.
    /// </summary>
    /// <param name="data">The tokenizer description.</param>
    /// <param name="eosId">The validated EOS id.</param>
    /// <param name="types">Types of all tokens.</param>
    /// <param name="knownNames">Token strings that count as end of generation when present.</param>
    /// <param name="lookup">Vocabulary lookup of a token string.</param>
    public static int[] ResolveEndOfGeneration(TokenizerData data, int? eosId, TokenType[] types, IEnumerable<string> knownNames, Func<string, int?> lookup)
    {
        var eog = new List<int>();
        foreach (int declared in data.EosIds)
        {
            if (ValidId(declared, types.Length) is int id && !eog.Contains(id))
            {
                eog.Add(id);
            }
        }

        if (eosId is int eos && !eog.Contains(eos))
        {
            eog.Add(eos);
        }

        foreach (string name in knownNames)
        {
            if (lookup(name) is int id && (types[id] is TokenType.Control or TokenType.UserDefined || types[id] == TokenType.Normal && name != TextTagName)
                && !eog.Contains(id))
            {
                eog.Add(id);
            }
        }

        // Harmony (gpt-oss) and Solar Open end messages with <|end|> but turns with <|return|> / <|call|> (<|calls|> / <|flush|>):
        // like llama.cpp, <|end|> does not end the generation there, so the final channel can follow the analysis one.
        bool Has(string name) => lookup(name) is int id && eog.Contains(id);
        bool hasCall = Has("<|call|>") || Has("<|calls|>");
        if (lookup("<|end|>") is int end && Has("<|end|>") && hasCall && (Has("<|return|>") || Has("<|flush|>")))
        {
            eog.Remove(end);
        }

        eog.Sort();
        return eog.ToArray();
    }
}
