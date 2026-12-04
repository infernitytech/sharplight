namespace Sharplight.Tokenizers.Bpe;

/// <summary>A resolved <c>tokenizer.pre</c> value: splitter plus the BPE behaviours llama.cpp ties to it.</summary>
internal sealed partial record PreTokenizerPreset(PreTokenizer Splitter, bool IgnoreMerges, bool DefaultAddBos)
{
    /// <summary>Whether text between special tokens is NFC-normalized before the split (llama.cpp does so for <c>raon</c>).</summary>
    public bool NormalizeNfc { get; init; }

    // Raon-1 (tokenizer.json's split, llama.cpp LLAMA_VOCAB_PRE_TYPE_RAON): CJK / kana runs, letter words (marks attached) that may span single
    // spaces, digit groups of 1-3 aligned to the end of the number, then the usual punctuation and whitespace pieces.
    private const string RaonCjk = @"一-龥぀-ゟ゠-ヿ";
    private const string RaonPattern = @" ?[" + RaonCjk + @"]+| ?(?:(?:(?![" + RaonCjk + @"])\p{L})\p{M}*)+(?: (?:(?:(?![" + RaonCjk + @"])\p{L})\p{M}*)+)*"
        + @"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    // Case-aware word pieces with optional contraction suffix and 1-3 digit groups (OpenAI o200k, Llama 4).
    private const string Gpt4oPattern = @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    // The BMP code points of the Unicode Han script (as a character class body).
    private const string HanRanges = @"\u2E80-\u2E99\u2E9B-\u2EF3\u2F00-\u2FD5\u3005\u3007\u3021-\u3029\u3038-\u303B\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFA6D\uFA70-\uFAD9";

    // tokenization_kimi.py's pat_str with \p{Han} spelled out (see the "kimi-k2" preset).
    private const string KimiPattern =
        @"(?:[" + HanRanges + @"]|[\uD840-\uD8BF][\uDC00-\uDFFF])+"
        + @"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}-[" + HanRanges + @"]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}-[" + HanRanges + @"]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        + @"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}-[" + HanRanges + @"]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}-[" + HanRanges + @"]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        + @"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    public static PreTokenizerPreset Resolve(string? name)
    {
        switch (name)
        {
            case null or "" or "default":
                return new(DefaultRegexStages.Instance, false, false);

            case "qwen35":
                return new(new RegexFamilySplitter(RegexFamily.Llama, caseInsensitiveContractions: true, maxDigits: 1, marks: true), false, false);

            // Qwen4 (ggml-org's Qwen4-35B-A3B GGUFs, llama.cpp b12973): the Qwen3.5 split with ignore_merges, as the release's
            // tokenizer-compat/tokenizer.json has it.
            case "qwen4":
                return new(new RegexFamilySplitter(RegexFamily.Llama, caseInsensitiveContractions: true, maxDigits: 1, marks: true), true, false);

            case "qwen2" or "deepseek-r1-qwen" or "kormo" or "f2llmv2" or "megrez" or "stablelm2" or "hunyuan" or "solar-open" or "domyn-edge":
                return new(new RegexFamilySplitter(RegexFamily.Llama, true, 1, false), false, false);

            case "llama3" or "llama-v3" or "llama-bpe" or "falcon3" or "falcon-h1" or "midm-2.0" or "jina-v5-nano":
                return new(new RegexFamilySplitter(RegexFamily.Llama, true, 3, false), true, true);

            // Mistral "Tekken" (Pixtral, Nemotron): case-aware word pieces, single digits, ignore_merges.
            // tokenizers' Whitespace pre-tokenizer (word runs and punctuation runs; Chatterbox's character BPE).
            case "whitespace":
                return new(new DefaultRegexStages([@"\w+|[^\w\s]+"]), false, false);

            // BOS by default, as llama.cpp (GGUFs without tokenizer.ggml.add_bos_token, e.g. ggml-org's pixtral-12b).
            case "pixtral" or "tekken":
                return new(new DefaultRegexStages([@"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"]), true, true);

            // Llama 4 / Muse: the Tekken-style case-aware words with optional contraction suffix and 1-3 digit groups.
            case "llama4":
                return new(new DefaultRegexStages([Gpt4oPattern]), true, false);

            // o200k (gpt-oss, MiniMax-M2, Kanana 2): the same word pattern as Llama 4, with the merges applied (llama.cpp GPT4O).
            case "gpt-4o" or "minimax-m2" or "kanana2" or "talkie" or "inkling" or "gigachat4":
                return new(new DefaultRegexStages([Gpt4oPattern]), false, false);

            // Inkling 2 as upstream llama.cpp converts it (ggml-org's Inkling-2-Mini GGUFs): the o200k split with ignore_merges, as
            // tokenizer.json has it, and no BOS.
            case "inkling2":
                return new(new DefaultRegexStages([Gpt4oPattern]), true, false);

            // Ling / Ring 2.0 (llama.cpp BAILINGMOE): single digits; tokenizer.json's possessive quantifiers become atomic groups.
            case "bailingmoe" or "bailingmoe2" or "llada-moe":
                return new(new DefaultRegexStages([@"'(?i:[sdmt]|ll|ve|re)|(?>[^\r\n\p{L}\p{N}]?)\p{L}+|\p{N}| ?(?>[^\s\p{L}\p{N}]+)[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"]), false, false);

            // Flint: digit groups, CJK runs, then Llama-4-style case-aware words (no contraction after digits, punctuation/symbols grouped).
            case "flint":
                return new(new DefaultRegexStages([@"\p{N}{1,3}", @"[一-龥぀-ゟ゠-ヿ]+", @"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"]), false, false);

            // Kimi K2 / Kimi Linear / Kimi K3 (tiktoken): Han runs, then o200k-style case-aware words without Han characters, 1-3 digit
            // groups. The tiktoken pattern spells the exclusion as [...&&[^\p{Han}]]; .NET has no Han script class, so it is written as a
            // subtraction of the BMP Han ranges. Supplementary-plane Han (planes 2 and 3) is matched as surrogate pairs; other
            // supplementary letters are not \p{L} in .NET (UTF-16 units), as for every other preset.
            case "kimi-k2":
                return new(new DefaultRegexStages([KimiPattern]), true, false);

            // DeepSeek LLM / V2: newlines, Latin-script words with an optional leading space, ASCII and full-width punctuation runs,
            // CJK runs and digit runs (llama.cpp LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM). llama.cpp's letter class also lists a few
            // supplementary-plane scripts (Deseret, Osage, Adlam, ...); .NET character classes work on UTF-16 units, so those are left out.
            case "deepseek-llm":
                return new(new DefaultRegexStages([
                    @"[\r\n]",
                    @"\s?[\u0041-\u005A\u0061-\u007A\u00B5\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u01BA\u01BC-\u01BF\u01C4-\u0293\u0295-\u02AF\u0370-\u0373\u0376-\u0377\u037B-\u037D\u037F\u0386\u0388-\u038A\u038C\u038E-\u03A1\u03A3-\u03F5\u03F7-\u0481\u048A-\u052F\u0531-\u0556\u10A0-\u10C5\u13A0-\u13F5\u13F8-\u13FD\u1C90-\u1CBA\u1CBD-\u1CBF\u1D00-\u1D2B\u1D6B-\u1D77\u1D79-\u1D9A\u1E00-\u1F15\u1F18-\u1F1D\u1F20-\u1F45\u1F48-\u1F4D\u1F50-\u1F57\u1F59\u1F5B\u1F5D\u1F5F-\u1F7D\u1F80-\u1FB4\u1FB6-\u1FBC\u1FBE\u1FC2-\u1FC4\u1FC6-\u1FCC\u1FD0-\u1FD3\u1FD6-\u1FDB\u1FE0-\u1FEC\u1FF2-\u1FF4\u1FF6-\u1FFC\u2102\u2107\u210A-\u2113\u2115\u2119-\u211D\u2124\u2126\u2128\u212A-\u212D\u212F-\u2134\u2139\u213C-\u213F\u2145-\u2149\u214E\u2183-\u2184\u2C00-\u2C7B\u2C7E-\u2CE4\u2CEB-\u2CEE\u2CF2-\u2CF3\uA640-\uA66D\uA680-\uA69B\uA722-\uA76F\uA771-\uA787\uA78B-\uA78E\uAB70-\uABBF\uFB00-\uFB06\uFB13-\uFB17\uFF21-\uFF3A\uFF41-\uFF5A]+",
                    @"\s?[\u0021-\u002F\u003A-\u007E\uFF01-\uFF0F\uFF1A-\uFF5E\u2018-\u201F\u3000-\u3002]+",
                    @"\s+$",
                    @"[\u4E00-\u9FA5\u0800-\u4E00\uAC00-\uD7FF]+",
                    @"\p{N}+",
                ]), false, false);

            // DeepSeek-V3 / R1: 1-3 digit groups, CJK / kana runs, then words with a leading punctuation mark or non-letter.
            case "deepseek-v3":
                return new(new DefaultRegexStages([
                    @"\p{N}{1,3}",
                    @"[\u4E00-\u9FA5\u3040-\u309F\u30A0-\u30FF]+",
                    @"[!""#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                ]), false, false);

            case "raon":
                return new(new DefaultRegexStages([RaonPattern]), false, false) { NormalizeNfc = true };

            case "lfm2":
                return new(new RegexFamilySplitter(RegexFamily.Llama, true, 3, false), true, true);

            case "smollm" or "codeshell" or "exaone" or "minerva":
                return SingleDigitGpt2();

            case "gpt-2" or "gpt2" or "phi-2" or "jina-es" or "jina-de" or "gigachat" or "jina-v2-es" or "jina-v2-de"
                or "a.x-4.0" or "mellum" or "modern-bert" or "mpt" or "olmo" or "jais" or "trillion" or "granite-docling":
                return new(new RegexFamilySplitter(RegexFamily.Gpt2, false, 0, false), false, false);

            default:
                return ResolveDecoderFamily(name) ?? throw new NotSupportedException($"Pre-tokenizer '{name}' is not supported.");
        }
    }
}
