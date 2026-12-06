using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// Translates a Hugging Face tokenizer (<c>tokenizer.json</c>, <c>tokenizer_config.json</c>, <c>config.json</c>,
/// chat template files) into the canonical <c>tokenizer.*</c> metadata, following llama.cpp's
/// <c>TextModel._set_vocab_gpt2</c> / <c>get_vocab_base</c> and gguf-py's <c>SpecialVocab</c>.
/// Supported model types: byte-level BPE ("gpt2", also Kimi's tiktoken files and slow vocab.json + merges.txt tokenizers), SentencePiece-style BPE with byte fallback, WordPiece and Unigram.
/// The per-model work lives in the partial files <c>.Bpe</c>, <c>.Tiktoken</c>, <c>.SentencePiece</c> and <c>.Vocabulary</c>; special tokens in
/// <see cref="HfSpecialVocab"/>.
/// </summary>
internal static partial class HfTokenizerTranslator
{
    // llama.cpp token types (gguf-py TokenType).
    private const int TypeNormal = 1;
    private const int TypeControl = 3;
    private const int TypeUserDefined = 4;
    private const int TypeUnused = 5;
    private const int TypeByte = 6;

    /// <summary>Score of tokens that have no meaningful probability (padding and added tokens).</summary>
    private const float PlaceholderScore = -1000f;

    /// <summary>Whether <paramref name="dir"/> holds a <c>tokenizer.json</c>.</summary>
    /// <param name="dir">The folder.</param>
    public static bool HasTokenizer(string dir) => File.Exists(Path.Combine(dir, "tokenizer.json"));

    /// <summary>
    /// Adds the canonical <c>tokenizer.*</c> keys of a tokenizer folder that has no <c>config.json</c> of its own (a TTS model's text tokenizer):
    /// <see cref="AddTo(IDictionary{string, object}, string, HfConfig)"/> with an empty config, so only the tokenizer files supply ids and sizes.
    /// </summary>
    /// <param name="md">The canonical metadata being built.</param>
    /// <param name="dir">The folder holding <c>tokenizer.json</c> and optional companions.</param>
    /// <param name="tokenizerPath">The <c>tokenizer.json</c> when it is not <c>dir/tokenizer.json</c>.</param>
    public static void AddWithoutConfig(IDictionary<string, object> md, string dir, string? tokenizerPath = null)
    {
        using var config = HfConfig.Parse("{}", dir);
        if (tokenizerPath is null)
        {
            AddTo(md, dir, config);
        }
        else
        {
            AddFromFile(md, tokenizerPath, dir, config);
        }
    }

    /// <summary>Adds the canonical <c>tokenizer.*</c> keys of the checkpoint in <paramref name="dir"/> to <paramref name="md"/>.</summary>
    /// <param name="md">The canonical metadata being built.</param>
    /// <param name="dir">The checkpoint directory (holds <c>tokenizer.json</c> and optional companions).</param>
    /// <param name="config">The checkpoint's <c>config.json</c>; supplies <c>vocab_size</c> and special-token id fallbacks.</param>
    /// <exception cref="NotSupportedException">There is no <c>tokenizer.json</c> (nor a Kimi <c>tiktoken.model</c>) or its model type is not supported.</exception>
    public static void AddTo(IDictionary<string, object> md, string dir, HfConfig config)
    {
        string tokenizerPath = Path.Combine(dir, "tokenizer.json");
        if (!File.Exists(tokenizerPath) && IsKimiTiktoken(dir))
        {
            AddKimiTiktoken(md, dir, config);
            return;
        }

        if (!File.Exists(tokenizerPath) && IsTekken(dir))
        {
            AddTekken(md, dir, config);
            return;
        }

        if (!File.Exists(tokenizerPath) && IsSlowByteLevelBpe(dir))
        {
            AddFromJson(md, ConvertSlowByteLevelBpe(dir), dir, config);
            return;
        }

        if (!File.Exists(tokenizerPath) && IsCharacterCtc(dir, config))
        {
            AddFromJson(md, ConvertCharacterCtc(dir), dir, config);
            return;
        }

        if (!File.Exists(tokenizerPath) && IsEsmVocabulary(dir, config))
        {
            AddEsmVocabulary(md, dir, config);
            return;
        }

        if (!File.Exists(tokenizerPath) && IsByteTokenizer(dir, config))
        {
            AddByteTokenizerVocabulary(md);
            return;
        }

        if (!File.Exists(tokenizerPath) && IsCaduceusTokenizer(dir))
        {
            AddCaduceusVocabulary(md, dir);
            return;
        }

        if (!File.Exists(tokenizerPath) && IsSlowWordPiece(dir, config))
        {
            AddFromJson(md, ConvertSlowWordPiece(dir), dir, config);
            AddSlowWordPieceIds(md, dir);
            return;
        }

        if (!File.Exists(tokenizerPath) && IsDebertaSpm(dir, config))
        {
            AddFromJson(md, ConvertDebertaSpm(dir), dir, config);
            return;
        }

        if (!File.Exists(tokenizerPath) && IsT5Spm(dir, config))
        {
            AddFromJson(md, ConvertT5Spm(dir), dir, config);
            return;
        }

        if (!File.Exists(tokenizerPath))
        {
            throw new NotSupportedException($"{dir}: no tokenizer.json (SentencePiece-only tokenizers are not supported yet).");
        }

        AddFromJson(md, File.ReadAllBytes(tokenizerPath), dir, config);
    }

    /// <summary>
    /// Adds the canonical <c>tokenizer.*</c> keys of a <c>tokenizer.json</c> given as bytes (e.g. an embedded vocabulary), with the
    /// optional companion files (<c>tokenizer_config.json</c>, ...) read from <paramref name="dir"/> when it holds them.
    /// </summary>
    /// <param name="md">The canonical metadata being built.</param>
    /// <param name="tokenizerJson">The UTF-8 <c>tokenizer.json</c>.</param>
    /// <param name="dir">A directory with companion files, or one without any.</param>
    /// <param name="config">The checkpoint's configuration (vocabulary size and special-token id fallbacks).</param>
    /// <exception cref="NotSupportedException">The tokenizer model type is not supported.</exception>
    public static void AddFromJson(IDictionary<string, object> md, byte[] tokenizerJson, string dir, HfConfig config)
    {
        using var tokenizerDocument = JsonDocument.Parse(tokenizerJson);
        var tok = tokenizerDocument.RootElement;

        var model = tok.GetProperty("model");
        string modelType = model.TypeName();
        if (modelType.Length == 0)
        {
            // Files written by older tokenizers releases (e.g. facebook/bart-base) leave the type out; the model's fields tell it.
            modelType = model.TryGetProperty("merges", out _) ? "BPE"
                : model.TryGetProperty("max_input_chars_per_word", out _) ? "WordPiece"
                : model.TryGetProperty("vocab", out var vocab) && vocab.ValueKind == JsonValueKind.Array ? "Unigram" : "";
        }

        // SentencePiece-style (Llama 2, Mistral, Gemma, Phi-3): BPE with byte fallback, scores come from tokenizer.model.
        if (modelType == "BPE" && model.IsTrue("byte_fallback") && File.Exists(Path.Combine(dir, "tokenizer.model")))
        {
            AddSentencePiece(md, dir, config, tok);
            return;
        }

        if (modelType is "WordPiece" or "Unigram")
        {
            AddVocabularyModel(md, dir, config, tok, model, modelType);
            return;
        }

        if (modelType != "BPE")
        {
            throw new NotSupportedException($"tokenizer.json model type '{modelType}' is not supported (BPE, WordPiece, Unigram).");
        }

        if (IsCharacterVocabularyBpe(tok, model))
        {
            AddCharacterVocabulary(md, dir, config, tok, model);
            return;
        }

        if (IsWhitespaceBpe(tok, model))
        {
            AddWhitespaceBpe(md, dir, config, tok, model);
            return;
        }

        AddByteLevelBpe(md, dir, config, tok, model);
    }

    /// <summary>Adds the canonical <c>tokenizer.*</c> keys of a tokenizer.json written under another file name (XTTS's <c>vocab.json</c>).</summary>
    /// <param name="md">The canonical metadata being built.</param>
    /// <param name="tokenizerPath">The tokenizers JSON file.</param>
    /// <param name="dir">The checkpoint directory (companion files).</param>
    /// <param name="config">The checkpoint's configuration.</param>
    public static void AddFromFile(IDictionary<string, object> md, string tokenizerPath, string dir, HfConfig config)
        => AddFromJson(md, File.ReadAllBytes(tokenizerPath), dir, config);

    /// <summary>The parsed <c>tokenizer_config.json</c> (detached from its document), or null when absent.</summary>
    private static JsonElement? ReadTokenizerConfig(string dir)
    {
        string path = Path.Combine(dir, "tokenizer_config.json");
        if (!File.Exists(path))
        {
            return null;
        }

        using var document = JsonDocument.Parse(File.ReadAllBytes(path));
        return document.RootElement.Clone();
    }
}
