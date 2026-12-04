using System.Buffers;

namespace Sharplight.Tokenizers;

/// <summary>
/// A text tokenizer over a fixed vocabulary. Implementations are immutable after construction and safe to use from several threads;
/// arrays they return are fresh unless stated otherwise. Hot paths use the <see cref="IBufferWriter{T}"/> overloads of <see cref="Encode(string, IBufferWriter{int}, bool, bool)"/>
/// and <see cref="DecodeBytes(ReadOnlySpan{int}, IBufferWriter{byte}, bool)"/> and the borrowed <see cref="TokenBytes"/> view (docs/api/buffers.md).
/// </summary>
public interface ITokenizer
{
    /// <summary>Number of token ids (ids are 0..VocabSize-1).</summary>
    public int VocabSize { get; }

    /// <summary>Id of the beginning-of-sequence token, or null if the vocabulary has none.</summary>
    public int? BosId { get; }

    /// <summary>Id of the end-of-sequence token, or null if the vocabulary has none.</summary>
    public int? EosId { get; }

    /// <summary>Id of the padding token, or null if the vocabulary has none.</summary>
    public int? PadId { get; }

    /// <summary>Whether <see cref="Encode(string, bool, bool)"/> with addSpecial=true prepends BOS.</summary>
    public bool AddBos { get; }

    /// <summary>Whether <see cref="Encode(string, bool, bool)"/> with addSpecial=true appends EOS.</summary>
    public bool AddEos { get; }

    /// <summary>
    /// Tokenizes text. When <paramref name="addSpecial"/> is set, BOS/EOS are added as configured by the model.
    /// When <paramref name="parseSpecial"/> is set, control tokens (e.g. &lt;|im_start|&gt;) in the text are
    /// matched literally and emitted as their single id (user-defined tokens are always matched).
    /// </summary>
    /// <param name="text">The text to tokenize.</param>
    /// <param name="addSpecial">Add the BOS/EOS tokens the model is configured to add.</param>
    /// <param name="parseSpecial">Match control tokens occurring literally in the text.</param>
    /// <returns>The token ids; empty text yields only the added special tokens.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="text"/> is null.</exception>
    public int[] Encode(string text, bool addSpecial = true, bool parseSpecial = true);

    /// <summary>
    /// Tokenizes text into <paramref name="destination"/> (appending), as <see cref="Encode(string, bool, bool)"/> does; no result array is allocated.
    /// The default implementation copies the array form's result; the built-in tokenizers write directly.
    /// </summary>
    /// <param name="text">The text to tokenize.</param>
    /// <param name="destination">Receives the token ids.</param>
    /// <param name="addSpecial">Add the BOS/EOS tokens the model is configured to add.</param>
    /// <param name="parseSpecial">Match control tokens occurring literally in the text.</param>
    /// <returns>The number of ids appended.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="text"/> or <paramref name="destination"/> is null.</exception>
    public int Encode(string text, IBufferWriter<int> destination, bool addSpecial = true, bool parseSpecial = true)
    {
        ArgumentNullException.ThrowIfNull(destination);
        var ids = Encode(text, addSpecial, parseSpecial);
        destination.Write(ids);
        return ids.Length;
    }

    /// <summary>Decodes ids to text. Invalid UTF-8 produced by the byte sequence is replaced with U+FFFD. With skipSpecial, control tokens render as nothing.</summary>
    /// <param name="ids">Token ids; ids outside the vocabulary render as nothing.</param>
    /// <param name="skipSpecial">Hide control and unknown tokens (see <see cref="IsSpecial"/>).</param>
    public string Decode(ReadOnlySpan<int> ids, bool skipSpecial = false);

    /// <summary>Decodes ids to raw bytes (no UTF-8 repair).</summary>
    /// <param name="ids">Token ids; ids outside the vocabulary render as nothing.</param>
    /// <param name="skipSpecial">Hide control and unknown tokens (see <see cref="IsSpecial"/>).</param>
    public byte[] DecodeBytes(ReadOnlySpan<int> ids, bool skipSpecial = false);

    /// <summary>
    /// Decodes ids to raw bytes (no UTF-8 repair) appended to <paramref name="destination"/>, as <see cref="DecodeBytes(ReadOnlySpan{int}, bool)"/> does;
    /// no result array is allocated. The default implementation copies the array form's result; the built-in tokenizers write directly.
    /// </summary>
    /// <param name="ids">Token ids; ids outside the vocabulary render as nothing.</param>
    /// <param name="destination">Receives the bytes.</param>
    /// <param name="skipSpecial">Hide control and unknown tokens (see <see cref="IsSpecial"/>).</param>
    /// <returns>The number of bytes appended.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="destination"/> is null.</exception>
    public int DecodeBytes(ReadOnlySpan<int> ids, IBufferWriter<byte> destination, bool skipSpecial = false)
    {
        ArgumentNullException.ThrowIfNull(destination);
        var bytes = DecodeBytes(ids, skipSpecial);
        destination.Write(bytes);
        return bytes.Length;
    }

    /// <summary>
    /// The bytes a token renders to (control tokens render as their literal text; unused tokens and ids outside the vocabulary as empty).
    /// Borrowed: a read-only view of the tokenizer's vocabulary, valid as long as the tokenizer; nothing is copied per call.
    /// </summary>
    public ReadOnlySpan<byte> TokenBytes(int id);

    /// <summary>The raw vocabulary string of a token (for byte-level BPE: the GPT-2 byte-mapped form), or null if out of range.</summary>
    public string? TokenString(int id);

    /// <summary>The classification of a token; <see cref="TokenType.Undefined"/> for ids outside the vocabulary.</summary>
    public TokenType GetTokenType(int id);

    /// <summary>True for control (and unknown) tokens, which <c>skipSpecial</c> hides.</summary>
    public bool IsSpecial(int id);

    /// <summary>True when generation should stop after emitting this token (EOS, end-of-turn, ...); see <see cref="EndOfGenerationIds"/>.</summary>
    public bool IsEndOfGeneration(int id);

    /// <summary>All end-of-generation token ids (declared by the model plus well-known names found in the vocabulary), sorted ascending.</summary>
    public IReadOnlyList<int> EndOfGenerationIds { get; }

    /// <summary>Looks up a token by its vocabulary string (e.g. "&lt;|im_end|&gt;"). Null if absent.</summary>
    public int? TokenId(string piece);
}
