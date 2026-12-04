using System.Text;
using Sharplight.Tokenizers;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Byte-level tokenizer: ids 0..255 are bytes, 256 = BOS, 257 = EOS (end of generation), 258 = <c>&lt;image|&gt;</c> (a control token no
/// template writes), 259 = <c>&lt;think&gt;</c> as a control token (#677), 260 / 261 = Gemma 4's <c>&lt;|channel&gt;</c> /
/// <c>&lt;channel|&gt;</c> (#693).
/// </summary>
public sealed class FakeTokenizer : ITokenizer
{
    public const int Bos = 256;
    public const int Eos = 257;
    public const int ImageEnd = 258;
    public const int Think = 259;
    public const int ChannelStart = 260;
    public const int ChannelEnd = 261;
    public int VocabSize => 262;
    public int? BosId => Bos;
    public int? EosId => Eos;
    public int? PadId => null;
    public bool AddBos => false;
    public bool AddEos => false;
    public int[] Encode(string text, bool addSpecial = true, bool parseSpecial = true)
        => [.. (addSpecial && AddBos ? [Bos] : Array.Empty<int>()), .. Encoding.UTF8.GetBytes(text).Select(b => (int)b)];
    public string Decode(ReadOnlySpan<int> ids, bool skipSpecial = false) => Encoding.UTF8.GetString(DecodeBytes(ids, skipSpecial));
    public byte[] DecodeBytes(ReadOnlySpan<int> ids, bool skipSpecial = false)
    {
        var l = new List<byte>();
        foreach (var id in ids)
        {
            if (!(skipSpecial && IsSpecial(id)))
            {
                l.AddRange(TokenBytes(id));
            }
        }

        return [.. l];
    }
    public ReadOnlySpan<byte> TokenBytes(int id) => id < 256 ? new[] { (byte)id } : TokenString(id) is { } s ? Encoding.UTF8.GetBytes(s) : [];
    public string? TokenString(int id) => id < 128 ? ((char)id).ToString() : id switch
    {
        Bos => "<s>",
        Eos => "</s>",
        ImageEnd => "<image|>",
        Think => "<think>",
        ChannelStart => "<|channel>",
        ChannelEnd => "<channel|>",
        _ => null,
    };
    public TokenType GetTokenType(int id) => id < 256 ? TokenType.Byte : TokenType.Control;
    public bool IsSpecial(int id) => id >= 256;
    public bool IsEndOfGeneration(int id) => id == Eos;
    public IReadOnlyList<int> EndOfGenerationIds { get; } = [Eos];
    public int? TokenId(string piece) => piece switch
    {
        "<s>" => Bos,
        "</s>" => Eos,
        "<image|>" => ImageEnd,
        "<think>" => Think,
        "<|channel>" => ChannelStart,
        "<channel|>" => ChannelEnd,
        _ => null,
    };
}
