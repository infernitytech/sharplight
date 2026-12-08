using System.Buffers;

namespace Sharplight.Tokenizers;

/// <summary>Detokenization shared by the byte-vocabulary tokenizers.</summary>
internal static class TokenizerDecoding
{
    /// <summary>Writes the bytes of <paramref name="ids"/> to <paramref name="destination"/>, concatenating each token's <see cref="ITokenizer.TokenBytes"/>.</summary>
    /// <param name="tokenizer">Supplies the bytes of each token; ids it has no token for contribute nothing.</param>
    /// <param name="ids">The token ids.</param>
    /// <param name="destination">Receives the bytes.</param>
    /// <param name="skipSpecial">Hide control and unknown tokens (see <see cref="ITokenizer.IsSpecial"/>).</param>
    /// <returns>The number of bytes written.</returns>
    public static int DecodeBytes(ITokenizer tokenizer, ReadOnlySpan<int> ids, IBufferWriter<byte> destination, bool skipSpecial)
    {
        ArgumentNullException.ThrowIfNull(destination);
        int written = 0;
        foreach (int id in ids)
        {
            if (!(skipSpecial && tokenizer.IsSpecial(id)))
            {
                var piece = tokenizer.TokenBytes(id);
                destination.Write(piece);
                written += piece.Length;
            }
        }

        return written;
    }
}
