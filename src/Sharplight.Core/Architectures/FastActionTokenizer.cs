using System.Text;
using Sharplight.Tokenizers.Bpe;

namespace Sharplight.Architectures;

/// <summary>
/// The decoding half of Physical Intelligence's FAST action tokenizer (<c>physical-intelligence/fast</c>, <c>UniversalActionProcessor</c>) as LeRobot's
/// <c>PI0FastPolicy.decode_actions_with_fast</c> runs it: the action tokens are a byte-level BPE (GPT-2's byte alphabet) over a string whose characters
/// are the quantized DCT coefficients of the chunk (<c>round(dct(chunk, axis=0, norm="ortho") · scale) − min_token</c>, flattened row-major
/// [horizon, dim]). Decoding joins the tokens' bytes (a token with a character outside the byte alphabet stands for its own UTF-8 bytes, as the
/// tokenizers library's ByteLevel decoder treats it), reads them as UTF-8 (invalid sequences become U+FFFD, as the tokenizers
/// library's lossy decode does), adds <c>min_token</c> to each code point, pads with zeros or cuts to horizon · dim values (LeRobot's relaxed
/// decoding) and applies scipy's inverse DCT-II (<c>idct(c / scale, axis=0, norm="ortho")</c>, a DCT-III) along time, in float64. Token ids beyond the
/// vocabulary are skipped (the tokenizer's <c>decode</c> drops unknown ids); a negative id fails the whole chunk, which LeRobot then replaces with
/// zeros.
/// </summary>
internal sealed class FastActionTokenizer
{
    private readonly byte[][] _bytes;
    private readonly double _scale;
    private readonly int _minToken;

    /// <summary>Creates the decoder.</summary>
    /// <param name="vocabulary">The BPE tokens by id, in the byte-level alphabet (<c>tokenizer.json</c>'s <c>model.vocab</c>).</param>
    /// <param name="scale">The quantization scale of the DCT coefficients.</param>
    /// <param name="minToken">The smallest quantized coefficient (character 0).</param>
    public FastActionTokenizer(IReadOnlyList<string> vocabulary, double scale, int minToken)
    {
        ArgumentNullException.ThrowIfNull(vocabulary);
        if (!(scale > 0))
        {
            throw new ArgumentOutOfRangeException(nameof(scale), "FAST: the scale must be positive.");
        }

        _bytes = new byte[vocabulary.Count][];
        for (int i = 0; i < vocabulary.Count; i++)
        {
            _bytes[i] = TokenBytes(vocabulary[i] ?? "");
        }

        _scale = scale;
        _minToken = minToken;
    }

    // The tokenizers library's ByteLevel decoder: a token's characters through GPT-2's byte table, or its own UTF-8 bytes when one of them is not
    // in the table (FAST tokenizers trained with a raw initial alphabet, jadechoghari/tokenizer-lib-mean, hold such tokens).
    private static byte[] TokenBytes(string token)
    {
        var bytes = new byte[token.Length];
        for (int c = 0; c < token.Length; c++)
        {
            if (!ByteEncoding.TryGetByte(token[c], out bytes[c]))
            {
                return Encoding.UTF8.GetBytes(token);
            }
        }

        return bytes;
    }

    /// <summary>The BPE vocabulary size.</summary>
    public int VocabularySize => _bytes.Length;

    /// <summary>
    /// The quantized DCT coefficients of a token sequence (the decoded code points plus <c>min_token</c>), or <see langword="null"/> when a token id is
    /// negative.
    /// </summary>
    /// <param name="tokens">The action tokens (BPE ids).</param>
    public int[]? Coefficients(ReadOnlySpan<int> tokens)
    {
        var bytes = new List<byte>();
        foreach (int t in tokens)
        {
            if (t < 0)
            {
                return null;
            }

            if (t < _bytes.Length)
            {
                bytes.AddRange(_bytes[t]);
            }
        }

        // .NET's replacing UTF-8 decoder substitutes maximal invalid subparts like Rust's String::from_utf8_lossy.
        string text = Encoding.UTF8.GetString([.. bytes]);
        var coefficients = new List<int>(text.Length);
        foreach (var rune in text.EnumerateRunes())
        {
            coefficients.Add(rune.Value + _minToken);
        }

        return [.. coefficients];
    }

    /// <summary>Decodes a token sequence into a chunk of normalized actions, row-major [<paramref name="horizon"/>, <paramref name="dimension"/>].</summary>
    /// <param name="tokens">The action tokens (BPE ids).</param>
    /// <param name="horizon">The chunk length.</param>
    /// <param name="dimension">The values per action.</param>
    public float[] Decode(ReadOnlySpan<int> tokens, int horizon, int dimension)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(horizon);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(dimension);
        var coefficients = Coefficients(tokens) ?? [];
        var c = new double[horizon * dimension];
        int n = Math.Min(c.Length, coefficients.Length);
        for (int i = 0; i < n; i++)
        {
            c[i] = coefficients[i] / _scale;
        }

        return InverseDct(c, horizon, dimension);
    }

    /// <summary>scipy's <c>idct(c, axis=0, norm="ortho")</c> of a row-major [<paramref name="rows"/>, <paramref name="columns"/>] array, in float64, rounded to float32.</summary>
    /// <param name="c">The coefficients.</param>
    /// <param name="rows">The transformed axis' length.</param>
    /// <param name="columns">The other axis' length.</param>
    internal static float[] InverseDct(ReadOnlySpan<double> c, int rows, int columns)
    {
        var result = new float[rows * columns];
        double first = Math.Sqrt(1.0 / rows);
        double rest = Math.Sqrt(2.0 / rows);
        for (int t = 0; t < rows; t++)
        {
            for (int d = 0; d < columns; d++)
            {
                double sum = first * c[d];
                for (int k = 1; k < rows; k++)
                {
                    sum += rest * c[(k * columns) + d] * Math.Cos(Math.PI * k * ((2 * t) + 1) / (2.0 * rows));
                }

                result[(t * columns) + d] = (float)sum;
            }
        }

        return result;
    }
}
