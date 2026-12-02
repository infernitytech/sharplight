using System.Globalization;
using Sharplight.Models;
using Sharplight.Tokenizers;

namespace Sharplight.Llm.Embeddings;

/// <summary>
/// How an encoder's tokenizer frames one text or a text pair as a sequence: BERT's <c>[CLS] a [SEP] b [SEP]</c> with token types 0 / 1, or
/// RoBERTa's <c>&lt;s&gt; a &lt;/s&gt;&lt;/s&gt; b &lt;/s&gt;</c> without token types (<see cref="CanonicalKeys.TokenizerPairStyle"/>; WordPiece
/// vocabularies default to the BERT layout). Shared by the cross-encoder reranker and the text / token classifiers.
/// </summary>
internal sealed class EncoderInputLayout
{
    private readonly int _cls, _sep;
    private readonly bool _bert;

    /// <summary>Reads the layout of <paramref name="def"/>'s tokenizer.</summary>
    /// <exception cref="NotSupportedException">The tokenizer has no classifier (BOS) or separator token.</exception>
    public EncoderInputLayout(ModelDefinition def, ITokenizer tokenizer)
        : this(def.SourceMetadata, tokenizer)
    {
    }

    /// <summary>Reads the layout of the tokenizer described by the canonical metadata <paramref name="md"/>.</summary>
    /// <exception cref="NotSupportedException">The tokenizer has no classifier (BOS) or separator token.</exception>
    public EncoderInputLayout(IReadOnlyDictionary<string, object> md, ITokenizer tokenizer)
    {
        string style = md.TryGetValue(CanonicalKeys.TokenizerPairStyle, out var ps) && ps is string p ? p
            : md.TryGetValue(CanonicalKeys.TokenizerModel, out var tm) && tm as string == "wordpiece" ? "bert" : "roberta";
        _bert = style == "bert";
        _cls = tokenizer.BosId ?? throw new NotSupportedException("The tokenizer has no classifier (BOS) token.");
        _sep = md.TryGetValue(CanonicalKeys.TokenizerSeparatorId, out var sv) ? Convert.ToInt32(sv, CultureInfo.InvariantCulture)
            : tokenizer.EosId ?? throw new NotSupportedException("The tokenizer has no separator token.");
    }

    /// <summary>Special tokens around one text.</summary>
    public int SingleSpecials => 2;

    /// <summary>Special tokens around a pair.</summary>
    public int PairSpecials => _bert ? 3 : 4;

    /// <summary><c>cls a sep</c>.</summary>
    public PackedSequence Single(ReadOnlySpan<int> a)
    {
        var tokens = new int[a.Length + 2];
        tokens[0] = _cls;
        a.CopyTo(tokens.AsSpan(1));
        tokens[^1] = _sep;
        return new PackedSequence(tokens, _bert ? new int[tokens.Length] : null);
    }

    /// <summary>The pair layout of <paramref name="a"/> and <paramref name="b"/>.</summary>
    public PackedSequence Pair(ReadOnlySpan<int> a, ReadOnlySpan<int> b)
    {
        var tokens = new List<int>(a.Length + b.Length + PairSpecials) { _cls };
        tokens.AddRange(a);
        tokens.Add(_sep);
        if (!_bert)
        {
            tokens.Add(_sep);
        }

        int second = tokens.Count;
        tokens.AddRange(b);
        tokens.Add(_sep);
        var types = new int[tokens.Count];
        if (_bert)
        {
            for (int i = second; i < types.Length; i++)
            {
                types[i] = 1;
            }
        }

        return new PackedSequence([.. tokens], types);
    }

    /// <summary>
    /// The pair cut to <paramref name="maxLength"/> tokens: longest-first (Hugging Face's default for pairs: drop tokens from the end of the
    /// longer text) or, with <paramref name="firstOnly"/>, only from the first text (the zero-shot pipeline's <c>only_first</c>).
    /// </summary>
    /// <exception cref="ArgumentException">The pair is too long and <paramref name="truncate"/> is false, or the second text alone does not fit.</exception>
    public PackedSequence Pair(int[] a, int[] b, int maxLength, bool truncate, bool firstOnly = false)
    {
        int over = a.Length + b.Length + PairSpecials - maxLength;
        if (over > 0)
        {
            if (!truncate)
            {
                throw new ArgumentException($"The pair has {a.Length + b.Length + PairSpecials} tokens; the model accepts at most {maxLength}.");
            }

            if (firstOnly)
            {
                if (over > a.Length)
                {
                    throw new ArgumentException($"The second text has {b.Length} tokens and leaves no room for the first one (the model accepts at most {maxLength}).");
                }

                a = a[..(a.Length - over)];
            }
            else
            {
                int la = a.Length;
                int lb = b.Length;
                while (over-- > 0)
                {
                    if (la > lb)
                    {
                        la--;
                    }
                    else
                    {
                        lb--;
                    }
                }
                a = a[..Math.Max(0, la)];
                b = b[..Math.Max(0, lb)];
            }
        }

        return Pair(a, b);
    }
}
