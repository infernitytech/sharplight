using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Xunit;

namespace Sharplight.Tokenizers.Tests;

/// <summary>
/// Buffer ownership of the tokenizer API (#1512, docs/api/buffers.md): the <see cref="System.Buffers.IBufferWriter{T}"/> overloads of
/// <see cref="ITokenizer.Encode(string, System.Buffers.IBufferWriter{int}, bool, bool)"/> and <see cref="ITokenizer.DecodeBytes(ReadOnlySpan{int}, System.Buffers.IBufferWriter{byte}, bool)"/>
/// give what the array forms give, <see cref="ITokenizer.TokenBytes"/> is a view of the vocabulary (no copy per call), and per-token
/// detokenization allocates only its text.
/// </summary>
public class TokenizerBufferTests
{
    private const string Text = "hello <usr> world, héllo 😀 again";

    public static TheoryData<string> Kinds() => ["bpe", "spm", "unigram", "wordpiece"];

    private static ITokenizer Create(string kind) => kind switch
    {
        "bpe" => TokenizerFactory.Create(TestData.Tiny()),
        "spm" => SentencePieceTests.Make(),
        "unigram" => UnigramTests.Make(),
        _ => WordPieceTests.Make(),
    };

    [Theory]
    [MemberData(nameof(Kinds))]
    public void Writer_overloads_match_the_array_forms(string kind)
    {
        var t = Create(kind);
        foreach (bool special in (bool[])[false, true])
        {
            int[] expected = t.Encode(Text, addSpecial: special);
            using var ids = new PooledBufferWriter<int>();
            ids.Write([42]);   // appends after what the writer holds
            Assert.Equal(expected.Length, t.Encode(Text, ids, addSpecial: special));
            Assert.Equal([42, .. expected], ids.WrittenSpan.ToArray());

            byte[] bytes = t.DecodeBytes(expected, special);
            using var destination = new PooledBufferWriter<byte>();
            Assert.Equal(bytes.Length, t.DecodeBytes(expected, destination, special));
            Assert.Equal(bytes, destination.WrittenSpan.ToArray());
        }
    }

    [Theory]
    [MemberData(nameof(Kinds))]
    public void TokenBytes_is_a_view_of_the_vocabulary(string kind)
    {
        var t = Create(kind);
        for (int id = 0; id < t.VocabSize; id++)
        {
            var first = t.TokenBytes(id);
            var second = t.TokenBytes(id);
            Assert.True(first.SequenceEqual(second));
            if (!first.IsEmpty)
            {
                // The same memory every time: nothing is copied per call.
                Assert.True(Unsafe.AreSame(ref MemoryMarshal.GetReference(first), ref MemoryMarshal.GetReference(second)), $"token {id} was copied");
            }
        }

        Assert.True(t.TokenBytes(-1).IsEmpty);
        Assert.True(t.TokenBytes(t.VocabSize).IsEmpty);
    }

    [Fact]
    public void Streaming_push_of_several_tokens_matches_one_by_one()
    {
        var t = TokenizerFactory.Create(TestData.Tiny());
        int[] ids = t.Encode(Text, addSpecial: false);
        var single = new StreamingDecoder(t);
        var sb = new StringBuilder();
        foreach (int id in ids)
        {
            sb.Append(single.Push(id));
        }

        var batch = new StreamingDecoder(t);
        Assert.Equal(sb.ToString(), batch.Push(ids.AsSpan(0, 5)) + batch.Push(ids.AsSpan(5)));
    }

    /// <summary>
    /// The hottest tokenizer path of serving: one token at a time through <see cref="StreamingDecoder"/> (the engine's streamed text). With
    /// <see cref="ITokenizer.TokenBytes"/> a view, a token allocates only its text; SentencePiece tokens allocated two arrays per token before #1512.
    /// Detokenizing into a reused writer allocates nothing. (The byte-level BPE and SentencePiece tokenizers are the generative ones; Unigram and
    /// WordPiece decode through text, whose cleanup needs the whole string.)
    /// </summary>
    [Theory]
    [InlineData("bpe")]
    [InlineData("spm")]
    public void Per_token_detokenization_allocates_only_the_text(string kind)
    {
        const int Runs = 200;
        var t = Create(kind);
        int[] ids = t.Encode(Text, addSpecial: false);
        var decoder = new StreamingDecoder(t);
        using var bytes = new PooledBufferWriter<byte>(initialCapacity: 4096);
        long textBytes = 0;
        void Pass(bool count)
        {
            foreach (int id in ids)
            {
                string s = decoder.Push(id);
                textBytes += count && s.Length > 0 ? 22 + 2L * s.Length : 0;   // a string's size (header, length, chars, terminator)
            }

            decoder.Reset();
            bytes.Clear();
            for (int i = 0; i < ids.Length; i++)
            {
                t.DecodeBytes(ids.AsSpan(i, 1), bytes);
            }
        }

        Pass(false);   // warm-up: token byte caches, writer capacity
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int r = 0; r < Runs; r++)
        {
            Pass(true);
        }

        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        double perToken = (double)allocated / (Runs * ids.Length);
        double textPerToken = (double)textBytes / (Runs * ids.Length);
        TestContext.Current.TestOutputHelper?.WriteLine($"{kind}: {perToken:F1} B per token allocated, of which text strings {textPerToken:F1} B");
        // The strings are rounded up to 8 bytes by the allocator; everything else is overhead the hot path should not have.
        Assert.True(perToken <= textPerToken + 8, $"{kind}: {perToken:F1} B per token, text {textPerToken:F1} B");
    }
}
