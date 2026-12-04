using Sharplight.Architectures;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// The thinker's input embeddings that <see cref="Qwen25OmniChatSpeech"/> hands the talker (#1216): rows read from the bf16 embedding table, each distinct token
/// once per answer, media rows left zero, and nothing kept between answers (the earlier model-lifetime cache grew toward vocabulary × hidden floats).
/// </summary>
public class Qwen25OmniEmbeddingRowsTests
{
    private const int Vocabulary = 4096;
    private const int Width = 64;

    [Fact]
    public void RowsMatchTheTableAndMediaRowsStayZero()
    {
        var (table, source) = Table();
        int[] tokens = [5, 17, 5, 4095, 0, 17];
        bool[] media = [false, true, false, false];
        var rows = Qwen25OmniChatSpeech.InputEmbeddings(table, tokens, media, Width);

        Assert.Equal(tokens.Length * Width, rows.Length);
        for (int i = 0; i < tokens.Length; i++)
        {
            for (int j = 0; j < Width; j++)
            {
                float expected = i < media.Length && media[i] ? 0 : Value(tokens[i], j);
                Assert.Equal(expected, rows[i * Width + j]);
            }
        }

        // 5, 4095, 0 and 17 (row 5; row 1 is media): each read once.
        Assert.Equal(4, source.Reads);
    }

    [Fact]
    public void ManyAnswersKeepNothing()
    {
        var (table, source) = Table();
        // Every token of the vocabulary over many answers: nothing outlives an answer, so the retained memory stays flat while the old cache would hold the
        // whole table (4,096 × 64 floats = 1 MiB here; ~1.2 GB on the 3B).
        long before = GC.GetTotalMemory(forceFullCollection: true);
        for (int answer = 0; answer < Vocabulary / 64; answer++)
        {
            int[] tokens = [.. Enumerable.Range(answer * 64, 64), .. Enumerable.Range(answer * 64, 64)];
            var rows = Qwen25OmniChatSpeech.InputEmbeddings(table, tokens, [], Width);
            Assert.Equal(Value(answer * 64 + 63, Width - 1), rows[^1]);
        }

        long after = GC.GetTotalMemory(forceFullCollection: true);
        Assert.Equal(Vocabulary, source.Reads);
        Assert.True(after - before < Vocabulary * Width * sizeof(float) / 4, $"{after - before} bytes retained after {Vocabulary / 64} answers");

        // A second pass reads the rows again: there is no cache across answers.
        Qwen25OmniChatSpeech.InputEmbeddings(table, [1, 2, 3], [], Width);
        Assert.Equal(Vocabulary + 3, source.Reads);
    }

    private static float Value(int token, int column) => BitConverter.Int32BitsToSingle(BitConverter.SingleToInt32Bits(token + column / 128f) & unchecked((int)0xFFFF0000));

    private static (WeightInfo Table, CountingSource Source) Table()
    {
        var bytes = new byte[Vocabulary * Width * sizeof(ushort)];
        var halves = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, ushort>(bytes.AsSpan());
        for (int t = 0; t < Vocabulary; t++)
        {
            for (int j = 0; j < Width; j++)
            {
                halves[t * Width + j] = (ushort)(BitConverter.SingleToInt32Bits(Value(t, j)) >>> 16);
            }
        }

        var source = new CountingSource(bytes);
        return (new WeightInfo { Name = "token_embedding.weight", Type = DataType.BF16, Shape = new Shape(Vocabulary, Width), Source = source }, source);
    }

    private sealed class CountingSource(byte[] data) : IWeightSource
    {
        public int Reads;

        public long ByteLength => data.LongLength;

        public void Read(long offset, Span<byte> destination)
        {
            Interlocked.Increment(ref Reads);
            data.AsSpan((int)offset, destination.Length).CopyTo(destination);
        }
    }
}
