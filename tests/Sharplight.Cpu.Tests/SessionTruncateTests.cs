using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Cpu.Tests;

/// <summary>
/// <see cref="InferenceSession.Truncate"/> (#2345): a session whose state is position-addressed KV caches drops the end of its context and
/// continues with the logits, bit for bit, of a context that never held the dropped rows: a tiny two-layer decoder (rotary attention, the
/// second layer with an 8-key sliding window) with f32, f16 and q8_0 caches, on the plain graph and on the one-slot paged form whose window layer
/// keeps a ring of 48 rows (<see cref="SessionKvLayout"/>) while the ring still holds the keys before the cut. Beyond the ring's reach, and
/// with recurrent state, the context is reset.
/// </summary>
public class SessionTruncateTests
{
    private const int Vocab = 64;
    private const int E = 32;
    private const int H = 2;
    private const int D = 32;
    private const int Window = 8;
    private const int Context = 256;
    private const int MaxTokens = 16;
    private const float Eps = 1e-6f;

    /// <summary>The decoder: token embedding, a full-attention layer, a window layer, optionally a causal convolution, tied output head.</summary>
    private static ComputeGraph Decoder(string kvType, bool recurrent = false, bool causal = true)
    {
        var g = new TestGraph("decode");
        var b = g.B;
        var T = TestGraph.T;
        var tokens = b.Input("tokens", InputRole.TokenIds, DataType.I32, new Shape(T));
        var positions = b.Input("positions", InputRole.Positions, DataType.I32, new Shape(T, 1));
        var rows = b.Input("output_rows", InputRole.OutputRows, DataType.I32, new Shape(Dim.Sym("R")));
        var embd = g.WF("token_embd.weight", Kit.Rand(Vocab * E, 1), Vocab, E);
        var x = b.Gather(embd, tokens, "inp_embd");
        var type = DataType.Get(kvType);
        for (int layer = 0; layer < 2; layer++)
        {
            using (b.Group($"blk.{layer}"))
            {
                int seed = 10 + layer * 10;
                var h = b.RmsNorm(x, g.WF($"l{layer}.norm", Ones(E), E), Eps);
                var q = b.Reshape(b.MatMul(h, g.WF($"l{layer}.q", Kit.Rand(H * D * E, seed, 0.3f), H * D, E)), 0, H, D);
                var k = b.Reshape(b.MatMul(h, g.WF($"l{layer}.k", Kit.Rand(H * D * E, seed + 1, 0.3f), H * D, E)), 0, H, D);
                var v = b.Reshape(b.MatMul(h, g.WF($"l{layer}.v", Kit.Rand(H * D * E, seed + 2, 0.3f), H * D, E)), 0, H, D);
                var rope = Attributes.From(("dims", D), ("base", 10000f), ("style", "neox"));
                q = b.Emit1("Rope", [q, positions], rope);
                k = b.Emit1("Rope", [k, positions], rope);
                var kc = g.State($"l{layer}.kc", type, StateKind.KeyCache, Dim.Sym(WellKnown.ContextSymbol), H, D);
                var vc = g.State($"l{layer}.vc", type, StateKind.ValueCache, Dim.Sym(WellKnown.ContextSymbol), H, D);
                b.CacheWrite(kc, k);
                b.CacheWrite(vc, v);
                var attributes = Attributes.From(("scale", 1f / MathF.Sqrt(D)), ("offset", WellKnown.PastScalar));
                if (layer == 1)
                {
                    attributes = attributes.With("window", (long)Window);
                }

                if (!causal)
                {
                    attributes = attributes.With("causal", false);
                }

                var attention = b.Emit1("CachedAttention", [q, kc, vc], attributes);
                x = b.Add(x, b.MatMul(b.Reshape(attention, 0, H * D), g.WF($"l{layer}.o", Kit.Rand(E * H * D, seed + 3, 0.3f), E, H * D)));
            }
        }

        if (recurrent)
        {
            using (b.Group("blk.2"))
            {
                var state = g.State("l2.conv", DataType.F32, StateKind.Recurrent, 3, E);
                var conv = b.Emit("CausalConv1d", [x, g.WF("l2.conv1d", Kit.Rand(E * 4, 40, 0.3f), E, 4), state], Attributes.From(("activation", "silu")), writes: [state])[0];
                x = b.Add(x, conv);
            }
        }

        var hidden = b.RmsNorm(x, g.WF("output_norm", Ones(E), E), Eps);
        b.Output("logits", b.MatMul(b.Gather(hidden, rows), embd));
        return b.Build();
    }

    private static float[] Ones(int n) => [.. Enumerable.Repeat(1f, n)];

    /// <summary>A session over <paramref name="graph"/> as <see cref="LlmModel"/> creates it: the plain graph, or its one-slot paged form with the window layer's ring.</summary>
    private static InferenceSession Session(ComputeGraph graph, bool ring)
    {
        var layout = ring ? SessionKvLayout.For(graph, Context, MaxTokens, 16) : null;
        Assert.Equal(ring, layout is not null);
        var bounds = new Dictionary<string, long> { ["R"] = 1 };
        if (layout is not null)
        {
            Assert.Equal(48, layout.WindowRows);
            bounds[WellKnown.RunSymbol] = 1;
        }

        var compiled = CompiledModel.Compile(layout is null ? graph : layout.Transform(graph).Graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = Kit.Device }],
            DeviceReserveBytes = 0,
            Compile = new CompileOptions { MaxTokens = MaxTokens, ContextLength = layout is null ? Context : layout.CacheRows, SymbolBounds = bounds },
        });
        return new InferenceSession(compiled, textPositionAxes: 1, kvLayout: layout, contextLength: Context, truncates: InferenceSession.TruncatesExactly(graph));
    }

    private static int[] Tokens(int count, int seed)
    {
        var rng = new Random(seed);
        return [.. Enumerable.Range(0, count).Select(_ => rng.Next(Vocab))];
    }

    /// <summary>Feeds <paramref name="tokens"/> as a chunk of 5 rows and then row by row; the logits after each call.</summary>
    private static List<float[]> Continue(InferenceSession session, int[] tokens)
    {
        var logits = new List<float[]> { (float[])session.Process(tokens.AsSpan(0, 5)).Clone() };
        foreach (int token in tokens.AsSpan(5))
        {
            logits.Add((float[])session.Process([token]).Clone());
        }

        return logits;
    }

    private static void AssertSame(List<float[]> expected, List<float[]> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < expected.Count; i++)
        {
            Assert.Equal(expected[i], actual[i]);
        }
    }

    /// <summary>
    /// Feeds <paramref name="a"/> as its first row alone and then the rest in one chunk (#2363): the cut down to a single row below compares
    /// with a context that processed that row alone, and the CPU projections of a row are not bit-identical between a 1-row and a 20-row
    /// call (different GEMM paths). In an f16 cache that difference (~1e-7) can round to another f16 value, and the logits then differ by
    /// ~2e-5 although truncation left nothing behind. Writing row 0 the same way in every context keeps the comparison exact.
    /// </summary>
    private static void A(InferenceSession session, int[] a)
    {
        session.Process(a.AsSpan(0, 1));
        session.Process(a.AsSpan(1));
    }

    [Theory]
    [InlineData("f32", false), InlineData("f16", false), InlineData("q8_0", false), InlineData("f16", true), InlineData("q8_0", true)]
    public void Truncate_ContinuesLikeAContextThatNeverHeldTheDroppedRows(string kvType, bool ring)
    {
        var graph = Decoder(kvType);
        Assert.True(InferenceSession.TruncatesExactly(graph));
        using var session = Session(graph, ring);
        Assert.True(session.CanTruncate);
        int[] a = Tokens(20, 1), b = Tokens(13, 2), c = Tokens(9, 3);

        A(session, a);
        var expected = Continue(session, c);
        // Other logits than after A + B (the test would pass on a session that ignores its context otherwise).
        session.Reset();
        A(session, a);
        session.Process(b);
        Assert.NotEqual(expected[0], Continue(session, c)[0]);

        session.Reset();
        A(session, a);
        session.Process(b);
        session.Process([7]);
        Assert.Equal(34, session.Position);
        Assert.Equal(34, session.Truncate(34));
        Assert.Equal(20, session.Truncate(20));
        Assert.Equal(20, session.Position);
        Assert.Equal(20, session.RopePosition);
        AssertSame(expected, Continue(session, c));

        // Again on the same context (the same prompt once more), and down to a single row.
        Assert.Equal(20, session.Truncate(20));
        AssertSame(expected, Continue(session, c));
        Assert.Equal(1, session.Truncate(1));
        var rest = Continue(session, [.. a[1..], .. c[..5]]);
        session.Reset();
        session.Process(a.AsSpan(0, 1));
        AssertSame(Continue(session, [.. a[1..], .. c[..5]]), rest);
        Assert.Throws<ArgumentOutOfRangeException>(() => session.Truncate(session.Position + 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => session.Truncate(-1));
    }

    /// <summary>
    /// The ring (48 rows, window 8) holds position q until position q + 48 is written: after 80 rows a cut at 40 still finds the keys 32..39,
    /// after 81 rows it does not, and the context starts over.
    /// </summary>
    [Theory]
    [InlineData("f16"), InlineData("q8_0")]
    public void Truncate_WindowRing_KeepsWhatTheRingStillHolds(string kvType)
    {
        var graph = Decoder(kvType);
        using var session = Session(graph, ring: true);
        int[] a = Tokens(20, 1), b1 = Tokens(20, 2), b2 = Tokens(41, 4), c = Tokens(9, 3);

        session.Process(a);
        session.Process(b1);
        var expected = Continue(session, c);

        session.Reset();
        session.Process(a);
        session.Process(b1);
        session.Process(b2.AsSpan(0, 40));
        Assert.Equal(80, session.Position);
        Assert.Equal(40, session.Truncate(40));
        AssertSame(expected, Continue(session, c));

        // The rows written before the cut still count: 40 + 9 rows now, 80 since the reset, so a cut at 31 needs key 23, overwritten by 71.
        Assert.Equal(0, session.Truncate(31));
        Assert.Equal(0, session.Position);

        session.Process(a);
        session.Process(b1);
        session.Process(b2);
        Assert.Equal(81, session.Position);
        Assert.Equal(0, session.Truncate(40));
        Assert.Equal(0, session.Position);
        Assert.Equal(0, session.RopePosition);
        session.Process(a);
        session.Process(b1);
        AssertSame(expected, Continue(session, c));

        // The plain session keeps a row per position: no such limit.
        using var plain = Session(graph, ring: false);
        plain.Process(a);
        plain.Process(b1);
        plain.Process(b2);
        Assert.Equal(40, plain.Truncate(40));
    }

    [Fact]
    public void Truncate_RecurrentState_StartsOver()
    {
        var graph = Decoder("f16", recurrent: true);
        Assert.False(InferenceSession.TruncatesExactly(graph));
        using var session = Session(graph, ring: false);
        Assert.False(session.CanTruncate);
        int[] a = Tokens(20, 1), c = Tokens(9, 3);
        session.Process(a);
        var expected = Continue(session, c);
        Assert.Equal(29, session.Truncate(29));
        Assert.Equal(0, session.Truncate(20));
        Assert.Equal(0, session.Position);
        session.Process(a);
        AssertSame(expected, Continue(session, c));
    }

    [Fact]
    public void TruncatesExactly_NotForBidirectionalRuns()
        => Assert.False(InferenceSession.TruncatesExactly(Decoder("f16", causal: false)));

    /// <summary>The engine's decoder over the session: truncation from the session's graph, never speculative rows, the kept length in <c>Length</c>.</summary>
    [Fact]
    public void SessionBatchDecoder_TruncatesWithItsSession()
    {
        using IBatchDecoder decoder = new SessionBatchDecoder(Session(Decoder("f16"), ring: true));
        Assert.True(decoder.CanTruncate);
        Assert.Equal(0, decoder.MaxSpeculativeRows);
        decoder.Step([new SequenceInput(0, Tokens(16, 1), false)]);
        decoder.Step([new SequenceInput(0, Tokens(16, 2), false)]);
        var expected = decoder.Step([new SequenceInput(0, Tokens(4, 3), true)])[0].ToArray();
        decoder.Truncate(0, 32);
        Assert.Equal(32, decoder.Length(0));
        Assert.Equal(expected, decoder.Step([new SequenceInput(0, Tokens(4, 3), true)])[0].ToArray());
        for (int i = 0; i < 4; i++)
        {
            decoder.Step([new SequenceInput(0, Tokens(16, 5 + i), false)]);
        }

        // 100 rows written: the ring no longer holds the keys before row 32.
        decoder.Truncate(0, 32);
        Assert.Equal(0, decoder.Length(0));

        using IBatchDecoder recurrent = new SessionBatchDecoder(Session(Decoder("f16", recurrent: true), ring: false));
        Assert.False(recurrent.CanTruncate);
        recurrent.Step([new SequenceInput(0, Tokens(16, 1), false)]);
        recurrent.Truncate(0, 8);
        Assert.Equal(0, recurrent.Length(0));
    }
}
