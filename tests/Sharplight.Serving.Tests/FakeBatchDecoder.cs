using System.Text;
using Sharplight.Llm.Serving;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Deterministic multi-slot decoder: the next token of a slot is a pure function of its context (<see cref="Next"/>), the logits
/// are a one-hot spike on it. Records every step so tests can assert on what the engine fed. (Sharplight Server's engine tests keep a copy
/// that also models the paged KV block cache of the batching engine.)
/// </summary>
internal sealed class FakeBatchDecoder : IBatchDecoder, ISimulatedStepTime
{
    public const int Marker = 1;   // prompts end with this token; scripted replies are indexed relative to it
    private readonly List<int>[] _ctx;
    private readonly float[] _logits;

    public FakeBatchDecoder(int slots, int contextLength = 4096, int maxBatchTokens = 64, bool batches = true, bool canTruncate = true, int maxLogitsRows = 0)
    {
        SlotCount = slots;
        ContextLength = contextLength;
        MaxBatchTokens = maxBatchTokens;
        BatchesSequences = batches;
        CanTruncate = canTruncate;
        _ctx = [.. Enumerable.Range(0, slots).Select(_ => new List<int>())];
        MaxLogitsRows = Math.Max(slots, maxLogitsRows);
        _logits = new float[MaxLogitsRows * VocabSize];
        Next = ctx => (ctx[^1] + 1) % 256;
    }

    public int SlotCount { get; }
    public int ContextLength { get; }
    public int MaxBatchTokens { get; }
    public int MaxLogitsRows { get; }
    public int VocabSize => 262;

    /// <summary>
    /// Width of the fake hidden states (0: none, the default). With capture on, each row's hidden state is [token, position in the slot, slot, 0, ...] (#1058).
    /// </summary>
    public int HiddenSize { get; set; }

    /// <inheritdoc/>
    public bool CaptureHiddenStates { get; set; }

    private readonly List<float[]> _hiddenRows = [];

    /// <inheritdoc/>
    public ReadOnlyMemory<float> HiddenStates(int input, int rows)
    {
        if (!CaptureHiddenStates || HiddenSize == 0)
        {
            throw new InvalidOperationException("Hidden states are not captured.");
        }

        return _hiddenRows[input].AsMemory(0, rows * HiddenSize);
    }
    /// <summary>Rows of the "embedding table" (#611): the engine rejects prompt ids at or above it; default unbounded.</summary>
    public int EmbeddingRows { get; set; } = int.MaxValue;
    public bool BatchesSequences { get; }
    public bool CanTruncate { get; }
    /// <summary>A batch-invariant decoder's fewest prompt-run rows (<see cref="IBatchDecoder.MinPromptRunRows"/>; default 0: any).</summary>
    public int MinPromptRunRows { get; set; }
    public Func<IReadOnlyList<int>, int> Next { get; set; }
    /// <summary>Logits of the tokens other than the scripted one (default: all -10); decides what a token mask falls back to.</summary>
    public float[]? Bias { get; set; }
    public TimeSpan StepDelay { get; set; }
    /// <summary>Extra delay of a step by its rows (a device whose cost follows token tiles, say).</summary>
    public Func<int, TimeSpan>? StepDelayForRows { get; set; }
    /// <summary>
    /// Steps take no time and report <see cref="StepDelay"/> plus <see cref="StepDelayForRows"/> as their time to the engine
    /// (<see cref="ISimulatedStepTime"/>), so tests of measured step prices do not depend on the host's load.
    /// </summary>
    public bool SimulatesStepTime { get; set; }
    /// <inheritdoc/>
    public TimeSpan? LastStepTime { get; private set; }
    public int FailAfterSteps { get; set; } = -1;
    /// <summary>Called at the start of every step with its number (counting failed ones): throws to inject a device failure.</summary>
    public Action<int>? Fault { get; set; }
    private int _attempts;
    /// <summary>Changes a computed logits row (slot, context, row) before it is returned: NaN values of a failed computation, say.</summary>
    public Action<int, IReadOnlyList<int>, Memory<float>>? Corrupt { get; set; }
    /// <summary>Injects a failure into <see cref="Reset"/>.</summary>
    public Action<int>? ResetFault { get; set; }
    public RecordedList<(int Slot, int Rows, bool Logits)[]> Steps { get; } = new();
    /// <summary>Embedding width of a decoder with media input (0: token rows only).</summary>
    public int EmbeddingWidth { get; set; }
    /// <summary>Rope position axes per row.</summary>
    public int PositionAxes { get; set; } = 1;
    /// <summary>Every row fed, per step input: slot, cache position, rope position (first axis), first value of its embedding row or NaN.</summary>
    public RecordedList<(int Slot, int Position, int Rope, float Embedding)> Rows { get; } = new();
    public RecordedList<int[]> LogitsRowsPerStep { get; } = new();
    /// <summary>The rows a truncation to the given length keeps (a decoder that keeps less, <see cref="IBatchDecoder.Truncate"/>); null: what was asked.</summary>
    public Func<int, int>? TruncateKeeps { get; set; }
    /// <summary>Every truncation: the slot and the length it kept.</summary>
    public RecordedList<(int Slot, int Length)> Truncations { get; } = new();
    public RecordedList<int> Resets { get; } = new();
    /// <summary>The reasoning efforts the decoder claims to steer by (null: none).</summary>
    public Sharplight.Llm.ReasoningEffortSteering? ReasoningEfforts { get; set; }
    /// <summary>Every step input's slot and <see cref="SequenceInput.SteeringScale"/>.</summary>
    public RecordedList<(int Slot, float? Scale)> SteeringScales { get; } = new();

    /// <summary>Replies with <paramref name="reply"/> (then end-of-generation) after a prompt ending in <see cref="Marker"/>; repeats if <paramref name="loop"/>.</summary>
    public void Script(string reply, bool loop = false) => ScriptTokens(Encoding.UTF8.GetBytes(reply).Select(b => (int)b).ToArray(), loop);

    /// <summary>Scripts a reply of token ids (bytes and special tokens of <see cref="FakeTokenizer"/>), followed by end of generation.</summary>
    public void ScriptTokens(int[] bytes, bool loop = false)
    {
        Next = ctx =>
        {
            int m = -1;
            for (int i = ctx.Count - 1; i >= 0; i--)
            {
                if (ctx[i] == Marker)
                {
                    m = i;
                    break;
                }
            }

            int k = m < 0 ? 0 : ctx.Count - m - 1;
            if (loop && bytes.Length > 0)
            {
                k %= bytes.Length;
            }

            return k < bytes.Length ? bytes[k] : FakeTokenizer.Eos;
        };
    }

    public int Length(int slot) => _ctx[slot].Count;
    public void Reset(int slot)
    {
        ResetFault?.Invoke(slot);
        _ctx[slot].Clear();
        lock (Resets)
        {
            Resets.Add(slot);
        }
    }
    public void Truncate(int slot, int length)
    {
        if (!CanTruncate)
        {
            throw new NotSupportedException();
        }

        length = TruncateKeeps?.Invoke(length) ?? length;
        _ctx[slot].RemoveRange(length, _ctx[slot].Count - length);
        lock (Truncations)
        {
            Truncations.Add((slot, length));
        }
    }
    public IReadOnlyList<int> Context(int slot) => _ctx[slot];

    private void RecordRows(SequenceInput input)
    {
        int n = input.Tokens.Length;
        var embedding = new float[n];
        embedding.AsSpan().Fill(float.NaN);
        foreach (var run in input.Embeddings ?? [])
        {
            if (EmbeddingWidth == 0 || run.Values.Length % EmbeddingWidth != 0 || run.Row + run.Rows(EmbeddingWidth) > n)
            {
                throw new InvalidOperationException("embedding rows the decoder cannot take");
            }

            for (int j = 0; j < run.Rows(EmbeddingWidth); j++)
            {
                embedding[run.Row + j] = run.Values.Span[j * EmbeddingWidth];
            }
        }

        if (!input.Positions.IsEmpty && input.Positions.Length != n * PositionAxes)
        {
            throw new InvalidOperationException("position ids of the wrong shape");
        }

        int start = _ctx[input.Slot].Count;
        for (int k = 0; k < n; k++)
        {
            int rope = input.Positions.IsEmpty ? start + k + input.PositionOffset : input.Positions.Span[k * PositionAxes];
            Rows.Add((input.Slot, start + k, rope, embedding[k]));
        }
    }

    public IReadOnlyList<Memory<float>> Step(IReadOnlyList<SequenceInput> inputs)
    {
        Fault?.Invoke(_attempts++);
        if (inputs.Select(i => i.Slot).Distinct().Count() != inputs.Count)
        {
            throw new InvalidOperationException("two inputs for one slot");
        }

        if (inputs.Sum(i => i.Tokens.Length) > MaxBatchTokens)
        {
            throw new InvalidOperationException("batch too large");
        }

        if (!BatchesSequences && inputs.Count > 1)
        {
            /* executed one after another;
            still recorded as one step */
        }
        lock (Steps)
        {
            if (FailAfterSteps >= 0 && Steps.Count >= FailAfterSteps)
            {
                throw new InvalidOperationException("injected failure");
            }

            Steps.Add([.. inputs.Select(i => (i.Slot, i.Tokens.Length, i.WantLogits))]);
            _hiddenRows.Clear();
            foreach (var input in inputs)
            {
                if (CaptureHiddenStates && HiddenSize > 0)
                {
                    var rows = new float[input.Tokens.Length * HiddenSize];
                    int start = _ctx[input.Slot].Count;
                    for (int row = 0; row < input.Tokens.Length; row++)
                    {
                        rows[row * HiddenSize] = input.Tokens.Span[row];
                        rows[row * HiddenSize + 1] = start + row;
                        rows[row * HiddenSize + 2] = input.Slot;
                    }

                    _hiddenRows.Add(rows);
                }

                RecordRows(input);
                SteeringScales.Add((input.Slot, input.SteeringScale));
            }

            LogitsRowsPerStep.Add([.. inputs.Select(i => i.OutputRows)]);
        }
        var extra = StepDelayForRows?.Invoke(inputs.Sum(i => i.Tokens.Length)) ?? TimeSpan.Zero;
        if (SimulatesStepTime)
        {
            // The engine prices the step at its delays (no sleep: host load cannot distort the prices).
            LastStepTime = StepDelay + extra;
        }
        else
        {
            if (StepDelay > TimeSpan.Zero)
            {
                Thread.Sleep(StepDelay);
            }

            if (extra > TimeSpan.Zero)
            {
                Thread.Sleep(extra);
            }
        }

        if (inputs.Sum(i => i.OutputRows) > MaxLogitsRows)
        {
            throw new InvalidOperationException("too many logits rows");
        }

        var res = new Memory<float>[inputs.Count];
        int r = 0;
        for (int i = 0; i < inputs.Count; i++)
        {
            var c = _ctx[inputs[i].Slot];
            var toks = inputs[i].Tokens.ToArray();
            if (c.Count + toks.Length > ContextLength)
            {
                throw new InvalidOperationException("context overflow");
            }

            int rows = inputs[i].OutputRows;
            res[i] = _logits.AsMemory(r * VocabSize, rows * VocabSize);
            for (int k = 0; k < toks.Length; k++)
            {
                c.Add(toks[k]);
                int row = k - (toks.Length - rows);
                if (row < 0)
                {
                    continue;
                }

                var l = _logits.AsSpan((r + row) * VocabSize, VocabSize);
                if (Bias is { } bias)
                {
                    bias.CopyTo(l);
                }
                else
                {
                    l.Fill(-10f);
                }

                l[Next(c)] = 10f;
                Corrupt?.Invoke(inputs[i].Slot, c, _logits.AsMemory((r + row) * VocabSize, VocabSize));
            }

            r += rows;
        }
        return res;
    }

    /// <summary>Whether <see cref="Dispose"/> was called.</summary>
    public bool Disposed { get; private set; }

    public void Dispose()
    {
        Disposed = true;
    }
}
