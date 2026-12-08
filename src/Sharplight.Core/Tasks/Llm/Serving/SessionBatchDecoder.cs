using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Llm.Serving;

/// <summary>
/// Single-slot <see cref="IBatchDecoder"/> over an <see cref="InferenceSession"/>: inputs of a step run one after another. A context whose
/// state is position-addressed KV caches can drop its end (<see cref="CanTruncate"/>, #2345: the same prompt again, another conversation with
/// the same start); other contexts (recurrent state) can only be reset, so their prefix reuse is limited to whole-context matches. The fallback of
/// <see cref="M:Sharplight.Llm.LlmModel.CreateBatchDecoder(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> for models whose graph has no multi-sequence form and for encoder-decoder models (the
/// prompt chunks of a new context are collected and encoded together; such contexts are never reused as prefixes). Not thread-safe.
/// </summary>
/// <param name="session">The session that holds the single context.</param>
/// <param name="ownsSession">Dispose <paramref name="session"/> together with the decoder.</param>
internal sealed class SessionBatchDecoder(InferenceSession session, bool ownsSession = true) : IBatchDecoder, IDeviceSamplingDecoder
{
    private readonly float[] _logits = new float[session.VocabSize];
    private readonly int _hiddenSize = session.Compiled.Graph.Outputs.TryGetValue(WellKnown.HiddenOutput, out var hidden) ? (int)hidden.Shape[-1].Fixed : 0;
    /// <summary>Per input of the last step: the hidden states of its rows (copied from <see cref="InferenceSession.LastHidden"/>, which the next input overwrites).</summary>
    private float[][] _hiddenRows = [];
    private int[] _hiddenCounts = [];

    /// <inheritdoc/>
    public int SlotCount => 1;
    /// <inheritdoc/>
    public int ContextLength => session.ContextLength;
    /// <inheritdoc/>
    public int MaxBatchTokens => (int)session.Compiled.Options.MaxTokens;
    /// <inheritdoc/>
    public int VocabSize => session.VocabSize;
    /// <inheritdoc/>
    public int EmbeddingRows => session.PromptTokenRows;
    /// <inheritdoc/>
    public bool BatchesSequences => false;
    /// <inheritdoc/>
    /// <remarks>The session's <see cref="InferenceSession.CanTruncate"/>, a property of its compiled graph.</remarks>
    public bool CanTruncate => session.CanTruncate;
    /// <inheritdoc/>
    /// <remarks>0: the open engine does not decode speculatively.</remarks>
    public int MaxSpeculativeRows => 0;
    /// <inheritdoc/>
    public bool ReusesPrefixes => !session.IsEncoderDecoder;
    /// <inheritdoc/>
    public long DeviceMemoryBytes => session.Compiled.ResidentMemoryBytes;
    /// <inheritdoc/>
    public int EmbeddingWidth => session.EmbeddingWidth;
    /// <inheritdoc/>
    public bool BidirectionalMediaRows => session.BidirectionalImageRows;
    /// <inheritdoc/>
    public ReasoningEffortSteering? ReasoningEfforts => session.ReasoningEfforts;
    /// <inheritdoc/>
    public int PositionAxes => Math.Max(1, session.PositionAxes);
    /// <inheritdoc/>
    public int TextPositionAxes => Math.Min(PositionAxes, session.TextPositionAxes);

    /// <inheritdoc/>
    /// <remarks>The width of the session graph's <see cref="WellKnown.HiddenOutput"/> (what the language model head reads), or 0 without one.</remarks>
    public int HiddenSize => _hiddenSize;

    /// <inheritdoc/>
    public bool CaptureHiddenStates
    {
        get => session.CaptureHidden;
        set
        {
            if (value && _hiddenSize == 0)
            {
                throw new NotSupportedException("This decoder does not expose hidden states.");
            }

            session.CaptureHidden = value;
        }
    }

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">The hidden states were not captured, or the input had fewer rows in its last forward pass.</exception>
    public ReadOnlyMemory<float> HiddenStates(int input, int rows)
    {
        if (_hiddenSize == 0)
        {
            throw new NotSupportedException("This decoder does not expose hidden states.");
        }

        if (!session.CaptureHidden || (uint)input >= (uint)_hiddenCounts.Length)
        {
            throw new InvalidOperationException("Hidden states are not captured (set CaptureHiddenStates before the step).");
        }

        if ((uint)rows > (uint)(_hiddenCounts[input] / _hiddenSize))
        {
            throw new InvalidOperationException($"Input {input} has {_hiddenCounts[input] / _hiddenSize} rows of hidden states, not {rows}.");
        }

        return _hiddenRows[input].AsMemory(0, rows * _hiddenSize);
    }

    /// <inheritdoc/>
    public int Length(int slot)
    {
        Check(slot);
        return session.Position;
    }

    /// <inheritdoc/>
    public void Reset(int slot)
    {
        Check(slot);
        session.Reset();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <see cref="InferenceSession.Truncate"/>: where dropping the end is not exact (no <see cref="CanTruncate"/>, or a window-sized cache whose
    /// ring no longer holds the keys before <paramref name="length"/>) the context is reset, so read <see cref="Length"/> afterwards.
    /// </remarks>
    public void Truncate(int slot, int length)
    {
        Check(slot);
        session.Truncate(length);
    }

    /// <inheritdoc/>
    /// <remarks>The session's <see cref="InferenceSession.MaxLogitsRows"/> (<see cref="LlmModel.CreateBatchDecoder"/>'s <c>maxLogitsRows</c>; 1 by default).</remarks>
    public int MaxLogitsRows => session.MaxLogitsRows;

    /// <inheritdoc/>
    bool IDeviceSamplingDecoder.SamplesOnDevice => session.SamplesOnDevice;

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">
    /// An input asks for more logits rows than <see cref="MaxLogitsRows"/>, or for more than one with media rows or device sampling.
    /// </exception>
    public IReadOnlyList<Memory<float>> Step(IReadOnlyList<SequenceInput> inputs, IReadOnlyList<SamplingRow?> sampling, Span<int> tokens, Span<float> logprobs)
    {
        var res = new Memory<float>[inputs.Count];
        bool capture = session.CaptureHidden && _hiddenSize > 0;
        if (capture && _hiddenCounts.Length < inputs.Count)
        {
            Array.Resize(ref _hiddenRows, inputs.Count);
            Array.Resize(ref _hiddenCounts, inputs.Count);
        }

        if (capture)
        {
            _hiddenCounts.AsSpan().Clear();
        }

        for (int i = 0, row0 = 0; i < inputs.Count; row0 += inputs[i].OutputRows, i++)
        {
            if (StepInput(inputs[i], i < sampling.Count ? sampling[i] : null, tokens, logprobs, row0, res, i) && capture)
            {
                KeepHidden(i);
            }
        }

        return res;
    }

    /// <summary>
    /// Runs one input of a step on the session (its logits into <paramref name="res"/>, or the device's token at <paramref name="row0"/>); false for a
    /// prompt chunk of an encoder-decoder model, which is only collected (encoded with the last one).
    /// </summary>
    private bool StepInput(SequenceInput input, SamplingRow? sample, Span<int> tokens, Span<float> logprobs, int row0, Memory<float>[] res, int i)
    {
        Check(input.Slot);
        if (input.OutputRows > MaxLogitsRows)
        {
            throw new NotSupportedException(MaxLogitsRows == 1
                ? "This decoder returns the logits of the last row only (create it with maxLogitsRows for more)."
                : $"This decoder returns the logits of at most {MaxLogitsRows} rows per step.");
        }

        if (input.OutputRows > 1)
        {
            if (input.HasMultimodalRows || sample is not null)
            {
                throw new NotSupportedException("Several logits rows are returned for text inputs without device sampling only.");
            }

            // Every row of the input's last OutputRows rows (a prompt chunk scored row by row, #1972): borrowed until the next step.
            var rows = session.ProcessRows(input.Tokens.Span, input.OutputRows);
            res[i] = MemoryMarshal.AsMemory(rows);
            return true;
        }

        if (session.ReasoningEfforts is { } efforts)
        {
            session.SteeringScale = input.SteeringScale ?? efforts.DefaultScale;
        }

        if (!input.WantLogits && session.IsEncoderDecoder && session.Position == 0)
        {
            session.AppendSource(input.Tokens.Span);   // a prompt chunk of an encoder-decoder model: encoded with the last one
            return false;
        }

        if (input.HasMultimodalRows)
        {
            var (prompt, embeddings) = ToPrompt(input);
            if (input.WantLogits && sample is { } mediaRow)
            {
                (tokens[row0], logprobs[row0]) = session.ProcessSampled(prompt, embeddings, mediaRow);
                return true;
            }

            var mediaLogits = session.Process(prompt, embeddings);
            if (input.WantLogits)
            {
                mediaLogits.CopyTo(_logits, 0);
                res[i] = _logits;
            }

            return true;
        }

        if (input.WantLogits && sample is { } row)
        {
            (tokens[row0], logprobs[row0]) = session.ProcessSampled(input.Tokens.Span, row);
            return true;
        }

        var lg = session.Process(input.Tokens.Span);
        if (input.WantLogits)
        {
            lg.CopyTo(_logits, 0);
            res[i] = _logits;
        }

        return true;
    }

    /// <summary>
    /// Copies the session's hidden states of the last forward pass for input <paramref name="input"/> (its rows when the input ran in one pass,
    /// as the engines feed at most <see cref="MaxBatchTokens"/> rows per input; nothing for a source chunk of an encoder-decoder model).
    /// </summary>
    private void KeepHidden(int input)
    {
        var last = session.LastHidden;
        ref var buffer = ref _hiddenRows[input];
        if (buffer is null || buffer.Length < last.Length)
        {
            buffer = new float[last.Length];
        }

        last.CopyTo(buffer);
        _hiddenCounts[input] = last.Length;
    }

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">An input asks for more logits rows than <see cref="MaxLogitsRows"/>, or for more than one with media rows.</exception>
    public IReadOnlyList<Memory<float>> Step(IReadOnlyList<SequenceInput> inputs) => Step(inputs, [], [], []);

    /// <summary>
    /// An input with embedding rows, explicit positions or a position offset as the session's multimodal prompt: every row's position is
    /// given explicitly, and the session's rope position afterwards is its cache position (later inputs carry their offset again).
    /// </summary>
    private (MultimodalPrompt Prompt, IReadOnlyList<float[]> Embeddings) ToPrompt(SequenceInput input)
    {
        int n = input.Tokens.Length;
        int axes = session.PositionAxes;
        int width = session.EmbeddingWidth;
        if (width == 0)
        {
            throw new NotSupportedException("This decoder's session takes token rows only; create it with media input (LlmModel.CreateBatchDecoder) for embedding rows.");
        }

        var imageIndex = new int[n];
        var imageRow = new int[n];
        imageIndex.AsSpan().Fill(-1);
        var embeddings = new List<float[]>();
        foreach (var run in input.Embeddings ?? [])
        {
            int rows = run.Rows(width);
            if (rows * width != run.Values.Length || run.Row < 0 || run.Row + rows > n)
            {
                throw new ArgumentException($"An embedding run ({run.Values.Length} values at row {run.Row}) is not whole rows of width {width} inside the input's {n} rows.");
            }

            int first = 0;
            float[] values;
            if (MemoryMarshal.TryGetArray(run.Values, out var segment) && segment.Array is { } array && segment.Offset % width == 0)
            {
                values = array;
                first = segment.Offset / width;
            }
            else
            {
                values = run.Values.ToArray();
            }

            for (int j = 0; j < rows; j++)
            {
                imageIndex[run.Row + j] = embeddings.Count;
                imageRow[run.Row + j] = first + j;
            }

            embeddings.Add(values);
        }

        int[] positions;
        if (!input.Positions.IsEmpty)
        {
            if (input.Positions.Length != n * axes)
            {
                throw new ArgumentException($"The input has {input.Positions.Length} position ids for {n} rows of {axes} axes.");
            }

            positions = input.Positions.ToArray();
        }
        else
        {
            positions = new int[n * axes];
            for (int t = 0; t < n; t++)
            {
                for (int a = 0; a < session.TextPositionAxes && a < axes; a++)
                {
                    positions[t * axes + a] = session.Position + t + input.PositionOffset;
                }
            }
        }

        var media = input.MediaWeights.Span;
        var prompt = new MultimodalPrompt
        {
            Tokens = input.Tokens.ToArray(),
            ImageIndex = imageIndex,
            ImageRow = imageRow,
            Positions = positions,
            PositionAxes = axes,
            NextPosition = session.Position + n,
            MediaWeights = media.IsEmpty ? null : media.ToArray(),
            Lookahead = input.Lookahead.IsEmpty ? null : input.Lookahead.ToArray(),
        };
        return (prompt, embeddings);
    }

    private static void Check(int slot)
    {
        if (slot != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(slot));
        }
    }

    /// <summary>Disposes the session when owned.</summary>
    public void Dispose()
    {
        if (ownsSession)
        {
            session.Dispose();
        }
    }
}
