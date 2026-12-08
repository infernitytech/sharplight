using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Speech;

/// <summary>
/// Runs the compiled encoder graph of a speech model over one window of audio features (<see cref="InputRole.AudioFeatures"/>) and keeps its
/// output rows. Fixed-window encoders (Whisper) take channel-major features [channels, frames]; variable-length encoders take time-major
/// features [<see cref="WellKnown.AudioFrameSymbol"/>, channels] of up to the component's bound of frames. An optional
/// <see cref="InputRole.Positions"/> input [P, 1] gets the row positions 0 … rows − 1 when P is the row count (rotary attention) or the
/// relative distances rows − 1 … −(rows − 1) when P is 2·rows − 1 (Transformer-XL relative attention). Not thread-safe.
/// </summary>
internal sealed class SpeechEncoder : IDisposable
{
    private readonly CompiledModel _encoder;
    private readonly Value _features;
    private readonly Value? _positions;
    private readonly Value? _spans;
    private readonly Value? _prompt;
    private readonly int _leftContext;
    private float[]? _promptValues;
    private readonly SpeechLanguagePrompt _languagePrompt;
    private int[] _promptMixture = [];
    private readonly string _output;
    private readonly Dim _rows;
    private readonly Dim _positionRows;
    private readonly float[] _encoded;
    private readonly RunParameters _run = new();
    private int[] _positionBuffer = [];
    private float[] _timeMajor = [];

    /// <summary>Compiles the encoder component of <paramref name="model"/>.</summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="output">The output to keep (<see cref="WellKnown.EncoderOutput"/>, or <see cref="WellKnown.LogitsOutput"/> of CTC models).</param>
    /// <param name="graph">The encoder component's graph to run (<see langword="null"/>: its first, <see cref="WellKnown.EncodeGraph"/>).</param>
    /// <param name="frameBound">The most frames a window may have (<see langword="null"/>: the component's bound).</param>
    /// <param name="cancellationToken">Cancels the compilation.</param>
    /// <exception cref="NotSupportedException">The encoder input is not two-dimensional.</exception>
    public SpeechEncoder(TaskModel model, string output, string? graph = null, int? frameBound = null, CancellationToken cancellationToken = default)
    {
        var bounds = frameBound is { } bound ? new Dictionary<string, long>(StringComparer.Ordinal) { [WellKnown.AudioFrameSymbol] = bound } : null;
        _encoder = model.CompileComponent(ModelComponentRoles.Encoder, graph, bounds, dimensions: null, cancellationToken);
        try
        {
            _output = output;
            _features = _encoder.Graph.Input(InputRole.AudioFeatures);
            if (_features.Rank != 2)
            {
                throw new NotSupportedException($"The speech encoder input must be [channels, frames] or [frames, channels], got {_features.Shape}.");
            }

            VariableLength = _features.Shape[0].IsSymbolic;
            Channels = (int)_features.Shape[VariableLength ? 1 : 0].Fixed;
            MaxFrames = VariableLength ? (int)_encoder.Options.Bound(WellKnown.AudioFrameSymbol) : (int)_features.Shape[1].Fixed;
            _positions = _encoder.Graph.TryInput(InputRole.Positions);
            _positionRows = _positions?.Shape[0] ?? Dim.Of(0);
            var component = model.Description.Component(ModelComponentRoles.Encoder);
            _spans = _encoder.Graph.TryInput(InputRole.RowSpans);
            ChunkChoices = ChunkChoicesOf(component);
            ChunkRows = ChunkChoices[^1];
            _leftContext = component.ConfigValue("leftContext", 0);
            _prompt = _encoder.Graph.Inputs.FirstOrDefault(v => v.Input!.Name == "prompt");
            PromptCount = _prompt is null ? 0 : (int)_prompt.Shape[1].Fixed;
            _languagePrompt = SpeechLanguagePrompt.From(component);
            _promptMixture = _languagePrompt.Slots(null);
            var shape = _encoder.Graph.Outputs[output].Shape;
            _rows = shape[0];
            Width = (int)shape[1].Fixed;
            MaxRows = (int)RowsOf(MaxFrames);
            Rows = MaxRows;
            MinFrames = VariableLength ? SmallestWindow() : MaxFrames;
            _encoded = new float[MaxRows * Width];
        }
        catch
        {
            _encoder.Dispose();
            throw;
        }
    }

    /// <summary>The chunk sizes (rows, ascending) of the chunk-limited attention the model was trained with (one unless it has several lookaheads).</summary>
    public IReadOnlyList<int> ChunkChoices { get; }

    /// <summary>
    /// Rows per attention chunk of the model's own chunk limits (encoders with an <see cref="InputRole.RowSpans"/> input whose model is chunk-limited): the
    /// largest of <see cref="ChunkChoices"/> unless set, i.e. the longest lookahead, the offline setting of transcribe.cpp. Nemotron 3.5 ASR misses the last
    /// word or period of recordings that end right after the speech at its 0.32 s streaming chunks, at 1.12 s it keeps them (#2252).
    /// </summary>
    public int ChunkRows { get; set; }

    /// <summary>The chunk sizes (rows, ascending) of a chunk-limited encoder component: its <c>chunkChoices</c>, or its <c>chunkRows</c> alone.</summary>
    /// <param name="component">The encoder component.</param>
    public static int[] ChunkChoicesOf(ModelComponent component)
    {
        int own = Math.Max(component.ConfigValue("chunkRows", 1), 1);
        var choices = new SortedSet<int> { own };
        if (component.Config.TryGetValue("chunkChoices", out var value) && value.ValueKind == System.Text.Json.JsonValueKind.Array)
        {
            foreach (var choice in value.EnumerateArray())
            {
                if (choice.GetInt32() > 0)
                {
                    choices.Add(choice.GetInt32());
                }
            }
        }

        return [.. choices];
    }

    /// <summary>The size of the language prompt one-hot of the encoder (0 when it has no prompt).</summary>
    public int PromptCount { get; }

    /// <summary>The prompt slots of the next windows: one, or the slots of a language mixture, which share the prompt vector equally.</summary>
    public IReadOnlyList<int> PromptSlots => _promptMixture;

    /// <summary>
    /// Selects the language prompt for a request (<see cref="SpeechLanguagePrompt.Slots"/>): the language's entry of the model's prompt dictionary
    /// (a locale such as "de-DE" or a bare code, matched by <see cref="SpeechLanguages.TryMatch"/>), the default (automatic detection) without one.
    /// Models whose prompt is a mixture (GigaAM-Multilingual-v2) also take tags whose parts, separated by '-', '+' or ',', are all in the
    /// dictionary ("ru-en"): each part gets an equal share.
    /// </summary>
    /// <param name="language">The requested language, or <see langword="null"/>.</param>
    /// <exception cref="ArgumentException">The model has no prompt for the language.</exception>
    public void SelectLanguage(string? language)
    {
        if (_prompt is null)
        {
            return;
        }

        _promptMixture = _languagePrompt.Slots(language);
    }

    /// <summary>The language prompt input of the selected language (<see cref="SelectLanguage"/>; the array is reused), or <see langword="null"/> without a prompt.</summary>
    public float[]? PromptVector()
    {
        if (_prompt is null)
        {
            return null;
        }

        _promptValues ??= new float[PromptCount];
        Array.Clear(_promptValues);
        foreach (int slot in _promptMixture)
        {
            _promptValues[slot] += 1f / _promptMixture.Length;
        }

        return _promptValues;
    }

    /// <summary>Feature channels per frame.</summary>
    public int Channels { get; }

    /// <summary>Frames of a full window (the most frames of a variable-length encoder).</summary>
    public int MaxFrames { get; }

    /// <summary>The fewest frames that make at least one row (shorter windows must be padded).</summary>
    public int MinFrames { get; }

    /// <summary>True when the encoder takes windows of any length from <see cref="MinFrames"/> to <see cref="MaxFrames"/>.</summary>
    public bool VariableLength { get; }

    /// <summary>Output rows of a full window.</summary>
    public int MaxRows { get; }

    /// <summary>Output rows of the last window.</summary>
    public int Rows { get; private set; }

    /// <summary>Values per output row.</summary>
    public int Width { get; }

    /// <summary>The output rows of the last window, row-major [<see cref="Rows"/>, <see cref="Width"/>].</summary>
    public ReadOnlySpan<float> Output => _encoded.AsSpan(0, Rows * Width);

    /// <summary>The compiled encoder graph (diagnostics: <see cref="SpeechStageTiming"/>).</summary>
    internal CompiledModel Compiled => _encoder;

    /// <summary>Encodes one window.</summary>
    /// <param name="window">Channel-major features [<see cref="Channels"/>, frames].</param>
    /// <param name="frames">The window's frames: <see cref="MaxFrames"/> for fixed-window encoders, <see cref="MinFrames"/> to <see cref="MaxFrames"/> otherwise.</param>
    /// <exception cref="ArgumentOutOfRangeException">The frame count does not fit the encoder.</exception>
    public void Encode(ReadOnlySpan<float> window, int frames) => Encode(window, frames, default);

    /// <summary>Encodes one window with the given attention limits.</summary>
    /// <param name="window">Channel-major features [<see cref="Channels"/>, frames].</param>
    /// <param name="frames">The window's frames (see <see cref="Encode(ReadOnlySpan{float}, int)"/>).</param>
    /// <param name="spans">
    /// The first key and key count of every output row's attention ([rows, 2]) for a graph with an <see cref="InputRole.RowSpans"/> input, or empty for the
    /// model's own chunk limits.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">The frame count does not fit the encoder.</exception>
    public void Encode(ReadOnlySpan<float> window, int frames, ReadOnlySpan<int> spans)
    {
        if (frames > MaxFrames || frames < MinFrames || (!VariableLength && frames != MaxFrames))
        {
            throw new ArgumentOutOfRangeException(nameof(frames), frames, $"The speech encoder takes {MinFrames} to {MaxFrames} frames.");
        }

        _run.Symbols.Clear();
        _run.SkipOutputs.Clear();
        foreach (string name in _encoder.Graph.Outputs.Keys.Where(name => name != _output))
        {
            _run.SkipOutputs.Add(name);
        }

        if (VariableLength)
        {
            Rows = (int)RowsOf(frames);
            _run.Symbols[WellKnown.AudioFrameSymbol] = frames;
            _encoder.SetInput(_features, TimeMajor(window, frames));
            if (_positions is not null)
            {
                _encoder.SetInput<int>(_positions, Positions(frames));
            }

            if (_spans is not null)
            {
                _encoder.SetInput<int>(_spans, spans.IsEmpty ? ChunkSpans(Rows) : spans);
            }

            if (_prompt is not null)
            {
                _encoder.SetInput<float>(_prompt, PromptVector()!);
            }
        }
        else
        {
            _encoder.SetInput(_features, window);
        }

        _encoder.Run(_run);
        _encoder.GetOutput<float>(_output, _encoded.AsSpan(0, Rows * Width));
    }

    /// <inheritdoc/>
    public void Dispose() => _encoder.Dispose();

    /// <summary>The output rows of a window of <paramref name="frames"/> frames.</summary>
    /// <param name="frames">The window's frames.</param>
    public long RowsOf(int frames)
        => _rows.IsSymbolic ? _rows.Resolve(new Dictionary<string, long> { [WellKnown.AudioFrameSymbol] = frames }) : _rows.Fixed;

    // Binary search for the shortest window with one row (the row count grows with the frame count).
    private int SmallestWindow()
    {
        int low = 1;
        int high = MaxFrames;
        while (low < high)
        {
            int middle = low + ((high - low) / 2);
            if (RowsOf(middle) >= 1)
            {
                high = middle;
            }
            else
            {
                low = middle + 1;
            }
        }

        return low;
    }

    // Chunk-limited attention: a row sees its own chunk (the rows with the same index / chunk size, up to the chunk's last row) and the chunks of the left context.
    private int[] ChunkSpans(int rows)
    {
        var spans = new int[2 * rows];
        int size = ChunkRows;
        int leftChunks = _leftContext / size;
        for (int i = 0; i < rows; i++)
        {
            int chunk = i / size;
            int first = Math.Max(0, chunk - leftChunks) * size;
            int last = Math.Min(rows, (chunk + 1) * size);
            spans[2 * i] = first;
            spans[(2 * i) + 1] = last - first;
        }

        return spans;
    }

    // Row positions, or relative distances when the input has 2·rows − 1 entries.
    private ReadOnlySpan<int> Positions(int frames)
    {
        int count = (int)(_positionRows.IsSymbolic
            ? _positionRows.Resolve(new Dictionary<string, long> { [WellKnown.AudioFrameSymbol] = frames })
            : _positionRows.Fixed);
        if (_positionBuffer.Length < count)
        {
            _positionBuffer = new int[count];
        }

        bool relative = count == (2 * Rows) - 1;
        for (int i = 0; i < count; i++)
        {
            _positionBuffer[i] = relative ? Rows - 1 - i : i;
        }

        return _positionBuffer.AsSpan(0, count);
    }

    // The channel-major window [C, frames] as time-major [frames, C] (a copy only when there is more than one channel).
    private ReadOnlySpan<float> TimeMajor(ReadOnlySpan<float> window, int frames)
    {
        if (Channels == 1)
        {
            return window[..frames];
        }

        if (_timeMajor.Length < Channels * MaxFrames)
        {
            _timeMajor = new float[Channels * MaxFrames];
        }

        for (int c = 0; c < Channels; c++)
        {
            var row = window.Slice(c * frames, frames);
            for (int t = 0; t < frames; t++)
            {
                _timeMajor[(t * Channels) + c] = row[t];
            }
        }

        return _timeMajor.AsSpan(0, Channels * frames);
    }
}
