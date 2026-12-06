using System.Globalization;
using System.Text;
using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// The <see cref="IRobotActionPredictor"/> of pi0-FAST policies (<see cref="Pi0FastAdapter"/>), as LeRobot's <c>PI0FastPolicy.predict_action_chunk</c>
/// with its processors runs them (greedy, the configured temperature 0): each camera image is resized with padding to the tower's square and encoded
/// (<see cref="Pi0Graph.VisionGraph"/>); the state is normalized with the dataset's statistics and discretized into 256 bins over [−1, 1]; the prompt
/// <c>"Task: {instruction}, State: {bins};\n"</c> (the instruction stripped, underscores and newlines as spaces) is tokenized with the start token, cut
/// to the model's token limit, and the start token appended; the cameras' rows and the prompt are one bidirectional prefix (positions without the
/// padding and the empty cameras LeRobot masks out), then the language model decodes greedily until the end marker <c>|</c> or the decoding limit.
/// The generated tokens are cut at the first <c>|</c>, every <c>"Action: "</c> token sequence is removed, the rest is mapped to FAST tokens
/// (<c>text vocab − 1 − skip − t</c>) and decoded (<see cref="FastActionTokenizer"/>) into the chunk, which is un-normalized.
/// </summary>
internal sealed class Pi0FastActionPredictor : IRobotActionPredictor
{
    private readonly TaskModel _model;
    private readonly LlmModel _llm;
    private readonly ITokenizer _tokenizer;
    private readonly FastActionTokenizer _fast;
    private readonly string[] _cameras;
    private readonly int _imageSize;
    private readonly int _patch;
    private readonly int _imageRows;
    private readonly int _hidden;
    private readonly int _horizon;
    private readonly int _stateDim;
    private readonly int _actionDim;
    private readonly int _maxTokens;
    private readonly int _maxSteps;
    private readonly int _skipTokens;
    private readonly int _textVocab;
    private readonly int _bos;
    private readonly int _end;
    private readonly int[] _actionPrefix;
    private readonly Dictionary<string, (Pi0Normalizer State, Pi0Normalizer Action)> _statistics = new(StringComparer.Ordinal);
    private readonly SemaphoreSlim _gate = new(1, 1);
    private Sharplight.Runtime.CompiledModel? _vision;
    private InferenceSession? _session;
    private bool _disposed;

    /// <summary>Creates the predictor; nothing is compiled until the first request (or <see cref="PrepareAsync"/>).</summary>
    /// <param name="model">A loaded pi0-FAST model.</param>
    public Pi0FastActionPredictor(TaskModel model)
    {
        _model = model;
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _imageSize = extractor.Config[Pi0Adapter.ImageSizeKey].GetInt32();
        _patch = extractor.Config[Pi0Adapter.PatchSizeKey].GetInt32();
        _cameras = [.. extractor.Config[Pi0Adapter.CamerasKey].EnumerateArray().Select(c => c.GetString() ?? "")];
        _imageRows = model.Description.Component(ModelComponentRoles.VisionEncoder).Config[Pi0Adapter.ImageRowsKey].GetInt32();
        var decoder = model.Description.Component(ModelComponentRoles.Decoder);
        _horizon = decoder.Config[Pi0FastAdapter.HorizonKey].GetInt32();
        _stateDim = decoder.Config[Pi0FastAdapter.StateKey].GetInt32();
        _actionDim = decoder.Config[Pi0FastAdapter.ActionKey].GetInt32();
        _maxTokens = decoder.Config[Pi0FastAdapter.MaxTokensKey].GetInt32();
        _maxSteps = decoder.Config[Pi0FastAdapter.MaxDecodingStepsKey].GetInt32();
        if (decoder.Config.TryGetValue(Pi0FastAdapter.StatisticsKey, out var statistics) && statistics.ValueKind == JsonValueKind.Object)
        {
            foreach (var dataset in statistics.EnumerateObject())
            {
                _statistics[dataset.Name] = (Pi0Normalizer.Read(Feature(dataset.Value, "state")), Pi0Normalizer.Read(Feature(dataset.Value, "action")));
            }
        }

        var fast = decoder.Config[Pi0FastAdapter.FastKey];
        _fast = new FastActionTokenizer([.. fast.GetProperty("vocabulary").EnumerateArray().Select(v => v.GetString() ?? "")],
            fast.GetProperty("scale").GetDouble(), fast.GetProperty("minToken").GetInt32());
        _skipTokens = fast.GetProperty("skipTokens").GetInt32();
        _textVocab = fast.GetProperty("textVocabSize").GetInt32();
        Datasets = [.. _statistics.Keys];
        _llm = new LlmModel(model, leaveOpen: true);
        _tokenizer = _llm.Tokenizer;
        _hidden = _llm.Definition.Graph(WellKnown.DecodeMultimodalGraph).TryInput(InputRole.Embeddings) is { } emb ? (int)emb.Shape[1].Fixed
            : throw new InvalidDataException("pi0_fast: the decoder takes no embedding rows.");
        _bos = _tokenizer.BosId ?? throw new InvalidDataException("pi0_fast: the tokenizer has no start token.");
        _end = _tokenizer.TokenId("|") ?? throw new InvalidDataException("pi0_fast: the tokenizer has no '|' token (the end of the actions).");
        _actionPrefix = _tokenizer.Encode("Action: ", addSpecial: false, parseSpecial: false);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> Datasets { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> Cameras => _cameras;

    /// <inheritdoc/>
    public int StateDimension => _stateDim;

    /// <inheritdoc/>
    public int Horizon => _horizon;

    /// <summary>Whether <paramref name="model"/> is a pi0-FAST policy this predictor runs.</summary>
    /// <param name="model">A loaded robot-action model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(ModelComponentRoles.Decoder, out var decoder) && decoder.Config.ContainsKey(Pi0FastAdapter.FastKey);

    /// <inheritdoc/>
    public int GetActionDimension(string? dataset = null)
    {
        Statistics(dataset);
        return _actionDim;
    }

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null)
        {
            return null;
        }

        return serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : serviceType.IsInstanceOfType(_llm) ? _llm : null;
    }

    /// <inheritdoc/>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await Task.Run(() => Compile(cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <inheritdoc/>
    public async Task<RobotActionResult> PredictAsync(RobotObservation observation, RobotActionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(observation);
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (observation.Images is null || observation.Images.Count != _cameras.Length)
        {
            throw new ArgumentException($"This model takes {_cameras.Length} camera images ({string.Join(", ", _cameras)}); {observation.Images?.Count ?? 0} given.", nameof(observation));
        }

        if (string.IsNullOrWhiteSpace(observation.Instruction))
        {
            throw new ArgumentException("The observation has no instruction.", nameof(observation));
        }

        if (observation.State.Length != _stateDim)
        {
            throw new ArgumentException($"This model takes a state of {_stateDim} values ({observation.State.Length} given).", nameof(observation));
        }

        var (dataset, normalizers) = Statistics(options?.Dataset);
        var state = observation.State.ToArray();
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await Task.Run(() => Predict(observation, state, dataset, normalizers, cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>The FAST action tokenizer.</summary>
    internal FastActionTokenizer Fast => _fast;

    /// <summary>The preprocessed planes of a camera image ([3, side, side] in [−1, 1]).</summary>
    /// <param name="image">The camera image.</param>
    internal float[] Pixels(RgbImage image) => Pi0ImagePreprocessing.Planes(image, _imageSize);

    /// <summary>The language-model rows of preprocessed planes [image rows, width] (compiles the vision graph on first use).</summary>
    /// <param name="planes">The planes [3, side, side].</param>
    /// <param name="cancellationToken">Cancels the lazy compilation.</param>
    internal float[] EncodePlanes(float[] planes, CancellationToken cancellationToken = default)
    {
        var vision = _vision ??= _model.CompileComponent(ModelComponentRoles.VisionEncoder, Pi0Graph.VisionGraph, cancellationToken: cancellationToken);
        using var processed = new ProcessedImage(planes, _imageSize, _imageSize, _imageSize, _imageSize, 1, 1, 0, 0);
        using var patches = processed.Patchify(_patch, _model.BufferPool);
        vision.SetInput<float>(vision.Graph.Inputs.First(v => v.Input!.Name == Pi0Graph.PatchesInput), (ReadOnlySpan<float>)patches.Span);
        vision.Run(new Sharplight.Runtime.RunParameters());
        var rows = new float[_imageRows * _hidden];
        vision.GetOutput<float>(Pi0Graph.EmbeddingsOutput, rows);
        return rows;
    }

    /// <summary>
    /// The prompt text of <c>Pi0FastPrepareStateAndLanguageTokenizerProcessorStep</c>: <c>"Task: {instruction}, State: {bins};\n"</c> with the instruction
    /// stripped and its underscores and newlines replaced by spaces, and each normalized state value as its bin, <c>digitize(x, linspace(−1, 1, 257)[:−1]) − 1</c>
    /// (−1 below −1, 255 from 1 − 1/128 up).
    /// </summary>
    /// <param name="instruction">The instruction.</param>
    /// <param name="normalizedState">The normalized state.</param>
    internal static string PromptText(string instruction, ReadOnlySpan<float> normalizedState)
    {
        var text = new StringBuilder("Task: ");
        text.Append(instruction.Trim(PythonWhitespace).Replace('_', ' ').Replace('\n', ' '));
        text.Append(", State: ");
        for (int i = 0; i < normalizedState.Length; i++)
        {
            if (i > 0)
            {
                text.Append(' ');
            }

            text.Append(Bin(normalizedState[i]).ToString(CultureInfo.InvariantCulture));
        }

        return text.Append(";\n").ToString();
    }

    /// <summary>The prompt's tokens: the start token and the prompt text, cut to the model's limit (the start token LeRobot appends after it is not included).</summary>
    /// <param name="instruction">The instruction.</param>
    /// <param name="normalizedState">The normalized state.</param>
    internal int[] PromptTokens(string instruction, ReadOnlySpan<float> normalizedState)
    {
        var tokens = _tokenizer.Encode(PromptText(instruction, normalizedState), addSpecial: true, parseSpecial: false);
        return tokens.Length > _maxTokens ? tokens[.._maxTokens] : tokens;
    }

    /// <summary>
    /// The normalized chunk of a generated token sequence as <c>PI0FastPolicy.detokenize_actions</c> decodes it: cut at the first <c>|</c>, every
    /// <c>"Action: "</c> token sequence removed, the text tokens mapped to FAST tokens and decoded, row-major [horizon, action dim].
    /// </summary>
    /// <param name="generated">The generated text tokens.</param>
    internal float[] Detokenize(ReadOnlySpan<int> generated)
    {
        var tokens = new List<int>(generated.Length);
        foreach (int t in generated)
        {
            if (t == _end)
            {
                break;
            }

            tokens.Add(t);
        }

        int i = 0;
        while (_actionPrefix.Length > 0 && i <= tokens.Count - _actionPrefix.Length)
        {
            if (tokens.Skip(i).Take(_actionPrefix.Length).SequenceEqual(_actionPrefix))
            {
                tokens.RemoveRange(i, _actionPrefix.Length);
            }
            else
            {
                i++;
            }
        }

        var fast = tokens.Select(t => _textVocab - 1 - _skipTokens - t).ToArray();
        return _fast.Decode(fast, _horizon, _actionDim);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _session?.Dispose();
        _vision?.Dispose();
        _llm.Dispose();
        _gate.Dispose();
    }

    private void Compile(CancellationToken cancellationToken)
    {
        _vision ??= _model.CompileComponent(ModelComponentRoles.VisionEncoder, Pi0Graph.VisionGraph, cancellationToken: cancellationToken);
        // The image + prompt prefix is one bidirectional block, so its rows must be in one pass.
        int prefix = (_cameras.Length * _imageRows) + _maxTokens + 1;
        _session ??= _llm.CreateSession(null, WellKnown.DecodeMultimodalGraph, maxTokens: Math.Max(_llm.BatchTokens, prefix));
    }

    private RobotActionResult Predict(RobotObservation observation, float[] state, string dataset, (Pi0Normalizer State, Pi0Normalizer Action) normalizers,
        CancellationToken cancellationToken)
    {
        Compile(cancellationToken);
        var images = new List<float[]>(_cameras.Length);
        for (int c = 0; c < _cameras.Length; c++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            images.Add(EncodePlanes(Pixels(observation.Images[c]), cancellationToken));
        }

        normalizers.State.Normalize(state);
        var tokens = PromptTokens(observation.Instruction, state);
        var session = _session!;
        session.Reset();
        var generated = new List<int>(_maxSteps);
        var logits = session.Process(Assemble(tokens, session.RopePosition), images);
        for (int step = 0; step < _maxSteps; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int next = ArgMax(logits);
            generated.Add(next);
            if (next == _end || step + 1 == _maxSteps)
            {
                break;
            }

            logits = session.Process([next]);
        }

        var normalized = Detokenize(generated.ToArray());
        var actions = (float[])normalized.Clone();
        for (int t = 0; t < _horizon; t++)
        {
            normalizers.Action.Denormalize(actions.AsSpan(t * _actionDim, _actionDim));
        }

        return new RobotActionResult
        {
            Dataset = dataset, Horizon = _horizon, Dimension = _actionDim, Actions = actions, NormalizedActions = normalized, Tokens = [.. generated],
        };
    }

    // The cameras' rows, then the prompt's tokens and the start token; every row takes the next position and sees the whole prefix.
    private MultimodalPrompt Assemble(int[] tokens, int startPosition)
    {
        int images = _cameras.Length * _imageRows;
        int length = images + tokens.Length + 1;
        var ids = new int[length];
        var imageIndex = new int[length];
        var imageRow = new int[length];
        var positions = new int[length];
        var lookahead = new int[length];
        for (int r = 0; r < length; r++)
        {
            bool image = r < images;
            ids[r] = image ? 0 : r - images < tokens.Length ? tokens[r - images] : _bos;
            imageIndex[r] = image ? r / _imageRows : -1;
            imageRow[r] = image ? r % _imageRows : 0;
            positions[r] = startPosition + r;
            lookahead[r] = length - 1 - r;
        }

        return new MultimodalPrompt
        {
            Tokens = ids,
            ImageIndex = imageIndex,
            ImageRow = imageRow,
            Positions = positions,
            PositionAxes = 1,
            NextPosition = startPosition + length,
            Lookahead = lookahead,
        };
    }

    // np.digitize(x, np.linspace(-1, 1, 257)[:-1]) - 1: the number of edges -1 + i / 128 (i < 256, exact in float64) at or below x, minus one.
    private static int Bin(float x)
    {
        double v = x;
        if (double.IsNaN(v))
        {
            return 255;
        }

        int count = 0;
        for (int i = 0; i < 256; i++)
        {
            if (-1.0 + (i / 128.0) <= v)
            {
                count++;
            }
        }

        return count - 1;
    }

    // Python's str.strip() whitespace (ASCII).
    private static readonly char[] PythonWhitespace = [' ', '\t', '\n', '\r', '\v', '\f'];

    private static int ArgMax(ReadOnlySpan<float> logits)
    {
        int best = -1;
        float max = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (float.IsFinite(logits[i]) && (best < 0 || logits[i] > max))
            {
                best = i;
                max = logits[i];
            }
        }

        return best >= 0 ? best : throw new InvalidLogitsException();
    }

    private (string Dataset, (Pi0Normalizer State, Pi0Normalizer Action) Normalizers) Statistics(string? dataset)
    {
        if (dataset is null)
        {
            return _statistics.Count switch
            {
                0 => ("", (Pi0Normalizer.Identity, Pi0Normalizer.Identity)),
                1 => (_statistics.Keys.First(), _statistics.Values.First()),
                _ => throw new ArgumentException($"This model carries the statistics of {_statistics.Count} datasets; name one in RobotActionOptions.Dataset ({string.Join(", ", _statistics.Keys)}).", nameof(dataset)),
            };
        }

        return _statistics.TryGetValue(dataset, out var normalizers) ? (dataset, normalizers)
            : throw new ArgumentException($"Unknown dataset '{dataset}' (known: {string.Join(", ", _statistics.Keys)}).", nameof(dataset));
    }

    private static JsonElement? Feature(JsonElement dataset, string name) => dataset.TryGetProperty(name, out var f) ? f : null;
}
