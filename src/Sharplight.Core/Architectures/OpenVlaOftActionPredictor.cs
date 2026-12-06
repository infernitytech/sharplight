using System.Text.Json;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// The <see cref="IRobotActionPredictor"/> of OpenVLA-OFT policies (<see cref="OpenVlaAdapter"/> with an L1-regression head), as openvla-oft's
/// <c>get_vla_action</c> runs them: every camera image is center-cropped (<see cref="OpenVlaOftImagePreprocessing"/>), preprocessed per tower and
/// encoded (<see cref="PrismaticImageEncoder"/>); the robot state is normalized with the dataset's range (<c>2 (s − low) / (high − low + 1e-8) − 1</c>
/// where the mask is set, clipped to [−1, 1]); FiLM towers (#1912) take the prompt's mean token embedding (<see cref="FilmTokens"/>);
/// <see cref="OpenVlaOftGraph"/> predicts the whole action chunk in one pass, which is mapped back with
/// <c>(x + 1) / 2 · (high − low + 1e-8) + low</c> where the dataset's action mask is set.
/// </summary>
internal sealed class OpenVlaOftActionPredictor : IRobotActionPredictor
{
    private readonly TaskModel _model;
    private readonly PrismaticImageEncoder _encoder;
    private readonly ITokenizer _tokenizer;
    private readonly int _imageCount;
    private readonly float _cropScale;
    private readonly int _horizon;
    private readonly int _actionDim;
    private readonly int _stateDim;
    private readonly int _startToken;
    private readonly int _stopToken;
    private readonly string _template;
    private readonly int _suffix;
    private readonly Dictionary<string, (ActionStatistics Action, ActionStatistics? State)> _statistics = new(StringComparer.Ordinal);
    private readonly SemaphoreSlim _gate = new(1, 1);
    private CompiledModel? _actions;
    private bool _disposed;

    /// <summary>Creates the predictor; nothing is compiled until the first request (or <see cref="PrepareAsync"/>).</summary>
    /// <param name="model">A loaded OpenVLA-OFT model.</param>
    public OpenVlaOftActionPredictor(TaskModel model)
    {
        _model = model;
        _encoder = new PrismaticImageEncoder(model);
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _imageCount = extractor.Config.TryGetValue(OpenVlaAdapter.ImageCountKey, out var count) ? count.GetInt32() : 1;
        Cameras = [.. Enumerable.Range(0, _imageCount).Select(i => CameraName(i, _imageCount))];
        _cropScale = extractor.Config.TryGetValue(OpenVlaAdapter.CropScaleKey, out var crop) ? crop.GetSingle() : 0f;
        var decoder = model.Description.Component(ModelComponentRoles.Decoder);
        _horizon = decoder.Config[OpenVlaAdapter.HorizonKey].GetInt32();
        _actionDim = decoder.Config[OpenVlaAdapter.ActionDimKey].GetInt32();
        _stateDim = decoder.Config[OpenVlaAdapter.StateDimKey].GetInt32();
        var sequence = decoder.Config[OpenVlaAdapter.SequenceTokensKey];
        _startToken = sequence[0].GetInt32();
        _stopToken = sequence[1].GetInt32();
        _template = decoder.Config[OpenVlaAdapter.PromptTemplateKey].GetString() ?? "{instruction}";
        _suffix = decoder.Config.TryGetValue(OpenVlaAdapter.PromptSuffixKey, out var suffix) ? suffix.GetInt32() : -1;
        if (decoder.Config.TryGetValue(OpenVlaAdapter.ActionStatisticsKey, out var statistics) && statistics.ValueKind == JsonValueKind.Object)
        {
            foreach (var dataset in statistics.EnumerateObject())
            {
                var state = dataset.Value.TryGetProperty("proprio", out var proprio) ? ActionStatistics.Read(proprio) : null;
                _statistics[dataset.Name] = (ActionStatistics.Read(dataset.Value), state);
            }
        }

        Datasets = [.. _statistics.Keys];
        _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> Datasets { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> Cameras { get; }

    /// <inheritdoc/>
    public int Horizon => _horizon;

    /// <inheritdoc/>
    public int StateDimension => _stateDim;

    /// <summary>Whether <paramref name="model"/> is an OpenVLA-OFT policy this predictor runs.</summary>
    /// <param name="model">A loaded robot-action model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(ModelComponentRoles.Decoder, out var decoder) && decoder.Graphs.Contains(OpenVlaOftGraph.GraphName);

    /// <summary>
    /// The name of camera <paramref name="index"/> of <paramref name="count"/>: openvla-oft's LIBERO / Bridge order puts the third-person view first,
    /// then the wrist view; ALOHA's three cameras are the high camera, then the left and right wrists (<c>get_aloha_image</c>, <c>get_left_wrist_img</c>,
    /// <c>get_right_wrist_img</c>).
    /// </summary>
    private static string CameraName(int index, int count)
        => (index, count) switch
        {
            (0, 3) => "high",
            (1, 3) => "left wrist",
            (2, 3) => "right wrist",
            (0, _) => "third-person",
            (1, _) => "wrist",
            _ => string.Create(System.Globalization.CultureInfo.InvariantCulture, $"wrist {index}"),
        };

    /// <inheritdoc/>
    public int GetActionDimension(string? dataset = null)
    {
        Statistics(ref dataset);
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

        return serviceType.IsInstanceOfType(this) ? this : serviceType.IsInstanceOfType(_model) ? _model : null;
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
        if (observation.Images is null || observation.Images.Count != _imageCount)
        {
            throw new ArgumentException($"This model takes {_imageCount} camera images ({string.Join(", ", Cameras)}); {observation.Images?.Count ?? 0} given.", nameof(observation));
        }

        if (string.IsNullOrWhiteSpace(observation.Instruction))
        {
            throw new ArgumentException("The observation has no instruction.", nameof(observation));
        }

        if (observation.State.Length != _stateDim)
        {
            throw new ArgumentException($"This model takes a state of {_stateDim} values ({observation.State.Length} given).", nameof(observation));
        }

        string? dataset = options?.Dataset;
        var statistics = Statistics(ref dataset);
        var state = observation.State.ToArray();
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await Task.Run(() => Predict(observation, state, dataset!, statistics, cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>The camera image as the towers' preprocessing sees it: center-cropped when the model asks for it.</summary>
    /// <param name="image">The camera image.</param>
    internal RgbImage Crop(RgbImage image) => _cropScale > 0 ? OpenVlaOftImagePreprocessing.CenterCrop(image, _cropScale, _encoder.ImageSize) : image;

    /// <summary>The vision encoder (planes and image rows per camera).</summary>
    internal PrismaticImageEncoder Encoder => _encoder;

    /// <summary>The prompt's tokens for an instruction: the start token, the template's text and the suffix token.</summary>
    /// <param name="instruction">The instruction.</param>
    internal int[] PromptTokens(string instruction) => OpenVlaPrompt.Tokens(_tokenizer, _template, _suffix, instruction);

    /// <summary>
    /// The tokens whose mean embedding conditions FiLM towers: openvla-oft averages the embeddings of every row that is not an action placeholder —
    /// the prompt (<see cref="PromptTokens"/>) and the stop token.
    /// </summary>
    /// <param name="tokens">The prompt's tokens.</param>
    internal int[] FilmTokens(int[] tokens) => [.. tokens, _stopToken];

    /// <summary>The normalized state openvla-oft feeds the proprio projector.</summary>
    /// <param name="state">The robot state.</param>
    /// <param name="dataset">The dataset whose statistics apply (null: the only one).</param>
    internal float[] NormalizeState(ReadOnlySpan<float> state, string? dataset)
    {
        var range = Statistics(ref dataset).State ?? throw new InvalidDataException($"The statistics of '{dataset}' have no robot-state range.");
        var result = new float[state.Length];
        for (int i = 0; i < state.Length; i++)
        {
            double v = state[i];
            if (range.Mask[i])
            {
                v = Math.Clamp((2 * (v - range.Low[i]) / (range.High[i] - range.Low[i] + 1e-8)) - 1, -1.0, 1.0);
            }

            result[i] = (float)Math.Clamp(v, -1.0, 1.0);
        }

        return result;
    }

    /// <summary>
    /// Runs the action graph on given image rows (all cameras, [cameras · image rows, hidden]), prompt and normalized state: the normalized actions
    /// [horizon · action dim] and the rows the action head read [horizon · action dim, hidden].
    /// </summary>
    /// <param name="imageRows">The cameras' image rows.</param>
    /// <param name="tokens">The prompt's tokens (<see cref="PromptTokens"/>).</param>
    /// <param name="state">The normalized state (empty without a proprio projector).</param>
    /// <param name="cancellationToken">Cancels the lazy compilation.</param>
    internal (float[] Actions, float[] Hidden) Run(float[] imageRows, int[] tokens, float[] state, CancellationToken cancellationToken = default)
    {
        Compile(cancellationToken);
        if (tokens.Length < 3 || tokens[0] != _startToken)
        {
            throw new ArgumentException($"The prompt must start with the start token {_startToken} and have a text.", nameof(tokens));
        }

        int images = imageRows.Length / _encoder.Hidden;
        int proprio = _stateDim > 0 ? 1 : 0;
        int actionRows = _horizon * _actionDim;
        int middle = tokens.Length - 2;

        // openvla-oft's positions: start 0, images 1 .. I, proprio, the prompt's other tokens, the placeholders, the stop token.
        int prompt = 1 + images + proprio;
        int last = prompt + tokens.Length - 2;
        var positions = new List<int>(actionRows + 3 + images + proprio + middle) { last };
        positions.AddRange(Enumerable.Range(last + 1, actionRows));
        positions.Add(last + 1 + actionRows);
        positions.Add(0);
        positions.AddRange(Enumerable.Range(1, images + proprio));
        positions.AddRange(Enumerable.Range(prompt, middle));

        var graph = _actions!;
        Value Input(string name) => graph.Graph.Inputs.First(v => v.Input!.Name == name);
        graph.SetInput<float>(Input(OpenVlaOftGraph.ImageRowsInput), imageRows);
        graph.SetInput<int>(Input(OpenVlaOftGraph.TokensInput), tokens.AsSpan(1, middle));
        graph.SetInput<int>(Input(OpenVlaOftGraph.AnchorTokensInput), [tokens[^1], _stopToken, _startToken]);
        graph.SetInput<int>(Input(OpenVlaOftGraph.PositionsInput), positions.ToArray());
        if (proprio > 0)
        {
            graph.SetInput<float>(Input(OpenVlaOftGraph.ProprioInput), state);
        }

        var run = new RunParameters();
        run.Symbols[OpenVlaOftGraph.ImageRowsSymbol] = images;
        run.Symbols[WellKnown.TokenSymbol] = middle;
        graph.Run(run);
        var actions = new float[actionRows];
        graph.GetOutput<float>(OpenVlaOftGraph.ActionsOutput, actions);
        var hidden = new float[actionRows * _encoder.Hidden];
        graph.GetOutput<float>(OpenVlaOftGraph.HiddenOutput, hidden);
        return (actions, hidden);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _actions?.Dispose();
        _encoder.Dispose();
        _gate.Dispose();
    }

    private void Compile(CancellationToken cancellationToken)
    {
        _encoder.Compile(cancellationToken);
        _actions ??= _model.CompileComponent(ModelComponentRoles.Decoder, OpenVlaOftGraph.GraphName, cancellationToken: cancellationToken);
    }

    private RobotActionResult Predict(RobotObservation observation, float[] state, string dataset, (ActionStatistics Action, ActionStatistics? State) statistics,
        CancellationToken cancellationToken)
    {
        Compile(cancellationToken);
        var tokens = PromptTokens(observation.Instruction);
        var filmTokens = _encoder.Film ? FilmTokens(tokens) : null;
        int rows = _encoder.ImageRows * _encoder.Hidden;
        var imageRows = new float[_imageCount * rows];
        for (int c = 0; c < _imageCount; c++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var image = observation.Images[c];
            var cropped = Crop(image);
            try
            {
                _encoder.Encode(cropped, filmTokens, cancellationToken).CopyTo(imageRows, c * rows);
            }
            finally
            {
                if (!ReferenceEquals(cropped, image))
                {
                    cropped.Dispose();
                }
            }
        }

        var normalizedState = _stateDim > 0 ? NormalizeState(state, dataset) : [];
        var (normalized, _) = Run(imageRows, tokens, normalizedState, cancellationToken);
        var action = statistics.Action;
        var actions = new float[normalized.Length];
        for (int i = 0; i < normalized.Length; i++)
        {
            int d = i % _actionDim;
            double x = normalized[i];
            actions[i] = action.Mask[d] ? (float)((0.5 * (x + 1) * (action.High[d] - action.Low[d] + 1e-8)) + action.Low[d]) : (float)x;
        }

        return new RobotActionResult { Dataset = dataset, Horizon = _horizon, Dimension = _actionDim, Actions = actions, NormalizedActions = normalized };
    }

    private (ActionStatistics Action, ActionStatistics? State) Statistics(ref string? dataset)
    {
        if (dataset is null)
        {
            if (_statistics.Count != 1)
            {
                throw new ArgumentException($"This model carries the statistics of {_statistics.Count} datasets; name one in RobotActionOptions.Dataset ({string.Join(", ", _statistics.Keys)}).", nameof(dataset));
            }

            dataset = _statistics.Keys.First();
        }

        return _statistics.TryGetValue(dataset, out var statistics) ? statistics
            : throw new ArgumentException($"Unknown dataset '{dataset}' (known: {string.Join(", ", _statistics.Keys)}).", nameof(dataset));
    }
}
