using System.Text.Json;
using Sharplight.Graph;
using Sharplight.Imaging;
using Sharplight.Models;
using Sharplight.Robotics;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// The <see cref="IRobotActionPredictor"/> of pi0 policies (<see cref="Pi0Adapter"/>), as LeRobot's <c>PI0Policy.predict_action_chunk</c> with its
/// processors runs them: each camera image is resized with padding to the tower's square and encoded (<see cref="Pi0Graph.VisionGraph"/>); the
/// instruction gets a trailing newline and the tokenizer's start token and is cut to the model's token limit; the state is normalized with the
/// dataset's statistics and zero-padded; <see cref="Pi0Graph.SampleGraph"/> integrates the flow from the noise (seeded, or
/// <see cref="RobotActionOptions.InitialNoise"/>) in one run; the chunk is cropped to the robot's action width and un-normalized.
/// </summary>
internal sealed class Pi0ActionPredictor : IRobotActionPredictor
{
    private readonly TaskModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly string[] _cameras;
    private readonly int _imageSize;
    private readonly int _patch;
    private readonly int _imageRows;
    private readonly int _textHidden;
    private readonly int _horizon;
    private readonly int _maxState;
    private readonly int _maxAction;
    private readonly int _stateDim;
    private readonly int _actionDim;
    private readonly int _maxTokens;
    private readonly Dictionary<string, (Pi0Normalizer State, Pi0Normalizer Action)> _statistics = new(StringComparer.Ordinal);
    private readonly SemaphoreSlim _gate = new(1, 1);
    private CompiledModel? _vision;
    private CompiledModel? _sample;
    private bool _disposed;

    /// <summary>Creates the predictor; nothing is compiled until the first request (or <see cref="PrepareAsync"/>).</summary>
    /// <param name="model">A loaded pi0 model.</param>
    public Pi0ActionPredictor(TaskModel model)
    {
        _model = model;
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _imageSize = extractor.Config[Pi0Adapter.ImageSizeKey].GetInt32();
        _patch = extractor.Config[Pi0Adapter.PatchSizeKey].GetInt32();
        _cameras = [.. extractor.Config[Pi0Adapter.CamerasKey].EnumerateArray().Select(c => c.GetString() ?? "")];
        _imageRows = model.Description.Component(ModelComponentRoles.VisionEncoder).Config[Pi0Adapter.ImageRowsKey].GetInt32();
        var decoder = model.Description.Component(ModelComponentRoles.Decoder);
        _horizon = decoder.Config[Pi0Adapter.HorizonKey].GetInt32();
        _maxState = decoder.Config[Pi0Adapter.MaxStateKey].GetInt32();
        _maxAction = decoder.Config[Pi0Adapter.MaxActionKey].GetInt32();
        _stateDim = decoder.Config[Pi0Adapter.StateKey].GetInt32();
        _actionDim = decoder.Config[Pi0Adapter.ActionKey].GetInt32();
        _maxTokens = decoder.Config[Pi0Adapter.MaxTokensKey].GetInt32();
        if (decoder.Config.TryGetValue(Pi0Adapter.StatisticsKey, out var statistics) && statistics.ValueKind == JsonValueKind.Object)
        {
            foreach (var dataset in statistics.EnumerateObject())
            {
                _statistics[dataset.Name] = (Pi0Normalizer.Read(Feature(dataset.Value, "state")), Pi0Normalizer.Read(Feature(dataset.Value, "action")));
            }
        }

        _textHidden = (int)model.Definition.Weights[Pi0Adapter.TextPrefix + "token_embd.weight"].Shape[1].Fixed;
        Datasets = [.. _statistics.Keys];
        _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> Datasets { get; }

    /// <inheritdoc/>
    public int ImageCount => _cameras.Length;

    /// <inheritdoc/>
    public int Horizon => _horizon;

    /// <summary>The camera names in the order <see cref="RobotObservation.Images"/> takes them.</summary>
    public IReadOnlyList<string> Cameras => _cameras;

    /// <summary>The robot's state width (<see cref="RobotObservation.State"/>).</summary>
    public int StateDimension => _stateDim;

    /// <summary>Whether <paramref name="model"/> is a pi0 policy this predictor runs.</summary>
    /// <param name="model">A loaded robot-action model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(ModelComponentRoles.Decoder, out var decoder) && decoder.Graphs.Contains(Pi0Graph.SampleGraph);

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

        int noiseLength = _horizon * _maxAction;
        if (options is { InitialNoise.Length: > 0 } && options.InitialNoise.Length != noiseLength)
        {
            throw new ArgumentException($"The initial noise must have {_horizon} x {_maxAction} values ({options.InitialNoise.Length} given).", nameof(options));
        }

        var (dataset, normalizers) = Statistics(options?.Dataset);
        var noise = options is { InitialNoise.Length: > 0 } ? options.InitialNoise.ToArray()
            : SpeechNoise.Gaussian(noiseLength, options?.Seed is { } seed ? Seeds.ToInt32(seed) : Random.Shared.Next());
        var state = observation.State.ToArray();
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await Task.Run(() => Predict(observation, state, noise, dataset, normalizers, cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
        }
    }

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
        vision.Run(new RunParameters());
        var rows = new float[_imageRows * _textHidden];
        vision.GetOutput<float>(Pi0Graph.EmbeddingsOutput, rows);
        return rows;
    }

    /// <summary>The prompt's tokens: the start token, the instruction with a trailing newline, cut to the model's limit.</summary>
    /// <param name="instruction">The instruction.</param>
    internal int[] PromptTokens(string instruction)
    {
        string text = instruction.EndsWith('\n') ? instruction : instruction + "\n";
        var tokens = _tokenizer.Encode(text, addSpecial: true, parseSpecial: false);
        return tokens.Length > _maxTokens ? tokens[.._maxTokens] : tokens;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _sample?.Dispose();
        _vision?.Dispose();
        _gate.Dispose();
    }

    private void Compile(CancellationToken cancellationToken)
    {
        _vision ??= _model.CompileComponent(ModelComponentRoles.VisionEncoder, Pi0Graph.VisionGraph, cancellationToken: cancellationToken);
        _sample ??= _model.CompileComponent(ModelComponentRoles.Decoder, Pi0Graph.SampleGraph, cancellationToken: cancellationToken);
    }

    private RobotActionResult Predict(RobotObservation observation, float[] state, float[] noise, string dataset,
        (Pi0Normalizer State, Pi0Normalizer Action) normalizers, CancellationToken cancellationToken)
    {
        Compile(cancellationToken);
        int images = _cameras.Length * _imageRows;
        var imageRows = new float[images * _textHidden];
        for (int c = 0; c < _cameras.Length; c++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            EncodePlanes(Pixels(observation.Images[c]), cancellationToken).CopyTo(imageRows, c * _imageRows * _textHidden);
        }

        var tokens = PromptTokens(observation.Instruction);
        normalizers.State.Normalize(state);
        var paddedState = new float[_maxState];
        state.AsSpan(0, Math.Min(state.Length, _maxState)).CopyTo(paddedState);
        int prefix = images + tokens.Length;
        int suffix = _horizon + 1;
        var prefixPositions = Enumerable.Range(0, prefix).ToArray();
        var suffixPositions = Enumerable.Range(prefix, suffix).ToArray();
        cancellationToken.ThrowIfCancellationRequested();
        var sample = _sample!;
        Value Input(string name) => sample.Graph.Inputs.First(v => v.Input!.Name == name);
        sample.SetInput<float>(Input(Pi0Graph.ImageRowsInput), imageRows);
        sample.SetInput<int>(Input(Pi0Graph.TokensInput), tokens);
        sample.SetInput<int>(Input(Pi0Graph.PrefixPositionsInput), prefixPositions);
        sample.SetInput<int>(Input(Pi0Graph.SuffixPositionsInput), suffixPositions);
        sample.SetInput<float>(Input(Pi0Graph.StateInput), paddedState);
        sample.SetInput<float>(Input(Pi0Graph.NoiseInput), noise);
        var run = new RunParameters();
        run.Symbols[Pi0Graph.ImageRowsSymbol] = images;
        run.Symbols[WellKnown.TokenSymbol] = tokens.Length;
        sample.Run(run);
        var chunk = new float[_horizon * _maxAction];
        sample.GetOutput<float>(Pi0Graph.ActionsOutput, chunk);

        var normalized = new float[_horizon * _actionDim];
        var actions = new float[_horizon * _actionDim];
        for (int t = 0; t < _horizon; t++)
        {
            chunk.AsSpan(t * _maxAction, _actionDim).CopyTo(normalized.AsSpan(t * _actionDim, _actionDim));
            chunk.AsSpan(t * _maxAction, _actionDim).CopyTo(actions.AsSpan(t * _actionDim, _actionDim));
            normalizers.Action.Denormalize(actions.AsSpan(t * _actionDim, _actionDim));
        }

        return new RobotActionResult { Dataset = dataset, Horizon = _horizon, Dimension = _actionDim, Actions = actions, NormalizedActions = normalized };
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
