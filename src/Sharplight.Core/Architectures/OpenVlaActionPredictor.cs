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
/// The <see cref="IRobotActionPredictor"/> of OpenVLA-style models (<see cref="OpenVlaAdapter"/>), as <c>OpenVLAForActionPrediction.predict_action</c>
/// runs them: the image goes through each tower's preprocessing and the vision graph (one language-model row per patch); the prompt (the template
/// with the instruction, the start token, the suffix token appended) is decoded with the image rows right after the start token; greedy decoding
/// emits one token per action value; token t is bin <c>clamp(vocab - t - 1, 0, bins - 2)</c>, whose center over [-1, 1] is mapped to the dataset's
/// range <c>low + (x + 1) / 2 · (high - low)</c> where the dataset's mask is set (the gripper keeps the normalized value).
/// <para>
/// MiniVLA (Prismatic VLA runs on Qwen2.5, #1911): the prompt names Qwen's special tokens and takes the lower-cased instruction; models with an image
/// sequence take several images whose rows follow each other; with a VQ action tokenizer (<see cref="OpenVlaAdapter.ActionVqKey"/>) one token per
/// residual-VQ group is generated and <see cref="ResidualVqActionDecoder"/> turns the codes into a chunk of <see cref="Horizon"/> actions (openvla-mini's
/// predict_action returns the chunk's first action).
/// </para>
/// </summary>
internal sealed class OpenVlaActionPredictor : IRobotActionPredictor
{
    private readonly TaskModel _model;
    private readonly LlmModel _llm;
    private readonly ITokenizer _tokenizer;
    private readonly PrismaticImageEncoder _encoder;
    private readonly int _imageRows;
    private readonly int _bins;
    private readonly int _vocab;
    private readonly string _template;
    private readonly int _suffix;
    private readonly int _positionAxes;
    private readonly bool _parseSpecial;
    private readonly bool _lowercase;
    private readonly ResidualVqActionDecoder? _vq;
    private readonly Dictionary<string, ActionStatistics> _statistics = new(StringComparer.Ordinal);
    private readonly SemaphoreSlim _gate = new(1, 1);
    private InferenceSession? _session;
    private bool _disposed;

    /// <summary>Creates the predictor; nothing is compiled until the first request (or <see cref="PrepareAsync"/>).</summary>
    /// <param name="model">A loaded OpenVLA model.</param>
    public OpenVlaActionPredictor(TaskModel model)
    {
        _model = model;
        _encoder = new PrismaticImageEncoder(model);
        _imageRows = _encoder.ImageRows;
        var decoder = model.Description.Component(ModelComponentRoles.Decoder);
        _bins = decoder.Config[OpenVlaAdapter.ActionBinsKey].GetInt32();
        _vocab = decoder.Config[OpenVlaAdapter.ActionVocabKey].GetInt32();
        _template = decoder.Config[OpenVlaAdapter.PromptTemplateKey].GetString() ?? "{instruction}";
        _suffix = decoder.Config.TryGetValue(OpenVlaAdapter.PromptSuffixKey, out var suffix) ? suffix.GetInt32() : -1;
        if (decoder.Config.TryGetValue(OpenVlaAdapter.ActionStatisticsKey, out var statistics) && statistics.ValueKind == JsonValueKind.Object)
        {
            foreach (var dataset in statistics.EnumerateObject())
            {
                _statistics[dataset.Name] = ActionStatistics.Read(dataset.Value);
            }
        }

        Datasets = [.. _statistics.Keys];
        _parseSpecial = decoder.Config.TryGetValue(OpenVlaAdapter.PromptSpecialTokensKey, out var special) && special.ValueKind == JsonValueKind.True;
        _lowercase = decoder.Config.TryGetValue(OpenVlaAdapter.PromptLowercaseKey, out var lowercase) && lowercase.ValueKind == JsonValueKind.True;
        if (decoder.Config.TryGetValue(OpenVlaAdapter.ActionVqKey, out var vq) && vq.ValueKind == JsonValueKind.Object)
        {
            _vq = new ResidualVqActionDecoder(model.Definition, vq);
        }

        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        int images = extractor.Config.TryGetValue(OpenVlaAdapter.ImageCountKey, out var count) ? count.GetInt32() : 1;
        Cameras = extractor.Config.TryGetValue(OpenVlaAdapter.CamerasKey, out var cameras) && cameras.ValueKind == JsonValueKind.Array
            ? [.. cameras.EnumerateArray().Select(c => c.GetString() ?? "")]
            : images == 1 ? ["third-person"] : [.. Enumerable.Range(0, images).Select(i => $"image {i}")];
        _llm = new LlmModel(model, leaveOpen: true);
        _tokenizer = _llm.Tokenizer;
        _positionAxes = model.Definition.Property(WellKnown.PositionAxes, 1);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> Datasets { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> Cameras { get; }

    /// <inheritdoc/>
    public int StateDimension => 0;

    /// <inheritdoc/>
    public int Horizon => _vq?.Horizon ?? 1;

    /// <summary>Whether <paramref name="model"/> is an OpenVLA-style model this predictor runs.</summary>
    /// <param name="model">A loaded robot-action model.</param>
    public static bool Handles(TaskModel model)
        => model.Description.TryGetComponent(ModelComponentRoles.VisionEncoder, out var vision) && vision.Graphs.Contains(PrismaticVisionGraph.GraphName)
           && model.Description.TryGetComponent(ModelComponentRoles.Decoder, out var decoder) && decoder.Config.ContainsKey(OpenVlaAdapter.ActionBinsKey);

    /// <inheritdoc/>
    public int GetActionDimension(string? dataset = null) => Statistics(ref dataset).Low.Length;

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
        if (observation.Images is null || observation.Images.Count != Cameras.Count)
        {
            throw new ArgumentException($"This model takes {Cameras.Count} camera image(s) ({string.Join(", ", Cameras)}; {observation.Images?.Count ?? 0} given).", nameof(observation));
        }

        if (string.IsNullOrWhiteSpace(observation.Instruction))
        {
            throw new ArgumentException("The observation has no instruction.", nameof(observation));
        }

        string? dataset = options?.Dataset;
        var statistics = Statistics(ref dataset);
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await Task.Run(() => Predict(observation, dataset!, statistics, cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>The image's language-model rows [image rows, hidden] (compiles the vision graph on first use).</summary>
    /// <param name="image">The camera image.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation.</param>
    internal float[] EncodeImage(RgbImage image, CancellationToken cancellationToken = default) => _encoder.Encode(image, cancellationToken);

    /// <summary>The language-model rows of already preprocessed planes, one <see cref="ProcessedImage"/> per tower.</summary>
    /// <param name="processed">The towers' planes.</param>
    /// <param name="cancellationToken">Cancels the lazy compilation.</param>
    internal float[] EncodeProcessed(IReadOnlyList<ProcessedImage> processed, CancellationToken cancellationToken = default)
        => _encoder.EncodeProcessed(processed, null, cancellationToken);

    /// <summary>The preprocessed planes of tower <paramref name="tower"/> for an image ([3, height, width]).</summary>
    /// <param name="image">The camera image.</param>
    /// <param name="tower">The tower index.</param>
    internal float[] Pixels(RgbImage image, int tower) => _encoder.Pixels(image, tower);

    /// <summary>The prompt's tokens for an instruction: the start token, the template's text and the suffix token.</summary>
    /// <param name="instruction">The instruction.</param>
    internal int[] PromptTokens(string instruction)
        => OpenVlaPrompt.Tokens(_tokenizer, _template, _suffix, _lowercase ? instruction.ToLowerInvariant() : instruction, _parseSpecial);

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _session?.Dispose();
        _encoder.Dispose();
        _llm.Dispose();
        _gate.Dispose();
    }

    private void Compile(CancellationToken cancellationToken)
    {
        _encoder.Compile(cancellationToken);
        _session ??= _llm.CreateSession(WellKnown.DecodeMultimodalGraph);
    }

    private RobotActionResult Predict(RobotObservation observation, string dataset, ActionStatistics statistics, CancellationToken cancellationToken)
    {
        Compile(cancellationToken);
        var rows = new float[observation.Images.Count][];
        for (int i = 0; i < rows.Length; i++)
        {
            rows[i] = EncodeImage(observation.Images[i], cancellationToken);
        }

        var tokens = PromptTokens(observation.Instruction);
        var session = _session!;
        session.Reset();
        int dimension = statistics.Low.Length;
        // openvla-mini generates as many tokens as the action has values (get_action_dim); a VQ tokenizer reads one code per group from them.
        var generated = new int[dimension];
        var logits = session.Process(Assemble(tokens, rows.Length, session.RopePosition), rows);
        for (int i = 0; i < dimension; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            generated[i] = ArgMax(logits);
            if (i + 1 < dimension)
            {
                logits = session.Process([generated[i]]);
            }
        }

        if (_vq is { } vq)
        {
            return DecodeChunk(vq, generated, dataset, statistics);
        }

        var normalized = new float[dimension];
        var actions = new float[dimension];
        for (int i = 0; i < dimension; i++)
        {
            int bin = Math.Clamp(_vocab - generated[i] - 1, 0, _bins - 2);
            double center = BinCenter(bin);
            normalized[i] = (float)center;
            actions[i] = statistics.Mask[i] ? (float)((0.5 * (center + 1) * (statistics.High[i] - statistics.Low[i])) + statistics.Low[i]) : (float)center;
        }

        return new RobotActionResult { Dataset = dataset, Horizon = 1, Dimension = dimension, Actions = actions, NormalizedActions = normalized, Tokens = generated };
    }

    // The VQ codes' chunk, un-normalized row by row as predict_action un-normalizes its first row (float64 like numpy).
    private RobotActionResult DecodeChunk(ResidualVqActionDecoder vq, int[] generated, string dataset, ActionStatistics statistics)
    {
        int dimension = statistics.Low.Length;
        if (vq.ActionDim != dimension || generated.Length % vq.Groups != 0)
        {
            throw new InvalidDataException($"openvla: the VQ decoder's {vq.ActionDim}-value actions and {vq.Groups} groups do not fit the {dimension}-value statistics of '{dataset}'.");
        }

        var normalized = vq.Decode(vq.Codes(generated.AsSpan(0, vq.Groups), _vocab));
        var actions = new float[normalized.Length];
        for (int i = 0; i < normalized.Length; i++)
        {
            int d = i % dimension;
            double x = normalized[i];
            actions[i] = statistics.Mask[d] ? (float)((0.5 * (x + 1) * (statistics.High[d] - statistics.Low[d])) + statistics.Low[d]) : (float)x;
        }

        return new RobotActionResult { Dataset = dataset, Horizon = vq.Horizon, Dimension = dimension, Actions = actions, NormalizedActions = normalized, Tokens = generated };
    }

    // np.linspace(-1, 1, bins) and the mean of neighbouring edges, as the reference computes it (float64).
    private double BinCenter(int bin)
    {
        double step = 2.0 / (_bins - 1);
        double left = bin == 0 ? -1.0 : -1.0 + (bin * step);
        double right = bin + 1 == _bins - 1 ? 1.0 : -1.0 + ((bin + 1) * step);
        return (left + right) / 2;
    }

    // The start token, the images' rows one image after the other, then the rest of the prompt; positions count every row.
    private MultimodalPrompt Assemble(int[] tokens, int images, int startPosition)
    {
        int imageRows = images * _imageRows;
        int length = tokens.Length + imageRows;
        var ids = new int[length];
        var imageIndex = new int[length];
        var imageRow = new int[length];
        var positions = new int[length * _positionAxes];
        for (int r = 0; r < length; r++)
        {
            bool image = r >= 1 && r <= imageRows;
            ids[r] = image ? 0 : tokens[r == 0 ? 0 : r - imageRows];
            imageIndex[r] = image ? (r - 1) / _imageRows : -1;
            imageRow[r] = image ? (r - 1) % _imageRows : 0;
            for (int a = 0; a < _positionAxes; a++)
            {
                positions[(r * _positionAxes) + a] = startPosition + r;
            }
        }

        return new MultimodalPrompt
        {
            Tokens = ids,
            ImageIndex = imageIndex,
            ImageRow = imageRow,
            Positions = positions,
            PositionAxes = _positionAxes,
            NextPosition = startPosition + length,
        };
    }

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

    private ActionStatistics Statistics(ref string? dataset)
    {
        if (dataset is null)
        {
            if (_statistics.Count != 1)
            {
                throw new ArgumentException($"This model carries the action statistics of {_statistics.Count} datasets; name one in RobotActionOptions.Dataset ({string.Join(", ", _statistics.Keys)}).", nameof(dataset));
            }

            dataset = _statistics.Keys.First();
        }

        return _statistics.TryGetValue(dataset, out var statistics) ? statistics
            : throw new ArgumentException($"Unknown dataset '{dataset}' (known: {string.Join(", ", _statistics.Keys)}).", nameof(dataset));
    }
}
