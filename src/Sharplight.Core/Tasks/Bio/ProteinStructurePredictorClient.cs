using Sharplight.Embeddings;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Bio;

/// <summary>
/// The built-in <see cref="IProteinStructurePredictor"/>: runs the <see cref="WellKnown.PredictStructureGraph"/> (the language model and the projection
/// of its mixed hidden states) on the model's devices, then ESMFold's folding trunk (on a GPU as <see cref="DeviceFoldingTrunk"/>, #1870; else on the
/// host), structure module and confidence heads (<see cref="EsmFold"/>, host weights read once at construction).
/// </summary>
internal sealed class ProteinStructurePredictorClient : IProteinStructurePredictor
{
    private const string WarmUp = "MKTAYIAKQR";
    private const int Slots = 37;

    private readonly TaskModel _model;
    private readonly PackedBatchRunner _runner;
    private readonly EsmFold _fold;
    private readonly DeviceFoldingTrunk? _deviceTrunk;
    private readonly SemaphoreSlim _gate = new(1, 1);

    /// <summary>Compiles the structure graph of <paramref name="model"/> onto its devices and reads the folding head's weights.</summary>
    /// <exception cref="NotSupportedException">The model has no <see cref="WellKnown.PredictStructureGraph"/>.</exception>
    public ProteinStructurePredictorClient(TaskModel model)
    {
        _model = model;
        var def = model.Definition;
        if (!def.Graphs.ContainsKey(WellKnown.PredictStructureGraph))
        {
            throw new NotSupportedException($"Model '{def.Name}' ({def.Architecture}) has no '{WellKnown.PredictStructureGraph}' graph (not a protein structure predictor).");
        }

        var config = EsmFoldConfig.Read(def.SourceMetadata);
        _fold = new EsmFold(def.Weights, config);
        _runner = TextEmbedderClient.Compile(model, WellKnown.PredictStructureGraph, WellKnown.FoldingSequenceStateOutput);
        if (_runner.OutputWidth != _fold.SequenceChannels)
        {
            _runner.Dispose();
            throw new InvalidDataException($"Model '{def.Name}': '{WellKnown.FoldingSequenceStateOutput}' has {_runner.OutputWidth} columns; the folding trunk takes {_fold.SequenceChannels}.");
        }

        // The trunk takes the devices where the audio front end does (CUDA, Metal, discrete Vulkan GPUs); on the CPU the host blocks stay (tuned f32
        // code, no compilation per length).
        // SHARPLIGHT_FOLDING_DEVICE_TRUNK=0|1 overrides the choice (A/B measurements, DiagnosticSwitches).
        var first = model.Options.Devices.Count > 0 ? model.Options.Devices[0].Device : null;
        if (first is not null && (FeatureToggles.ReadBool("SHARPLIGHT_FOLDING_DEVICE_TRUNK") ?? TaskLoadOptions.TakesGraphByDefault(first.Info)))
        {
            _deviceTrunk = new DeviceFoldingTrunk(graph => model.Compile(graph), name => def.Weights.GetValueOrDefault(name), config);
        }

        MaxSequenceLength = EncoderLoadDefaults.ResolveMaxLength(def, 0, model.Options.MaxBatchTokens) - 2;
        DefaultRecycles = Math.Max(0, config.Recycles - 1);
        Metadata = new TaskClientMetadata(ModelKinds.ProteinStructure, def.Name, def.Architecture);
    }

    public TaskClientMetadata Metadata { get; }

    public int MaxSequenceLength { get; }

    public int DefaultRecycles { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    /// <inheritdoc/>
    /// <remarks>Folds one short sequence: the first run of the graph happens at load.</remarks>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        using var structure = await PredictStructureAsync(WarmUp, new ProteinStructureOptions { Recycles = 0 }, cancellationToken).ConfigureAwait(false);
    }

    public Task<ProteinStructure> PredictStructureAsync(string sequence, ProteinStructureOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sequence);
        cancellationToken.ThrowIfCancellationRequested();
        string residues = string.Concat(sequence.Where(c => !char.IsWhiteSpace(c))).ToUpperInvariant();
        if (residues.Length == 0)
        {
            throw new ArgumentException("The sequence is empty.", nameof(sequence));
        }

        if (residues.Length > MaxSequenceLength)
        {
            throw new ArgumentException($"The sequence has {residues.Length} residues; the model accepts at most {MaxSequenceLength}.", nameof(sequence));
        }

        int recycles = options?.Recycles ?? DefaultRecycles;
        ArgumentOutOfRangeException.ThrowIfNegative(recycles, nameof(options));
        return BackgroundCompute.RunAsync(_gate, () => Predict(residues, recycles + 1, cancellationToken), cancellationToken);
    }

    private ProteinStructure Predict(string residues, int passes, CancellationToken cancellationToken)
    {
        int n = residues.Length;
        int cs = _fold.SequenceChannels;
        var config = _fold.Config;
        var restypes = residues.Select(ResidueConstants.RestypeIndex).ToArray();
        var tokens = new int[n + 2];
        tokens[0] = config.ClsToken;
        for (int i = 0; i < n; i++)
        {
            tokens[i + 1] = config.ResidueTokens[restypes[i]];
        }

        tokens[^1] = config.EosToken;
        var state = new float[n * cs];
        using (var rows = _runner.Run([new PackedSequence(tokens)], _model.BufferPool))
        {
            rows.Span.Slice(cs, n * cs).CopyTo(state);
        }

        var (atom37, plddt, ptm, alignedError) = _fold.Run(state, restypes, passes, _deviceTrunk, cancellationToken);
        var pool = _model.BufferPool;
        PooledBuffer<float>? positions = null, mask = null, confidence = null, error = null;
        try
        {
            positions = pool.Rent<float>(atom37.Length);
            atom37.CopyTo(positions.Span);
            mask = pool.Rent<float>(n * Slots);
            confidence = pool.Rent<float>(n * Slots);
            for (int i = 0; i < n; i++)
            {
                ResidueConstants.Atom37Mask.AsSpan(restypes[i] * Slots, Slots).CopyTo(mask.Span.Slice(i * Slots, Slots));
            }

            for (int e = 0; e < plddt.Length; e++)
            {
                confidence.Span[e] = plddt[e] * 100f;
            }

            error = pool.Rent<float>(alignedError.Length);
            alignedError.CopyTo(error.Span);
            return new ProteinStructure(residues, positions, mask, confidence, error, ptm);
        }
        catch
        {
            positions?.Dispose();
            mask?.Dispose();
            confidence?.Dispose();
            error?.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        _runner.Dispose();
        _deviceTrunk?.Dispose();
        _gate.Dispose();
    }
}
