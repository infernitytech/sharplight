using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Tasks;

/// <summary>
/// How a model is loaded (<see cref="TaskModel.Load(ModelLoader, TaskLoadOptions, CancellationToken)"/>) and how its graphs are compiled:
/// the settings every model kind shares. Kind-specific loaders extend it (<c>LlmLoadOptions</c>); <see cref="ForKind"/> gives the defaults of a model kind.
/// Configured in code or through Microsoft.Extensions.Options: a client registered with <c>services.AddTaskClient&lt;TClient&gt;(...)</c>
/// (or <c>services.AddTextGenerator(...)</c> and the other task-client adders) loads its model with the options named
/// <see cref="NameFor{TClient}(object?)"/>.
/// </summary>
public class TaskLoadOptions
{
    /// <summary>
    /// The name of the options instance a task-client registration (<c>services.AddTaskClient&lt;TClient&gt;(...)</c>,
    /// <c>services.AddTextGenerator(...)</c>, ...) loads its model with, for configuration that needs other services or binds from
    /// configuration: <c>services.AddOptions&lt;TaskLoadOptions&gt;(TaskLoadOptions.NameFor&lt;ITextGenerator&gt;()).Configure&lt;ExecutionProviderCatalog&gt;((o, providers) =&gt; ...)</c>.
    /// </summary>
    /// <typeparam name="TClient">The client interface the registration adds (<c>ITextGenerator</c>, <c>ISpeechRecognizer</c>, ...).</typeparam>
    /// <param name="serviceKey">The registration's service key, or <see langword="null"/> for an unkeyed client.</param>
    /// <returns>The options name.</returns>
    public static string NameFor<TClient>(object? serviceKey = null) => NameFor(typeof(TClient), serviceKey);

    /// <summary>
    /// New options with the load defaults of models of <paramref name="kind"/>, the ones the task-client registrations
    /// (<c>services.AddTextEmbedder(...)</c>, ...) start from. The packed-sequence encoder kinds (text embedding, reranking, multi-vector and
    /// sparse embedding, text, zero-shot and token classification, entity extraction, span scoring) batch up to 8192 tokens (which also bounds
    /// the longest input) and store F32 matrices as F16 on GPUs; the other kinds get the plain defaults.
    /// </summary>
    /// <param name="kind">The task kind (<see cref="ModelKinds"/>), or <see langword="null"/> for the plain defaults.</param>
    /// <returns>New options; set <see cref="ModelPath"/>, the devices and what else differs.</returns>
    public static TaskLoadOptions ForKind(string? kind)
    {
        var options = new TaskLoadOptions();
        if (Embeddings.EncoderLoadDefaults.Applies(kind))
        {
            Embeddings.EncoderLoadDefaults.Apply(options);
        }

        return options;
    }

    internal static string NameFor(Type client, object? serviceKey) => serviceKey is null
        ? client.FullName!
        : string.Create(System.Globalization.CultureInfo.InvariantCulture, $"{client.FullName}:{serviceKey}");

    /// <summary>Model file or directory, as understood by the registered importers (an <c>.slm</c> package, a GGUF file, ...).</summary>
    public string? ModelPath { get; set; }

    /// <summary>Devices in pipeline order (layers are split across them). At least one is required.</summary>
    public IList<DeviceSlot> Devices { get; set; } = [];

    /// <summary>Fallback device (e.g. CPU) for layers that do not fit and ops the devices cannot run.</summary>
    public DeviceSlot? Fallback { get; set; }

    /// <summary>
    /// Opt-in: with a CPU <see cref="Fallback"/>, routed experts that fit neither the devices nor host memory stay in the model file and the
    /// CPU reads the ones each pass selects into a cache (<see cref="Runtime.Experts.ExpertStore"/>), so mixture-of-experts models larger
    /// than RAM and VRAM together run (decode at the disk's speed; a fast NVMe drive gives about 1 token/s on models of several hundred GB).
    /// The results equal those of resident experts. Without it such a model pages its mapped experts in and out (slow) or does not load.
    /// </summary>
    public bool ExpertsOnDisk { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: bytes of host memory for the cache of experts read from disk, or null to size it from the free host
    /// memory. A cache smaller than the experts on the CPU leaves them on disk even when they would fit.
    /// </summary>
    public long? ExpertCacheBytes { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: whether a GPU that streams from the expert cache (CUDA) runs the large passes (prefill) of the layers
    /// whose experts are on disk, copying each pass's experts from the cache into its memory (default true; the results equal the CPU's
    /// placement-for-streaming results with resident experts). False keeps those passes on the CPU.
    /// </summary>
    public bool ExpertPrefillOnDevices { get; set; } = true;

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: reads of experts in flight at most (the reader's queue depth), or null (default) for the reader's own
    /// (32 with io_uring, 8 threads), which the store widens up to 64 where its probe finds a latency per read (a network volume;
    /// <see cref="Runtime.Experts.ExpertReadTuning"/>). A depth set here is kept. The feature toggle <c>SHARPLIGHT_EXPERT_READ_DEPTH</c> overrides it.
    /// </summary>
    public int? ExpertReadDepth { get; set; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: how many routed layers ahead each layer with experts on disk predicts the experts the next layers select
    /// and reads them ahead (<see cref="Runtime.Experts.ExpertStore.PredictionLayers"/>): 0 none, 1 (default) the next layer, 2 also the layer
    /// after it (for a slow drive: its reads get two layers of compute to finish, docs/benchmarks.md section 151). Predictions only decide what
    /// is read ahead; results do not change. The feature toggles <c>SHARPLIGHT_EXPERT_PREDICT</c> and <c>SHARPLIGHT_EXPERT_PREDICT_AHEAD</c>
    /// override it.
    /// </summary>
    public int ExpertPredictionLayers { get; set; } = 1;

    /// <summary>Bytes kept free on each device for activations and scratch when placing a graph (null: 1 GiB).</summary>
    public long? ReservePerDevice { get; set; }

    /// <summary>
    /// Bytes kept free on a device for every extra device segment that offloading to the <see cref="Fallback"/> creates
    /// (<see cref="PlacementOptions.ReservePerSegment"/>), or null (default) for the devices' own estimate. The feature toggle
    /// <c>SHARPLIGHT_SEGMENT_RESERVE_MIB</c> overrides it.
    /// </summary>
    public long? ReservePerSegment { get; set; }

    /// <summary>
    /// Upper bound of the context symbol (cached positions) of graphs with persistent state, e.g. the KV cache of a decoder; 0 uses the
    /// model's own limit (text generation: 8192 at most).
    /// </summary>
    public int ContextLength { get; set; }

    /// <summary>
    /// Upper bound of the row symbol (tokens, frames, latent positions) per forward pass. Language models (<see cref="Llm.LlmLoadOptions"/>)
    /// take 0 as their default: rows chosen from the model's footprint and the free device memory (<see cref="Llm.LlmModel.BatchTokens"/>).
    /// </summary>
    public int MaxBatchTokens { get; set; } = 512;

    /// <summary>
    /// Auxiliary model files by role (<see cref="Vision.AuxiliaryRoles"/>), opened with the primary one (e.g. a separately shipped
    /// vision projector or VAE).
    /// </summary>
    public IDictionary<string, string> Auxiliary { get; set; } = new Dictionary<string, string>(StringComparer.Ordinal);

    /// <summary>Architecture-adapter settings (KV cache type, graph optimization, ...).</summary>
    public AdapterOptions Adapter { get; set; } = new();

    /// <summary>Device features (<see cref="DeviceFeatures"/>) not to use when compiling.</summary>
    public ISet<string> DisabledFeatures { get; set; } = new HashSet<string>(StringComparer.Ordinal);

    /// <summary>
    /// Feature toggles (switch name, with or without the <c>SHARPLIGHT_</c> prefix, and value, e.g. <c>CPU_INT_GEMM</c> = <c>0</c>) set for the
    /// process before the model loads (<see cref="Runtime.FeatureToggles.Apply"/>); they take precedence over the environment variables of
    /// the same names. Toggles are process-wide and mostly read once: a toggle already read with another value makes the load fail.
    /// </summary>
    public IDictionary<string, string> FeatureToggles { get; set; } = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// The block-scaled FP8 mode (default on): where the device multiplies E4M3 operands with a power-of-two scale per 32 values in the
    /// tensor cores (<see cref="DeviceFeatures.BlockScaledFp8"/>, CUDA on compute capability 12.x), matrices of block-scaled E4M3 weights
    /// (128-value scale groups) are requantized to power-of-two scales at load, activations get power-of-two scales, and prompt-sized
    /// products run on the block-scaled MMA. It is the form vLLM uses by default (DeepGEMM's E8M0 scales): about 2 % more serving throughput
    /// at 64 streams, perplexity +0.3 to +0.8 % against f32 scales (benchmarks.md §86.3, §89.4). False keeps the checkpoint's f32 scales
    /// (as <see cref="DisabledFeatures"/> with <see cref="DeviceFeatures.BlockScaledFp8"/> does). Ignored for models without such weights
    /// and on devices without the feature. The environment variable <c>SHARPLIGHT_FP8_BLOCK_SCALED=1|0</c> overrides it for the process.
    /// </summary>
    public bool BlockScaledFp8 { get; set; } = true;

    /// <summary>Opt-in: let kernels trade precision for speed (see <see cref="CompileOptions.AllowReducedPrecision"/>).</summary>
    public bool AllowReducedPrecision { get; set; }

    /// <summary>
    /// Precision of the products of f32-weight matmuls, convolutions and attention (<see cref="CompileOptions.MatrixPrecision"/>): the default
    /// <see cref="Runtime.MatrixPrecision.Strict"/> (as accurate as f32), the opt-in <see cref="Runtime.MatrixPrecision.Fast"/> (TF32-class
    /// accuracy for speed) or <see cref="Runtime.MatrixPrecision.Full"/> (f32-accurate activations for f16 / bf16 weights too). The feature
    /// toggle <c>SHARPLIGHT_MATRIX_PRECISION=strict|fast|full</c> overrides it.
    /// </summary>
    public MatrixPrecision MatrixPrecision { get; set; }

    /// <summary>
    /// Time every segment's runs of the compiled graphs (<see cref="CompileOptions.SegmentTiming"/>, read with
    /// <see cref="CompiledModel.TakeSegmentTimings"/>). Default false; the feature toggle <c>SHARPLIGHT_SEGMENT_TIMING=1|0</c> overrides it.
    /// </summary>
    public bool SegmentTiming { get; set; }

    /// <summary>
    /// Where speech recognizers with a log-mel front end compute their features: <see cref="Tasks.AudioFeatureExtraction.Host"/> (default)
    /// or <see cref="Tasks.AudioFeatureExtraction.Graph"/> (on the model's devices; docs/model-support.md section 13). The feature toggle
    /// <c>SHARPLIGHT_AUDIO_FEATURES=host|graph</c> overrides it.
    /// </summary>
    public AudioFeatureExtraction AudioFeatureExtraction { get; set; }

    /// <summary>The front end speech recognizers of this load use: <see cref="AudioFeatureExtraction"/> unless <c>SHARPLIGHT_AUDIO_FEATURES</c> overrides it.</summary>
    internal AudioFeatureExtraction EffectiveAudioFeatureExtraction() => Runtime.FeatureToggles.Read("SHARPLIGHT_AUDIO_FEATURES")?.Trim().ToLowerInvariant() switch
    {
        "graph" => AudioFeatureExtraction.Graph,
        "host" => AudioFeatureExtraction.Host,
        _ => AudioFeatureExtraction,
    };

    /// <summary>The matrix precision compilations of this load use: <see cref="MatrixPrecision"/> unless <c>SHARPLIGHT_MATRIX_PRECISION</c> overrides it.</summary>
    /// <summary>The adapter options a load builds the model with: <see cref="Adapter"/> with <see cref="ContextLength"/> when it sets none.</summary>
    internal virtual Models.AdapterOptions LoadAdapter()
        => ContextLength > 0 && Adapter.ContextLength == 0 ? Adapter.WithContext(ContextLength) : Adapter;

    internal MatrixPrecision CompileMatrixPrecision() => CompileOptions.MatrixPrecisionOverride() ?? MatrixPrecision;

    /// <summary>The reserve per extra device segment of this load's placements: <see cref="ReservePerSegment"/> unless <c>SHARPLIGHT_SEGMENT_RESERVE_MIB</c> overrides it.</summary>
    internal long? PlacementReservePerSegment() => PlacementOptions.ReservePerSegmentOverride() ?? ReservePerSegment;

    /// <summary>
    /// Whether single-row products on Q8_0 weights (on Metal: on every integer-dot format) keep f32 activations (true) or take the integer-dot
    /// matvec on 8-bit activations (false); null (default) leaves it to the backend: int-dot on Vulkan, f32 on CUDA and Metal (see
    /// <see cref="CompileOptions.ExactSingleRowActivations"/>).
    /// </summary>
    public bool? ExactSingleRowActivations { get; set; }

    /// <summary>
    /// Store F32 matrices (rank ≥ 2 weights, e.g. of Hugging Face checkpoints saved in float32) as F16 at load: half the memory and f16
    /// matrix units on GPUs, at a cosine similarity to the F32 result of ~0.99999 for text embedders. False (default) keeps the stored
    /// types; null = on when the first device is a GPU (what the hosting loader and <c>AddTextEmbedder</c> / <c>AddTextReranker</c> use
    /// for text embedding and reranking models). Norms, biases and quantized or 16-bit weights are never changed, nor are prebuilt
    /// <c>.slm</c> definitions.
    /// </summary>
    public bool? HalfPrecisionMatrices { get; set; } = false;

    /// <summary>
    /// The device features compilations of this load must not use: <see cref="DisabledFeatures"/>, plus
    /// <see cref="DeviceFeatures.BlockScaledFp8"/> when <see cref="BlockScaledFp8"/> (or <c>SHARPLIGHT_FP8_BLOCK_SCALED</c>) turns the mode off.
    /// </summary>
    internal HashSet<string> CompileDisabledFeatures()
    {
        var features = new HashSet<string>(DisabledFeatures, StringComparer.Ordinal);
        if (!(Llm.DiagnosticSwitches.Fp8BlockScaled ?? BlockScaledFp8))
        {
            features.Add(DeviceFeatures.BlockScaledFp8);
        }
        else if (Llm.DiagnosticSwitches.Fp8BlockScaled == true)
        {
            features.Remove(DeviceFeatures.BlockScaledFp8);
        }

        return features;
    }

    /// <summary>
    /// Precompiled-artifact routing shared with other loads, or <see langword="null"/> to consult the artifact sets stored in the model
    /// package (see <see cref="CompilationArtifacts"/>).
    /// </summary>
    public CompilationArtifacts? Artifacts { get; set; }

    /// <summary>Receives progress and compile-plan messages; null for silence.</summary>
    public Action<string>? Log { get; set; }

    /// <summary>Receives load and compile progress; null for none.</summary>
    public IProgress<LoadProgress>? Progress { get; set; }

    /// <summary>
    /// Abandons the model: checked between load stages and during compilation (between segments, kernels and weight uploads), which
    /// then throws <see cref="OperationCanceledException"/> after releasing what it allocated. It applies to the load and to every
    /// later compilation of the model (a task client's first request compiles its graphs), so cancel it only to abandon the model.
    /// </summary>
    public CancellationToken CancellationToken { get; set; }
}
