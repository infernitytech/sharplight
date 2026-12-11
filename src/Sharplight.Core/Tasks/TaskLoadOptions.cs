using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Tasks;

/// <summary>
/// How a model is loaded (<see cref="TaskModel.Load(ModelLoader, TaskLoadOptions, CancellationToken)"/>; the cancellation token of the load is also the model's
/// lifetime token) and how its graphs are compiled:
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
    /// How the routed experts of mixture-of-experts models are placed and read: split from their layers when the model does not fit the devices
    /// (default) and, opt-in, left on disk when they fit neither the devices nor host memory (<see cref="ExpertOptions.OnDisk"/>).
    /// </summary>
    public ExpertOptions Experts { get; set; } = new();

    /// <summary>
    /// The pool the model's clients rent the buffers of their <see cref="PooledBuffer{T}"/> results from (docs/api/buffers.md), or null (default)
    /// for <see cref="Sharplight.BufferPool.Shared"/>. An object, not a setting: it is configured in code only (no hosting JSON / CLI / Studio switch).
    /// </summary>
    public BufferPool? BufferPool { get; set; }

    /// <summary>Bytes kept free on each device for activations and scratch when placing a graph (null: 1 GiB).</summary>
    public long? DeviceReserveBytes { get; set; }

    /// <summary>
    /// Bytes kept free on a device for every extra device segment that offloading to the <see cref="Fallback"/> creates
    /// (<see cref="PlacementOptions.SegmentReserveBytes"/>), or null (default) for the devices' own estimate. The feature toggle
    /// <c>SHARPLIGHT_SEGMENT_RESERVE_MIB</c> overrides it.
    /// </summary>
    public long? SegmentReserveBytes { get; set; }

    /// <summary>
    /// Upper bound of the context symbol (cached positions) of graphs with persistent state, e.g. the KV cache of a decoder; 0 uses the
    /// model's own limit (text generation: 8192 at most). The only home of the setting: loads pass it to the architecture adapter
    /// (<see cref="AdapterOptions.ContextLength"/>), which must not be set on <see cref="Adapter"/>.
    /// </summary>
    public int ContextLength { get; set; }

    /// <summary>
    /// Element type of the attention KV caches: f16, f32, the block-quantized q8_0 (about half the memory of f16) / f8e4m3_b32 / q4_0 (about a
    /// quarter), or f8e4m3 (E4M3 codes without a scale, half of f16); caches whose rows per head are not whole 32-value blocks stay f16. Null
    /// (default): the model's, f16, or for a checkpoint that declares an FP8 KV cache f8e4m3 (unit k / v scales) or f8e4m3_b32 (docs/kv-cache.md), and a package (<c>.slm</c>) keeps the type it was built with. A type set here is honoured for packages too, by rebuilding their graphs from the stored weights and metadata;
    /// the load fails when the package cannot be rebuilt (see <see cref="PackageGraphs"/>; f16 keeps a package's smaller caches unless
    /// <see cref="AdapterOptions.PackageGraphs"/> is <see cref="PackageGraphs.Rebuild"/>). The only home of the setting: loads pass it to the
    /// architecture adapter (<see cref="AdapterOptions.KvCacheType"/>).
    /// </summary>
    public DataType? KvCacheType { get; set; }

    /// <summary>
    /// Element type of 16-bit-capable recurrent states (the state matrices of the gated delta rule, the selective scan and the RWKV
    /// recurrences, and the causal-convolution windows of gated delta rule, Mamba-1 / Mamba-2 / PLaMo-2, short-convolution and block-residual decoder layers, which then
    /// hold their inputs rounded to the type; <see cref="AdapterOptions.RecurrentStateType"/> has the list): f32, bf16 or f16. Null (default): bf16 when <see cref="MatrixPrecision"/> is <see cref="Runtime.MatrixPrecision.Reduced"/>,
    /// otherwise f32; <see cref="Runtime.PerformanceOptions.Bf16ConvWindows"/> sets the windows' type apart (#2415). The environment variable
    /// <c>SHARPLIGHT_RECURRENT_STATE</c> (f32, bf16, f16) overrides it. A package keeps the type it was
    /// built with unless its graphs are rebuilt (<see cref="AdapterOptions.PackageGraphs"/> = <see cref="PackageGraphs.Rebuild"/> uses the
    /// recorded type; <c>sharplight-convert rebuild</c>). The only home of the setting: loads pass it to the architecture adapter
    /// (<see cref="AdapterOptions.RecurrentStateType"/>).
    /// </summary>
    public DataType? RecurrentStateType { get; set; }

    /// <summary>
    /// Upper bound of the row symbol (tokens, frames, latent positions) per forward pass. Language models (<see cref="Llm.LlmLoadOptions"/>)
    /// take 0 as their default: rows chosen from the model's footprint and the free device memory (<see cref="Llm.LlmModel.BatchTokens"/>).
    /// </summary>
    public int MaxBatchTokens { get; set; } = 512;

    /// <summary>
    /// Longest input of text embedders and rerankers (<see cref="Embeddings.ITextEmbedder.MaxSequenceLength"/>,
    /// <see cref="Embeddings.ITextReranker.MaxSequenceLength"/>, #2707), special tokens included: 0 (default) = the model's own maximum
    /// (<c>context_length</c>, lowered by the tokenizer's maximum length), a positive value lowers it. Not bounded by <see cref="MaxBatchTokens"/>:
    /// when longer, their packed graph is compiled for this many rows (activations grow with them, attention stays linear in memory) and an input
    /// longer than <see cref="MaxBatchTokens"/> runs in a forward pass of its own; batches of several inputs keep filling up to
    /// <see cref="MaxBatchTokens"/>. Other packed-sequence encoders (classifiers, sparse and multi-vector embedders, ...) keep their inputs at most
    /// <see cref="MaxBatchTokens"/>.
    /// </summary>
    public int MaxSequenceLength { get; set; }

    /// <summary>
    /// Auxiliary model files by role (<see cref="Vision.AuxiliaryRoles"/>), opened with the primary one (e.g. a separately shipped
    /// vision projector or VAE).
    /// </summary>
    public IDictionary<string, string> Auxiliary { get; set; } = new Dictionary<string, string>(StringComparer.Ordinal);

    /// <summary>
    /// Architecture-adapter settings (package graphs, graph optimization, embedding pooling, ...). Its <see cref="AdapterOptions.ContextLength"/>,
    /// <see cref="AdapterOptions.KvCacheType"/> and <see cref="AdapterOptions.RecurrentStateType"/> come from <see cref="ContextLength"/>,
    /// <see cref="KvCacheType"/> and <see cref="RecurrentStateType"/>; a load fails when they are set here.
    /// </summary>
    public AdapterOptions Adapter { get; set; } = new();

    /// <summary>Device features (<see cref="DeviceFeatures"/>) not to use when compiling (case-insensitive).</summary>
    public ISet<string> DisabledFeatures { get; set; } = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// The one precision setting of the load (<see cref="CompileOptions.MatrixPrecision"/>): the default <see cref="Runtime.MatrixPrecision.Strict"/>
    /// (as accurate as f32), the opt-ins <see cref="Runtime.MatrixPrecision.Fast"/> (TF32-class accuracy for speed) and
    /// <see cref="Runtime.MatrixPrecision.Reduced"/> (plain f16 / bf16 products, quantized activations for every format, 16-bit caches and recurrent
    /// states where models support them; what <c>AllowReducedPrecision</c> was), or <see cref="Runtime.MatrixPrecision.Full"/> (f32-accurate
    /// activations for f16 / bf16 weights too). The feature toggle <c>SHARPLIGHT_MATRIX_PRECISION=strict|fast|full|reduced</c> overrides it.
    /// <para>
    /// Precedence of the other precision settings: <see cref="ExactSingleRowActivations"/> decides only the activations of single-row
    /// products on integer-dot weight formats, independent of the precision (which decides f32-weight products and the activations of matmuls
    /// marked f32-only or of weight-only formats); <see cref="KvCacheType"/> and <see cref="RecurrentStateType"/>, when set, win over the precision's defaults;
    /// <see cref="WeightStorage"/> changes the stored weights, which the precision then multiplies. The block-scaled FP8 mode is the device
    /// feature <see cref="DeviceFeatures.BlockScaledFp8"/> (on where supported; add it to <see cref="DisabledFeatures"/> to keep a
    /// checkpoint's f32 FP8 scales). <see cref="CompileOptions.SplitHalfMatMul"/> is a kernel choice inside
    /// <see cref="Runtime.MatrixPrecision.Strict"/>, not a load option.
    /// </para>
    /// </summary>
    public MatrixPrecision MatrixPrecision { get; set; }

    /// <summary>
    /// Time every segment's runs of the compiled graphs (<see cref="CompileOptions.SegmentTiming"/>, read with
    /// <see cref="CompiledModel.TakeSegmentTimings"/>). Default false; the feature toggle <c>SHARPLIGHT_SEGMENT_TIMING=1|0</c> overrides it.
    /// </summary>
    public bool SegmentTiming { get; set; }

    /// <summary>
    /// Where speech recognizers with a log-mel front end compute their features: <see cref="Tasks.AudioFeatureExtraction.Auto"/> (default:
    /// the graph when the first device reports <see cref="Runtime.DeviceInfo.PrefersGraphFrontEnds"/>, otherwise the host), <see cref="Tasks.AudioFeatureExtraction.Host"/> or
    /// <see cref="Tasks.AudioFeatureExtraction.Graph"/> (on the model's devices; docs/model-support.md section 13). The feature toggle
    /// <c>SHARPLIGHT_AUDIO_FEATURES=host|graph|auto</c> overrides it.
    /// </summary>
    public AudioFeatureExtraction AudioFeatureExtraction { get; set; } = AudioFeatureExtraction.Auto;

    /// <summary>
    /// The front end speech recognizers of this load use: <see cref="AudioFeatureExtraction"/> unless <c>SHARPLIGHT_AUDIO_FEATURES</c> overrides
    /// it, <see cref="Tasks.AudioFeatureExtraction.Auto"/> resolved against the first device (never <see cref="Tasks.AudioFeatureExtraction.Auto"/>).
    /// </summary>
    internal AudioFeatureExtraction EffectiveAudioFeatureExtraction()
    {
        var extraction = Runtime.FeatureToggles.Read("SHARPLIGHT_AUDIO_FEATURES")?.Trim().ToLowerInvariant() switch
        {
            "graph" => AudioFeatureExtraction.Graph,
            "host" => AudioFeatureExtraction.Host,
            "auto" => AudioFeatureExtraction.Auto,
            _ => AudioFeatureExtraction,
        };
        if (extraction != AudioFeatureExtraction.Auto)
        {
            return extraction;
        }

        // The providers report where the graph wins (DeviceInfo.PrefersGraphFrontEnds): on the CPU the 30 s Whisper case loses.
        var first = Devices.Count > 0 ? Devices[0].Device : null;
        return first is not null && TakesGraphByDefault(first.Info) ? AudioFeatureExtraction.Graph : AudioFeatureExtraction.Host;
    }

    /// <summary>Whether <see cref="Tasks.AudioFeatureExtraction.Auto"/> resolves to the graph on a model whose first device is <paramref name="info"/>: the provider's <see cref="Runtime.DeviceInfo.PrefersGraphFrontEnds"/>.</summary>
    internal static bool TakesGraphByDefault(Runtime.DeviceInfo info) => info.PrefersGraphFrontEnds;

    /// <summary>The matrix precision compilations of this load use: <see cref="MatrixPrecision"/> unless <c>SHARPLIGHT_MATRIX_PRECISION</c> overrides it.</summary>
    internal MatrixPrecision CompileMatrixPrecision() => ProcessOverrides.MatrixPrecision ?? MatrixPrecision;

    /// <summary>Whether this load computes at <see cref="Runtime.MatrixPrecision.Reduced"/> precision (after the process override).</summary>
    internal bool ReducedPrecision => CompileMatrixPrecision() == Runtime.MatrixPrecision.Reduced;

    /// <summary>The reserve per extra device segment of this load's placements: <see cref="SegmentReserveBytes"/> unless <c>SHARPLIGHT_SEGMENT_RESERVE_MIB</c> overrides it.</summary>
    internal long? PlacementSegmentReserveBytes() => ProcessOverrides.SegmentReserveBytes ?? SegmentReserveBytes;

    /// <summary>Whether this load's placements split routed experts from their layers: <see cref="ExpertOptions.SplitFromLayers"/> unless <c>SHARPLIGHT_SPLIT_EXPERTS</c> overrides it.</summary>
    internal bool PlacementSplitExperts() => ProcessOverrides.SplitExperts ?? Experts.SplitFromLayers;

    /// <summary>Where this load's compilations write their timing lines: <see cref="Log"/> (or standard error without one) when <see cref="LoadTiming"/> or <c>SHARPLIGHT_LOAD_TIMING</c> asks for them, otherwise null.</summary>
    internal Action<string>? CompileTimingLog() => ProcessOverrides.LoadTiming ?? LoadTiming ? Log ?? Console.Error.WriteLine : null;

    /// <summary>Whether this load reads memory-mapped weights ahead: <see cref="WeightWarmup"/> unless <c>SHARPLIGHT_WEIGHT_WARMUP</c> overrides it.</summary>
    internal bool EffectiveWeightWarmup() => ProcessOverrides.WeightWarmup ?? WeightWarmup;

    /// <summary>Whether this load checks its files for fragmentation: <see cref="FragmentationCheck"/> unless <c>SHARPLIGHT_FRAGMENTATION_CHECK</c> overrides it.</summary>
    internal bool EffectiveFragmentationCheck() => ProcessOverrides.FragmentationCheck ?? FragmentationCheck;

    /// <summary>The recurrent state type of this load: <see cref="RecurrentStateType"/>, or bf16 at reduced precision and f32 otherwise; <c>SHARPLIGHT_RECURRENT_STATE</c> overrides it.</summary>
    internal DataType EffectiveRecurrentStateType()
        => Llm.DiagnosticSwitches.RecurrentState ?? RecurrentStateType ?? (ReducedPrecision ? DataType.BF16 : DataType.F32);

    /// <summary>
    /// The convolution window type of this load (<see cref="AdapterOptions.ConvWindowType"/>) beside the recurrent state type <paramref name="stateType"/>:
    /// null (the windows take <paramref name="stateType"/>) unless <see cref="Runtime.PerformanceOptions.Bf16ConvWindows"/> or
    /// <c>SHARPLIGHT_CONV_WINDOW_BF16</c> sets it — true: <paramref name="stateType"/> when it is 16-bit, else bf16; false: f32.
    /// </summary>
    internal DataType? EffectiveConvWindowType(DataType stateType) => (Runtime.ProcessOverrides.Bf16ConvWindows ?? Performance.Bf16ConvWindows) switch
    {
        null => null,
        true => stateType == DataType.BF16 || stateType == DataType.F16 ? stateType : DataType.BF16,
        false => DataType.F32,
    };

    /// <summary>
    /// The adapter settings of this load: <see cref="Adapter"/> with the context length, KV cache type and recurrent state type of these options.
    /// </summary>
    /// <param name="contextLength">The context length to build for (by default <see cref="ContextLength"/>).</param>
    /// <exception cref="ArgumentException"><see cref="Adapter"/> sets one of the settings that belong to these options.</exception>
    internal virtual AdapterOptions LoadAdapter(int? contextLength = null)
    {
        var defaults = new AdapterOptions();
        if (Adapter.ContextLength != defaults.ContextLength || Adapter.KvCacheType != defaults.KvCacheType || Adapter.RecurrentStateType != defaults.RecurrentStateType
            || Adapter.ConvWindowType is not null || Adapter.RequireKvCacheType)
        {
            throw new ArgumentException("Set the context length, KV cache type, recurrent state type and convolution window type of a load on TaskLoadOptions "
                + "(ContextLength, KvCacheType, RecurrentStateType, Performance.Bf16ConvWindows), not on TaskLoadOptions.Adapter.", nameof(Adapter));
        }

        var stateType = EffectiveRecurrentStateType();
        return Adapter.ForLoad(KvCacheType ?? DataType.F16, KvCacheType is not null, contextLength ?? ContextLength, stateType, EffectiveConvWindowType(stateType));
    }

    /// <summary>
    /// Whether single-row products on Q8_0 weights (on Metal: on every integer-dot format) keep f32 activations (true) or take the integer-dot
    /// matvec on 8-bit activations (false); null (default) leaves it to the backend: int-dot on Vulkan, f32 on CUDA and Metal (see
    /// <see cref="CompileOptions.ExactSingleRowActivations"/>).
    /// </summary>
    public bool? ExactSingleRowActivations { get; set; }

    /// <summary>
    /// Overrides of the engine's performance defaults (<see cref="Runtime.PerformanceOptions"/>: bf16 residual stream, bf16 intermediate stores,
    /// fused attention gate; #1966). Default: <see cref="Runtime.PerformanceOptions.Default"/>, every choice left to the engine's rules for the
    /// <see cref="MatrixPrecision"/> and weight format. Set a property to true or false to force that choice for this load.
    /// </summary>
    public Runtime.PerformanceOptions Performance { get; set; } = Runtime.PerformanceOptions.Default;

    /// <summary>
    /// How F32 matrices are stored (<see cref="Tasks.WeightStorage"/>): as stored (default), as F16, or as F16 when the first device is a GPU.
    /// </summary>
    public WeightStorage WeightStorage { get; set; }

    /// <summary>
    /// The device features compilations of this load must not use: <see cref="DisabledFeatures"/>, plus
    /// with <see cref="DeviceFeatures.BlockScaledFp8"/> added or removed as <c>SHARPLIGHT_FP8_BLOCK_SCALED=0|1</c> says.
    /// </summary>
    internal HashSet<string> CompileDisabledFeatures()
    {
        var features = new HashSet<string>(DisabledFeatures, StringComparer.OrdinalIgnoreCase);
        if (Llm.DiagnosticSwitches.Fp8BlockScaled == false)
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

    /// <summary>
    /// Write the load's timing and memory lines (placement retries, device memory after each compilation, weight warm-up and upload times) to
    /// <see cref="Log"/>, or to standard error without one. Default false; the feature toggle <c>SHARPLIGHT_LOAD_TIMING=1|0</c> overrides it
    /// (and turns on the device providers' own timing lines, which go to standard error).
    /// </summary>
    public bool LoadTiming { get; set; }

    /// <summary>
    /// Read the memory-mapped weights a compilation will upload ahead of the upload, on background threads (default true), where the host has
    /// the memory for it: loads from a cold page cache or a network volume go up to a few times faster. The feature toggle
    /// <c>SHARPLIGHT_WEIGHT_WARMUP=0|1</c> overrides it.
    /// </summary>
    public bool WeightWarmup { get; set; } = true;

    /// <summary>
    /// Prepare the clients created over the model as part of the load (default true; #1463, #1468): compile the graphs a request runs and run one
    /// short request through them (<see cref="ITaskClient.PrepareAsync"/>: a second of silence, a short text, one tiny input; a small grey image for vision clients, #1522; image and video generators and image upscalers only compile their graphs at the native / default tile size, #1474), so the first request after loading runs at warm speed
    /// instead of compiling (a speech recognizer's first request on Metal took seconds, a warm one tens of milliseconds). Hosts apply it
    /// where they create clients: the hosted task-model loader (hosting, Studio, the C API) and <see cref="TaskClientProvider.CreateAsync{TClient}"/>;
    /// <see cref="TaskClientProvider.Create{TClient}"/> never prepares. False leaves the work to the first request (the load returns
    /// sooner). The feature toggle <c>SHARPLIGHT_TASK_WARMUP=0|1</c> overrides it.
    /// </summary>
    public bool WarmUp { get; set; } = true;

    /// <summary>Whether hosts prepare this load's clients: <see cref="WarmUp"/> unless <c>SHARPLIGHT_TASK_WARMUP</c> overrides it.</summary>
    internal bool EffectiveWarmUp() => ProcessOverrides.TaskWarmUp ?? WarmUp;

    /// <summary>
    /// Check the model files for fragmentation on a background thread and warn through <see cref="Log"/> about files that lie in many small
    /// pieces and so load slowly (default true; once per file and process). The feature toggle <c>SHARPLIGHT_FRAGMENTATION_CHECK=0|1</c>
    /// overrides it.
    /// </summary>
    public bool FragmentationCheck { get; set; } = true;

    /// <summary>Receives load and compile progress; null for none.</summary>
    public IProgress<LoadProgress>? Progress { get; set; }
}
