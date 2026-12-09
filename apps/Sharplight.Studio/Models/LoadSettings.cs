using System.Text.Json.Serialization;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;

namespace Sharplight.Studio.Models;

/// <summary>How a model is loaded: device, context, batching, KV cache and speculation.</summary>
internal sealed record LoadSettings
{
    /// <summary>Default context length in tokens.</summary>
    public const int DefaultContextLength = 8192;

    /// <summary>The device id (<c>provider:index</c>, e.g. <c>vulkan:0</c> or <c>cpu:0</c>); null picks the first GPU, else the CPU.</summary>
    public string? DeviceId { get; init; }

    /// <summary>Context length per sequence in tokens.</summary>
    public int ContextLength { get; init; } = DefaultContextLength;

    /// <summary>Maximum rows per forward pass (prompt chunk size).</summary>
    public int BatchTokens { get; init; } = 512;

    /// <summary>The <see cref="KvCacheType"/> that leaves the type to the model (<see cref="IsAutoKvCache"/>).</summary>
    public const string AutoKvCacheType = "auto";

    /// <summary>The KV cache type estimates assume for <see cref="AutoKvCacheType"/> when the model's own is not known (the engine's default).</summary>
    public const string DefaultKvCacheType = "f16";

    /// <summary>
    /// KV cache element type: <see cref="AutoKvCacheType"/> (default, #1056) for the model's own (the engine's default, f16, unless the checkpoint
    /// declares an FP8 KV cache, then <c>f8e4m3_b32</c>; docs/kv-cache.md), or <c>f16</c>, <c>f32</c>, <c>q8_0</c>, <c>f8e4m3_b32</c>, <c>q4_0</c>.
    /// Null or empty (a settings file that stored none) is Auto too.
    /// </summary>
    public string? KvCacheType { get; init; } = AutoKvCacheType;

    /// <summary>The KV cache type is left to the model (<see cref="AutoKvCacheType"/>, null or empty).</summary>
    [JsonIgnore]
    public bool IsAutoKvCache => string.IsNullOrEmpty(KvCacheType) || KvCacheType.Equals(AutoKvCacheType, StringComparison.OrdinalIgnoreCase);

    /// <summary>The KV cache type the engine loads with: null for Auto (the model's own), else the explicit type.</summary>
    [JsonIgnore]
    public Sharplight.Tensors.DataType? EngineKvCacheType => IsAutoKvCache ? null : Sharplight.Tensors.DataType.Get(KvCacheType!);

    /// <summary>
    /// A concrete KV cache type for estimates: the explicit type, or for Auto <paramref name="resolved"/> (the type the model gets,
    /// <see cref="Services.Runtime.IModelRuntime.ResolveKvCacheTypeAsync"/>), else <see cref="DefaultKvCacheType"/> as a conservative fallback.
    /// </summary>
    /// <param name="resolved">The type an Auto load of the model builds, when known.</param>
    public string ConcreteKvCacheType(string? resolved = null) => IsAutoKvCache ? resolved ?? DefaultKvCacheType : KvCacheType!;

    /// <summary>
    /// Concurrent requests (chat plus API requests), each in its own session. One by default: a single session, whose window-sized caches
    /// make long contexts of sliding-window models fit; more serve concurrent API clients at the cost of a cache per session.
    /// </summary>
    public int Slots { get; init; } = 1;

    /// <summary>Run layers that do not fit, and ops the device cannot execute, on the CPU.</summary>
    public bool CpuOffload { get; init; }

    /// <summary>
    /// With <see cref="CpuOffload"/>: routed experts of mixture-of-experts models that fit neither the GPU nor system memory stay on disk and are
    /// read on demand (models larger than RAM + VRAM, slow: about 1 token/s on a fast NVMe drive).
    /// </summary>
    public bool ExpertsOnDisk { get; init; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: reads of experts in flight at most, or null for the reader's own depth (widened on high-latency
    /// storage; <c>TaskLoadOptions.ExpertReadDepth</c>).
    /// </summary>
    public int? ExpertReadDepth { get; init; }

    /// <summary>
    /// With <see cref="ExpertsOnDisk"/>: routed layers ahead whose experts are predicted and read ahead: 0 none, 1 (default) the next layer,
    /// 2 also the one after it (slow drives; <c>TaskLoadOptions.ExpertPredictionLayers</c>).
    /// </summary>
    public int ExpertPredictionLayers { get; init; } = 1;

    /// <summary>With <see cref="ExpertsOnDisk"/>: how experts are read from disk (<c>ExpertOptions.Reader</c>); <c>Auto</c> picks io_uring on Linux, threads elsewhere.</summary>
    public ExpertReaderKind ExpertReader { get; init; }

    /// <summary>With <see cref="ExpertsOnDisk"/>: which experts the cache keeps (<c>ExpertOptions.CachePolicy</c>).</summary>
    public ExpertCachePolicy ExpertCachePolicy { get; init; }

    /// <summary>With <see cref="ExpertsOnDisk"/>: GiB of host memory kept free beside the expert cache, or null for the engine's default (4 GiB).</summary>
    public double? ExpertHostReserveGiB { get; init; }

    /// <summary>
    /// Place the routed experts of the first layers on the CPU, apart from their layers, when the model does not fit (default); off moves
    /// whole layers (<c>ExpertOptions.SplitFromLayers</c>).
    /// </summary>
    public bool SplitExperts { get; init; } = true;

    /// <summary>
    /// With experts on the CPU and a CUDA GPU: decode steps give the GPU a fixed half of the experts they split between the devices, so greedy
    /// output is the same from run to run (<c>ExpertOptions.ReproducibleDecode</c>; default off: the share follows the measured step times).
    /// </summary>
    public bool ReproducibleDecode { get; init; }

    /// <summary>
    /// Batch-invariant serving of a chat model (<c>LlmLoadOptions.BatchInvariant</c>): serving steps choose their attention kernel per request
    /// instead of per step (CUDA), so an answer depends less on what runs beside it; default off.
    /// </summary>
    public bool BatchInvariant { get; init; }

    /// <summary>
    /// Precision of the products of f32-weight matmuls, convolutions and attention (<c>TaskLoadOptions.MatrixPrecision</c>);
    /// <see cref="Sharplight.Runtime.MatrixPrecision.Reduced"/> also trades precision for speed in other kernels (f16 products where Strict keeps near-f32 accuracy).
    /// </summary>
    public MatrixPrecision MatrixPrecision { get; init; }

    /// <summary>
    /// Overrides of the engine's performance choices for the graphs a load compiles (<c>TaskLoadOptions.Performance</c>: bf16 residual stream,
    /// gated activations and projection outputs, the fused attention gate); every choice left null follows the engine's default.
    /// </summary>
    public PerformanceOptions Performance { get; init; } = PerformanceOptions.Default;

    /// <summary>What loading an <c>.slm</c> package does with its stored graphs (<c>AdapterOptions.PackageGraphs</c>); other files ignore it.</summary>
    public Sharplight.Models.PackageGraphs PackageGraphs { get; init; }

    /// <summary>Where a speech recognizer computes its log-mel features (<c>TaskLoadOptions.AudioFeatureExtraction</c>); other models ignore it.</summary>
    public Sharplight.Tasks.AudioFeatureExtraction AudioFeatureExtraction { get; init; } = Sharplight.Tasks.AudioFeatureExtraction.Auto;

    /// <summary>
    /// Compile a speech recognizer's graphs and run a short silent request at load so the first transcription runs at warm speed
    /// (<c>TaskLoadOptions.WarmUp</c>); other models ignore it.
    /// </summary>
    public bool WarmUp { get; init; } = true;

    /// <summary>
    /// Speak a chat model's answers in its own voice when its speech models lie beside it (<c>ChatModelOptions.OwnVoice</c>: MiniCPM-o 4.5's TTS and token2wav,
    /// whose memory the load then counts); other models ignore it.
    /// </summary>
    public bool OwnVoice { get; init; } = true;

    /// <summary>
    /// The compiled per-image token bound of a vision-capable chat model (<c>LlmLoadOptions.ImageTokens</c>, as the maximum of an <c>ImageTokenLimits</c>); null (default)
    /// keeps the model's own pixel budget, at most 1,024 tokens. Other models ignore it.
    /// </summary>
    public int? ImageTokens { get; init; }

    /// <summary>
    /// The token budget of chat images whose detail is auto (<c>ModelServiceOptions.DefaultImageTokens</c>); null (default) uses the compiled bound
    /// (<see cref="ImageTokens"/>). Requests with detail low or high keep their own budgets. Other models ignore it.
    /// </summary>
    public int? DefaultImageTokens { get; init; }

    /// <summary>
    /// The longest input of a text embedder or reranker, special tokens included (<c>TaskLoadOptions.MaxSequenceLength</c>, #2707); null (default) reads up to the
    /// model's own maximum, which may exceed the batch tokens: the packed graph is then compiled for that many rows. Other models ignore it.
    /// </summary>
    public int? MaxSequenceLength { get; init; }

    /// <summary>
    /// The settings file's former reduced-precision switch (<c>AllowReducedPrecision</c>), read only so <see cref="Migrated"/> can turn it into
    /// <see cref="MatrixPrecision"/> <c>Reduced</c>; never written.
    /// </summary>
    [JsonPropertyName("AllowReducedPrecision")]
    public bool? LegacyAllowReducedPrecision { get; init; }

    /// <summary>
    /// Block-scaled FP8 (default on): on GPUs whose tensor cores apply a power-of-two scale per 32 values, block-scaled E4M3 weights are
    /// requantized to such scales at load and prompt-sized products run on the block-scaled MMA. Off keeps the checkpoint's f32 scales.
    /// Ignored for models without such weights and on other devices.
    /// </summary>
    public bool BlockScaledFp8 { get; init; } = true;

    /// <summary>
    /// FP4 activations (default on): on GPUs with the block-scaled E2M1 MMA, prompt-sized products of NVFP4 weights quantize their
    /// activations to FP4 per 16 values and run on the FP4 GEMM (W4A4). Off keeps 16-bit activations. Ignored for models without NVFP4 weights
    /// and on other devices.
    /// </summary>
    public bool Fp4Activations { get; init; } = true;

    /// <summary>These settings with the former reduced-precision switch of an older settings file mapped to <see cref="MatrixPrecision"/> <c>Reduced</c>.</summary>
    public LoadSettings Migrated()
    {
        if (LegacyAllowReducedPrecision is null)
        {
            return this;
        }

        return this with
        {
            MatrixPrecision = LegacyAllowReducedPrecision == true && MatrixPrecision == MatrixPrecision.Strict ? MatrixPrecision.Reduced : MatrixPrecision,
            LegacyAllowReducedPrecision = null,
        };
    }
}
