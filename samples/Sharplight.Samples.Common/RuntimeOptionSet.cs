using System.CommandLine;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Runtime.Experts;
using Sharplight.Tensors;

namespace Sharplight.Samples;

/// <summary>
/// The device and sizing options shared by the LLM samples: <c>--cpu</c>, <c>--device</c>, <c>--ctx</c>, <c>--batch</c>,
/// <c>--kv-type</c>, <c>--disable-features</c>, <c>--cpu-offload</c>, <c>--experts-on-disk</c>, <c>--expert-cache</c>,
/// <c>--fp8-block-scaled</c>, <c>--provider</c>, <c>--threads</c>, <c>--matrix-precision</c>, <c>--package-graphs</c>, <c>--expert-read-depth</c>, <c>--expert-predict</c>,
/// <c>--expert-reader</c>, <c>--expert-cache-policy</c>, <c>--expert-host-reserve</c>, <c>--split-experts</c>, <c>--reproducible-decode</c>, <c>--bf16-residual</c>, <c>--bf16-gated-activations</c>, <c>--bf16-projection-outputs</c>,
/// <c>--fused-attention-gate</c>, <c>--f16-reranker-attention</c>, <c>--bf16-conv-windows</c>, <c>--load-timing</c>, <c>--weight-warmup</c>,
/// <c>--fragmentation-check</c>, <c>--audio-features</c>, <c>--segment-timing</c>, <c>--toggle</c>.
/// </summary>
public sealed class RuntimeOptionSet
{
    /// <summary>Context length used when <c>--ctx</c> is not given.</summary>
    public const int DefaultContextLength = 4096;

    /// <summary>Forward-pass batch size used when <c>--batch</c> is not given: 0, chosen from the model and the free device memory.</summary>
    public const int DefaultBatchTokens = 0;

    /// <summary>
    /// KV cache element type of models that declare none when <c>--kv-type</c> is not given (f16); without the option the engine follows the
    /// model: a checkpoint that declares an FP8 KV cache gets <c>f8e4m3_b32</c>, a package keeps the type it was built with.
    /// </summary>
    public const string DefaultKvCacheType = "f16";

    /// <summary><c>--cpu</c>.</summary>
    public Option<bool> Cpu { get; } = new("--cpu") { Description = "Run on the CPU provider instead of a GPU." };

    /// <summary><c>--provider</c>.</summary>
    public Option<string> Provider { get; } = new("--provider")
    {
        Description = "GPU provider to run on (metal, vulkan, cuda, webgpu); default: the first available one (Metal on Apple silicon, else Vulkan).",
        HelpName = "name",
    };

    /// <summary><c>--device</c>.</summary>
    public Option<int?> Device { get; } = OptionFactory.OptionalInteger("--device", "Index of the device to use (see the CLI's --devices); default: a discrete GPU when there is one.", minimum: 0, helpName: "index");

    /// <summary><c>--ctx</c>.</summary>
    public Option<int> Context { get; } = OptionFactory.Integer("--ctx", "Context length in tokens (per sequence).", DefaultContextLength, helpName: "tokens");

    /// <summary><c>--batch</c>.</summary>
    public Option<int> Batch { get; } = OptionFactory.Integer("--batch", "Maximum rows (prompt tokens) per forward pass (0: up to 2048, or the device's preferred rows such as 512 on Apple GPUs, chosen from the model's footprint and the free device memory).", DefaultBatchTokens, minimum: 0, helpName: "rows");

    /// <summary><c>--kv-type</c>.</summary>
    public Option<string> KvType { get; } = CreateKvType();

    /// <summary><c>--disable-features</c>.</summary>
    public Option<string[]> DisableFeatures { get; } = OptionFactory.CommaSeparatedList(
        "--disable-features",
        "Comma-separated device features never to use, e.g. matrix_f16,float16 (diagnostics and fallback testing).",
        "features");

    /// <summary><c>--cpu-offload</c>.</summary>
    public Option<bool> CpuOffload { get; } = new("--cpu-offload")
    {
        Description = "Run layers that do not fit in device memory, and ops the device cannot execute, on the CPU.",
    };

    /// <summary><c>--experts-on-disk</c>.</summary>
    public Option<bool> ExpertsOnDisk { get; } = new("--experts-on-disk")
    {
        Description = "With --cpu-offload: routed experts of mixture-of-experts models that fit neither the GPU nor host memory stay in the model file "
            + "and are read from disk on demand into a cache (models larger than RAM + VRAM; decode at the disk's speed).",
    };

    /// <summary><c>--expert-cache</c>.</summary>
    public Option<long?> ExpertCache { get; } = OptionFactory.Size("--expert-cache",
        "With --experts-on-disk: host memory for the cache of experts read from disk, e.g. 24G (default: sized from the free host memory). "
        + "A cache smaller than the experts on the CPU leaves them on disk even when they would fit.");

    /// <summary><c>--expert-prefill</c>.</summary>
    public Option<string> ExpertPrefill { get; } = CreateExpertPrefill();

    /// <summary><c>--exact-q8</c>.</summary>
    public Option<bool?> ExactQ8 { get; } = new("--exact-q8")
    {
        Description = "true: single-row (decode) products on Q8_0 weights keep f32 activations (the default on CUDA); false: they take "
            + "the 8-bit integer-dot matvec (the default on Vulkan, faster speculative verification there). Changes greedy output.",
    };

    /// <summary><c>--fp8-block-scaled</c>.</summary>
    public Option<string> BlockScaledFp8 { get; } = CreateBlockScaledFp8();

    /// <summary><c>--threads</c>.</summary>
    public Option<int?> Threads { get; } = OptionFactory.OptionalInteger("--threads",
        "Threads of the CPU kernels (--cpu, --cpu-offload); default: one per logical processor (or the SHARPLIGHT_CPU_THREADS toggle).", helpName: "count");

    /// <summary><c>--matrix-precision</c>.</summary>
    public Option<string> MatrixPrecision { get; } = CreateMatrixPrecision();

    /// <summary><c>--package-graphs</c>.</summary>
    public Option<string> PackageGraphs { get; } = CreatePackageGraphs();

    /// <summary><c>--audio-features</c>.</summary>
    public Option<string> AudioFeatures { get; } = OptionFactory.AudioFeatures();

    /// <summary><c>--warm-up</c>.</summary>
    public Option<string> WarmUp { get; } = OptionFactory.WarmUp();

    /// <summary><c>--expert-read-depth</c>.</summary>
    public Option<int?> ExpertReadDepth { get; } = OptionFactory.OptionalInteger("--expert-read-depth",
        "With --experts-on-disk: reads of experts in flight at most (default: the reader's own, 32 with io_uring or 8 threads, widened up to 64 "
        + "on high-latency storage; a depth given here is kept). The SHARPLIGHT_EXPERT_READ_DEPTH toggle overrides it.", helpName: "reads");

    /// <summary><c>--expert-predict</c>.</summary>
    public Option<int?> ExpertPredict { get; } = CreateExpertPredict();

    /// <summary><c>--expert-reader</c>.</summary>
    public Option<string> ExpertReader { get; } = CreateChoice("--expert-reader", "auto|io_uring|threads",
        "With --experts-on-disk: how experts are read from the model file: auto (default; io_uring on Linux, threads elsewhere), "
        + "io_uring or threads. The SHARPLIGHT_EXPERT_READER toggle overrides it.", "auto", "io_uring", "threads");

    /// <summary><c>--expert-cache-policy</c>.</summary>
    public Option<string> ExpertCachePolicy { get; } = CreateChoice("--expert-cache-policy", "frequency|slru",
        "With --experts-on-disk: which experts the cache keeps: frequency (default; the most often routed ones) or slru (segmented LRU; follows "
        + "a changing topic faster). The SHARPLIGHT_EXPERT_CACHE_POLICY toggle overrides it.", "frequency", "slru");

    /// <summary><c>--expert-host-reserve</c>.</summary>
    public Option<double?> ExpertHostReserve { get; } = CreateHostReserve();

    /// <summary><c>--reproducible-decode</c>.</summary>
    public Option<string> ReproducibleDecode { get; } = CreateChoice("--reproducible-decode", "on|off",
        "With --cpu-offload on CUDA: decode steps give the GPU a fixed half of the routed experts they split between the CPU and the GPU, so greedy "
        + "output is the same from run to run (on), or the share follows the measured step times (off, default; fastest, but the logits move with "
        + "the timing).", "on", "off");

    /// <summary><c>--batch-invariant</c>.</summary>
    public Option<string> BatchInvariant { get; } = CreateChoice("--batch-invariant", "on|off",
        "on: a serving step chooses its attention kernel per sequence instead of per step (CUDA), so a sequence's logits depend less on the "
        + "requests beside it (matmul forms are not covered yet; single-row decode at long contexts is a few percent slower); off (default): "
        + "the step's kernels follow the whole batch.", "on", "off");

    /// <summary><c>--bf16-residual</c>.</summary>
    public Option<string> Bf16Residual { get; } = CreateChoice("--bf16-residual", "on|off",
        "Keep the residual stream in bf16 between layers. on|off; default: the engine's choice per precision and weight format (#1966).", "on", "off");

    /// <summary><c>--bf16-gated-activations</c>.</summary>
    public Option<string> Bf16GatedActivations { get; } = CreateChoice("--bf16-gated-activations", "on|off",
        "Compute the gated (SwiGLU-style) activations in bf16. on|off; default: the engine's choice per precision and weight format (#1966).", "on", "off");

    /// <summary><c>--bf16-projection-outputs</c>.</summary>
    public Option<string> Bf16ProjectionOutputs { get; } = CreateChoice("--bf16-projection-outputs", "on|off",
        "Write the outputs of the projection matmuls as bf16. on|off; default: the engine's choice per precision and weight format (#1966).", "on", "off");

    /// <summary><c>--fused-attention-gate</c>.</summary>
    public Option<string> FusedAttentionGate { get; } = CreateChoice("--fused-attention-gate", "on|off",
        "Fuse the attention output gate into the attention kernel. on|off; default: the engine's choice per precision and weight format (#1966).", "on", "off");

    /// <summary><c>--f16-reranker-attention</c>.</summary>
    public Option<string> F16RerankerAttention { get; } = CreateChoice("--f16-reranker-attention", "on|off",
        "Compute a reranker's attention in single f16 products. on|off; default: on except under --precision full (#2059).", "on", "off");

    /// <summary><c>--bf16-conv-windows</c>.</summary>
    public Option<string> Bf16ConvWindows { get; } = CreateChoice("--bf16-conv-windows", "on|off",
        "Keep the causal-convolution windows of recurrent layers (Qwen3.5 / 3.8 gated delta rule, Mamba, ...) in bf16 beside an f32 recurrent state. "
        + "on|off; default: the windows take the recurrent state type, bf16 only under --precision reduced (#2415).", "on", "off");

    /// <summary><c>--quantized-denoiser-activations</c>.</summary>
    public Option<string> QuantizedDenoiserActivations { get; } = CreateChoice("--quantized-denoiser-activations", "on|off",
        "Quantize the activations of a diffusion denoiser's quantized-weight products to 8 bits (int8 GEMMs; faster, less accurate). "
        + "on|off; default: off, f16 activations (#2558).", "on", "off");

    /// <summary><c>--split-experts</c>.</summary>
    public Option<string> SplitExperts { get; } = CreateChoice("--split-experts", "on|off",
        "When the model does not fit, the routed experts of the first layers go to the CPU and attention stays on the devices (on, default) or whole "
        + "layers move (off). The SHARPLIGHT_SPLIT_EXPERTS toggle overrides it.", "on", "off");

    /// <summary><c>--load-timing</c>.</summary>
    public Option<bool> LoadTiming { get; } = new("--load-timing")
    {
        Description = "Write the load's timing and memory lines (placement retries, device memory after each compilation, weight warm-up and upload times) to the log. The SHARPLIGHT_LOAD_TIMING toggle overrides it.",
    };

    /// <summary><c>--weight-warmup</c>.</summary>
    public Option<string> WeightWarmup { get; } = CreateChoice("--weight-warmup", "on|off",
        "Read the memory-mapped weights a compilation will upload ahead of the upload, on background threads (on, default; loads from a cold page cache "
        + "or a network volume go up to a few times faster) or not (off). The SHARPLIGHT_WEIGHT_WARMUP toggle overrides it.", "on", "off");

    /// <summary><c>--fragmentation-check</c>.</summary>
    public Option<string> FragmentationCheck { get; } = CreateChoice("--fragmentation-check", "on|off",
        "Check the model files for fragmentation on a background thread and warn about files that lie in many small pieces and so load slowly "
        + "(on, default) or skip the check (off). The SHARPLIGHT_FRAGMENTATION_CHECK toggle overrides it.", "on", "off");

    /// <summary><c>--segment-timing</c>.</summary>
    public Option<bool> SegmentTiming { get; } = new("--segment-timing")
    {
        Description = "Time every segment's runs of the compiled graphs (--bench prints them per prompt pass and per decode step). The SHARPLIGHT_SEGMENT_TIMING toggle overrides it.",
    };

    /// <summary><c>--toggle</c>.</summary>
    public Option<string[]> Toggles { get; } = CreateToggles();

    /// <summary>Adds all options to <paramref name="command"/>.</summary>
    public void AddTo(Command command)
    {
        command.Options.Add(Cpu);
        command.Options.Add(Provider);
        command.Options.Add(Device);
        command.Options.Add(Context);
        command.Options.Add(Batch);
        command.Options.Add(KvType);
        command.Options.Add(DisableFeatures);
        command.Options.Add(CpuOffload);
        command.Options.Add(ExpertsOnDisk);
        command.Options.Add(ExpertCache);
        command.Options.Add(ExpertPrefill);
        command.Options.Add(ExactQ8);
        command.Options.Add(BlockScaledFp8);
        command.Options.Add(Threads);
        command.Options.Add(MatrixPrecision);
        command.Options.Add(PackageGraphs);
        command.Options.Add(ExpertReadDepth);
        command.Options.Add(ExpertPredict);
        command.Options.Add(ExpertReader);
        command.Options.Add(ExpertCachePolicy);
        command.Options.Add(ExpertHostReserve);
        command.Options.Add(SplitExperts);
        command.Options.Add(ReproducibleDecode);
        command.Options.Add(BatchInvariant);
        command.Options.Add(Bf16Residual);
        command.Options.Add(Bf16GatedActivations);
        command.Options.Add(Bf16ProjectionOutputs);
        command.Options.Add(FusedAttentionGate);
        command.Options.Add(F16RerankerAttention);
        command.Options.Add(Bf16ConvWindows);
        command.Options.Add(QuantizedDenoiserActivations);
        command.Options.Add(LoadTiming);
        command.Options.Add(WeightWarmup);
        command.Options.Add(FragmentationCheck);
        command.Options.Add(AudioFeatures);
        command.Options.Add(WarmUp);
        command.Options.Add(SegmentTiming);
        command.Options.Add(Toggles);
    }

    /// <summary>
    /// Sets the feature toggles of <c>--toggle</c> for the process (the last value of a repeated name wins); returns them by canonical name.
    /// Commands that take single options instead of <see cref="AddTo"/> call it before a device opens.
    /// </summary>
    /// <exception cref="SampleException">A toggle was already read with another value.</exception>
    public IReadOnlyDictionary<string, string> ApplyToggles(ParseResult parseResult)
    {
        var toggles = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var assignment in parseResult.GetValue(Toggles) ?? [])
        {
            var (name, value) = FeatureToggles.ParseAssignment(assignment);
            toggles[name] = value;
        }

        try
        {
            FeatureToggles.Apply(toggles);
        }
        catch (InvalidOperationException error)
        {
            throw new SampleException($"--toggle: {error.Message}", error);
        }

        return toggles;
    }

    /// <summary>Reads the parsed values and applies <c>--toggle</c> (<see cref="ApplyToggles"/>).</summary>
    /// <exception cref="SampleException">A feature toggle was already read with another value.</exception>
    public RuntimeSettings Read(ParseResult parseResult)
    {
        var toggles = ApplyToggles(parseResult);
        return new RuntimeSettings(
            parseResult.GetValue(Cpu),
            parseResult.GetValue(Device),
            parseResult.GetValue(Context),
            parseResult.GetValue(Batch),
            parseResult.GetValue(KvType) is { } kvType ? DataType.Get(kvType) : null,
            DisabledFeatures(parseResult),
            parseResult.GetValue(CpuOffload),
            parseResult.GetValue(Provider),
            parseResult.GetValue(ExpertsOnDisk),
            parseResult.GetValue(ExpertCache),
            parseResult.GetValue(ExactQ8),
            parseResult.GetValue(ExpertPrefill) != "cpu",
            toggles,
            parseResult.GetValue(Threads),
            parseResult.GetValue(MatrixPrecision) is { } precision ? Enum.Parse<MatrixPrecision>(precision, ignoreCase: true) : null,
            parseResult.GetValue(ExpertReadDepth),
            parseResult.GetValue(ExpertPredict),
            parseResult.GetValue(SegmentTiming),
            parseResult.GetValue(PackageGraphs) is { } graphs ? Enum.Parse<PackageGraphs>(graphs, ignoreCase: true) : null,
            parseResult.GetValue(ExpertReader) switch { "io_uring" => ExpertReaderKind.IoUring, "threads" => ExpertReaderKind.Threads, "auto" => ExpertReaderKind.Auto, _ => null },
            parseResult.GetValue(ExpertCachePolicy) switch { "frequency" => Runtime.Experts.ExpertCachePolicy.Frequency, "slru" => Runtime.Experts.ExpertCachePolicy.SegmentedLru, _ => null },
            parseResult.GetValue(ExpertHostReserve) is { } reserve ? (long)(reserve * (1L << 30)) : null,
            OnOff(parseResult.GetValue(SplitExperts)),
            parseResult.GetValue(LoadTiming),
            OnOff(parseResult.GetValue(WeightWarmup)),
            OnOff(parseResult.GetValue(FragmentationCheck)),
            OptionFactory.ParseAudioFeatures(parseResult.GetValue(AudioFeatures)),
            OnOff(parseResult.GetValue(ReproducibleDecode)),
            OnOff(parseResult.GetValue(WarmUp)),
            OnOff(parseResult.GetValue(BatchInvariant)),
            OnOff(parseResult.GetValue(Bf16Residual)),
            OnOff(parseResult.GetValue(Bf16GatedActivations)),
            OnOff(parseResult.GetValue(Bf16ProjectionOutputs)),
            OnOff(parseResult.GetValue(FusedAttentionGate)),
            OnOff(parseResult.GetValue(F16RerankerAttention)),
            OnOff(parseResult.GetValue(Bf16ConvWindows)),
            OnOff(parseResult.GetValue(QuantizedDenoiserActivations)));
    }

    private static bool? OnOff(string? value)
    {
        return value is null ? null : value == "on";
    }

    private IReadOnlyList<string> DisabledFeatures(ParseResult parseResult)
    {
        var features = parseResult.GetValue(DisableFeatures) ?? [];
        return parseResult.GetValue(BlockScaledFp8) == "off" && !features.Contains(DeviceFeatures.BlockScaledFp8, StringComparer.OrdinalIgnoreCase)
            ? [.. features, DeviceFeatures.BlockScaledFp8]
            : features;
    }

    private static Option<string[]> CreateToggles()
    {
        var option = new Option<string[]>("--toggle")
        {
            Description = "Sets an engine feature toggle (a SHARPLIGHT_* switch; the prefix may be left out), e.g. --toggle NO_DUAL=1; repeatable. "
                + "Wins over the environment variable; segment workers get the toggles too. Diagnostics and A/B runs: a misspelled name has no effect.",
            HelpName = "name=value",
            DefaultValueFactory = _ => [],
        };
        option.Validators.Add(result =>
        {
            foreach (var token in result.Tokens)
            {
                try
                {
                    FeatureToggles.ParseAssignment(token.Value);
                }
                catch (FormatException error)
                {
                    result.AddError($"--toggle: {error.Message}");
                }
            }
        });
        return option;
    }

    private static Option<string> CreateMatrixPrecision()
    {
        var option = new Option<string>("--matrix-precision")
        {
            Description = "Precision of the products of f32-weight matmuls, convolutions and attention: strict (default, as accurate as f32), fast "
                + "(opt-in, TF32-class accuracy for speed on f16 matrix units), full (f32-accurate activations for f16 / bf16 weights too) or "
                + "reduced (opt-in: faster kernels at f16 precision where strict keeps near-f32 accuracy, e.g. one f16 product in the chunked delta rule of "
                + "Qwen3.5-style models and their delta-rule state in bf16). The SHARPLIGHT_MATRIX_PRECISION toggle overrides it.",
            HelpName = "strict|fast|full|reduced",
        };
        option.AcceptOnlyFromAmong("strict", "fast", "full", "reduced");
        return option;
    }

    private static Option<string> CreateChoice(string name, string helpName, string description, params string[] values)
    {
        var option = new Option<string>(name) { Description = description, HelpName = helpName };
        option.AcceptOnlyFromAmong(values);
        return option;
    }

    private static Option<double?> CreateHostReserve()
    {
        var option = new Option<double?>("--expert-host-reserve")
        {
            Description = "With --experts-on-disk: host memory in GiB kept free from the expert cache for the system and other programs (default 4). "
                + "The SHARPLIGHT_EXPERT_HOST_RESERVE_MIB toggle overrides it.",
            HelpName = "GiB",
        };
        option.Validators.Add(result =>
        {
            if (result.GetValueOrDefault<double?>() is < 0)
            {
                result.AddError("--expert-host-reserve must not be negative.");
            }
        });
        return option;
    }

    private static Option<string> CreatePackageGraphs()
    {
        var option = new Option<string>("--package-graphs")
        {
            Description = "What loading an .slm package does with its stored graphs: auto (default; rebuilt from the package's weights and metadata "
                + "when the load needs it, e.g. another --kv-type than the package was built with, or when an older builder made them), stored "
                + "(always the stored graphs; what they cannot honour is logged and ignored) or rebuild (always rebuilt; fails when the package "
                + "cannot be). Other model files ignore it.",
            HelpName = "auto|stored|rebuild",
        };
        option.AcceptOnlyFromAmong("auto", "stored", "rebuild");
        return option;
    }

    private static Option<int?> CreateExpertPredict()
    {
        var option = new Option<int?>("--expert-predict")
        {
            Description = "With --experts-on-disk: routed layers ahead whose experts are predicted and read ahead: 0 none, 1 (default) the next "
                + "layer, 2 also the one after it (slow drives). Results do not change. The SHARPLIGHT_EXPERT_PREDICT / _AHEAD toggles override it.",
            HelpName = "0|1|2",
        };
        option.Validators.Add(result =>
        {
            if (result.GetValueOrDefault<int?>() is < 0 or > 2)
            {
                result.AddError("--expert-predict must be 0, 1 or 2.");
            }
        });
        return option;
    }

    private static Option<string> CreateExpertPrefill()
    {
        var option = new Option<string>("--expert-prefill")
        {
            Description = "With --experts-on-disk: gpu (default) runs the prompt passes of the layers whose experts are on disk on a GPU that streams "
                + "them from the expert cache (CUDA); cpu keeps those passes on the CPU.",
            DefaultValueFactory = _ => "gpu",
        };
        option.AcceptOnlyFromAmong("gpu", "cpu");
        return option;
    }

    private static Option<string> CreateBlockScaledFp8()
    {
        var option = new Option<string>("--fp8-block-scaled")
        {
            Description = "Block-scaled FP8 (default on): models with block-scaled E4M3 weights run their prompt-sized products on the "
                + "block-scaled MMA with power-of-two scales where the device has it (CUDA, compute capability 12.x; about 2 % more serving "
                + "throughput, perplexity +0.3 to +0.8 %, the form vLLM uses by default). off keeps the checkpoints' f32 scales "
                + "(the same as --disable-features block_scaled_fp8).",
            DefaultValueFactory = _ => "on",
            HelpName = "on|off",
        };
        option.AcceptOnlyFromAmong("on", "off");
        return option;
    }

    private static Option<string> CreateKvType()
    {
        var option = new Option<string>("--kv-type")
        {
            Description = "KV cache element type: f16, f32, q8_0 (half the memory of f16), f8e4m3_b32 (FP8 E4M3 with a scale per 32 values, "
                + "0.56x of f16), f8e4m3 (FP8 E4M3 codes of the values without a scale, vLLM's FP8 cache, 0.5x of f16; values beyond ±448 saturate) "
                + "or q4_0 (a quarter, less accurate). Caches whose rows are not whole 32-value blocks stay f16. Default: the model's "
                + "(f16; f8e4m3 for checkpoints that declare an FP8 KV cache with unit k / v scales, f8e4m3_b32 for other FP8 declarations; a package's own).",
            HelpName = "type",
        };
        option.AcceptOnlyFromAmong("f16", "f32", "q8_0", "q4_0", "f8e4m3_b32", "f8e4m3");
        return option;
    }
}
