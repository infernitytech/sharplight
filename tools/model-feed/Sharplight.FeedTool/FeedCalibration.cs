using System.Diagnostics;
using System.Security.Cryptography;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.FeedTool;

/// <summary>
/// How a feed build computes the importance matrix of a variant with <see cref="FeedVariantDefinition.Calibrate"/>: llama-imatrix's
/// calibration pass over the committed calibration text (<see cref="FeedToolPaths.CalibrationText"/>), as <c>sharplight-convert quantize
/// --calibrate</c> does (samples/Sharplight.Convert/ImportanceCalibration.cs): the text's tokens (special tokens added) are cut into chunks of
/// <see cref="Chunk"/> tokens, each run as a fresh context in one prompt pass (the first token replaced by BOS when the tokenizer adds one),
/// and the rows every layer product multiplies are collected (<see cref="MatMulInputStatistics"/>; plain matmuls of fewer than 16 rows are
/// skipped, the output head and token embedding left out, as llama-imatrix without <c>--process-output</c>).
/// </summary>
internal sealed record FeedCalibration
{
    /// <summary>The device spec that picks the first CUDA device when there is one and the CPU otherwise.</summary>
    public const string AutoDevice = "auto";

    /// <summary>The calibration text.</summary>
    public required string TextPath { get; init; }

    /// <summary>Tokens per chunk (llama-imatrix <c>-c</c>, 512).</summary>
    public int Chunk { get; init; } = 512;

    /// <summary>At most this many chunks (128: #1368 measured Qwen3-0.6B Q4_K_M with 128 x 512 tokens); fewer when the text holds fewer.</summary>
    public int MaxChunks { get; init; } = 128;

    /// <summary>Where the pass runs: <c>provider:index</c> (<c>cpu:0</c>, <c>cuda:0</c>, <c>vulkan:0</c>) or <see cref="AutoDevice"/>.</summary>
    public string Device { get; init; } = AutoDevice;

    /// <summary>CPU threads (0: all).</summary>
    public int Threads { get; init; }

    /// <summary>Runs the calibration pass on <paramref name="package"/> (the converted, unquantized source).</summary>
    /// <param name="services">The container (model loader, execution providers).</param>
    /// <param name="package">The package to calibrate.</param>
    /// <param name="log">Progress lines.</param>
    /// <param name="cancellationToken">Cancellation (checked between chunks).</param>
    /// <returns>The importance matrix and what the manifest records about it.</returns>
    /// <exception cref="FileNotFoundException">The calibration text is missing.</exception>
    /// <exception cref="InvalidOperationException">The device is not available, or the text is shorter than one chunk.</exception>
    public ImportanceCalibrationResult Collect(IServiceProvider services, string package, Action<string> log, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(log);
        if (!File.Exists(TextPath))
        {
            throw new FileNotFoundException($"Calibration text '{TextPath}' not found.", TextPath);
        }

        if (Chunk < 16 || MaxChunks < 1)
        {
            throw new InvalidOperationException("The calibration needs chunks of at least 16 tokens and at least one chunk.");
        }

        var bytes = File.ReadAllBytes(TextPath);
        var statistics = new MatMulInputStatistics { Filter = name => name.StartsWith("layers.", StringComparison.Ordinal), MinRows = 16 };
        var options = new DeviceOptions { MatMulInputStatistics = statistics };
        if (Threads > 0)
        {
            options.Threads = Threads;
        }

        var (provider, index) = ResolveDevice(services.GetRequiredService<ExecutionProviderCatalog>(), Device);
        var devices = provider.GetDevices();
        if (index >= devices.Count)
        {
            throw new InvalidOperationException($"The {provider.Name} provider has {devices.Count} device(s); there is no device {index}.");
        }

        var deviceName = $"{provider.Name}:{index}";
        using var device = provider.OpenDevice(devices[index], options);
        using var model = new LlmModel(TaskModel.Load(services.GetRequiredService<ModelLoader>(), new LlmLoadOptions
        {
            ModelPath = package,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = Chunk,
            MaxBatchTokens = Chunk,
        }, cancellationToken));
        var tokenizer = model.Tokenizer;
        var tokens = tokenizer.Encode(System.Text.Encoding.UTF8.GetString(bytes), addSpecial: true, parseSpecial: false);
        var available = tokens.Length / Chunk;
        if (available < 1)
        {
            throw new InvalidOperationException($"The calibration text has {tokens.Length} tokens, fewer than one chunk of {Chunk}.");
        }

        var chunks = Math.Min(MaxChunks, available);
        var bos = tokenizer.AddBos ? tokenizer.BosId : null;
        log($"calibration on {deviceName}: {Path.GetFileName(TextPath)}, {tokens.Length} tokens, {chunks} chunk(s) of {Chunk}{(bos is not null ? ", each starting with BOS" : "")}");

        // Two slots: a single slot gets the session decoder (as PplBench and the sample); the steps fill slot 0 only.
        using var decoder = model.CreateBatchDecoder(2, Chunk, maxLogitsRows: 1, kvCacheTokens: 0);
        var step = decoder.MaxBatchTokens;
        var clock = Stopwatch.StartNew();
        for (var c = 0; c < chunks; c++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var ids = tokens.AsSpan(c * Chunk, Chunk).ToArray();
            if (bos is { } first)
            {
                ids[0] = first;
            }

            decoder.Reset(0);
            for (var at = 0; at < Chunk; at += step)
            {
                var n = Math.Min(step, Chunk - at);
                decoder.Step([new SequenceInput(0, ids.AsMemory(at, n), true, LogitsRows: 1)]);
            }

            if (c == 0 || (c + 1) % 16 == 0 || c + 1 == chunks)
            {
                log($"calibration chunk {c + 1}/{chunks} [{clock.Elapsed.TotalSeconds:F1} s]");
            }
        }

        statistics.Flush();
        var importance = statistics.Entries.Values.Where(entry => entry.Counts.Any(count => count > 0))
            .ToDictionary(entry => entry.Weight, entry => entry.Importance(), StringComparer.Ordinal);
        log($"importance matrix: {importance.Count} weight(s) from {chunks} x {Chunk} tokens [{clock.Elapsed.TotalSeconds:F1} s]");
        return new ImportanceCalibrationResult
        {
            Text = Path.GetFileName(TextPath),
            Sha256 = Convert.ToHexStringLower(SHA256.HashData(bytes)),
            Chunks = chunks,
            Chunk = Chunk,
            Device = deviceName,
            Importance = importance,
        };
    }

    /// <summary>The provider and device index of a device spec.</summary>
    /// <param name="providers">The registered providers.</param>
    /// <param name="spec"><c>provider:index</c>, or <see cref="AutoDevice"/>: the first CUDA device when CUDA is available, else <c>cpu:0</c>.</param>
    /// <returns>The provider and the index.</returns>
    /// <exception cref="InvalidOperationException">The spec is malformed or names an unavailable provider.</exception>
    public static (IExecutionProvider Provider, int Index) ResolveDevice(ExecutionProviderCatalog providers, string spec)
    {
        ArgumentNullException.ThrowIfNull(providers);
        ArgumentNullException.ThrowIfNull(spec);
        if (spec == AutoDevice)
        {
            return providers.TryFind("cuda", out var cuda) && cuda.GetDevices().Count > 0 ? (cuda, 0)
                : providers.TryFind("cpu", out var cpu) ? (cpu, 0)
                : throw new InvalidOperationException("No CPU provider is registered.");
        }

        var colon = spec.LastIndexOf(':');
        if (colon <= 0 || !int.TryParse(spec.AsSpan(colon + 1), System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out var index))
        {
            throw new InvalidOperationException($"'{spec}' is not a calibration device; expected provider:index (cpu:0, cuda:0) or {AutoDevice}.");
        }

        var name = spec[..colon];
        return providers.TryFind(name, out var provider) ? (provider, index)
            : throw new InvalidOperationException($"The calibration device's provider '{name}' is not available: "
                + string.Join("; ", providers.Discover().Select(found => $"{found.Provider.Name}: {(found.Availability.IsAvailable ? "available" : found.Availability.Reason)}")));
    }
}
