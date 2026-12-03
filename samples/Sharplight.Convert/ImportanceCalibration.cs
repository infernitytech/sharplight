using System.Diagnostics;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Tasks;

namespace Sharplight.Convert;

/// <summary>
/// llama-imatrix's calibration pass on a device (the CPU by default; on CUDA / Vulkan the statistics are summed on the GPU and flushed at
/// the end, <see cref="MatMulInputStatistics.Flush"/>): the text's tokens (special tokens added as llama-imatrix does) are cut into chunks of
/// <c>chunk</c> tokens, each run as a fresh context in one prompt pass (the first token replaced by BOS when the tokenizer adds one), and the
/// rows every product multiplies are collected (<see cref="MatMulInputStatistics"/>): every layer weight and expert bank, the output head and
/// token embedding only with <c>processOutput</c>; plain matmuls of fewer than 16 rows are skipped, as llama-imatrix does.
/// </summary>
internal static class ImportanceCalibration
{
    /// <summary>The statistics, with the number of chunks they were collected over. <paramref name="cancellationToken"/> (Ctrl+C) cancels the
    /// model's load and compilations and stops between chunks.</summary>
    public static (MatMulInputStatistics Statistics, int Chunks) Collect(SampleRuntime runtime, string package, string textFile, int chunk, int maxChunks,
        bool processOutput, int threads, DeviceSpec deviceSpec, TextWriter output, CancellationToken cancellationToken)
    {
        if (!File.Exists(textFile))
        {
            throw new SampleException($"Calibration text '{textFile}' not found.", ExitCodes.UsageError);
        }

        if (chunk < 16)
        {
            throw new SampleException("--chunk must be at least 16 tokens.", ExitCodes.UsageError);
        }

        var statistics = new MatMulInputStatistics
        {
            Filter = name => name.StartsWith("layers.", StringComparison.Ordinal)
                || (processOutput && name is "lm_head.weight" or "token_embedding.weight"),
            MinRows = 16,
        };
        var options = new DeviceOptions { MatMulInputStatistics = statistics };
        if (threads > 0)
        {
            options.Threads = threads;
        }

        using var device = new DeviceOpener(runtime.Providers).Open(deviceSpec, options);
        using var model = new LlmModel(TaskModel.Load(runtime.Loader, new LlmLoadOptions
        {
            ModelPath = package,
            Devices = [new DeviceSlot { Device = device }],
            ContextLength = chunk,
            MaxBatchTokens = chunk,
            CancellationToken = cancellationToken,
        }));
        var tokenizer = model.Tokenizer;
        var tokens = tokenizer.Encode(File.ReadAllText(textFile), addSpecial: true, parseSpecial: false);
        int available = tokens.Length / chunk;
        if (available < 1)
        {
            throw new SampleException($"The calibration text has {tokens.Length} tokens, fewer than one chunk of {chunk}.", ExitCodes.InvalidInput);
        }

        int chunks = maxChunks > 0 ? Math.Min(maxChunks, available) : available;
        output.WriteLine($"Calibration on {deviceSpec}: {tokens.Length} tokens, {chunks} chunk(s) of {chunk}{(tokenizer.AddBos && tokenizer.BosId is not null ? ", each starting with BOS" : "")}.");

        // Two slots: a single slot gets the session decoder (see PplBench); the steps fill slot 0 only.
        using var decoder = model.CreateBatchDecoder(2, chunk, maxLogitsRows: processOutput ? chunk : 1, kvCacheTokens: 0);
        int step = decoder.MaxBatchTokens;
        var clock = Stopwatch.StartNew();
        for (int c = 0; c < chunks; c++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var ids = tokens.AsSpan(c * chunk, chunk).ToArray();
            if (tokenizer.AddBos && tokenizer.BosId is { } bos)
            {
                ids[0] = bos;
            }

            decoder.Reset(0);
            for (int at = 0; at < chunk; at += step)
            {
                int n = Math.Min(step, chunk - at);
                decoder.Step([new SequenceInput(0, ids.AsMemory(at, n), true, LogitsRows: processOutput ? n : 1)]);
            }

            if (c == 0 || (c + 1) % 10 == 0 || c + 1 == chunks)
            {
                output.WriteLine($"  chunk {c + 1}/{chunks} [{clock.Elapsed.TotalSeconds:F1} s]");
            }
        }

        statistics.Flush();
        return (statistics, chunks);
    }
}
