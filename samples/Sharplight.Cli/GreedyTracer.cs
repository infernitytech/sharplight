using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Sharplight.Samples;
using Sharplight.Tokenizers;

namespace Sharplight.Cli;

/// <summary>
/// Greedy decoding one token at a time straight through the session, for comparisons with llama.cpp
/// (<c>tests/Sharplight.Families.Tests/tools/llamacpp_greedy.c</c> prints the same fields): the prompt ids, the generated ids, the
/// smallest top-1 / top-2 logit margin and each step's runner-up with its gap, plus the rendered prompt text (with <c>--chat</c>) so the
/// reference can be fed exactly the same text. Lowest ids win exact ties, as the reference's scan does.
/// </summary>
internal static class GreedyTracer
{
    public static void Run(LoadedModel loaded, GenerationSettings settings, string outputPath, TextWriter output, TextWriter log, CancellationToken cancellationToken)
    {
        var tokenizer = loaded.Model.Tokenizer;
        string text = settings.UseChatTemplate ? TextGenerator.RenderChat(loaded, settings.Prompt) : settings.Prompt;
        int[] prompt = tokenizer.Encode(text, addSpecial: !settings.UseChatTemplate, parseSpecial: true);
        if (loaded.Session.ReasoningEfforts is { } efforts)
        {
            loaded.Session.SteeringScale = efforts.TryGetScale(settings.ReasoningEffort, out float scale) ? scale
                : throw new SampleException($"Unknown reasoning effort '{settings.ReasoningEffort}'; the model knows {string.Join(", ", efforts.Names)}.");
        }

        // Streamed like generation: a per-token Decode([id]) would strip every token's ▁ space as the text's dummy prefix (#524).
        var decoder = new StreamingDecoder(tokenizer);
        var ids = new List<int>();
        var gaps = new List<object[]>();
        float margin = float.MaxValue;
        var sw = Stopwatch.StartNew();
        TimeSpan prefill = default;
        // Diagnostics (#125): SHARPLIGHT_TRACE_IDS=<id,id,...> feeds these ids instead of the greedy ones (teacher forcing, so two
        // runtimes are compared on the same history); SHARPLIGHT_TRACE_LOGITS=<file> stores every step's logits as raw float32.
        int[]? forced = Environment.GetEnvironmentVariable("SHARPLIGHT_TRACE_IDS") is { Length: > 0 } forceList
            ? [.. forceList.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse)]
            : null;
        using var logitsOut = Environment.GetEnvironmentVariable("SHARPLIGHT_TRACE_LOGITS") is { Length: > 0 } logitsPath ? File.Create(logitsPath) : null;
        float[] logits = loaded.Session.Process(prompt);
        for (int step = 0; step < settings.MaxNewTokens; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (step == 0)
            {
                prefill = sw.Elapsed;
            }

            int best = 0;
            for (int v = 1; v < logits.Length; v++)
            {
                if (logits[v] > logits[best])
                {
                    best = v;
                }
            }

            int second = best == 0 ? 1 : 0;
            for (int v = 0; v < logits.Length; v++)
            {
                if (v != best && logits[v] > logits[second])
                {
                    second = v;
                }
            }

            float gap = logits[best] - logits[second];
            margin = Math.Min(margin, gap);
            ids.Add(best);
            gaps.Add([second, MathF.Round(gap, 4)]);
            output.Write(decoder.Push(best));
            logitsOut?.Write(MemoryMarshal.AsBytes(logits.AsSpan()));
            if (forced is not null && step < forced.Length)
            {
                best = forced[step];
            }

            if (step + 1 < settings.MaxNewTokens)
            {
                logits = loaded.Session.Process([best]);
            }
        }

        output.Write(decoder.Flush());
        output.WriteLine();
        var total = sw.Elapsed;
        log.WriteLine($"prompt: {prompt.Length} tok in {prefill.TotalMilliseconds:F0} ms | generated: {ids.Count} tok, "
            + $"{Math.Max(0, ids.Count - 1) / Math.Max(1e-9, (total - prefill).TotalSeconds):F2} tok/s");
        var trace = new Dictionary<string, object>
        {
            ["prompt"] = prompt,
            ["ids"] = ids,
            ["margin"] = margin,
            ["gaps"] = gaps,
            ["text"] = text,
        };
        File.WriteAllText(outputPath, JsonSerializer.Serialize(trace));
    }
}
