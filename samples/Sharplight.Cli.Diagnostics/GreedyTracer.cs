using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.Cli.Diagnostics;

/// <summary>
/// Greedy decoding one token at a time straight through the session, for comparisons with llama.cpp
/// (<c>tests/Sharplight.Families.Tests/tools/llamacpp_greedy.c</c> prints the same fields): the prompt ids, the generated ids, the
/// smallest top-1 / top-2 logit margin and each step's runner-up with its gap, plus the rendered prompt text (with <c>--chat</c>) so the
/// reference can be fed exactly the same text, and the devices with their CPU kernel tier. Lowest ids win exact ties, as the reference's scan does. With <c>--image</c> the prompt is the
/// chat template's with the images (<c>mtmd_greedy.c</c> is the reference) and the prompt ids hold the image rows as the placeholder id.
/// </summary>
internal static class GreedyTracer
{
    /// <summary>Compiles a single-sequence session of <paramref name="graph"/>, decodes greedily on it and writes the trace to <paramref name="outputPath"/>.</summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="graph">The decode graph (<see cref="Models.WellKnown.DecodeMultimodalGraph"/> for a trace with images).</param>
    /// <param name="settings">Prompt and length.</param>
    /// <param name="images">Images of the prompt (none: a text prompt).</param>
    /// <param name="devices">The devices the model runs on, written to the trace with their CPU kernel tier.</param>
    /// <param name="outputPath">The JSON trace.</param>
    /// <param name="output">Receives the generated text.</param>
    /// <param name="log">Receives the timing line.</param>
    /// <param name="cancellationToken">Stops between steps.</param>
    public static void Run(LlmModel model, string graph, GreedyTraceSettings settings, IReadOnlyList<RgbImage> images, IReadOnlyList<DeviceInfo> devices,
        string outputPath, TextWriter output, TextWriter log, CancellationToken cancellationToken)
    {
        var tokenizer = model.Tokenizer;
        using var vision = images.Count > 0 ? model.CreateVisionEncoder() : null;
        string text = settings.RenderPrompt(vision?.ImageToken);
        using var session = model.CreateSession(graph);
        int[] prompt;
        Func<float[]> prefillPrompt;
        if (vision is null)
        {
            prompt = tokenizer.Encode(text, addSpecial: settings.AddSpecialTokens, parseSpecial: true);
            prefillPrompt = () => session.Process(prompt);
        }
        else
        {
            var tokens = tokenizer.Encode(vision.Parameters.WithImageTokens(text), addSpecial: true, parseSpecial: true);
            var preprocessed = images.Select(vision.Preprocess).ToList();
            var embeddings = preprocessed.Select(vision.EncodeToArray).ToList();
            var context = new MultimodalContext(model.Definition,
                t => tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [var id] ? id : null);
            var architecture = vision.Multimodal ?? throw new SampleException("The model has no multimodal prompt assembly.");
            var assembled = architecture.Assemble(context, tokens, preprocessed, 0);
            prompt = assembled.Tokens;
            prefillPrompt = () => session.Process(assembled, embeddings);
        }

        if (session.ReasoningEfforts is { } efforts)
        {
            session.SteeringScale = efforts.TryGetScale(settings.ReasoningEffort, out float scale) ? scale
                : throw new SampleException($"Unknown reasoning effort '{settings.ReasoningEffort}'; the model knows {string.Join(", ", efforts.Names)}.");
        }

        // Streamed like generation: a per-token Decode([id]) would strip every token's ▁ space as the text's dummy prefix (#524).
        var decoder = new StreamingDecoder(tokenizer);
        var ids = new List<int>();
        var gaps = new List<(int Token, float Gap)>();
        float margin = float.MaxValue;
        var sw = Stopwatch.StartNew();
        TimeSpan prefill = default;
        // Diagnostics (#125): SHARPLIGHT_TRACE_IDS=<id,id,...> feeds these ids instead of the greedy ones (teacher forcing, so two
        // runtimes are compared on the same history); SHARPLIGHT_TRACE_LOGITS=<file> stores every step's logits as raw float32.
        int[]? forced = Environment.GetEnvironmentVariable("SHARPLIGHT_TRACE_IDS") is { Length: > 0 } forceList
            ? [.. forceList.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Select(int.Parse)]
            : null;
        using var logitsOut = Environment.GetEnvironmentVariable("SHARPLIGHT_TRACE_LOGITS") is { Length: > 0 } logitsPath ? File.Create(logitsPath) : null;
        float[] logits = prefillPrompt();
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
            gaps.Add((second, MathF.Round(gap, 4)));
            output.Write(decoder.Push(best));
            logitsOut?.Write(MemoryMarshal.AsBytes(logits.AsSpan()));
            if (forced is not null && step < forced.Length)
            {
                best = forced[step];
            }

            if (step + 1 < settings.MaxNewTokens)
            {
                logits = session.Process([best]);
            }
        }

        output.Write(decoder.Flush());
        output.WriteLine();
        var total = sw.Elapsed;
        log.WriteLine($"prompt: {prompt.Length} tok in {prefill.TotalMilliseconds:F0} ms | generated: {ids.Count} tok, "
            + $"{Math.Max(0, ids.Count - 1) / Math.Max(1e-9, (total - prefill).TotalSeconds):F2} tok/s");
        WriteTrace(outputPath, prompt, ids, margin, gaps, text, devices);
    }

    private static void WriteTrace(string path, int[] prompt, List<int> ids, float margin, List<(int Token, float Gap)> gaps, string text,
        IReadOnlyList<DeviceInfo> devices)
    {
        using var stream = File.Create(path);
        using var json = new Utf8JsonWriter(stream);
        json.WriteStartObject();
        WriteIds(json, "prompt", prompt);
        WriteIds(json, "ids", ids);
        json.WriteNumber("margin", margin);
        json.WriteStartArray("gaps");
        foreach (var (token, gap) in gaps)
        {
            json.WriteStartArray();
            json.WriteNumberValue(token);
            json.WriteNumberValue(gap);
            json.WriteEndArray();
        }

        json.WriteEndArray();
        json.WriteString("text", text);
        // What ran: CPU kernel tiers round int-dot products differently (#897), so traces of one host can differ by the tier alone.
        json.WriteStartArray("devices");
        foreach (var info in devices)
        {
            json.WriteStartObject();
            json.WriteString("provider", info.Provider);
            json.WriteString("name", info.Name);
            foreach (string key in (string[])["isa", "isa_detected"])
            {
                if (info.Capabilities.TryGetValue(key, out var value))
                {
                    json.WriteString(key, value);
                }
            }

            json.WriteEndObject();
        }

        json.WriteEndArray();
        json.WriteEndObject();
    }

    private static void WriteIds(Utf8JsonWriter json, string name, IEnumerable<int> ids)
    {
        json.WriteStartArray(name);
        foreach (int id in ids)
        {
            json.WriteNumberValue(id);
        }

        json.WriteEndArray();
    }
}
