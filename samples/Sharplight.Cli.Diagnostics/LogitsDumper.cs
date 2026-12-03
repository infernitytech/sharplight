using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Llm;

namespace Sharplight.Cli.Diagnostics;

/// <summary>Processes a prompt, prints its token ids and the most likely next tokens, and stores the raw last-token logits.</summary>
internal static class LogitsDumper
{
    private const int TopTokenCount = 5;

    /// <summary>Compiles a single-sequence session of <paramref name="graph"/> and processes <paramref name="prompt"/> on it.</summary>
    public static void Dump(LlmModel model, string graph, string prompt, string outputPath, TextWriter output)
    {
        var tokenizer = model.Tokenizer;
        var ids = tokenizer.Encode(prompt, addSpecial: true, parseSpecial: true);
        using var session = model.CreateSession(graph);
        float[] logits = session.Process(ids);
        File.WriteAllBytes(outputPath, MemoryMarshal.AsBytes<float>(logits).ToArray());

        output.WriteLine("ids: " + string.Join(",", ids));
        var best = Enumerable.Range(0, logits.Length)
            .OrderByDescending(id => logits[id])
            .Take(TopTokenCount);
        foreach (int id in best)
        {
            output.WriteLine($"  {id} {logits[id]:F4} {Encoding.UTF8.GetString(tokenizer.TokenBytes(id))}");
        }
    }
}
