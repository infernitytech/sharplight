using System.Collections;
using Sharplight.Models;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>
/// The recognition tasks of a decoder-only OCR model (<see cref="CanonicalKeys.RecognitionTasks"/>: <c>name=prompt</c> entries, the default first), as
/// <c>LanguageModelTextRecognizerFactory</c> reads them in the engine.
/// </summary>
internal static class RecognitionTasks
{
    /// <summary>The tasks by name with their prompts, in the model's order; empty when the metadata has none.</summary>
    /// <param name="metadata">The model's source metadata.</param>
    public static IReadOnlyList<KeyValuePair<string, string>> Read(IReadOnlyDictionary<string, object> metadata)
    {
        if (!metadata.TryGetValue(CanonicalKeys.RecognitionTasks, out var value) || value is string || value is not IEnumerable entries)
        {
            return [];
        }

        var tasks = new List<KeyValuePair<string, string>>();
        foreach (string entry in entries.Cast<object?>().Select(item => item?.ToString() ?? ""))
        {
            int at = entry.IndexOf('=', StringComparison.Ordinal);
            if (at > 0 && !tasks.Any(task => task.Key == entry[..at]))
            {
                tasks.Add(new(entry[..at], entry[(at + 1)..]));
            }
        }

        return tasks;
    }

    /// <summary>
    /// Whether a model with these graphs and metadata reads text from images: the engine's test (<c>LanguageModelTextRecognizerFactory.CanCreate</c>),
    /// a multimodal decode graph and a vision tower beside the recognition tasks.
    /// </summary>
    /// <param name="graphs">The model's graph names.</param>
    /// <param name="metadata">The model's source metadata.</param>
    public static bool Recognizes(IReadOnlySet<string> graphs, IReadOnlyDictionary<string, object> metadata)
        => graphs.Contains(WellKnown.DecodeMultimodalGraph) && graphs.Contains(WellKnown.VisionEncodeGraph) && Read(metadata).Count > 0;

    /// <summary>A task name for a choice list: "text" → "Text".</summary>
    /// <param name="task">The task name.</param>
    public static string Label(string task) => task.Length == 0 ? task : char.ToUpperInvariant(task[0]) + task[1..];
}
