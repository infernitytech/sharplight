using Sharplight.Llm;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>Feeds precomputed embedding rows to a decoder session, as the speech synthesizers' backbones take them.</summary>
internal static class SpeechSessionRows
{
    /// <summary>Runs <paramref name="count"/> embedding rows through <paramref name="session"/> at its current position and returns the last row's logits.</summary>
    /// <param name="session">The decoder session.</param>
    /// <param name="rows">The input embedding rows.</param>
    /// <param name="count">The number of rows.</param>
    internal static float[] Process(InferenceSession session, float[] rows, int count)
    {
        var prompt = new MultimodalPrompt
        {
            Tokens = new int[count],
            ImageIndex = new int[count],
            ImageRow = [.. Enumerable.Range(0, count)],
            Positions = [.. Enumerable.Range(session.RopePosition, count)],
            PositionAxes = 1,
            NextPosition = session.RopePosition + count,
        };
        return session.Process(prompt, [rows]);
    }
}
