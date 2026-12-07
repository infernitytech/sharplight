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
    internal static float[] Process(InferenceSession session, float[] rows, int count) => Process(session, rows, count, session.RopePosition);

    /// <summary>Runs <paramref name="count"/> embedding rows through <paramref name="session"/> at the 1-D positions from <paramref name="start"/> on.</summary>
    /// <param name="session">The decoder session.</param>
    /// <param name="rows">The input embedding rows.</param>
    /// <param name="count">The number of rows.</param>
    /// <param name="start">The rotary position of the first row.</param>
    internal static float[] Process(InferenceSession session, float[] rows, int count, int start)
        => Process(session, rows, count, [.. Enumerable.Range(start, count)], 1, start + count);

    /// <summary>Runs <paramref name="count"/> embedding rows through <paramref name="session"/> at explicit (possibly multi-axis) rotary positions.</summary>
    /// <param name="session">The decoder session.</param>
    /// <param name="rows">The input embedding rows.</param>
    /// <param name="count">The number of rows.</param>
    /// <param name="positions">The rotary positions, <paramref name="axes"/> per row (<see cref="MultimodalPrompt.Positions"/>).</param>
    /// <param name="axes">The position axes (1, or <see cref="DecoderHyperParameters.MRopeAxes"/> for M-RoPE).</param>
    /// <param name="next">The position of the row after these.</param>
    internal static float[] Process(InferenceSession session, float[] rows, int count, int[] positions, int axes, int next)
    {
        var prompt = new MultimodalPrompt
        {
            Tokens = new int[count],
            ImageIndex = new int[count],
            ImageRow = [.. Enumerable.Range(0, count)],
            Positions = positions,
            PositionAxes = axes,
            NextPosition = next,
        };
        return session.Process(prompt, [rows]);
    }
}
