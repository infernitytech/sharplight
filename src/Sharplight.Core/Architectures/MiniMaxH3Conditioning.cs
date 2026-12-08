namespace Sharplight.Architectures;

/// <summary>The conditioning of one <see cref="MiniMaxH3VideoGenerator"/> request, in the denoiser graph's row order.</summary>
/// <param name="Sequence">The rows of the graph.</param>
/// <param name="Positions">Every row's rotary position [rows · 3].</param>
/// <param name="Context">The text encoder's states in the graph's text row order [text rows, D].</param>
/// <param name="ConditionRows">The conditioning video rows (keyframes, reference pictures and videos), or empty.</param>
/// <param name="AudioConditionRows">The conditioning audio rows (reference sound), or empty.</param>
internal sealed record MiniMaxH3Conditioning(MiniMaxH3Sequence Sequence, float[] Positions, float[] Context, float[] ConditionRows, float[] AudioConditionRows);
