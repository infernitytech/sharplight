using Sharplight.Llm;

namespace Sharplight.Speech;

/// <summary>
/// Greedy transducer decoding on the host (RNN-T and the token-and-duration transducer, TDT), as NeMo and transformers decode: at the current
/// encoder row the joint network scores the tokens (and, for TDT, the durations); a token other than blank is emitted and advances the
/// prediction network; the row advances by one on blank (RNN-T) or by the predicted duration (TDT, at least one row on blank). A row emits at
/// most <see cref="FrameDecodingSettings.MaxSymbolsPerStep"/> tokens before the decoding moves on.
/// </summary>
internal static class TransducerDecoding
{
    /// <summary>Decodes the projected encoder rows of one window.</summary>
    /// <param name="network">The prediction and joint networks.</param>
    /// <param name="settings">The decoding settings.</param>
    /// <param name="rows">The projected encoder rows, row-major [count, <see cref="TransducerNetwork.Width"/>].</param>
    /// <param name="cancellationToken">Stops between steps.</param>
    public static List<AlignedToken> Greedy(TransducerNetwork network, FrameDecodingSettings settings, ReadOnlySpan<float> rows, CancellationToken cancellationToken)
    {
        network.Reset(settings.Blank);
        int skip = 0;
        var tokens = new List<AlignedToken>();
        Continue(network, settings, rows, 0, ref skip, tokens, cancellationToken);
        return tokens;
    }

    /// <summary>
    /// Decodes the next rows of a stream, continuing from the prediction network's state after the previous rows (after <see cref="TransducerNetwork.Reset"/>
    /// for the first ones): the same tokens as <see cref="Greedy"/> over all rows at once, since a row's decoding never looks at later rows.
    /// </summary>
    /// <param name="network">The prediction and joint networks, in the state the previous rows left.</param>
    /// <param name="settings">The decoding settings.</param>
    /// <param name="rows">The new projected encoder rows, row-major [count, <see cref="TransducerNetwork.Width"/>].</param>
    /// <param name="firstRow">The stream row of the first new row (the tokens' <see cref="AlignedToken.Row"/> count from the stream's start).</param>
    /// <param name="skip">Rows a TDT duration jumped past the previous rows (0 at the start); updated for the next call.</param>
    /// <param name="tokens">Receives the decoded tokens (appended; live streams pass the same list every step, #1563).</param>
    /// <param name="cancellationToken">Stops between steps.</param>
    public static void Continue(TransducerNetwork network, FrameDecodingSettings settings, ReadOnlySpan<float> rows, int firstRow, ref int skip,
        List<AlignedToken> tokens, CancellationToken cancellationToken)
    {
        int width = network.Width;
        int count = rows.Length / width;
        int durations = settings.Decoding == "tdt" ? settings.Durations.Length : 0;
        int vocabulary = network.Outputs - durations;
        int row = skip;
        int symbols = 0;
        while (row < count)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var logits = network.Joint(rows.Slice(row * width, width));
            var tokenLogits = logits.AsSpan(0, vocabulary);
            int token = Sampler.ArgMax(tokenLogits);
            int advance;
            if (durations > 0)
            {
                advance = settings.Durations[Sampler.ArgMax(logits.AsSpan(vocabulary, durations))];
                if (token == settings.Blank && advance == 0)
                {
                    advance = 1;
                }
            }
            else
            {
                advance = token == settings.Blank ? 1 : 0;
            }

            if (token != settings.Blank)
            {
                tokens.Add(new AlignedToken(token, firstRow + row, Math.Max(advance, 1), (float)LogProbabilities.Of(tokenLogits, token)));
                network.Predict(token);
            }

            // Too many tokens at one row: move on (NeMo's max_symbols_per_step).
            symbols = advance == 0 ? symbols + 1 : 0;
            if (symbols >= settings.MaxSymbolsPerStep)
            {
                advance = 1;
                symbols = 0;
            }

            row += advance;
        }

        skip = row - count;
    }

}
