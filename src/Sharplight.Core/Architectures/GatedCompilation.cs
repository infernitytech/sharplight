namespace Sharplight.Architectures;

/// <summary>The warm-up of the model predictors that compile their graphs on the first request.</summary>
internal static class GatedCompilation
{
    /// <summary>
    /// Runs <paramref name="compile"/> on the thread pool while holding <paramref name="gate"/>, so a warm-up and a request never compile at the same time
    /// and the caller's thread is not blocked by the compilation.
    /// </summary>
    /// <param name="gate">The predictor's gate; released again whatever the outcome.</param>
    /// <param name="compile">The compilation, called with <paramref name="cancellationToken"/>.</param>
    /// <param name="cancellationToken">Cancels waiting for the gate and the start of the compilation.</param>
    public static async Task RunAsync(SemaphoreSlim gate, Action<CancellationToken> compile, CancellationToken cancellationToken)
    {
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await Task.Run(() => compile(cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            gate.Release();
        }
    }
}
