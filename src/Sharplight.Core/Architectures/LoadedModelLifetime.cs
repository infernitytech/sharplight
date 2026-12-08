namespace Sharplight.Architectures;

/// <summary>The disposal of chat speech models that load their weights lazily on a background task.</summary>
internal static class LoadedModelLifetime
{
    /// <summary>
    /// Marks the owner disposed (once; later calls return at once) and releases the loaded models: a load still running is released when it ends.
    /// </summary>
    /// <param name="gate">The owner's lock guarding <paramref name="disposed"/> and <paramref name="loadTask"/>.</param>
    /// <param name="disposed">The owner's disposed flag.</param>
    /// <param name="loadTask">The owner's load task, or null when nothing was requested yet; read under <paramref name="gate"/>.</param>
    public static void Dispose<T>(Lock gate, ref bool disposed, in Task<T>? loadTask)
        where T : IDisposable
    {
        Task<T>? load;
        lock (gate)
        {
            if (disposed)
            {
                return;
            }

            disposed = true;
            load = loadTask;
        }

        // A load still running is released when it ends.
        load?.ContinueWith(t =>
        {
            if (t.IsCompletedSuccessfully)
            {
                t.Result.Dispose();
            }
        }, CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default);
    }
}
