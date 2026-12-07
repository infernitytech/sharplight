namespace Sharplight.Runtime;

/// <summary>Helpers for waiting on background tasks.</summary>
internal static class TaskWaiting
{
    /// <summary>Blocks until <paramref name="task"/> finishes and swallows its failure; for callers that are already failing with another exception.</summary>
    /// <param name="task">The task to wait for.</param>
    public static void WaitQuietly(Task task)
    {
        try
        {
            task.GetAwaiter().GetResult();
        }
        catch (Exception)
        {
            // The caller is already failing; this task's error would only hide the original one.
        }
    }
}
