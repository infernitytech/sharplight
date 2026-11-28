namespace Sharplight.Distributed.Transport;

/// <summary>One work completion: the slot it used, the bytes received and the verbs status (0 = success).</summary>
/// <param name="Slot">The send or receive slot.</param>
/// <param name="Length">Bytes received (receive completions).</param>
/// <param name="Status">The verbs work completion status (0 = success, 5 = flushed, 12 = retries exceeded, ...).</param>
internal readonly record struct RdmaCompletion(int Slot, int Length, int Status)
{
    /// <summary>Whether the work request succeeded.</summary>
    public bool Success => Status == 0;
}
