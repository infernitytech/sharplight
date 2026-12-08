namespace Sharplight.Bashkit;

/// <summary>A bashkit C ABI call failed (not a nonzero shell exit code, which is a normal <see cref="BashkitExecution"/>).</summary>
internal sealed class BashkitException : Exception
{
    public BashkitException(BashkitStatus status, string message)
        : base($"bashkit: {status}: {message}")
    {
        Status = status;
    }

    /// <summary>The ABI status of the failed call.</summary>
    public BashkitStatus Status { get; }
}
