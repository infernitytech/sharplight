namespace Sharplight.Bashkit;

/// <summary>
/// A bashkit call failed: an invalid configuration, a resource limit that stopped a script, a failing filesystem operation. A script
/// that ends with a nonzero exit code is not a failure; it is a normal <see cref="BashkitExecution"/>.
/// </summary>
public sealed class BashkitException : Exception
{
    /// <summary>Creates the exception of a failed call.</summary>
    /// <param name="status">The status the call returned.</param>
    /// <param name="message">bashkit's error text.</param>
    public BashkitException(BashkitStatus status, string message)
        : base($"bashkit: {status}: {message}")
    {
        Status = status;
    }

    internal BashkitException(BashkitStatus status, string message, Exception innerException)
        : base($"bashkit: {status}: {message}", innerException)
    {
        Status = status;
    }

    /// <summary>The status of the failed call.</summary>
    public BashkitStatus Status { get; }
}
