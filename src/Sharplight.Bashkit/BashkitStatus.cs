namespace Sharplight.Bashkit;

/// <summary>Status codes of bashkit's C ABI v1 (<c>BASHKIT_*</c> in <c>bashkit.h</c>).</summary>
public enum BashkitStatus : uint
{
    /// <summary>The call succeeded.</summary>
    Ok = 0,

    /// <summary>An argument was invalid.</summary>
    InvalidArgument = 1,

    /// <summary>A script, path or configuration was not valid UTF-8.</summary>
    InvalidUtf8 = 2,

    /// <summary>The shell configuration was rejected.</summary>
    InvalidConfig = 3,

    /// <summary>The interpreter failed: a resource limit (commands, time, loop iterations, session limits) or a failing output callback.</summary>
    ExecutionError = 4,

    /// <summary>A virtual filesystem operation failed (missing file, read-only filesystem, a filesystem limit).</summary>
    IoError = 5,

    /// <summary>The library does not support the request (a capability that was not compiled in, another ABI version).</summary>
    Unsupported = 6,

    /// <summary>The run was cancelled.</summary>
    Cancelled = 7,

    /// <summary>The instance is busy (a blocking call from a callback).</summary>
    Busy = 8,

    /// <summary>An unexpected failure inside bashkit.</summary>
    InternalError = 255,
}
