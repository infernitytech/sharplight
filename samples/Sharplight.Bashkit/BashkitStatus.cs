namespace Sharplight.Bashkit;

/// <summary>Status codes of bashkit's C ABI v1 (<c>BASHKIT_*</c> in <c>bashkit.h</c>).</summary>
internal enum BashkitStatus : uint
{
    Ok = 0,
    InvalidArgument = 1,
    InvalidUtf8 = 2,
    InvalidConfig = 3,
    ExecutionError = 4,
    IoError = 5,
    Unsupported = 6,
    Cancelled = 7,
    Busy = 8,
    InternalError = 255,
}
