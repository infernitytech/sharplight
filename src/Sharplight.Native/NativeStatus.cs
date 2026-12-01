namespace Sharplight.Native;

/// <summary><c>sharplight_status</c>.</summary>
internal enum NativeStatus
{
    Ok = 0,
    InvalidArgument = 1,
    AbiMismatch = 2,
    InvalidState = 3,
    File = 4,
    ModelUnsupported = 5,
    OutOfMemory = 6,
    DeviceLost = 7,
    Cancelled = 8,
    Internal = 9,
}
