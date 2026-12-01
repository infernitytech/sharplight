namespace Sharplight.Native;

/// <summary>A failure with the status to report to the caller.</summary>
internal sealed class NativeApiException(NativeStatus status, string message) : Exception(message)
{
    public NativeStatus Status { get; } = status;

    public static NativeApiException InvalidArgument(string message) => new(NativeStatus.InvalidArgument, message);
}
