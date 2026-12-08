namespace Sharplight.WebGpu.Interop;

/// <summary>
/// The outcome of one asynchronous webgpu.h request. The request's callback fills it through a <see cref="System.Runtime.InteropServices.GCHandle"/>
/// passed as <c>userdata1</c>; the caller then reads it after waiting for the future.
/// </summary>
internal sealed class WgpuCallbackResult
{
    private volatile bool _completed;

    /// <summary>True once the callback ran.</summary>
    public bool Completed => _completed;

    /// <summary>The callback's status enum, as an integer (1 is success for every request kind).</summary>
    public int Status { get; private set; }

    /// <summary>The object the request produced (adapter or device), or 0.</summary>
    public nint Handle { get; private set; }

    /// <summary>The <see cref="WgpuErrorType"/> of a popped error scope.</summary>
    public WgpuErrorType ErrorType { get; private set; }

    /// <summary>The callback's message text, or null.</summary>
    public string? Message { get; private set; }

    /// <summary>Records the outcome and marks the request completed.</summary>
    /// <param name="status">The status value.</param>
    /// <param name="handle">The produced object, or 0.</param>
    /// <param name="errorType">The error type, for error scopes.</param>
    /// <param name="message">The message text.</param>
    public void Complete(int status, nint handle, WgpuErrorType errorType, string? message)
    {
        Status = status;
        Handle = handle;
        ErrorType = errorType;
        Message = message;
        _completed = true;
    }
}
