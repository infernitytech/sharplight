namespace Sharplight.WebGpu;

/// <summary>A WebGPU call failed: a request was rejected, a shader did not compile, a validation error was captured or the device was lost.</summary>
public sealed class WebGpuException : Exception
{
    /// <summary>Creates the exception.</summary>
    /// <param name="message">What failed, with the native library's message text.</param>
    public WebGpuException(string message)
        : base(message)
    {
    }
}
