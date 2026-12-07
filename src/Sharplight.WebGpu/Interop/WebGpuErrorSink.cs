namespace Sharplight.WebGpu.Interop;

/// <summary>
/// Collects what a device reports outside any call: uncaptured errors (reported once, on the next call) and device loss (sticky).
/// Written from native callback threads, read by <see cref="WebGpuContext"/>.
/// </summary>
internal sealed class WebGpuErrorSink
{
    private readonly Lock _gate = new();
    private string? _error;
    private string? _lost;

    /// <summary>Records an uncaptured error; the first one since the last <see cref="Take"/> wins.</summary>
    /// <param name="message">The error text.</param>
    public void Report(string message)
    {
        lock (_gate)
        {
            _error ??= message;
        }
    }

    /// <summary>Records the loss of the device; it stays reported.</summary>
    /// <param name="message">The loss text.</param>
    public void ReportLost(string message)
    {
        lock (_gate)
        {
            _lost ??= message;
        }
    }

    /// <summary>The pending failure (device loss, else the last uncaptured error, which is cleared), or null.</summary>
    public string? Take()
    {
        lock (_gate)
        {
            if (_lost is not null)
            {
                return _lost;
            }

            string? error = _error;
            _error = null;
            return error;
        }
    }
}
