namespace Sharplight.Bashkit.Interop;

/// <summary>The managed side of one streamed run's output callback: the receiver and the exception it threw, if any.</summary>
internal sealed class OutputRelay
{
    public OutputRelay(BashkitOutput output)
    {
        Output = output;
    }

    public BashkitOutput Output { get; }

    public Exception? Error { get; set; }
}
