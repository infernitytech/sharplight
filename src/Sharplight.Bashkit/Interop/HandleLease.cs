namespace Sharplight.Bashkit.Interop;

/// <summary>Holds a reference on a <see cref="BashkitHandle"/> for one native call, so a concurrent Dispose frees it only afterwards.</summary>
internal readonly struct HandleLease : IDisposable
{
    private readonly BashkitHandle _owner;

    public HandleLease(BashkitHandle owner)
    {
        bool added = false;
        owner.DangerousAddRef(ref added);
        _owner = owner;
        Handle = owner.DangerousGetHandle();
    }

    public IntPtr Handle { get; }

    public void Dispose() => _owner.DangerousRelease();
}
