using Microsoft.Win32.SafeHandles;

namespace Sharplight.Bashkit.Interop;

/// <summary>
/// Owns one <c>Bashkit*</c> instance. The SafeHandle reference count keeps <c>bashkit_free</c> from racing a running call
/// (the C ABI leaves that synchronization to the caller), while <c>bashkit_cancel</c> stays callable from any thread.
/// </summary>
internal sealed class BashkitHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public BashkitHandle()
        : base(ownsHandle: true)
    {
    }

    public BashkitHandle(IntPtr handle)
        : base(ownsHandle: true)
    {
        SetHandle(handle);
    }

    protected override bool ReleaseHandle()
    {
        BashkitNative.Free(handle);
        return true;
    }
}
