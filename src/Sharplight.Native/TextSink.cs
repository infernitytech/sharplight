using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary>
/// Passes the pieces of an answer to the host's text callback. Used on the thread of the <c>sharplight_model_chat</c> call only, so the
/// calls are serialized and none comes after the function returned.
/// </summary>
internal sealed unsafe class TextSink(delegate* unmanaged[Cdecl]<void*, byte*, void> callback, void* userData)
{
    private readonly delegate* unmanaged[Cdecl]<void*, byte*, void> _callback = callback;
    private readonly void* _userData = userData;

    /// <summary>Calls the host with <paramref name="text"/>.</summary>
    public void Send(string text)
    {
        byte* copy = Utf8.Allocate(text);
        NativeCallbacks.Enter();
        try
        {
            _callback(_userData, copy);
        }
        finally
        {
            NativeCallbacks.Exit();
            NativeMemory.Free(copy);
        }
    }
}
