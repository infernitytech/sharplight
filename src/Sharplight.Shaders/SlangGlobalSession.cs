using System.Runtime.InteropServices;
using SlangShaderSharp;

namespace Sharplight.Shaders;

/// <summary>
/// A Slang global session (the core module and its caches, ~190 MB of native memory) held as a raw COM pointer, so it is released when
/// <see cref="Dispose"/> says, not when a finalizer runs (#640). Not thread-safe: one per <see cref="SlangWorkerPool"/> worker.
/// </summary>
internal sealed unsafe partial class SlangGlobalSession : IDisposable
{
    // Slots of slang::IGlobalSession's vtable (slang.h; IUnknown takes 0-2).
    private const int FindProfileSlot = 4;

    private void* _session;

    private SlangGlobalSession(void* session)
    {
        _session = session;
    }

    /// <summary>The native <c>slang::IGlobalSession*</c>; valid until <see cref="Dispose"/>.</summary>
    public void* Pointer => _session is not null ? _session : throw new ObjectDisposedException(nameof(SlangGlobalSession));

    /// <summary>Creates a global session.</summary>
    /// <exception cref="InvalidOperationException">Slang does not create it.</exception>
    public static SlangGlobalSession Create()
    {
        void* session = null;
        int result = CreateGlobalSession(Slang.ApiVersion, &session);
        if (result < 0 || session is null)
        {
            throw new InvalidOperationException($"Failed to create Slang global session ({new SlangResult(result)}).");
        }

        return new SlangGlobalSession(session);
    }

    /// <summary>The profile named <paramref name="name"/> (e.g. <c>spirv_1_6</c>).</summary>
    public SlangProfileID FindProfile(string name)
    {
        void* session = Pointer;
        nint text = Marshal.StringToCoTaskMemUTF8(name);
        try
        {
            return ((delegate* unmanaged[MemberFunction]<void*, byte*, SlangProfileID>)(*(void***)session)[FindProfileSlot])(session, (byte*)text);
        }
        finally
        {
            Marshal.FreeCoTaskMem(text);
        }
    }

    /// <summary>Releases the session; sessions created from it must be released first.</summary>
    public void Dispose()
    {
        if (_session is not null)
        {
            Marshal.Release((nint)_session);
            _session = null;
        }
    }

    [LibraryImport("slang-compiler", EntryPoint = "slang_createGlobalSession")]
    private static partial int CreateGlobalSession(nint apiVersion, void** session);
}
