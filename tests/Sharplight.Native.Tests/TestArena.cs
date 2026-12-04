using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Sharplight.Native.Tests;

/// <summary>
/// A host's output allocator (#1518) for tests: hands out aligned pieces of one native block, counts the calls, and returns NULL when
/// <see cref="Refuse"/> is set. Its state lives in native memory, so the unmanaged callback reaches it through the user data pointer.
/// </summary>
internal sealed unsafe class TestArena : IDisposable
{
    private readonly State* _state;

    public TestArena(int capacity)
    {
        _state = (State*)NativeMemory.AllocZeroed((nuint)sizeof(State));
        _state->Memory = (byte*)NativeMemory.AlignedAlloc((nuint)capacity, 16);
        _state->Capacity = (nuint)capacity;
    }

    /// <summary>Calls of the allocator so far.</summary>
    public int Calls => _state->Calls;

    /// <summary>Makes the allocator return NULL.</summary>
    public bool Refuse
    {
        get => _state->Refuse != 0;
        set => _state->Refuse = value ? 1 : 0;
    }

    /// <summary>The <c>sharplight_output_allocator</c> of this arena.</summary>
    public NativeOutputAllocator Allocator() => new()
    {
        StructSize = (uint)sizeof(NativeOutputAllocator),
        Allocate = &Allocate,
        UserData = _state,
    };

    /// <summary><paramref name="bytes"/> bytes at <paramref name="pointer"/> lie in what the arena handed out.</summary>
    public bool Contains(void* pointer, long bytes)
        => (byte*)pointer >= _state->Memory && (byte*)pointer + bytes <= _state->Memory + _state->Used;

    public void Dispose()
    {
        NativeMemory.AlignedFree(_state->Memory);
        NativeMemory.Free(_state);
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static void* Allocate(void* userData, nuint size, nuint alignment)
    {
        var state = (State*)userData;
        state->Calls++;
        nuint at = (state->Used + alignment - 1) & ~(alignment - 1);
        if (state->Refuse != 0 || at + size > state->Capacity)
        {
            return null;
        }

        state->Used = at + size;
        return state->Memory + at;
    }

    private struct State
    {
        public byte* Memory;
        public nuint Capacity;
        public nuint Used;
        public int Calls;
        public int Refuse;
    }
}
