namespace Sharplight.Native;

/// <summary>
/// The host's output allocator of one call (#1518, docs/c-api.md "Output buffers"), or none: the large arrays of the result (audio samples, image
/// pixels, embedding values) reserved with <see cref="NativeBlock.ReserveOutput{T}(int)"/> go into memory it returns instead of the result's block.
/// </summary>
internal readonly unsafe struct NativeOutput
{
    private readonly delegate* unmanaged[Cdecl]<void*, nuint, nuint, void*> _allocate;
    private readonly void* _userData;

    private NativeOutput(delegate* unmanaged[Cdecl]<void*, nuint, nuint, void*> allocate, void* userData)
    {
        _allocate = allocate;
        _userData = userData;
    }

    /// <summary>No allocator: everything stays in the result's one allocation.</summary>
    public static NativeOutput None => default;

    /// <summary>The host gave an allocator.</summary>
    public bool IsSet => _allocate != null;

    /// <summary>Reads a <c>const sharplight_output_allocator *</c> field of an options struct (NULL = none); every value is checked here.</summary>
    /// <param name="allocator">The pointer.</param>
    /// <param name="name">The field's name, for errors.</param>
    public static NativeOutput Read(NativeOutputAllocator* allocator, string name)
    {
        if (allocator == null)
        {
            return None;
        }

        // 1 MiB at most: a garbage size must not read through the host's memory. A newer header may append fields: they must be 0.
        uint size = allocator->StructSize;
        if (size < sizeof(NativeOutputAllocator) || size > 1 << 20)
        {
            throw NativeApiException.InvalidArgument($"{name}->struct_size {size} is not valid (sizeof(sharplight_output_allocator) is {sizeof(NativeOutputAllocator)}).");
        }

        if (new ReadOnlySpan<byte>(allocator, (int)size)[sizeof(NativeOutputAllocator)..].ContainsAnyExcept((byte)0))
        {
            throw NativeApiException.InvalidArgument($"{name} has fields this library (Sharplight {NativeVersion.Text}) does not know; it is older than the host's header.");
        }

        if (allocator->Reserved != 0)
        {
            throw NativeApiException.InvalidArgument($"{name}->reserved is not 0.");
        }

        if (allocator->Allocate == null)
        {
            throw NativeApiException.InvalidArgument($"{name}->allocate is NULL.");
        }

        return new NativeOutput(allocator->Allocate, allocator->UserData);
    }

    /// <summary>
    /// Asks the host for <paramref name="size"/> bytes aligned to <paramref name="alignment"/> (a callback: the API refuses calls meanwhile).
    /// NULL is <c>OUT_OF_MEMORY</c>, a misaligned pointer <c>INVALID_ARGUMENT</c>.
    /// </summary>
    public byte* Allocate(nuint size, nuint alignment)
    {
        void* memory;
        NativeCallbacks.Enter();
        try
        {
            memory = _allocate(_userData, size, alignment);
        }
        finally
        {
            NativeCallbacks.Exit();
        }

        if (memory == null)
        {
            throw new NativeApiException(NativeStatus.OutOfMemory, $"The output allocator returned NULL for {size} bytes.");
        }

        if ((nuint)memory % alignment != 0)
        {
            throw NativeApiException.InvalidArgument($"The output allocator returned memory that is not aligned to {alignment} bytes.");
        }

        return (byte*)memory;
    }
}
