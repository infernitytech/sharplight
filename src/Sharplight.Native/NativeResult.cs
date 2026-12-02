using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary>A result struct and its strings in one allocation (released with one <c>sharplight_free</c>).</summary>
internal static unsafe class NativeResult
{
    /// <summary>Allocates <typeparamref name="T"/> followed by <paramref name="strings"/>; <paramref name="fill"/> gets their pointers (null for null).</summary>
    public static T* Write<T>(string?[] strings, Func<nint[], T> fill)
        where T : unmanaged
    {
        int size = sizeof(T) + strings.Sum(text => text is null ? 0 : Utf8.SizeOf(text));
        var block = (byte*)NativeMemory.AllocZeroed((nuint)size);
        try
        {
            var pointers = new nint[strings.Length];
            byte* next = block + sizeof(T);
            for (int i = 0; i < strings.Length; i++)
            {
                if (strings[i] is { } text)
                {
                    pointers[i] = (nint)next;
                    next += Utf8.Write(text, next);
                }
            }

            *(T*)block = fill(pointers);
            return (T*)block;
        }
        catch
        {
            NativeMemory.Free(block);
            throw;
        }
    }
}
