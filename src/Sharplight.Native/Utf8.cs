using System.Runtime.InteropServices;
using System.Text;

namespace Sharplight.Native;

/// <summary>Strings across the boundary: UTF-8, NUL terminated.</summary>
internal static unsafe class Utf8
{
    private static readonly UTF8Encoding s_strict = new(false, throwOnInvalidBytes: true);

    /// <summary>Reads an argument; null for NULL.</summary>
    /// <param name="text">The bytes.</param>
    /// <param name="name">The argument's name, for the error.</param>
    public static string? Read(byte* text, string name)
    {
        if (text == null)
        {
            return null;
        }

        try
        {
            return s_strict.GetString(MemoryMarshal.CreateReadOnlySpanFromNullTerminated(text));
        }
        catch (DecoderFallbackException)
        {
            throw NativeApiException.InvalidArgument($"{name} is not valid UTF-8.");
        }
    }

    /// <summary>Bytes of <paramref name="text"/> including the terminator.</summary>
    public static int SizeOf(string text) => Encoding.UTF8.GetByteCount(text) + 1;

    /// <summary>Writes <paramref name="text"/> with its terminator; a NUL inside it, which would end it early, becomes a space.</summary>
    /// <returns>The bytes written.</returns>
    public static int Write(string text, byte* destination)
    {
        int size = SizeOf(text);
        var bytes = new Span<byte>(destination, size);
        Encoding.UTF8.GetBytes(text, bytes);
        bytes[..^1].Replace((byte)0, (byte)' ');
        bytes[^1] = 0;
        return size;
    }

    /// <summary>A copy of <paramref name="text"/> the caller releases with <c>sharplight_free</c> (<see cref="NativeMemory.Free"/>).</summary>
    public static byte* Allocate(string text)
    {
        var copy = (byte*)NativeMemory.Alloc((nuint)SizeOf(text));
        Write(text, copy);
        return copy;
    }
}
