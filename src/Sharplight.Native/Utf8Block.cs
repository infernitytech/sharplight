namespace Sharplight.Native;

/// <summary>Helpers for laying UTF-8 strings out in one native block.</summary>
internal static unsafe class Utf8Block
{
    /// <summary>Writes <paramref name="text"/> at <paramref name="next"/> as a UTF-8 string with its terminator and advances the cursor past it.</summary>
    /// <param name="text">The text, or null.</param>
    /// <param name="next">The write cursor.</param>
    /// <returns>The start of the written string, or null when <paramref name="text"/> is null.</returns>
    public static byte* Put(string? text, ref byte* next)
    {
        if (text is null)
        {
            return null;
        }

        var start = next;
        next += Utf8.Write(text, start);
        return start;
    }
}
