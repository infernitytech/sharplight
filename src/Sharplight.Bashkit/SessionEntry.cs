namespace Sharplight.Bashkit;

/// <summary>One path of a shell's virtual filesystem as a session capture lists it.</summary>
/// <param name="Type"><c>d</c> directory, <c>f</c> file, <c>l</c> symbolic link.</param>
/// <param name="Mode">The permission bits in octal (<c>644</c>).</param>
/// <param name="Size">The size in bytes.</param>
/// <param name="Path">The absolute path.</param>
/// <param name="Target">The target of a symbolic link, otherwise empty.</param>
internal readonly record struct SessionEntry(char Type, string Mode, long Size, string Path, string Target);
