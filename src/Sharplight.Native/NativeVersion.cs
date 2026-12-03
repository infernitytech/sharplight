using System.Reflection;

namespace Sharplight.Native;

/// <summary>The versions the library reports.</summary>
internal static unsafe class NativeVersion
{
    /// <summary><c>SHARPLIGHT_ABI_VERSION</c>.</summary>
    public const uint Abi = 2;

    /// <summary>The Sharplight version with the commit.</summary>
    public static string Text { get; } = typeof(NativeVersion).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "unknown";

    /// <summary><see cref="Text"/> for the host; lives as long as the process.</summary>
    public static byte* Utf8Text { get; } = Utf8.Allocate(Text);
}
