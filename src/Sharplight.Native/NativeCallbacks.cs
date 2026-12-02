namespace Sharplight.Native;

/// <summary>Marks the threads that are inside a callback of the host, where the API refuses calls (except a few).</summary>
internal static class NativeCallbacks
{
    [ThreadStatic]
    private static int s_depth;

    /// <summary>The calling thread is inside a callback (of any engine).</summary>
    public static bool InCallback => s_depth > 0;

    /// <summary>Before calling the host.</summary>
    public static void Enter() => s_depth++;

    /// <summary>After the host's callback returned.</summary>
    public static void Exit() => s_depth--;
}
