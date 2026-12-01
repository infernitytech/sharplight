using System.Runtime.InteropServices;
using Microsoft.Extensions.Logging;

namespace Sharplight.Native;

/// <summary>
/// Where an engine's messages go: the host's callback, or stderr without one. <see cref="Close"/> waits for callbacks in progress, so
/// none runs after the engine is destroyed. Thread-safe.
/// </summary>
internal sealed unsafe class LogSink(delegate* unmanaged[Cdecl]<void*, int, byte*, byte*, void> callback, void* userData, LogLevel minimum)
{
    [ThreadStatic]
    private static int s_depth;

    private readonly delegate* unmanaged[Cdecl]<void*, int, byte*, byte*, void> _callback = callback;
    private readonly void* _userData = userData;
    private readonly Lock _lock = new();
    private readonly ManualResetEventSlim _idle = new(true);
    private int _running;
    private bool _closed;

    /// <summary>The calling thread is inside a log callback (of any engine).</summary>
    public static bool InCallback => s_depth > 0;

    public bool HasCallback => _callback != null;

    public bool IsEnabled(LogLevel level) => level != LogLevel.None && level >= minimum;

    public void Write(LogLevel level, string category, string message)
    {
        if (!IsEnabled(level))
        {
            return;
        }

        if (_callback == null)
        {
            // stderr of the runtime itself: another engine's callback must not receive this engine's messages.
            DiagnosticOutput.WriteToStandardError($"[sharplight] {level} {category}: {message}");
            return;
        }

        lock (_lock)
        {
            if (_closed)
            {
                return;
            }

            _running++;
            _idle.Reset();
        }

        byte* nativeCategory = null;
        byte* nativeMessage = null;
        s_depth++;
        try
        {
            nativeCategory = Utf8.Allocate(category);
            nativeMessage = Utf8.Allocate(message);
            _callback(_userData, NativeLevel(level), nativeCategory, nativeMessage);
        }
        finally
        {
            s_depth--;
            NativeMemory.Free(nativeCategory);
            NativeMemory.Free(nativeMessage);
            lock (_lock)
            {
                if (--_running == 0)
                {
                    _idle.Set();
                }
            }
        }
    }

    /// <summary>Stops the callbacks; returns when none is running. Not to be called from a callback.</summary>
    public void Close()
    {
        lock (_lock)
        {
            _closed = true;
        }

        _idle.Wait();
    }

    /// <summary>The level of a <c>sharplight_log_level</c>.</summary>
    public static LogLevel LevelOf(int level) => level switch
    {
        0 or 3 => LogLevel.Information,
        1 => LogLevel.Trace,
        2 => LogLevel.Debug,
        4 => LogLevel.Warning,
        5 => LogLevel.Error,
        _ => throw NativeApiException.InvalidArgument($"log_level {level} is not a sharplight_log_level."),
    };

    private static int NativeLevel(LogLevel level) => level switch
    {
        LogLevel.Trace => 1,
        LogLevel.Debug => 2,
        LogLevel.Information => 3,
        LogLevel.Warning => 4,
        _ => 5,
    };
}
