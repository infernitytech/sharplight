using System.Text;
using Microsoft.Extensions.Logging;

namespace Sharplight.Native;

/// <summary>
/// While an engine with a log callback exists, the lines the engine's code writes to <see cref="Console.Error"/> (diagnostic switches)
/// go to the callbacks of all such engines at <see cref="LogLevel.Debug"/> instead. <see cref="Console"/> belongs to the library's own
/// runtime, so the host's stderr is not touched.
/// </summary>
internal sealed class DiagnosticOutput : TextWriter
{
    private static readonly Lock s_lock = new();
    private static readonly TextWriter s_standardError = Console.Error;
    private static LogSink[] s_sinks = [];

    private readonly StringBuilder _line = new();

    public override Encoding Encoding => Encoding.UTF8;

    public static void Attach(LogSink sink)
    {
        lock (s_lock)
        {
            if (s_sinks.Length == 0)
            {
                Console.SetError(new DiagnosticOutput());
            }

            s_sinks = [.. s_sinks, sink];
        }
    }

    public static void Detach(LogSink sink)
    {
        lock (s_lock)
        {
            s_sinks = [.. s_sinks.Where(other => other != sink)];
            if (s_sinks.Length == 0)
            {
                Console.SetError(s_standardError);
            }
        }
    }

    public static void WriteToStandardError(string line) => s_standardError.WriteLine(line);

    /// <summary>Called under the lock of the synchronized writer <see cref="Console.SetError"/> puts around this one.</summary>
    public override void Write(char value)
    {
        if (value != '\n')
        {
            _line.Append(value);
            return;
        }

        var line = _line.ToString().TrimEnd('\r');
        _line.Clear();
        if (line.Length == 0)
        {
            return;
        }

        foreach (var sink in Volatile.Read(ref s_sinks))
        {
            sink.Write(LogLevel.Debug, "diagnostics", line);
        }
    }
}
