using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Hip.Interop;
using Sharplight.Runtime;
using Sharplight.Shaders;

namespace Sharplight.Hip;

/// <summary>
/// hiprtc compiles in worker processes (#2399). hiprtc compiles one program at a time per process (comgr's global lock, #2078), so the
/// kernels of a load compile in up to <see cref="MaxProcesses"/> processes of <c>sharplight-hiprtc</c> (native/sharplight_hiprtc: a
/// small C program that loads the same libhiprtc as this process and compiles one kernel per request, from stdin to stdout). A
/// worker serves one compile at a time; workers start when a compile finds none idle, stay for the load and end after
/// <c>SHARPLIGHT_COMPILE_IDLE_MS</c> (default 5 s) without work, on <see cref="Trim"/> or at process exit. Kernel compilation runs on
/// <c>SHARPLIGHT_COMPILE_THREADS</c> threads, which bounds the workers in use.
/// </summary>
/// <remarks>
/// <see cref="TryCompile"/> returns false whenever the processes cannot be used (no worker program for this platform, no hiprtc path,
/// <see cref="MaxProcesses"/> 0, a worker that does not start); the caller then compiles in its own process, as before #2399. A
/// worker that dies during a compile is replaced and the compile tried once more; a second death fails the kernel instead of
/// risking the host process with the same source.
/// </remarks>
internal sealed class HiprtcWorkerPool
{
    /// <summary>File name of the worker program.</summary>
    public const string WorkerFileName = "sharplight-hiprtc";

    private const uint Magic = 0x52484c53;
    private const uint Protocol = 1;

    private static int s_configured = -1;

    private readonly Lock _gate = new();
    private readonly object _released = new();
    private readonly Stack<Worker> _idle = new();
    private readonly int _idleMilliseconds;
    private readonly int? _maxProcesses;
    private Timer? _trimTimer;
    private int _live;
    private int _started;
    private int _compiled;
    private string? _disabled;

    /// <summary>A pool (tests; the process uses <see cref="Shared"/>).</summary>
    /// <param name="idleMilliseconds">Idle time after which a worker ends; negative: never.</param>
    /// <param name="maxProcesses">The most workers of this pool, or null for <see cref="MaxProcesses"/>.</param>
    internal HiprtcWorkerPool(int idleMilliseconds, int? maxProcesses = null)
    {
        _idleMilliseconds = idleMilliseconds;
        _maxProcesses = maxProcesses;
    }

    private int Limit => _maxProcesses ?? MaxProcesses;

    /// <summary>The pool of the process.</summary>
    public static HiprtcWorkerPool Shared { get; } = CreateShared();

    private static HiprtcWorkerPool CreateShared()
    {
        var pool = new HiprtcWorkerPool(FeatureToggles.ReadInt("SHARPLIGHT_COMPILE_IDLE_MS") ?? 5000);
        AppDomain.CurrentDomain.ProcessExit += (_, _) => pool.Trim();
        return pool;
    }

    /// <summary>
    /// Sets the most worker processes (<see cref="HipProviderOptions.CompileProcesses"/>); null keeps the current setting. Applies to
    /// compiles that start afterwards; workers above a lowered limit end when they become idle.
    /// </summary>
    public static void Configure(int? processes)
    {
        if (processes is { } count)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(count, nameof(HipProviderOptions.CompileProcesses));
            Volatile.Write(ref s_configured, count);
        }
    }

    /// <summary>
    /// The most worker processes: <see cref="HipProviderOptions.CompileProcesses"/>, else <c>SHARPLIGHT_HIP_COMPILE_PROCESSES</c>, else
    /// half the logical processors (at least 1). 0 compiles in this process.
    /// </summary>
    public static int MaxProcesses => Volatile.Read(ref s_configured) is int configured and >= 0 ? configured
        : (FeatureToggles.ReadInt("SHARPLIGHT_HIP_COMPILE_PROCESSES") is int n and >= 0 ? n : Math.Max(1, Environment.ProcessorCount / 2));

    /// <summary>Workers started, kernels they compiled and the reason the processes are not used (null while they are), for diagnostics.</summary>
    public (int Started, int Compiled, string? Disabled) Statistics
    {
        get
        {
            lock (_gate)
            {
                return (_started, _compiled, _disabled);
            }
        }
    }

    /// <summary>The worker program next to the application (also in <c>runtimes/&lt;rid&gt;/native/</c>), or null.</summary>
    public static string? FindWorker()
    {
        if (!OperatingSystem.IsLinux())
        {
            return null;
        }

        string rid = RuntimeInformation.OSArchitecture switch
        {
            Architecture.X64 => "linux-x64",
            Architecture.Arm64 => "linux-arm64",
            _ => "",
        };
        string directory = AppContext.BaseDirectory;
        foreach (string path in new[] { Path.Combine(directory, WorkerFileName), Path.Combine(directory, "runtimes", rid, "native", WorkerFileName) })
        {
            if (File.Exists(path))
            {
                return path;
            }
        }

        return null;
    }

    /// <summary>The process ids of the idle workers (tests).</summary>
    internal int[] IdleProcessIds()
    {
        lock (_gate)
        {
            return [.. _idle.Select(w => w.ProcessId)];
        }
    }

    /// <summary>Ends the idle workers (busy ones end when their compile returns and they are idle past the idle time).</summary>
    public void Trim()
    {
        Worker[] idle;
        lock (_gate)
        {
            idle = [.. _idle];
            _idle.Clear();
            _live -= idle.Length;
        }

        foreach (var worker in idle)
        {
            worker.Dispose();
        }

        lock (_released)
        {
            Monitor.PulseAll(_released);
        }
    }

    /// <summary>Compiles one source in a worker process.</summary>
    /// <param name="source">The HIP C++ source.</param>
    /// <param name="fileName">Its file name, for hiprtc's messages.</param>
    /// <param name="options">The hiprtc options.</param>
    /// <param name="headers">The headers hiprtc serves for <c>#include</c>.</param>
    /// <param name="code">The code object.</param>
    /// <param name="log">hiprtc's whole log when it rejected the source.</param>
    /// <param name="result">The <c>hiprtcResult</c> of the compile (0: compiled).</param>
    /// <returns>False when no worker can be used: compile in this process instead.</returns>
    /// <exception cref="HipException">A hiprtc call other than the compile failed in the worker.</exception>
    /// <exception cref="KernelCompilationException">The worker died twice compiling the source.</exception>
    public bool TryCompile(string source, string fileName, string[] options, (string Name, string Text)[] headers, out byte[] code, out string log, out int result)
    {
        code = [];
        log = "";
        result = 0;
        if (Limit == 0 || Volatile.Read(ref _disabled) is not null)
        {
            return false;
        }

        byte[] request = Request(source, fileName, options, headers);
        for (int attempt = 0; ; attempt++)
        {
            var worker = Acquire();
            if (worker is null)
            {
                return false;
            }

            Response response;
            try
            {
                response = worker.Compile(request);
            }
            catch (Exception e) when (e is IOException or ObjectDisposedException or InvalidDataException)
            {
                string why = worker.Exit(e);
                Discard();
                if (attempt == 0)
                {
                    continue;
                }

                throw new KernelCompilationException($"hiprtc worker {WorkerFileName} ended twice compiling {fileName}: {why}");
            }

            Release(worker);
            switch (response.Status)
            {
                case 0:
                    code = response.Payload;
                    Interlocked.Increment(ref _compiled);
                    return true;
                case 1:
                    result = BinaryPrimitives.ReadInt32LittleEndian(response.Payload);
                    log = Encoding.UTF8.GetString(response.Payload, 4, response.Payload.Length - 4);
                    return true;
                default:
                    throw new HipException(-1, Encoding.UTF8.GetString(response.Payload));
            }
        }
    }

    private static byte[] Request(string source, string fileName, string[] options, (string Name, string Text)[] headers)
    {
        using var stream = new MemoryStream(source.Length + 4096);
        Write(stream, (uint)options.Length);
        Write(stream, (uint)headers.Length);
        Blob(stream, fileName);
        Blob(stream, source);
        foreach (string option in options)
        {
            Blob(stream, option);
        }

        foreach (var (name, text) in headers)
        {
            Blob(stream, name);
            Blob(stream, text);
        }

        return stream.ToArray();
    }

    private static void Write(MemoryStream stream, uint value)
    {
        Span<byte> number = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32LittleEndian(number, value);
        stream.Write(number);
    }

    private static void Blob(MemoryStream stream, string text)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(text);
        Write(stream, (uint)bytes.Length);
        stream.Write(bytes);
    }

    /// <summary>An idle worker, a new one when below the limit, or null when workers cannot be used.</summary>
    private Worker? Acquire()
    {
        while (true)
        {
            lock (_gate)
            {
                if (_disabled is not null)
                {
                    return null;
                }

                if (_idle.TryPop(out var idle))
                {
                    return idle;
                }

                if (_live < Limit)
                {
                    _live++;
                    break;
                }
            }

            lock (_released)
            {
                // Woken by Release / Discard / Trim; the timeout covers a pulse between the check above and the wait.
                Monitor.Wait(_released, 100);
            }
        }

        try
        {
            var worker = Worker.Start();
            lock (_gate)
            {
                _started++;
                _trimTimer ??= _idleMilliseconds < 0 ? null : new Timer(_ => TrimIdle(), null, Math.Max(_idleMilliseconds / 2, 250), Math.Max(_idleMilliseconds / 2, 250));
            }

            return worker;
        }
        catch (Exception e) when (e is InvalidOperationException or IOException or InvalidDataException or System.ComponentModel.Win32Exception or UnauthorizedAccessException)
        {
            lock (_gate)
            {
                _disabled = e.Message;
                _live--;
            }

            Pulse();
            return null;
        }
    }

    private void Release(Worker worker)
    {
        bool keep;
        lock (_gate)
        {
            keep = _live <= Limit;
            if (keep)
            {
                worker.IdleSince = Stopwatch.GetTimestamp();
                _idle.Push(worker);
            }
            else
            {
                _live--;
            }
        }

        if (!keep)
        {
            worker.Dispose();
        }

        Pulse();
    }

    private void Discard()
    {
        lock (_gate)
        {
            _live--;
        }

        Pulse();
    }

    private void Pulse()
    {
        lock (_released)
        {
            Monitor.PulseAll(_released);
        }
    }

    private void TrimIdle()
    {
        var expired = new List<Worker>();
        lock (_gate)
        {
            long now = Stopwatch.GetTimestamp();
            var keep = _idle.Where(w => Stopwatch.GetElapsedTime(w.IdleSince, now).TotalMilliseconds < _idleMilliseconds).Reverse().ToArray();
            expired.AddRange(_idle.Where(w => !keep.Contains(w)));
            _idle.Clear();
            foreach (var worker in keep)
            {
                _idle.Push(worker);
            }

            _live -= expired.Count;
        }

        foreach (var worker in expired)
        {
            worker.Dispose();
        }
    }

    private readonly record struct Response(int Status, byte[] Payload);

    /// <summary>One worker process.</summary>
    private sealed class Worker : IDisposable
    {
        private readonly Process _process;
        private readonly Stream _input;
        private readonly Stream _output;
        private readonly StringBuilder _errors = new();

        private Worker(Process process)
        {
            _process = process;
            _input = process.StandardInput.BaseStream;
            _output = process.StandardOutput.BaseStream;
        }

        /// <summary>The worker's process id.</summary>
        public int ProcessId => _process.Id;

        /// <summary>When the worker became idle (<see cref="Stopwatch.GetTimestamp"/>).</summary>
        public long IdleSince { get; set; }

        /// <summary>Starts a worker on the hiprtc this process loaded and reads its greeting.</summary>
        /// <exception cref="InvalidOperationException">No worker program, no hiprtc, or the worker could not load hiprtc.</exception>
        public static Worker Start()
        {
            string path = FindWorker() ?? throw new InvalidOperationException($"no {WorkerFileName} next to Sharplight.Hip (built on Linux hosts from native/sharplight_hiprtc)");
            if (HipLibraries.RtcPath is null)
            {
                _ = HiprtcTranslator.HiprtcVersion;
            }

            string rtc = HipLibraries.RtcPath ?? throw new InvalidOperationException("hiprtc is not loaded in this process");
            if (!OperatingSystem.IsWindows() && (File.GetUnixFileMode(path) & UnixFileMode.UserExecute) == 0)
            {
                // Package extraction drops the execute bit.
                File.SetUnixFileMode(path, File.GetUnixFileMode(path) | UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute);
            }

            var info = new ProcessStartInfo(path)
            {
                RedirectStandardInput = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            info.ArgumentList.Add(rtc);
            var process = Process.Start(info) ?? throw new InvalidOperationException($"{path} did not start");
            var worker = new Worker(process);
            process.ErrorDataReceived += (_, e) => worker.Error(e.Data);
            process.BeginErrorReadLine();
            try
            {
                Span<byte> head = stackalloc byte[12];
                worker.ReadExactly(head);
                if (BinaryPrimitives.ReadUInt32LittleEndian(head) != Magic || BinaryPrimitives.ReadUInt32LittleEndian(head[4..]) != Protocol)
                {
                    throw new InvalidDataException($"{path} is not a protocol {Protocol} worker");
                }

                int status = BinaryPrimitives.ReadInt32LittleEndian(head[8..]);
                string message = Encoding.UTF8.GetString(worker.ReadBlob());
                if (status != 0)
                {
                    throw new InvalidOperationException($"{WorkerFileName} could not load {rtc}: {message}");
                }

                return worker;
            }
            catch (Exception e) when (e is IOException or EndOfStreamException)
            {
                string why = worker.Exit(e);
                throw new InvalidOperationException($"{WorkerFileName} ended at start: {why}", e);
            }
            catch
            {
                worker.Dispose();
                throw;
            }
        }

        public Response Compile(byte[] request)
        {
            _input.Write(request);
            _input.Flush();
            Span<byte> status = stackalloc byte[4];
            ReadExactly(status);
            return new Response(BinaryPrimitives.ReadInt32LittleEndian(status), ReadBlob());
        }

        private void ReadExactly(Span<byte> buffer)
        {
            try
            {
                _output.ReadExactly(buffer);
            }
            catch (EndOfStreamException e)
            {
                throw new IOException("the worker closed its output", e);
            }
        }

        private byte[] ReadBlob()
        {
            Span<byte> size = stackalloc byte[4];
            ReadExactly(size);
            int length = BinaryPrimitives.ReadInt32LittleEndian(size);
            if (length < 0)
            {
                throw new InvalidDataException($"blob of {length} bytes");
            }

            var blob = new byte[length];
            ReadExactly(blob);
            return blob;
        }

        private void Error(string? line)
        {
            if (line is null)
            {
                return;
            }

            lock (_errors)
            {
                if (_errors.Length < 4096)
                {
                    _errors.AppendLine(line);
                }
            }
        }

        /// <summary>Ends a worker that failed and describes how it ended (exit code or signal, its standard error).</summary>
        public string Exit(Exception error)
        {
            Dispose();
            string exit = _process.HasExited ? _process.ExitCode is > 128 and < 160 ? $"signal {_process.ExitCode - 128}" : $"exit code {_process.ExitCode}" : "still running";
            string errors;
            lock (_errors)
            {
                errors = _errors.ToString().Trim();
            }

            return $"{error.Message} ({exit}){(errors.Length > 0 ? ": " + errors : "")}";
        }

        public void Dispose()
        {
            try
            {
                _input.Dispose();
                if (!_process.WaitForExit(1000))
                {
                    _process.Kill();
                    _process.WaitForExit(1000);
                }
            }
            catch (Exception e) when (e is IOException or InvalidOperationException or System.ComponentModel.Win32Exception)
            {
                // Already gone.
            }
        }
    }
}
