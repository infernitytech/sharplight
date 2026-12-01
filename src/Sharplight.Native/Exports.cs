using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary>
/// The exported functions of <c>include/sharplight.h</c>. Every fallible one runs in <see cref="Guard(byte**, Action)"/>: no exception leaves the library.
/// </summary>
internal static unsafe class Exports
{
    [UnmanagedCallersOnly(EntryPoint = "sharplight_abi_version", CallConvs = [typeof(CallConvCdecl)])]
    public static uint AbiVersion() => NativeVersion.Abi;

    [UnmanagedCallersOnly(EntryPoint = "sharplight_version", CallConvs = [typeof(CallConvCdecl)])]
    public static byte* Version()
    {
        try
        {
            return NativeVersion.Utf8Text;
        }
        catch (Exception)
        {
            // Only without memory; the literal is in the image.
            fixed (byte* unknown = "unknown"u8)
            {
                return unknown;
            }
        }
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_status_name", CallConvs = [typeof(CallConvCdecl)])]
    public static byte* StatusName(int status)
    {
        var name = (NativeStatus)status switch
        {
            NativeStatus.Ok => "ok"u8,
            NativeStatus.InvalidArgument => "invalid_argument"u8,
            NativeStatus.AbiMismatch => "abi_mismatch"u8,
            NativeStatus.InvalidState => "invalid_state"u8,
            NativeStatus.File => "file"u8,
            NativeStatus.ModelUnsupported => "model_unsupported"u8,
            NativeStatus.OutOfMemory => "out_of_memory"u8,
            NativeStatus.DeviceLost => "device_lost"u8,
            NativeStatus.Cancelled => "cancelled"u8,
            NativeStatus.Internal => "internal"u8,
            _ => "unknown"u8,
        };

        // Literals are NUL terminated and lie in the image, which never moves.
        return (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetReference(name));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_free", CallConvs = [typeof(CallConvCdecl)])]
    public static void Free(void* pointer) => NativeMemory.Free(pointer);

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_create", CallConvs = [typeof(CallConvCdecl)])]
    public static int EngineCreate(void* options, nint* engine, byte** error)
    {
        return Guard(error, engine, "engine", () =>
        {
            if (options == null)
            {
                throw NativeApiException.InvalidArgument("options is NULL.");
            }

            // The first two fields never move, so they are readable whatever header the host was built with.
            uint size = *(uint*)options;
            uint abi = ((uint*)options)[1];
            if (abi != NativeVersion.Abi)
            {
                throw new NativeApiException(NativeStatus.AbiMismatch,
                    $"The host was built for ABI {abi}, this library (Sharplight {NativeVersion.Text}) has ABI {NativeVersion.Abi}. Build the host with the header of this library.");
            }

            var read = ReadSized<NativeEngineOptions>(options, size, "sharplight_engine_options");
            if (read.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument("options.reserved is not 0.");
            }

            var providers = new string[read.Providers == null && read.ProviderCount > 0
                ? throw NativeApiException.InvalidArgument("options.providers is NULL but provider_count is not 0.")
                : checked((int)read.ProviderCount)];
            for (int i = 0; i < providers.Length; i++)
            {
                providers[i] = Utf8.Read(read.Providers[i], "options.providers") ?? throw NativeApiException.InvalidArgument($"options.providers[{i}] is NULL.");
            }

            var root = Utf8.Read(read.StorageRoot, "options.storage_root");
            if (string.IsNullOrWhiteSpace(root))
            {
                throw NativeApiException.InvalidArgument("options.storage_root is required.");
            }

            var log = new LogSink(read.LogCallback, read.LogUserData, LogSink.LevelOf(read.LogLevel));
            *engine = EngineHandles.Add(new NativeEngine(root, providers, log));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_destroy", CallConvs = [typeof(CallConvCdecl)])]
    public static int EngineDestroy(nint engine, byte** error)
    {
        return Guard(error, () =>
        {
            if (engine != 0)
            {
                EngineHandles.Remove(engine).Dispose();
            }
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_devices", CallConvs = [typeof(CallConvCdecl)])]
    public static int EngineDevices(nint engine, nint* devices, byte** error)
    {
        return Guard(error, devices, "devices", () =>
        {
            EngineHandles.Use(engine, e => *devices = (nint)NativeDeviceWriter.WriteList(e.Devices()));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_select_device", CallConvs = [typeof(CallConvCdecl)])]
    public static int EngineSelectDevice(nint engine, byte* selection, nint* device, byte** error)
    {
        return Guard(error, device, "device", () =>
        {
            EngineHandles.Use(engine, e =>
            {
                var (selected, status) = e.Select(Utf8.Read(selection, "selection") ?? "auto");
                *device = (nint)NativeDeviceWriter.Write(selected, status);
            });
        });
    }

    /// <summary>Like <see cref="Guard(byte**, Action)"/> for a function with a result, which is cleared first and required.</summary>
    private static int Guard(byte** error, nint* result, string name, Action body)
    {
        if (result == null)
        {
            return Guard(error, () => throw NativeApiException.InvalidArgument($"{name} is NULL."));
        }

        *result = 0;
        return Guard(error, body);
    }

    /// <summary>Runs an export: refuses calls from callbacks and turns every exception into a status and a message.</summary>
    private static int Guard(byte** error, Action body)
    {
        if (error != null)
        {
            *error = null;
        }

        try
        {
            if (LogSink.InCallback)
            {
                throw new NativeApiException(NativeStatus.InvalidState, "The API cannot be called from a callback.");
            }

            body();
            return (int)NativeStatus.Ok;
        }
        catch (Exception exception)
        {
            return Fail(exception, error);
        }
    }

    private static int Fail(Exception exception, byte** error)
    {
        try
        {
            var (status, message) = NativeErrors.Describe(exception);
            if (error != null)
            {
                *error = Utf8.Allocate(message);
            }

            return (int)status;
        }
        catch (Exception)
        {
            // No memory for the message.
            return (int)NativeStatus.OutOfMemory;
        }
    }

    /// <summary>
    /// Copies an options struct of the host's size: fields the host does not know stay 0, and fields this library does not know must be 0
    /// (the host asks for something an older library cannot do).
    /// </summary>
    private static T ReadSized<T>(void* source, uint size, string name)
        where T : unmanaged
    {
        // 1 MiB: a garbage size must not read through the host's memory.
        if (size < 2 * sizeof(uint) || size > 1 << 20)
        {
            throw NativeApiException.InvalidArgument($"{name}.struct_size {size} is not valid.");
        }

        T result = default;
        var bytes = new ReadOnlySpan<byte>(source, (int)size);
        var known = bytes[..Math.Min(sizeof(T), bytes.Length)];
        known.CopyTo(new Span<byte>(&result, sizeof(T)));
        if (bytes[known.Length..].ContainsAnyExcept((byte)0))
        {
            throw NativeApiException.InvalidArgument($"{name} has fields this library (Sharplight {NativeVersion.Text}) does not know; it is older than the host's header.");
        }

        return result;
    }
}
