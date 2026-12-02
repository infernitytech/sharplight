using System.Runtime.InteropServices;

/// <summary>
/// A <c>DOTNET_STARTUP_HOOKS</c> assembly for checking device-loss handling end to end (#756): once the file named by
/// <c>CUDA_POISON_TRIGGER</c> exists, the hook deletes it and launches a kernel that stores through address 0 in the primary context of
/// CUDA ordinal <c>CUDA_POISON_ORDINAL</c> (default 0). That leaves the process with a sticky error (700), the same way
/// <c>CudaDeviceLossHostingTests</c> does. Usage is in README.md next to this file. Linux only (libcuda.so.1).
/// </summary>
internal static unsafe class StartupHook
{
    private const string Library = "libcuda.so.1";

    private const string PoisonPtx = ".version 7.0\n.target sm_52\n.address_size 64\n.visible .entry poison()\n{\n.reg .b64 %rd<2>;\n.reg .b32 %r<2>;\n"
        + "mov.u64 %rd1, 0;\nmov.u32 %r1, 1;\nst.global.u32 [%rd1], %r1;\nret;\n}\n\0";

    public static void Initialize()
    {
        string? trigger = Environment.GetEnvironmentVariable("CUDA_POISON_TRIGGER");
        if (trigger is null)
        {
            return;
        }

        int ordinal = int.TryParse(Environment.GetEnvironmentVariable("CUDA_POISON_ORDINAL"), out int o) ? o : 0;
        new Thread(() =>
        {
            while (!File.Exists(trigger))
            {
                Thread.Sleep(100);
            }

            File.Delete(trigger);
            try
            {
                int result = Poison(ordinal);
                Console.Error.WriteLine($"[poison] cuda:{ordinal} primary context poisoned, cuCtxSynchronize = {result}");
            }
            catch (Exception e)
            {
                Console.Error.WriteLine($"[poison] failed: {e}");
            }
        })
        {
            IsBackground = true,
            Name = "cuda poison hook",
        }.Start();
    }

    private static int Poison(int ordinal)
    {
        nint context, module, function;
        Check(cuInit(0), "cuInit");
        Check(cuDevicePrimaryCtxRetain(&context, ordinal), "cuDevicePrimaryCtxRetain");
        Check(cuCtxPushCurrent(context), "cuCtxPushCurrent");
        try
        {
            fixed (byte* ptx = System.Text.Encoding.ASCII.GetBytes(PoisonPtx))
            {
                Check(cuModuleLoadData(&module, ptx), "cuModuleLoadData");
            }

            fixed (byte* name = "poison\0"u8)
            {
                Check(cuModuleGetFunction(&function, module, name), "cuModuleGetFunction");
            }

            Check(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, 0, null, null), "cuLaunchKernel");
            return cuCtxSynchronize();
        }
        finally
        {
            nint popped;
            cuCtxPopCurrent(&popped);
            cuDevicePrimaryCtxRelease(ordinal);
        }
    }

    private static void Check(int result, string call)
    {
        if (result != 0)
        {
            throw new InvalidOperationException($"{call} returned {result}");
        }
    }

    [DllImport(Library)]
    private static extern int cuInit(uint flags);

    [DllImport(Library)]
    private static extern int cuDevicePrimaryCtxRetain(nint* context, int device);

    [DllImport(Library, EntryPoint = "cuDevicePrimaryCtxRelease_v2")]
    private static extern int cuDevicePrimaryCtxRelease(int device);

    [DllImport(Library, EntryPoint = "cuCtxPushCurrent_v2")]
    private static extern int cuCtxPushCurrent(nint context);

    [DllImport(Library, EntryPoint = "cuCtxPopCurrent_v2")]
    private static extern int cuCtxPopCurrent(nint* context);

    [DllImport(Library)]
    private static extern int cuModuleLoadData(nint* module, byte* image);

    [DllImport(Library)]
    private static extern int cuModuleGetFunction(nint* function, nint module, byte* name);

    [DllImport(Library)]
    private static extern int cuLaunchKernel(nint function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ,
        uint sharedMemoryBytes, nint stream, void** parameters, void** extra);

    [DllImport(Library)]
    private static extern int cuCtxSynchronize();
}
