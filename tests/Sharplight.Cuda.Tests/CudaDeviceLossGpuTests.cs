using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Cpu;
using Sharplight.Cuda.Interop;
using Sharplight.Runtime;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// The sticky error of a real GPU (#690): a kernel that stores through address 0 leaves the primary context with CUDA_ERROR_ILLEGAL_ADDRESS
/// (700). The provider reports it as <see cref="DeviceLostException"/>; the driver keeps the error for the whole process (a primary context
/// reset does not clear it), so a reopen fails with the loss too, and the models of the lost device fail with the loss and dispose without
/// crashing.
/// </summary>
public sealed class CudaDeviceLossGpuTests
{
    private const int K = 256;
    private const int N = 512;
    private const int Rows = 4;

    /// <summary>A kernel that stores through the null pointer: CUDA_ERROR_ILLEGAL_ADDRESS at the next synchronization.</summary>
    private const string PoisonPtx = """
        .version 7.0
        .target sm_52
        .address_size 64
        .visible .entry poison()
        {
            .reg .b64 %rd<2>;
            .reg .b32 %r<2>;
            mov.u64 %rd1, 0;
            mov.u32 %r1, 1;
            st.global.u32 [%rd1], %r1;
            ret;
        }
        """;

    private static (CudaProvider Provider, DeviceInfo Info)? Gpu()
    {
        var provider = new CudaProvider();
        return provider.CheckAvailability().IsAvailable ? (provider, provider.GetDevices()[0]) : null;
    }

    private static DeviceOptions Options() => new() { UseCompilationCache = false };

    /// <summary>Launches <see cref="PoisonPtx"/> on the device's upload stream and waits for it.</summary>
    internal static unsafe void Poison(CudaDevice device)
    {
        device.Enter();
        nint module;
        var ptx = Encoding.ASCII.GetBytes(PoisonPtx + "\0");
        fixed (byte* image = ptx)
        {
            CudaApi.Check(CudaApi.cuModuleLoadData(&module, image), "cuModuleLoadData");
        }

        nint function;
        var name = "poison\0"u8.ToArray();
        fixed (byte* entry = name)
        {
            CudaApi.Check(CudaApi.cuModuleGetFunction(&function, module, entry), "cuModuleGetFunction");
        }

        CudaApi.Check(CudaApi.cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, device.Stream, null, null), "cuLaunchKernel");
        CudaApi.Check(CudaApi.cuStreamSynchronize(device.Stream), "cuStreamSynchronize");
    }

    private static (CompiledModel Model, Sharplight.Graph.Value Input) Compile(IComputeDevice device)
    {
        var tg = new TG();
        var x = tg.InF("x", TG.T, K);
        var w = tg.WF("w", Rnd.F(N * K, 11, 0.05f), N, K);
        tg.B.Output("y", tg.B.MatMul(x, w));
        var model = CompiledModel.Compile(tg.B.Build(), new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = Rows, ContextLength = Rows },
            DeviceReserveBytes = 0,
        });
        return (model, x);
    }

    private static float[] Run(CompiledModel model, Sharplight.Graph.Value x)
    {
        var input = Rnd.F(Rows * K, 5, 1f);
        model.SetInput(x, MemoryMarshal.AsBytes(input.AsSpan()));
        var parameters = new RunParameters();
        parameters.Symbols["T"] = Rows;
        model.Run(parameters);
        var y = new float[Rows * N];
        model.GetOutput<float>("y", y);
        return y;
    }

    private static float[] RunOn(IComputeDevice device)
    {
        var (model, x) = Compile(device);
        using (model)
        {
            return Run(model, x);
        }
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        float worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(expected[i] - actual[i]) / Math.Max(1f, Math.Abs(expected[i])));
        }

        Assert.True(worst < 2e-2f, $"max relative error {worst}");
    }

    private static float[] CpuReference()
    {
        using var cpu = new CpuProvider().OpenDevice(new CpuProvider().GetDevices()[0]);
        return RunOn(cpu);
    }

    /// <summary>
    /// Runs <see cref="StickyError_LosesTheGpuForTheProcess"/> in a child process: the loss leaves the GPU unusable for the rest of the
    /// process, so it must not share one with the other tests.
    /// </summary>
    [Fact]
    public async Task StickyError_InAChildProcess()
    {
        Assert.SkipUnless(Gpu() is not null, "No CUDA device.");
        string assembly = typeof(CudaDeviceLossGpuTests).Assembly.Location;
        string apphost = Path.ChangeExtension(assembly, OperatingSystem.IsWindows() ? ".exe" : null);
        var start = File.Exists(apphost)
            ? new System.Diagnostics.ProcessStartInfo(apphost)
            : new System.Diagnostics.ProcessStartInfo(Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet") { ArgumentList = { assembly } };
        foreach (string argument in new[] { "-method", $"{typeof(CudaDeviceLossGpuTests).FullName}.{nameof(StickyError_LosesTheGpuForTheProcess)}", "-explicit", "only" })
        {
            start.ArgumentList.Add(argument);
        }

        start.RedirectStandardOutput = true;
        start.RedirectStandardError = true;
        using var child = System.Diagnostics.Process.Start(start)!;
        var output = child.StandardOutput.ReadToEndAsync(TestContext.Current.CancellationToken);
        var error = child.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        bool exited = child.WaitForExit(TimeSpan.FromMinutes(3));
        if (!exited)
        {
            child.Kill(entireProcessTree: true);
        }

        string log = await output + await error;
        Assert.True(exited, "The device-loss process hung:\n" + log);
        Assert.True(child.ExitCode == 0 && log.Contains("Total: 1, Errors: 0, Failed: 0, Skipped: 0"), log);
    }

    /// <summary>
    /// Two models on one CUDA device, a kernel storing through address 0 on it (#690). The loss is a <see cref="DeviceLostException"/> with
    /// the driver's 700 inside and the device set; both models fail with the loss, also after a reopen reset the primary context (not a plain
    /// <see cref="CudaException"/>, which would keep a host serving instead of reloading). The driver keeps the error for the process, so the
    /// reopen fails with the loss, every time and at once; models and devices of the lost context dispose without crashing or hanging.
    /// Explicit: it leaves the GPU unusable for the process (<see cref="StickyError_InAChildProcess"/> runs it).
    /// </summary>
    [Fact(Explicit = true)]
    public void StickyError_LosesTheGpuForTheProcess()
    {
        var found = Gpu();
        Assert.SkipUnless(found is not null, "No CUDA device.");
        var gpu = found.Value;
        var expected = CpuReference();
        using var pool = new DevicePool();
        var lost = (CudaDevice)pool.Open(gpu.Provider, gpu.Info, Options());
        var (a, ax) = Compile(lost);
        var (b, bx) = Compile(lost);
        AssertClose(expected, Run(a, ax));
        AssertClose(expected, Run(b, bx));

        var loss = Assert.Throws<DeviceLostException>(() => Poison(lost));
        Assert.Equal(700, Assert.IsType<CudaException>(loss.InnerException).Result);
        Assert.Same(lost, loss.ComputeDevice);
        Assert.Equal(gpu.Info.Index, loss.Info?.Index);
        Assert.Equal(CudaProvider.ProviderName, loss.Info?.Provider);

        // Every later call in the context sees the loss: model A's next step fails with it, and A is unloaded.
        var again = Assert.Throws<DeviceLostException>(() => Run(a, ax));
        Assert.Same(lost, again.ComputeDevice);
        Assert.True(pool.Retire(lost));
        a.Dispose();

        // The reload's open resets the primary context, which does not bring the GPU back on this driver: the open fails with the loss.
        var reopen = Assert.Throws<DeviceLostException>(() => pool.Open(gpu.Provider, gpu.Info, Options()));
        Assert.Null(reopen.ComputeDevice);
        Assert.Equal(gpu.Info.Index, reopen.Info?.Index);
        Assert.Contains("restart the process", reopen.Message);
        Assert.True(CudaApi.LeavesContextUnusable(Assert.IsType<CudaException>(reopen.InnerException).Result));
        Assert.True(lost.ContextReset);

        // Model B, still on the old device, fails with the loss too (its handles went with the reset), not with a plain CUDA error.
        var other = Record.Exception(() => Run(b, bx));
        Assert.True(DeviceLostException.Find(other) is { } lostB && ReferenceEquals(lostB.ComputeDevice, lost),
            $"model B failed with {other?.GetType().Name}: {other?.Message}");

        // B's reload fails the same way at once: the cascade settles with every request failing fast.
        var started = System.Diagnostics.Stopwatch.StartNew();
        Assert.Throws<DeviceLostException>(() => pool.Open(gpu.Provider, gpu.Info, Options()));
        Assert.True(started.Elapsed < TimeSpan.FromSeconds(10), $"the failing open took {started.Elapsed}");

        // Models and the device of the lost context go away without crashing or hanging, and the CPU still computes.
        b.Dispose();
        lost.Dispose();
        AssertClose(expected, CpuReference());
    }
}
