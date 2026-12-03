using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// A hosted chat model on a real CUDA GPU whose context gets a sticky error between two requests (#690): the next request fails with
/// <see cref="DeviceLostException"/> (HTTP 503 <c>device_lost</c>), the host unloads the model and retires the device, and the reload fails
/// with the loss at once, saying that the process must be restarted (the driver keeps a sticky error for the whole process). Needs a CUDA GPU
/// and SmolLM2-135M; the loss runs in a child process, since it leaves the GPU unusable for the rest of the process.
/// </summary>
public sealed class CudaDeviceLossHostingTests
{
    private static readonly string Chat = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf");

    [Fact]
    public void StickyError_InAChildProcess()
    {
        Assert.SkipUnless(File.Exists(Chat), "SmolLM2-135M not found");
        Assert.SkipUnless(CudaDriver.Available, "No CUDA driver.");
        string assembly = typeof(CudaDeviceLossHostingTests).Assembly.Location;
        string apphost = Path.ChangeExtension(assembly, OperatingSystem.IsWindows() ? ".exe" : null);
        var start = File.Exists(apphost)
            ? new ProcessStartInfo(apphost)
            : new ProcessStartInfo(Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet") { ArgumentList = { assembly } };
        foreach (string argument in new[] { "-method", $"{typeof(CudaDeviceLossHostingTests).FullName}.{nameof(StickyError_DuringServing)}", "-explicit", "only" })
        {
            start.ArgumentList.Add(argument);
        }

        start.RedirectStandardOutput = true;
        start.RedirectStandardError = true;
        using var child = Process.Start(start)!;
        var output = child.StandardOutput.ReadToEndAsync(TestContext.Current.CancellationToken);
        var error = child.StandardError.ReadToEndAsync(TestContext.Current.CancellationToken);
        bool exited = child.WaitForExit(TimeSpan.FromMinutes(5));
        if (!exited)
        {
            child.Kill(entireProcessTree: true);
        }

#pragma warning disable xUnit1031 // the child has exited (or was killed): the reads end at once
        string log = output.Result + error.Result;
#pragma warning restore xUnit1031
        Assert.True(exited, "The device-loss process hung:\n" + log);
        Assert.True(child.ExitCode == 0 && log.Contains("Total: 1, Errors: 0, Failed: 0, Skipped: 0"), log);
    }

    [Fact(Explicit = true)]
    public async Task StickyError_DuringServing()
    {
        Assert.SkipUnless(File.Exists(Chat) && CudaDriver.Available, "SmolLM2-135M or the CUDA driver not found");
        var token = TestContext.Current.CancellationToken;
        var log = new List<string>();
        var services = new ServiceCollection();
        services.AddSharplight();
        services.AddCudaProvider();
        services.AddSharplightHosting(options =>
        {
            options.Reserve = 0;
            options.Defaults.Device = "cuda:0";
            options.Defaults.ContextLength = 512;
            options.Defaults.BatchTokens = 64;
            options.Defaults.Slots = 2;
            options.Models.Add(new HostedModelOptions { Name = "chat", Path = Chat });
        });
        await using var provider = services.BuildServiceProvider();
        var manager = provider.GetRequiredService<IModelHostManager>();
        await manager.Host.LoadStartupModelsAsync(token);
        var request = new CompletionRequest { Prompt = "The capital of France is", MaxTokens = 4, Sampling = new SamplingOptions { Temperature = 0 } };

        IComputeDevice device;
        using (var lease = await manager.Host.AcquireAsync("chat", ModelKind.Chat, token))
        {
            var service = ((IChatModel)lease.As<LoadedModel>()).Service;
            Assert.True((await service.Submit(request, token).CompleteAsync(token)).Usage.CompletionTokens > 0);
            device = Assert.Single(manager.Devices.OpenedDevices);
            Assert.Equal("cuda", device.Info.Provider);

            // The loss: a kernel of another module in the same (primary) context stores through address 0.
            Assert.Equal(700, CudaDriver.PoisonPrimaryContext(device.Info.Index));

            // The request after it fails with the loss (HTTP 503 device_lost), not with a plain CUDA error.
            // The engine ends the generation with the error and the loss as its failure (GenerationChunk.Failure).
            var failed = Assert.Single((await service.Submit(request, token).CompleteAsync(token)).Choices);
            Assert.Equal(FinishReason.Error, failed.Finish);
            var lost = DeviceLostException.Find(failed.Failure);
            Assert.True(lost is not null, $"the request failed with {failed.Failure?.GetType().Name}: {failed.Failure?.Message}");
            Assert.True(((LoadedModel)lease.As<LoadedModel>()).DeviceLost is not null);
            Assert.Same(device, lost.ComputeDevice);
        }

        // The next request unloads the model, retires the device and reloads: the driver refuses the GPU for the process, so the load fails
        // with the loss (503 again, at once) and says to restart.
        var started = Stopwatch.StartNew();
        var reload = await Record.ExceptionAsync(() => manager.Host.AcquireAsync("chat", ModelKind.Chat, token));
        var refused = DeviceLostException.Find(reload);
        Assert.True(refused is not null, $"the reload failed with {reload?.GetType().Name}: {reload?.Message}");
        Assert.Contains("restart the process", refused.Message);
        Assert.True(refused.RequiresRestart);
        Assert.Same(DeviceLostException.Find(manager.Host.RestartRequired), manager.Host.RestartRequired);
        Assert.NotNull(manager.Host.RestartRequired);
        Assert.Null(manager.Devices.FindOpened(manager.Devices.Devices.First(d => d.Id == "cuda:0")));
        Assert.True(started.Elapsed < TimeSpan.FromSeconds(30), $"the failed reload took {started.Elapsed}");

        // The cascade settles: every later request fails the same way, quickly, without loading anything.
        started.Restart();
        var again = await Record.ExceptionAsync(() => manager.Host.AcquireAsync("chat", ModelKind.Chat, token));
        Assert.NotNull(DeviceLostException.Find(again));
        Assert.True(started.Elapsed < TimeSpan.FromSeconds(30), $"the second failed reload took {started.Elapsed}");
        var hostStatus = manager.GetStatus();
        var status = Assert.Single(hostStatus.Models);
        Assert.Contains("restart the process", status.Error);

        // #744: the status says so too (the health endpoints of sharplight serve then answer 503 restart_required).
        Assert.True(hostStatus.RestartRequired);
        Assert.Contains("restart the process", hostStatus.RestartReason);
        Assert.True(Assert.Single(hostStatus.Devices, d => d.Id == "cuda:0").RestartRequired);
    }

    /// <summary>The CUDA driver API, called directly: the test reaches the engine's primary context without the provider's internals.</summary>
    private static unsafe class CudaDriver
    {
        private const string Library = "libcuda.so.1";

        private const string PoisonPtx = ".version 7.0\n.target sm_52\n.address_size 64\n.visible .entry poison()\n{\n.reg .b64 %rd<2>;\n.reg .b32 %r<2>;\n"
            + "mov.u64 %rd1, 0;\nmov.u32 %r1, 1;\nst.global.u32 [%rd1], %r1;\nret;\n}\n\0";

        public static bool Available => OperatingSystem.IsLinux() && NativeLibrary.TryLoad(Library, out _) && cuInit(0) == 0;

        /// <summary>Launches a kernel that stores through address 0 in the device's primary context; returns the synchronization's result.</summary>
        public static int PoisonPrimaryContext(int ordinal)
        {
            nint context, module, function;
            Check(cuDevicePrimaryCtxRetain(&context, ordinal));
            Check(cuCtxPushCurrent(context));
            try
            {
                fixed (byte* ptx = System.Text.Encoding.ASCII.GetBytes(PoisonPtx))
                {
                    Check(cuModuleLoadData(&module, ptx));
                }

                fixed (byte* name = "poison\0"u8)
                {
                    Check(cuModuleGetFunction(&function, module, name));
                }

                Check(cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, 0, null, null));
                return cuCtxSynchronize();
            }
            finally
            {
                nint popped;
                cuCtxPopCurrent(&popped);
                cuDevicePrimaryCtxRelease(ordinal);
            }
        }

        private static void Check(int result) => Assert.Equal(0, result);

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

        [DllImport(Library, EntryPoint = "cuLaunchKernel")]
        private static extern int cuLaunchKernel(nint function, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ,
            uint sharedMemoryBytes, nint stream, void** parameters, void** extra);

        [DllImport(Library)]
        private static extern int cuCtxSynchronize();
    }
}
