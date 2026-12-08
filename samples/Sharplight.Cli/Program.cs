using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cli;
using Sharplight.Samples;

// A NativeAOT x86-64-v3 build hands over to sharplight-avx512 next to it on AVX-512 hosts (docs/native-aot.md).
if (Avx512Companion.TryRun(args) is int companionExitCode)
{
    return companionExitCode;
}

// macOS: the long-lived commands start with MallocSpaceEfficient=1, so memory a load freed (Metal kernel compilation) goes back
// to the system (#902, docs/macos.md "Freed memory and MallocSpaceEfficient"). One-shot runs keep the default allocator: it compiles 10-18 % faster.
if (args.Length > 0 && args[0] is "serve" or "run")
{
    Sharplight.Launch.SpaceEfficientMalloc.Relaunch();
}

// The CUDA provider is registered after Vulkan: Vulkan stays the default GPU provider, CUDA runs with --provider cuda (docs/cuda.md).
// WebGPU (#2132) comes last and runs only with --provider webgpu: it needs a webgpu.h library (wgpu-native / Dawn, SHARPLIGHT_WEBGPU_LIBRARY)
// and stays slower than the native providers on the same GPU (docs/notes/webgpu.md).
using var runtime = new SampleRuntime(services => services.AddCudaProvider().AddWebGpuProvider());
var options = new CliOptionSet(runtime);
var command = options.BuildCommand((settings, cancellationToken) => CliApplication.RunAsync(runtime, settings, cancellationToken));
return await CommandRunner.RunAsync(command, args);
