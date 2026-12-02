using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cli;
using Sharplight.Samples;

// A NativeAOT x86-64-v3 build hands over to sharplight-avx512 next to it on AVX-512 hosts (docs/native-aot.md).
if (Avx512Companion.TryRun(args) is int companionExitCode)
{
    return companionExitCode;
}

// The CUDA provider is registered after Vulkan: Vulkan stays the default GPU provider, CUDA runs with --provider cuda (docs/cuda.md).
using var runtime = new SampleRuntime(services => services.AddCudaProvider());
var options = new CliOptionSet(runtime);
var command = options.BuildCommand((settings, cancellationToken) => CliApplication.RunAsync(runtime, settings, cancellationToken));
return await CommandRunner.RunAsync(command, args);
