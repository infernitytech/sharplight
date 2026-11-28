using Microsoft.Extensions.DependencyInjection;
using Sharplight.Convert;
using Sharplight.Samples;

// The CUDA provider is registered after Vulkan, as in the CLI: --device cuda:N, --all-devices and --profile cuda:<model> reach it.
using var runtime = new SampleRuntime(services => services.AddCudaProvider());
return await CommandRunner.RunAsync(ConvertCommandLine.Build(runtime), args);
