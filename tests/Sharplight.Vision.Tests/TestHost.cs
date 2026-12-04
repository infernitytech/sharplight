using Microsoft.Extensions.DependencyInjection;
using Sharplight.Import.HuggingFace;
using Sharplight.Models;
using Sharplight.Package;
using Sharplight.Runtime;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The services the tests load models through: the formats, architectures and execution providers of Sharplight
/// (<c>services.AddSharplight()</c>), built once per test assembly.
/// </summary>
internal static class TestHost
{
    // The references (transformers, llama.cpp) keep quantized checkpoints' 16-bit output heads, so the tests import them unquantized (#1314;
    // with the Q8_0 head the FP8 release form of tiny-random-mistral-large4 was 0.02-0.03 off transformers' logits, #1412).
    private static readonly Lazy<ServiceProvider> s_services = new(() => SharplightDefaults.CreateServiceProvider(
        services => services.Configure<HuggingFaceImportOptions>(options => options.QuantizeOutputHead = false)));

    /// <summary>The container.</summary>
    public static IServiceProvider Services => s_services.Value;

    /// <summary>Opens and builds models.</summary>
    public static ModelLoader Loader => Services.GetRequiredService<ModelLoader>();

    /// <summary>The execution providers (Vulkan, then CPU).</summary>
    public static ExecutionProviderCatalog Providers => Services.GetRequiredService<ExecutionProviderCatalog>();

    /// <summary>Converts models to packages.</summary>
    public static PackageTools Packages => Services.GetRequiredService<PackageTools>();
}
