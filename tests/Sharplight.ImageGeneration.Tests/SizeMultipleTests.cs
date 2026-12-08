namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// <see cref="ImageGenerationCapabilities.SizeMultiple"/> of every image adapter (#2284), on the tiny random pipelines: the native size is a
/// multiple of it, and a size off it is refused by the adapter with exactly that multiple, so the capability and the adapter's rule cannot
/// drift apart.
/// </summary>
public sealed class SizeMultipleTests
{
    /// <summary>The adapter's tiny pipeline (a diffusers folder under the user's models).</summary>
    public static TheoryData<string, string> Pipelines => new()
    {
        { "latent_diffusion sd1", Env.TinyDiffusersOf("sd1") },
        { "latent_diffusion sd2", Env.TinyDiffusersOf("sd2") },
        { "latent_diffusion sdxl", Env.TinyDiffusersOf("sdxl") },
        { "flux dev", Path.Combine(Env.TinyFlux, "dev", "diffusers") },
        { "flux schnell", Path.Combine(Env.TinyFlux, "schnell", "diffusers") },
        { "sd3", Path.Combine(Env.TinySd3, "sd3", "diffusers") },
        { "sd3.5", Path.Combine(Env.TinySd3, "sd35", "diffusers") },
        { "chroma", Path.Combine(Env.TinyChroma, "diffusers") },
        { "zimage", Path.Combine(Env.TinyZImage, "diffusers") },
        { "qwen_image", Path.Combine(Env.TinyQwenImage, "diffusers") },
        { "qwen_image21", Path.Combine(Env.TinyQwenImage21, "diffusers") },
        { "flux2", Path.Combine(Env.TinyFlux2, "diffusers") },
        { "krea2", Path.Combine(Env.TinyKrea2, "diffusers") },
    };

    [Theory]
    [MemberData(nameof(Pipelines))]
    public async Task TheCapabilityIsTheAdaptersRule(string adapter, string folder)
    {
        Assert.SkipUnless(File.Exists(Path.Combine(folder, "model_index.json")), $"tiny pipeline of {adapter} missing");
        using var model = Env.Load(folder, Env.Cpu());
        using var generator = Env.Clients.Create<IImageGenerator>(model);
        int multiple = generator.Capabilities.SizeMultiple;
        var defaults = generator.Defaults;
        Assert.True(multiple >= 8, $"{adapter}: size multiple {multiple}");
        Assert.Equal(0, defaults.Width % multiple);
        Assert.Equal(0, defaults.Height % multiple);

        // Half a multiple off: the adapter refuses it when it builds the graphs for that size, before anything runs, and names the multiple.
        var options = new ImageGenerationOptions { Width = defaults.Width + multiple / 2, Height = defaults.Height, Steps = 1 };
        var refused = await Assert.ThrowsAsync<ArgumentException>(
            () => generator.GenerateAsync(new ImageGenerationRequest { Prompt = "a fox" }, options, TestContext.Current.CancellationToken));
        Assert.Contains($"must be a positive multiple of {multiple} pixels", refused.Message, StringComparison.Ordinal);
    }
}
