using Sharplight.Tasks;

namespace Sharplight.ImageGeneration;

/// <summary>
/// Two latent-diffusion generators as one (<see cref="ImageGeneratorExtensions"/>, <c>WithRefiner</c>): the first runs the noise schedule until
/// <see cref="ImageGenerationOptions.RefinerStart"/>, the refiner the rest of the same schedule on its own conditioning and decodes the image
/// (diffusers' <c>denoising_end</c> / <c>denoising_start</c>). Does not own the two generators: disposing it leaves them loaded.
/// </summary>
internal sealed class RefinedImageGenerator : IImageGenerator
{
    private readonly LatentDiffusionGenerator _generator;
    private readonly LatentDiffusionGenerator _refiner;

    /// <summary>Combines a generator with its refiner.</summary>
    /// <param name="generator">The first stage.</param>
    /// <param name="refiner">The second stage.</param>
    /// <exception cref="NotSupportedException">Either is not a built-in latent-diffusion generator, or the refiner cannot continue the generator's latents.</exception>
    public RefinedImageGenerator(IImageGenerator generator, IImageGenerator refiner)
    {
        ArgumentNullException.ThrowIfNull(generator);
        ArgumentNullException.ThrowIfNull(refiner);
        _generator = generator as LatentDiffusionGenerator
            ?? throw new NotSupportedException("Only the built-in latent-diffusion generators take a refiner.");
        _refiner = refiner as LatentDiffusionGenerator
            ?? throw new NotSupportedException("The refiner must be a latent-diffusion generator (the SDXL refiner for the SDXL base).");
        _generator.CheckRefiner(_refiner);
    }

    public TaskClientMetadata Metadata => _generator.Metadata;

    public ImageGenerationDefaults Defaults => _generator.Defaults;

    public ImageGenerationCapabilities Capabilities => _generator.Capabilities;

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is null && serviceType.IsInstanceOfType(this) ? this : _generator.GetService(serviceType, serviceKey);
    }

    public async Task<ImageGenerationResult> GenerateAsync(ImageGenerationRequest request, ImageGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ImageGenerationResult? result = null;
        await foreach (var update in GenerateStreamingAsync(request, options, cancellationToken).ConfigureAwait(false))
        {
            result = update.Result ?? result;
        }

        return result ?? throw new InvalidOperationException("Image generation produced no result.");
    }

    public IAsyncEnumerable<ImageGenerationUpdate> GenerateStreamingAsync(ImageGenerationRequest request, ImageGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
        => _generator.GenerateStreamingAsync(request, options, _refiner, cancellationToken);

    /// <summary>Prepares both generators (<see cref="LatentDiffusionGenerator.PrepareAsync"/>; graphs already compiled are kept).</summary>
    /// <param name="cancellationToken">Stops the preparation.</param>
    public async Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        await _generator.PrepareAsync(cancellationToken).ConfigureAwait(false);
        await _refiner.PrepareAsync(cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Does nothing: the two generators stay with their owner.</summary>
    public void Dispose()
    {
    }
}
