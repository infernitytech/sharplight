using Sharplight.ImageGeneration;

namespace Sharplight.AspNetCore;

/// <summary>Default model and limits of <c>/v1/images/generations</c> and <c>/v1/images/edits</c> (the image generators a host serves, by the name clients pass as <c>model</c>).
/// The models are registered with <c>AddSharplightImageGenerator</c>; their <c>configure</c> callbacks and an instance registered in the container set the limits and defaults.
/// </summary>
public sealed class ImageApiOptions
{
    /// <summary>Image generators by name.</summary>
    internal Dictionary<string, IImageGenerator> Generators { get; } = new(StringComparer.Ordinal);

    /// <summary>Generator used when a request names none or an unknown one while only one is registered (default: the first registered).</summary>
    public string? DefaultGenerator { get; set; }

    /// <summary>Most images in one request (<c>n</c>).</summary>
    public int MaxImages { get; set; } = 4;

    /// <summary>Largest accepted request body (JSON or multipart; input images arrive in it).</summary>
    public long MaxRequestBodyBytes { get; set; } = 32 * 1024 * 1024;

    /// <summary>Most pixels (width · height) of one input image (<c>image</c>, <c>mask</c>, reference and control images), checked before decoding.</summary>
    public long MaxInputPixels { get; set; } = 4096L * 4096;

    private readonly Dictionary<IImageGenerator, SemaphoreSlim> _gates = new(ReferenceEqualityComparer.Instance);

    /// <summary>The gate that runs one request at a time on <paramref name="generator"/> (one per generator and registration).</summary>
    internal SemaphoreSlim GateOf(IImageGenerator generator)
    {
        lock (_gates)
        {
            if (!_gates.TryGetValue(generator, out var gate))
            {
                gate = new SemaphoreSlim(1, 1);
                _gates[generator] = gate;
            }

            return gate;
        }
    }
}
