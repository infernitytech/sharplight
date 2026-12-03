using Sharplight.Tasks;

namespace Sharplight.ThreeD;

/// <summary>
/// 3D generation (kind <see cref="Models.ModelKinds.ThreeDGeneration"/>): an image and/or a prompt in, a <see cref="MeshGenerationResult"/> (a <see cref="Mesh3D"/> and the seed) out, either a triangle mesh with
/// vertex colours (image-to-3D models: TripoSR, Hunyuan3D, TRELLIS) or a coloured point cloud (reconstruction models: VGGT). Follows the task-client pattern of every
/// model kind (<see cref="ITaskClient"/>); the call runs the compiled graphs off the caller's thread, one request at a time. <see cref="MeshFiles"/> writes the result
/// as PLY, OBJ or binary glTF.
/// </summary>
public interface IMeshGenerator : ITaskClient
{
    /// <summary>What the model takes and what it produces.</summary>
    public MeshGenerationCapabilities Capabilities { get; }

    /// <summary>The values the model uses for the settings a request leaves unset.</summary>
    public MeshGenerationDefaults Defaults { get; }

    /// <summary>Generates the object of <paramref name="request"/>.</summary>
    /// <param name="request">The input image and/or prompt (see <see cref="Capabilities"/> for what the model takes).</param>
    /// <param name="options">Request settings, or <see langword="null"/> for the defaults; settings a model does not use are ignored.</param>
    /// <param name="progress">Receives the share done (0 to 1) after each stage (encoding, denoising steps, surface extraction), or <see langword="null"/>.</param>
    /// <param name="cancellationToken">Stops the generation between stages.</param>
    /// <returns>The mesh and the seed used.</returns>
    /// <exception cref="ArgumentException">The request lacks an input the model needs (an image for an image-to-3D model, a prompt for a text-to-3D model).</exception>
    public Task<MeshGenerationResult> GenerateAsync(MeshGenerationRequest request, MeshGenerationOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default);
}
