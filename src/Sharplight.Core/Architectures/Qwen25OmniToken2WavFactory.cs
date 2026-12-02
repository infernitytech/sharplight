using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates the decode-only <see cref="IAudioCodec"/> of Qwen2.5-Omni's token2wav (built by <see cref="Qwen25OmniToken2WavAdapter"/>).</summary>
internal sealed class Qwen25OmniToken2WavFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.AudioCodec;

    /// <inheritdoc/>
    public Type ClientType => typeof(IAudioCodec);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => Qwen25OmniToken2Wav.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new Qwen25OmniToken2Wav(model);
}
