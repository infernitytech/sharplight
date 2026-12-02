using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Architectures;

/// <summary>Creates the decode-only <see cref="IAudioCodec"/> of MiniCPM-o's token2wav models (built by <see cref="MiniCpmoToken2WavAdapter"/>).</summary>
internal sealed class MiniCpmoToken2WavFactory : ITaskClientFactory
{
    /// <inheritdoc/>
    public string Kind => ModelKinds.AudioCodec;

    /// <inheritdoc/>
    public Type ClientType => typeof(IAudioCodec);

    /// <inheritdoc/>
    public bool CanCreate(TaskModel model) => MiniCpmoToken2Wav.Handles(model);

    /// <inheritdoc/>
    public ITaskClient Create(TaskModel model) => new MiniCpmoToken2Wav(model);
}
