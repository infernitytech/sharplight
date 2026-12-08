using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Audio;

/// <summary>Creates the <see cref="IAudioFeatureExtractor"/> a model's feature-extractor component describes (its <c>type</c> configuration).</summary>
internal static class AudioFeatureExtractors
{
    /// <summary>The extractor of <paramref name="model"/>'s <see cref="ModelComponentRoles.FeatureExtractor"/> component.</summary>
    /// <param name="model">The loaded model.</param>
    /// <exception cref="KeyNotFoundException">The model has no feature extractor.</exception>
    /// <exception cref="NotSupportedException">The extractor type is unknown.</exception>
    public static IAudioFeatureExtractor Create(TaskModel model) => Create(model, ModelComponentRoles.FeatureExtractor);

    /// <summary>The extractor of <paramref name="model"/>'s component <paramref name="role"/> (models with several front ends, such as Chatterbox's encoders).</summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="role">The component's role.</param>
    /// <exception cref="KeyNotFoundException">The model has no such component.</exception>
    /// <exception cref="NotSupportedException">The extractor type is unknown.</exception>
    public static IAudioFeatureExtractor Create(TaskModel model, string role) => Create(model, role, AudioFeatureExtraction.Host);

    /// <summary>
    /// The front end of a speech recognizer: the <see cref="ModelComponentRoles.FeatureExtractor"/> component's extractor, as a graph on
    /// the model's devices (<see cref="GraphLogMelSpectrogram"/>) when the load asks for it (<see cref="TaskLoadOptions.AudioFeatureExtraction"/>)
    /// and the front end is log-mel. The caller disposes it when it is <see cref="IDisposable"/>.
    /// </summary>
    /// <param name="model">The loaded model.</param>
    public static IAudioFeatureExtractor CreateRecognizerFrontEnd(TaskModel model)
        => Create(model, ModelComponentRoles.FeatureExtractor, model.Options.EffectiveAudioFeatureExtraction());

    /// <summary>The extractor of component <paramref name="role"/>, a log-mel one as a graph with <see cref="AudioFeatureExtraction.Graph"/>.</summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="role">The component's role.</param>
    /// <param name="extraction">Where a log-mel front end runs.</param>
    internal static IAudioFeatureExtractor Create(TaskModel model, string role, AudioFeatureExtraction extraction)
    {
        var component = model.Description.Component(role);
        return component.ConfigValue("type", "") switch
        {
            LogMelSpectrogram.Type => LogMel(model, component, extraction),
            WaveformFeatures.Type => new WaveformFeatures(component, model.BufferPool),
            KaldiFilterBank.Type => new KaldiFilterBank(component, model.BufferPool),
            var other => throw new NotSupportedException(
                $"Audio feature extractor type '{other}' is not supported (supported: {LogMelSpectrogram.Type}, {WaveformFeatures.Type}, {KaldiFilterBank.Type})."),
        };
    }

    private static IAudioFeatureExtractor LogMel(TaskModel model, ModelComponent component, AudioFeatureExtraction extraction)
    {
        var host = new LogMelSpectrogram(
            component,
            model.ReadAttachment(component.Role, ModelComponentAttachments.MelFilters),
            component.Attachments.ContainsKey(ModelComponentAttachments.Window) ? model.ReadAttachment(component.Role, ModelComponentAttachments.Window) : default,
            model.BufferPool);
        return extraction == AudioFeatureExtraction.Graph ? new GraphLogMelSpectrogram(model, host) : host;
    }
}
