using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// What every engine factory shares about a chat model served with <see cref="ChatModelOptions"/>: whether image / audio rows are served, the
/// media prompt builders and the engine for a chat model (<see cref="LlmModel.CreateEngine"/>,
/// <see cref="LlmChatModelLoader"/>).
/// </summary>
public static class ChatEngineBuilder
{
    /// <summary>The factory of <paramref name="chat"/>: its <see cref="ChatModelOptions.Engine"/>, else the open sequential engine.</summary>
    public static IGenerationEngineFactory FactoryOf(ChatModelOptions chat) => chat.Engine ?? SequentialEngineFactory.Default;

    /// <summary>Whether the engine takes image or audio rows.</summary>
    public static bool TakesMedia(LlmModel model, ChatModelOptions chat) => TakesImages(model, chat) || TakesAudio(model, chat);

    /// <summary>Whether image parts are served: image input is on and the model has a vision tower and a multimodal decode graph.</summary>
    public static bool TakesImages(LlmModel model, ChatModelOptions chat)
        => chat.RgbImage && model.SupportsImages && model.SupportsMediaInput && model.Architectures.TryFindMultimodal(model.Definition.Architecture, out _);

    /// <summary>Whether audio parts are served: audio input is on and the model has chat audio input.</summary>
    public static bool TakesAudio(LlmModel model, ChatModelOptions chat) => chat.AudioInput && model.SupportsAudio;

    /// <summary>The bytes of the vision and audio towers the engine loads beside its decoders.</summary>
    public static long MediaBytes(LlmModel model, ChatModelOptions chat) => MediaFootprint(model, chat).Total;

    /// <summary>
    /// The vision and audio towers <see cref="CreateMedia"/> loads beside the decoders: their weights and workspace. An engine has one of each,
    /// encoding one image or clip at a time, so they count once however many sessions or lanes the engine runs (#2333).
    /// </summary>
    public static ModelFootprint MediaFootprint(LlmModel model, ChatModelOptions chat)
    {
        var vision = TakesImages(model, chat) ? model.EstimateVisionFootprint() : default;
        var audio = TakesAudio(model, chat) ? model.EstimateAudioFootprint() : default;
        return new ModelFootprint(vision.WeightBytes + audio.WeightBytes, vision.StateBytes + audio.StateBytes, vision.ActivationBytes + audio.ActivationBytes);
    }

    /// <summary>
    /// The image / audio prompt builders of an engine whose decoders take media rows (<paramref name="first"/>), or null. Created before the engine
    /// starts its threads (which prepare the decode steps on the device).
    /// </summary>
    public static GenerationEngineMedia? CreateMedia(LlmModel model, ChatModelOptions chat, bool media, IBatchDecoder first)
    {
        if (!media || first.EmbeddingWidth <= 0)
        {
            return null;
        }

        ImagePrompts? images = null;
        try
        {
            images = TakesImages(model, chat) ? new ImagePrompts(model.CreateVisionEncoder(), model.Tokenizer, ownsEncoder: true) : null;
            var audio = TakesAudio(model, chat) ? model.CreateAudioPrompts() : null;
            return images is null && audio is null ? null : new GenerationEngineMedia(images, audio);
        }
        catch
        {
            images?.Dispose();
            throw;
        }
    }

    /// <summary>Compiles the media towers <see cref="CreateMedia"/> would load and releases them.</summary>
    public static void CompileMedia(LlmModel model, ChatModelOptions chat, bool media, IBatchDecoder first)
    {
        if (!media || first.EmbeddingWidth <= 0)
        {
            return;
        }

        if (TakesImages(model, chat))
        {
            model.CreateVisionEncoder().Dispose();
        }

        if (TakesAudio(model, chat))
        {
            model.CreateAudioPrompts().Dispose();
        }
    }

    /// <summary>The placement's devices of a loaded model in pipeline order.</summary>
    public static IReadOnlyList<DeviceInfo> DevicesOf(LlmLoadOptions load) => [.. load.Devices.Select(d => d.Device.Info)];
}
