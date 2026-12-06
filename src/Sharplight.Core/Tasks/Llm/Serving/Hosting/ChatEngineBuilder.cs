using Sharplight.Llm.Serving.Speculative;
using Sharplight.Runtime;

namespace Sharplight.Llm.Serving.Hosting;

/// <summary>
/// What every engine factory shares about a chat model served with <see cref="ChatModelOptions"/>: whether image / audio rows are served, the
/// speculator of a sequence, the media prompt builders and the engine for a chat model (<see cref="LlmModel.CreateEngine"/>,
/// <see cref="LlmChatModelLoader"/>).
/// </summary>
internal static class ChatEngineBuilder
{
    /// <summary>The factory of <paramref name="chat"/>: its <see cref="ChatModelOptions.Engine"/>, else the open sequential engine.</summary>
    internal static IGenerationEngineFactory FactoryOf(ChatModelOptions chat) => chat.Engine ?? SequentialEngineFactory.Default;

    /// <summary>Whether the engine takes image or audio rows.</summary>
    internal static bool TakesMedia(LlmModel model, ChatModelOptions chat) => TakesImages(model, chat) || TakesAudio(model, chat);

    /// <summary>Whether image parts are served: image input is on and the model has a vision tower and a multimodal decode graph.</summary>
    internal static bool TakesImages(LlmModel model, ChatModelOptions chat)
        => chat.RgbImage && model.SupportsImages && model.SupportsMediaInput && model.Architectures.TryFindMultimodal(model.Definition.Architecture, out _);

    /// <summary>Whether audio parts are served: audio input is on and the model has chat audio input.</summary>
    internal static bool TakesAudio(LlmModel model, ChatModelOptions chat) => chat.AudioInput && model.SupportsAudio;

    /// <summary>Whether the model's own draft head speculates (<see cref="ChatModelOptions.MtpDraftTokens"/>).</summary>
    internal static bool UsesDraftHead(LlmModel model, ChatModelOptions chat) => chat.MtpDraftTokens > 0 && model.HasDraftHead;

    /// <summary>The draft tokens per step a decoder must verify: the draft head's, else the n-gram drafts, else 0.</summary>
    internal static int DraftTokens(LlmModel model, ChatModelOptions chat)
        => UsesDraftHead(model, chat) ? chat.MtpDraftTokens : Math.Max(0, chat.NgramDraftTokens);

    /// <summary>The bytes of the vision and audio towers the engine loads beside its decoders.</summary>
    internal static long MediaBytes(LlmModel model, ChatModelOptions chat)
        => (TakesImages(model, chat) ? model.EstimateVisionFootprint().Total : 0) + (TakesAudio(model, chat) ? model.EstimateAudioFootprint().Total : 0);

    /// <summary>
    /// The speculator of <paramref name="slots"/> sequences: the model's draft head (<see cref="ChatModelOptions.MtpDraftTokens"/>), else n-gram
    /// drafts (<see cref="ChatModelOptions.NgramDraftTokens"/>), else null.
    /// </summary>
    internal static ISpeculator? CreateSpeculator(LlmModel model, ChatModelOptions chat, int slots, int contextLength, long? kvTokens, bool media)
    {
        ISpeculator? speculator = UsesDraftHead(model, chat)
            ? model.CreateMtpSpeculator(slots, chat.MtpDraftTokens, contextLength, kvTokens, media)
            : chat.NgramDraftTokens > 0 ? new NgramSpeculator(chat.NgramDraftTokens) : null;
        if (speculator is BlockDraftSpeculator block)
        {
            block.MinConfidence = chat.DraftMinConfidence;
        }

        return speculator;
    }

    /// <summary>
    /// The image / audio prompt builders of an engine whose decoders take media rows (<paramref name="first"/>), or null. Created before the engine
    /// starts its threads (which prepare the decode steps on the device).
    /// </summary>
    internal static GenerationEngineMedia? CreateMedia(LlmModel model, ChatModelOptions chat, bool media, IBatchDecoder first)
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
    internal static void CompileMedia(LlmModel model, ChatModelOptions chat, bool media, IBatchDecoder first)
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
    internal static IReadOnlyList<DeviceInfo> DevicesOf(LlmLoadOptions load) => [.. load.Devices.Select(d => d.Device.Info)];
}
