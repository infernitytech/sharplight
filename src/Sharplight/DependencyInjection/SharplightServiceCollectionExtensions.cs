using Sharplight;
using Sharplight.Runtime;

namespace Microsoft.Extensions.DependencyInjection;

/// <summary>
/// The one registration entry point for hosts that want Sharplight with its defaults: <c>services.AddSharplight()</c> registers the
/// storage layout, the image codecs, the model importers, the architectures, the execution providers, the task layer and the native audio and video
/// codecs; task clients for concrete models are added on top (<c>services.AddTextGenerator(...)</c>,
/// <c>services.AddSpeechRecognizer(...)</c>, ...).
/// </summary>
/// <remarks>
/// Every registration is idempotent and only adds services, so hosts can call the narrower aggregates
/// (<see cref="AddSharplightImporters"/>, <c>services.AddSharplightArchitectures()</c>, <see cref="AddSharplightProviders"/>,
/// <c>services.AddSharplightTasks()</c>) or the per-package ones (<c>services.AddGgufImporter()</c>, <c>services.AddCpuProvider()</c>)
/// instead, or add their own importers, adapters and providers next to the defaults. Options are ordinary
/// Microsoft.Extensions.Options: <c>services.Configure&lt;VulkanProviderOptions&gt;(...)</c>,
/// <c>services.Configure&lt;HuggingFaceImportOptions&gt;(...)</c>. Nothing is process-wide: two containers with different registrations
/// load models independently.
/// </remarks>
public static class SharplightServiceCollectionExtensions
{
    extension(IServiceCollection services)
    {
        /// <summary>
        /// Adds the storage layout (<c>services.AddSharplightStorage()</c>), the image codecs (<c>services.AddImageCodecs()</c>), the model importers (<see cref="AddSharplightImporters"/>),
        /// the architectures (<c>services.AddSharplightArchitectures()</c> and <c>services.AddVideoEnhancementArchitectures()</c>), the
        /// execution providers (Metal, Vulkan, CPU), the task layer (<c>services.AddSharplightTasks()</c>), the native audio codecs and
        /// devices (<c>services.AddSharplightAudio()</c>) and the FFmpeg video codecs (<c>services.AddSharplightVideo()</c>).
        /// <paramref name="configure"/> leaves parts out (<see cref="SharplightOptions"/>). Idempotent: a second call only adds what the
        /// first one left out. The CUDA provider comes from the Sharplight.Cuda package: call <c>services.AddCudaProvider()</c> next to it.
        /// </summary>
        /// <param name="configure">Turns parts off, or <see langword="null"/> for everything.</param>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplight(Action<SharplightOptions>? configure = null)
        {
            ArgumentNullException.ThrowIfNull(services);
            var options = new SharplightOptions();
            configure?.Invoke(options);
            services.AddSharplightStorage().AddImageCodecs().AddSharplightImporters().AddSharplightArchitectures();
            if (options.VideoEnhancement)
            {
                services.AddVideoEnhancementArchitectures();
            }

            if (options.Metal)
            {
                services.AddMetalProvider();
            }

            if (options.Vulkan)
            {
                services.AddVulkanProvider();
            }

            services.AddCpuProvider().AddSharplightTasks();
            if (options.Audio)
            {
                services.AddSharplightAudio();
            }

            if (options.Video)
            {
                services.AddSharplightVideo();
            }

            return services;
        }

        /// <summary>
        /// Adds the importers of every format the Sharplight package ships: GGUF, Hugging Face (safetensors and PyTorch shards), super-resolution
        /// (RRDBNet <c>.pth</c>), TripoSR, ONNX, whisper.cpp, diffusers, the text-to-speech and audio formats (Kokoro, ACE-Step, Stable Audio,
        /// Chatterbox, VoxCPM, F5-TTS, XTTS, CosyVoice, SNAC, Silero VAD), Ultralytics, SeedVR2 and <c>.slm</c> packages. Only importers:
        /// the architectures that build the opened models come from <c>services.AddSharplightArchitectures()</c>. Idempotent.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightImporters()
        {
            ArgumentNullException.ThrowIfNull(services);
            return services.AddGgufImporter()
                .AddHuggingFaceImporter()
                .AddSuperResolutionImporter()
                .AddTripoSrImporter()
                .AddOnnxImporter()
                .AddWhisperCppImporter()
                .AddKokoroImporter()
                .AddAceStepImporter()
                .AddStableAudioImporter()
                .AddChatterboxImporter()
                .AddVoxCpmImporter()
                .AddF5TtsImporter()
                .AddXttsImporter()
                .AddCosyVoiceImporter()
                .AddSnacImporter()
                .AddSileroVadImporter()
                .AddUltralyticsImporter()
                .AddSeedVrImporter()
                .AddDiffusersImporter()
                .AddPackageImporter();
        }

        /// <summary>
        /// Adds the Metal, Vulkan and CPU execution providers, in that order (so <see cref="ExecutionProviderCatalog.Discover"/> lists the
        /// GPUs first, and on Apple silicon the native Metal provider ahead of Vulkan through MoltenVK). A provider whose driver is missing
        /// (Metal everywhere but macOS; Vulkan on macOS unless the application adds the Sharplight.Vulkan.MoltenVK package) reports itself
        /// unavailable with the reason. The CUDA provider is not part of the Sharplight package: add Sharplight.Cuda and call
        /// <c>services.AddCudaProvider()</c>. Idempotent.
        /// </summary>
        /// <returns>The service collection.</returns>
        public IServiceCollection AddSharplightProviders()
        {
            ArgumentNullException.ThrowIfNull(services);
            return services.AddMetalProvider().AddVulkanProvider().AddCpuProvider();
        }
    }
}
