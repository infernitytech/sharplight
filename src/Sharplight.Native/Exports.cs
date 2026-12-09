using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Sharplight.Native;

/// <summary>
/// The exported functions of <c>include/sharplight.h</c>. Every fallible one runs in <see cref="Guard(byte**, Action, bool)"/>: no exception leaves the library.
/// </summary>
internal static unsafe partial class Exports
{
    [UnmanagedCallersOnly(EntryPoint = "sharplight_abi_version", CallConvs = [typeof(CallConvCdecl)])]
    public static uint AbiVersion() => NativeVersion.Abi;

    [UnmanagedCallersOnly(EntryPoint = "sharplight_version", CallConvs = [typeof(CallConvCdecl)])]
    public static byte* Version()
    {
        try
        {
            return NativeVersion.Utf8Text;
        }
        catch (Exception)
        {
            // Only without memory; the literal is in the image.
            fixed (byte* unknown = "unknown"u8)
            {
                return unknown;
            }
        }
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_status_name", CallConvs = [typeof(CallConvCdecl)])]
    public static byte* StatusName(int status)
    {
        var name = (NativeStatus)status switch
        {
            NativeStatus.Ok => "ok"u8,
            NativeStatus.InvalidArgument => "invalid_argument"u8,
            NativeStatus.AbiMismatch => "abi_mismatch"u8,
            NativeStatus.InvalidState => "invalid_state"u8,
            NativeStatus.File => "file"u8,
            NativeStatus.ModelUnsupported => "model_unsupported"u8,
            NativeStatus.OutOfMemory => "out_of_memory"u8,
            NativeStatus.DeviceLost => "device_lost"u8,
            NativeStatus.Cancelled => "cancelled"u8,
            NativeStatus.Internal => "internal"u8,
            _ => "unknown"u8,
        };

        // Literals are NUL terminated and lie in the image, which never moves.
        return (byte*)Unsafe.AsPointer(ref MemoryMarshal.GetReference(name));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_free", CallConvs = [typeof(CallConvCdecl)])]
    public static void Free(void* pointer) => NativeMemory.Free(pointer);

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_create", CallConvs = [typeof(CallConvCdecl)])]
    public static int EngineCreate(void* options, nint* engine, byte** error)
    {
        return Guard(error, engine, "engine", () =>
        {
            if (options == null)
            {
                throw NativeApiException.InvalidArgument("options is NULL.");
            }

            // The first two fields never move, so they are readable whatever header the host was built with.
            uint size = *(uint*)options;
            uint abi = ((uint*)options)[1];
            if (abi != NativeVersion.Abi)
            {
                throw new NativeApiException(NativeStatus.AbiMismatch,
                    $"The host was built for ABI {abi}, this library (Sharplight {NativeVersion.Text}) has ABI {NativeVersion.Abi}. Build the host with the header of this library.");
            }

            var read = ReadSized<NativeEngineOptions>(options, size, "sharplight_engine_options");
            if (read.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument("options.reserved is not 0.");
            }

            if (read.Providers == null && read.ProviderCount > 0)
            {
                throw NativeApiException.InvalidArgument("options.providers is NULL but provider_count is not 0.");
            }

            if (read.ProviderCount > MaxProviders)
            {
                throw NativeApiException.InvalidArgument($"options.provider_count {read.ProviderCount} is more than there are providers.");
            }

            var providers = new string[(int)read.ProviderCount];
            for (int i = 0; i < providers.Length; i++)
            {
                providers[i] = Utf8.Read(read.Providers[i], "options.providers") ?? throw NativeApiException.InvalidArgument($"options.providers[{i}] is NULL.");
            }

            var root = Utf8.Read(read.StorageRoot, "options.storage_root");
            if (string.IsNullOrWhiteSpace(root))
            {
                throw NativeApiException.InvalidArgument("options.storage_root is required.");
            }

            var settings = ReadProcessSettings(read);
            var log = new LogSink(read.LogCallback, read.LogUserData, LogSink.LevelOf(read.LogLevel));
            *engine = NativeHandles.Engines.Add(new NativeEngine(root, providers, settings, log));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_destroy", CallConvs = [typeof(CallConvCdecl)])]
    public static int EngineDestroy(nint engine, byte** error)
    {
        return Guard(error, () =>
        {
            if (engine != 0)
            {
                NativeHandles.Engines.Remove(engine, e => e.BeginClose()).Dispose();
            }
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_get_devices", CallConvs = [typeof(CallConvCdecl)])]
    public static int EngineGetDevices(nint engine, nint* devices, byte** error)
    {
        return Guard(error, devices, "devices", () =>
        {
            NativeHandles.Engines.Use(engine, e => *devices = (nint)NativeDeviceWriter.WriteList(e.Devices()));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_select_device", CallConvs = [typeof(CallConvCdecl)])]
    public static int EngineSelectDevice(nint engine, byte* selection, nint* device, byte** error)
    {
        return Guard(error, device, "device", () =>
        {
            NativeHandles.Engines.Use(engine, e =>
            {
                var (selected, status) = e.Select(Utf8.Read(selection, "selection") ?? "auto");
                *device = (nint)NativeDeviceWriter.Write(selected, status);
            });
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_get_restart_required", CallConvs = [typeof(CallConvCdecl)])]
    public static int EngineGetRestartRequired(nint engine, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            NativeHandles.Engines.Use(engine, e => *result = (nint)NativeResults.RestartRequired(e.RestartRequired()));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_plan_fit", CallConvs = [typeof(CallConvCdecl)])]
    public static int EnginePlanFit(nint engine, void* options, nint* fit, byte** error)
    {
        return Guard(error, fit, "fit", () =>
        {
            var model = ReadModelOptions(options);
            NativeHandles.Engines.Use(engine, e => *fit = (nint)NativeResults.Fit(e.PlanFit(model)));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_engine_precompile", CallConvs = [typeof(CallConvCdecl)])]
    public static int EnginePrecompile(nint engine, void* model, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var hosted = ReadModelOptions(model);
            var call = ReadCallOptions(options, "sharplight_precompile_options");
            if ((call.Flags & ~PrecompileIntoPackage) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{call.Flags:x} has unknown flags.");
            }

            var cancellation = Cancellation(call.Cancellation);
            NativeHandles.Engines.Use(engine, e => Run(call, sink =>
            {
                *result = (nint)NativeResults.Precompile(e.Precompile(hosted, (call.Flags & PrecompileIntoPackage) != 0, sink, cancellation));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_create", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelCreate(nint engine, void* options, nint* model, byte** error)
    {
        return Guard(error, model, "model", () =>
        {
            var hosted = ReadModelOptions(options);
            NativeHandles.Engines.Use(engine, e =>
            {
                var handle = NativeHandles.Models.Add(e.CreateModel(engine, hosted));
                e.Track(handle);
                *model = handle;
            });
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_load", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelLoad(nint model, void* options, byte** error)
    {
        return Guard(error, () =>
        {
            var call = ReadCallOptions(options, "sharplight_load_options");
            if (call.Flags != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{call.Flags:x} has unknown flags.");
            }

            var cancellation = Cancellation(call.Cancellation);
            OnModel(model, (e, m) => Run(call, sink => e.Load(m, sink, cancellation)));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_unload", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelUnload(nint model, uint drainMs, byte** error)
    {
        return Guard(error, () => OnModel(model, (e, m) => e.Release(m, TimeSpan.FromMilliseconds(drainMs))));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_get_info", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGetInfo(nint model, nint* info, byte** error)
    {
        return Guard(error, info, "info", () => OnModel(model, (e, m) => *info = (nint)NativeResults.Info(m, e.Describe(m))));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_get_load_statistics", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGetLoadStatistics(nint model, nint* statistics, byte** error)
    {
        return Guard(error, statistics, "statistics", () => OnModel(model, (e, m) => *statistics = (nint)NativeResults.LoadStatistics(e.LoadStatistics(m))));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_get_task_info", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGetTaskInfo(nint model, nint* info, byte** error)
    {
        return Guard(error, info, "info", () => OnModel(model, (e, m) => *info = (nint)e.OnLoaded(m, clients =>
        {
            var task = m.Options.Task ?? "chat";
            var client = clients is null ? null : NativeTaskInfo.Client(clients, task)
                ?? throw new NativeApiException(NativeStatus.ModelUnsupported, $"The model has no {task} client.");
            return (nint)NativeTaskInfo.Create(task, client);
        })));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_destroy", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelDestroy(nint model, byte** error)
    {
        return Guard(error, () =>
        {
            if (model == 0)
            {
                return;
            }

            var removed = NativeHandles.Models.Remove(model);
            if (NativeHandles.Engines.TryGet(removed.Engine) is not null)
            {
                try
                {
                    NativeHandles.Engines.Use(removed.Engine, e =>
                    {
                        e.Forget(model);
                        e.Release(removed, TimeSpan.Zero);
                    });
                }
                catch (NativeApiException)
                {
                    // The engine is being destroyed; it unloads the model.
                }
            }
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_chat", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelChat(nint model, void* request, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var read = ReadChatRequest(request);
            var chat = NativeChat.Build(read, *(uint*)request, warmUp: false);
            var sink = read.OnText == null ? null : new TextSink(read.OnText, read.UserData);
            var spoken = NativeChat.SpokenAnswer(read);
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnChat(m, cancellation, (service, token) =>
            {
                if (spoken is not { } speak)
                {
                    return NativeChat.Run(service, chat, sink, token);
                }

                // The answer in the model's own voice (#1500): its audio comes through on_audio while the text streams.
                var answer = NativeChat.BeginAnswer(service, speak.Voice, token);
                try
                {
                    return NativeChat.Run(service, chat with { Speech = answer }, sink, token,
                        (delegate* unmanaged[Cdecl]<void*, NativeAudioChunk*, void>)speak.OnAudio, read.UserData);
                }
                finally
                {
                    answer.Dispose();
                }
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_warm_up", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelWarmUp(nint model, void* prefix, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var read = ReadChatRequest(prefix);
            var chat = NativeChat.Build(read, *(uint*)prefix, warmUp: true);
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnChat(m, cancellation, (service, token) => NativeChat.WarmUp(service, chat, token)));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_live_transcription_start", CallConvs = [typeof(CallConvCdecl)])]
    public static int LiveTranscriptionStart(nint model, void* options, nint* live, byte** error)
    {
        return Guard(error, live, "live", () =>
        {
            if (options == null)
            {
                throw NativeApiException.InvalidArgument("The live transcription options are NULL.");
            }

            var read = ReadSized<NativeLiveOptions>(options, *(uint*)options, "sharplight_live_transcription_options");
            var speech = LiveOptions(read);
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) =>
            {
                var started = e.StartLive(m, speech, cancellation, read.OnUpdate, read.UserData);
                var handle = NativeHandles.LiveTranscriptions.Add(started);
                e.TrackLive(handle);
                *live = handle;
            });
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_live_transcription_push", CallConvs = [typeof(CallConvCdecl)])]
    public static int LiveTranscriptionPush(nint live, float* samples, nuint frames, uint sampleRate, uint channels, byte** error)
    {
        return Guard(error, () =>
        {
            var copy = ReadAudio(samples, frames, sampleRate, channels);
            NativeHandles.LiveTranscriptions.Use(live, l => l.Push(copy, (int)sampleRate, (int)channels));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_live_transcription_finish", CallConvs = [typeof(CallConvCdecl)])]
    public static int LiveTranscriptionFinish(nint live, byte** error)
    {
        return Guard(error, () =>
        {
            if (live == 0)
            {
                return;
            }

            // Out of the table first: later calls with the handle fail, and the engine no longer ends it.
            var removed = NativeHandles.LiveTranscriptions.Remove(live);
            NativeHandles.Engines.TryGet(removed.Engine)?.ForgetLive(live);
            removed.Finish();
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_speech_conversation_start", CallConvs = [typeof(CallConvCdecl)])]
    public static int SpeechConversationStart(nint model, void* options, nint* conversation, byte** error)
    {
        return Guard(error, conversation, "conversation", () =>
        {
            if (options == null)
            {
                throw NativeApiException.InvalidArgument("The speech conversation options are NULL.");
            }

            var read = ReadSized<NativeConversationOptions>(options, *(uint*)options, "sharplight_speech_conversation_options");
            var settings = ConversationOptions(read);
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) =>
            {
                var started = e.StartConversation(m, settings, cancellation, read.OnText, read.OnAudio, read.UserData);
                var handle = NativeHandles.SpeechConversations.Add(started);
                e.TrackConversation(handle);
                *conversation = handle;
            });
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_speech_conversation_push", CallConvs = [typeof(CallConvCdecl)])]
    public static int SpeechConversationPush(nint conversation, float* samples, nuint frames, uint sampleRate, uint channels, byte** error)
    {
        return Guard(error, () =>
        {
            var copy = ReadAudio(samples, frames, sampleRate, channels);
            NativeHandles.SpeechConversations.Use(conversation, c => c.Push(copy, (int)sampleRate, (int)channels));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_speech_conversation_finish", CallConvs = [typeof(CallConvCdecl)])]
    public static int SpeechConversationFinish(nint conversation, byte** error)
    {
        return Guard(error, () =>
        {
            if (conversation == 0)
            {
                return;
            }

            // Out of the table first: later calls with the handle fail, and the engine no longer ends it.
            var removed = NativeHandles.SpeechConversations.Remove(conversation);
            NativeHandles.Engines.TryGet(removed.Engine)?.ForgetConversation(conversation);
            removed.Finish();
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_transcribe", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelTranscribe(nint model, float* samples, nuint frames, uint sampleRate, uint channels, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = System.Diagnostics.Stopwatch.GetTimestamp();
            using var audio = ReadAudioPooled(samples, frames, sampleRate, channels);
            if (audio.Length == 0)
            {
                throw NativeApiException.InvalidArgument("frames is 0: there is no recording to transcribe.");
            }

            var read = options == null ? default : ReadSized<NativeTranscriptionOptions>(options, *(uint*)options, "sharplight_transcription_options");
            if ((read.Flags & ~TranscribeFlags) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            var language = Utf8.Read(read.Language, "options.language");
            var prompt = Utf8.Read(read.Prompt, "options.prompt");
            var speech = new Speech.SpeechRecognitionOptions
            {
                Language = string.IsNullOrWhiteSpace(language) ? null : language,
                Prompt = string.IsNullOrWhiteSpace(prompt) ? null : prompt,
                Translate = (read.Flags & TranscribeTranslate) != 0,
            };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) =>
            {
                var (transcription, wait) = e.Transcribe(m, new Audio.AudioBuffer(audio.Memory, (int)sampleRate, (int)channels), speech, cancellation);
                *result = (nint)NativeTranscriptionWriter.Write(transcription, wait, System.Diagnostics.Stopwatch.GetElapsedTime(started));
            });
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_cancellation_create", CallConvs = [typeof(CallConvCdecl)])]
    public static int CancellationCreate(nint* cancellation, byte** error)
    {
        return Guard(error, cancellation, "cancellation", () => *cancellation = NativeHandles.Cancellations.Add(new CancellationTokenSource()));
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_cancellation_cancel", CallConvs = [typeof(CallConvCdecl)])]
    public static int CancellationCancel(nint cancellation, byte** error)
    {
        // Allowed from callbacks: the cancellation's callbacks run on other threads, never in the caller's.
        return Guard(error, () => NativeHandles.Cancellations.Use(cancellation, source => source.CancelAsync()), fromCallback: true);
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_cancellation_destroy", CallConvs = [typeof(CallConvCdecl)])]
    public static int CancellationDestroy(nint cancellation, byte** error)
    {
        return Guard(error, () =>
        {
            if (cancellation != 0)
            {
                // Not disposed: calls that took its token may still be observing it.
                NativeHandles.Cancellations.Remove(cancellation);
            }
        });
    }

    /// <summary>Flag <c>SHARPLIGHT_PRECOMPILE_INTO_PACKAGE</c>.</summary>
    private const uint PrecompileIntoPackage = 1;

    /// <summary>Flag <c>SHARPLIGHT_MODEL_CPU_OFFLOAD</c>.</summary>
    private const uint ModelCpuOffload = 1;

    /// <summary>Audio rates and channels a push may have (#959).</summary>
    private const uint MinSampleRate = 1000;
    private const uint MaxSampleRate = 768_000;
    private const uint MaxChannels = 64;

    /// <summary>Flag <c>SHARPLIGHT_TRANSCRIBE_TRANSLATE</c> (#982), of whole-recording and live transcriptions.</summary>
    internal const uint TranscribeTranslate = 1;

    /// <summary>The flags <c>SHARPLIGHT_TRANSCRIBE_*</c>.</summary>
    private const uint TranscribeFlags = TranscribeTranslate;

    /// <summary>Checks and copies <paramref name="frames"/> frames of interleaved samples (a push the engine keeps after the call).</summary>
    internal static float[] ReadAudio(float* samples, nuint frames, uint sampleRate, uint channels)
        => CheckAudio(samples, frames, sampleRate, channels).ToArray();

    /// <summary>
    /// Checks and copies a whole recording of a one-shot call into a buffer of <see cref="NativeBuffers.Pool"/> (#1518); the call disposes it once
    /// its result is written (nothing of the engine keeps the input afterwards).
    /// </summary>
    internal static PooledBuffer<float> ReadAudioPooled(float* samples, nuint frames, uint sampleRate, uint channels)
        => NativeBuffers.Pool.RentCopy(CheckAudio(samples, frames, sampleRate, channels));

    /// <summary>Checks <paramref name="frames"/> frames of interleaved samples; returns a view of the host's memory.</summary>
    private static ReadOnlySpan<float> CheckAudio(float* samples, nuint frames, uint sampleRate, uint channels)
    {
        if (sampleRate is < MinSampleRate or > MaxSampleRate)
        {
            throw NativeApiException.InvalidArgument($"sample_rate {sampleRate} is not between {MinSampleRate} and {MaxSampleRate}.");
        }

        if (channels is < 1 or > MaxChannels)
        {
            throw NativeApiException.InvalidArgument($"channels {channels} is not between 1 and {MaxChannels}.");
        }

        if (frames > (nuint)(Array.MaxLength / (int)channels))
        {
            throw NativeApiException.InvalidArgument($"frames {frames} is too many for one call.");
        }

        if (samples == null && frames > 0)
        {
            throw NativeApiException.InvalidArgument("samples is NULL.");
        }

        return new ReadOnlySpan<float>(samples, (int)frames * (int)channels);
    }

    /// <summary>Flags <c>SHARPLIGHT_CONVERSATION_*</c> (#1500).</summary>
    private const uint ConversationSeed = 1;
    private const uint ConversationSampled = 2;
    private const uint ConversationNoListenAfter = 4;
    private const uint ConversationFlags = ConversationSeed | ConversationSampled | ConversationNoListenAfter;

    /// <summary>The longest <c>listen_after_ms</c> (10 min).</summary>
    private const uint MaxListenAfterMs = 600_000;

    /// <summary>Reads <c>sharplight_speech_conversation_options</c> into conversation options; every value is checked here.</summary>
    private static Speech.SpeechConversationOptions ConversationOptions(NativeConversationOptions read)
    {
        if ((read.Flags & ~ConversationFlags) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        if (read.OnText == null && read.OnAudio == null)
        {
            throw NativeApiException.InvalidArgument("options.on_text and options.on_audio are both NULL: the conversation's reply would go nowhere.");
        }

        if (read.ListenAfterMs > MaxListenAfterMs || ((read.Flags & ConversationNoListenAfter) != 0 && read.ListenAfterMs != 0))
        {
            throw NativeApiException.InvalidArgument(read.ListenAfterMs > MaxListenAfterMs
                ? $"options.listen_after_ms {read.ListenAfterMs} is more than {MaxListenAfterMs}."
                : "options.listen_after_ms is set together with SHARPLIGHT_CONVERSATION_NO_LISTEN_AFTER.");
        }

        if (read.ChunkFrames > 1000)
        {
            throw NativeApiException.InvalidArgument($"options.chunk_frames {read.ChunkFrames} is more than 1000.");
        }

        long? seed = (read.Flags & ConversationSeed) != 0 ? unchecked((long)read.Seed) : null;
        bool sampling = (read.Flags & ConversationSampled) != 0;
        if (!sampling && (read.AudioTemperature != 0 || read.AudioTopK != 0 || read.AudioTopP != 0 || read.TextTemperature != 0 || read.TextTopK != 0
            || read.TextTopP != 0))
        {
            throw NativeApiException.InvalidArgument("options.audio_* / text_* sampling fields are set without SHARPLIGHT_CONVERSATION_SAMPLING.");
        }

        var voice = Utf8.Read(read.Voice, "options.voice");
        var defaults = new Speech.SpeechConversationOptions();
        return new Speech.SpeechConversationOptions
        {
            AudioSampling = sampling
                ? ConversationSampling(read.AudioTemperature, read.AudioTopK, read.AudioTopP, seed, "audio")
                : new Llm.SamplingOptions { Seed = seed },
            TextSampling = sampling
                ? ConversationSampling(read.TextTemperature, read.TextTopK, read.TextTopP, seed, "text")
                : new Llm.SamplingOptions(),
            ListenAfter = (read.Flags & ConversationNoListenAfter) != 0 ? TimeSpan.Zero
                : read.ListenAfterMs > 0 ? TimeSpan.FromMilliseconds(read.ListenAfterMs) : defaults.ListenAfter,
            ChunkFrames = read.ChunkFrames > 0 ? (int)read.ChunkFrames : defaults.ChunkFrames,
            Voice = string.IsNullOrWhiteSpace(voice) ? null : voice,
        };
    }

    private static Llm.SamplingOptions ConversationSampling(float temperature, int topK, float topP, long? seed, string name)
    {
        if (!(temperature >= 0) || float.IsInfinity(temperature))
        {
            throw NativeApiException.InvalidArgument($"options.{name}_temperature {temperature} is not valid (0 = greedy).");
        }

        if (topK < 0 || !(topP is >= 0 and <= 1))
        {
            throw NativeApiException.InvalidArgument($"options.{name}_top_k {topK} / {name}_top_p {topP} is not valid.");
        }

        return new Llm.SamplingOptions { Temperature = temperature, TopK = topK, TopP = topP > 0 ? topP : 1f, Seed = seed };
    }

    /// <summary>The flags <c>SHARPLIGHT_LIVE_*</c>.</summary>
    private const uint LiveFlags = NativeLiveTranscription.NoPartials | TranscribeTranslate;

    /// <summary>Reads <c>sharplight_live_transcription_options</c> into recognition options; every value is checked here.</summary>
    private static Speech.SpeechRecognitionOptions LiveOptions(NativeLiveOptions read)
    {
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        if ((read.Flags & ~LiveFlags) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        if (read.OnUpdate == null)
        {
            throw NativeApiException.InvalidArgument("options.on_update is NULL.");
        }

        if (read.UpdateIntervalMs is > 0 and (< 100 or > 30_000))
        {
            throw NativeApiException.InvalidArgument($"options.update_interval_ms {read.UpdateIntervalMs} is not between 100 and 30000.");
        }

        if (read.MaxPendingAudioMs is > 0 and (< 1000 or > 600_000))
        {
            throw NativeApiException.InvalidArgument($"options.max_pending_audio_ms {read.MaxPendingAudioMs} is not between 1000 and 600000.");
        }

        if (read.AgreementPasses is < 0 or > 10)
        {
            throw NativeApiException.InvalidArgument($"options.agreement_passes {read.AgreementPasses} is not between 0 (the default) and 10.");
        }

        var defaults = new Speech.LiveTranscriptionOptions();
        var language = Utf8.Read(read.Language, "options.language");
        var prompt = Utf8.Read(read.Prompt, "options.prompt");
        return new Speech.SpeechRecognitionOptions
        {
            Language = string.IsNullOrWhiteSpace(language) ? null : language,
            Prompt = string.IsNullOrWhiteSpace(prompt) ? null : prompt,
            Translate = (read.Flags & TranscribeTranslate) != 0,
            Live = new Speech.LiveTranscriptionOptions
            {
                UpdateInterval = read.UpdateIntervalMs > 0 ? TimeSpan.FromMilliseconds(read.UpdateIntervalMs) : defaults.UpdateInterval,
                MaxPendingAudio = read.MaxPendingAudioMs > 0 ? TimeSpan.FromMilliseconds(read.MaxPendingAudioMs) : defaults.MaxPendingAudio,
                AgreementPasses = read.AgreementPasses > 0 ? read.AgreementPasses : defaults.AgreementPasses,
                PartialResults = (read.Flags & NativeLiveTranscription.NoPartials) == 0,
            },
        };
    }

    /// <summary>More providers than the library has can only be a garbage count.</summary>
    private const nuint MaxProviders = 64;

    /// <summary>A garbage count of toggles or device indices must not read through the host's memory.</summary>
    private const nuint MaxListEntries = 4096;

    /// <summary>
    /// The process-wide settings of <c>sharplight_engine_options</c> as feature toggles (canonical names), checked here; the typed fields
    /// become the toggles of their environment variables. Applied by <see cref="NativeEngine"/> once the engine's own options are valid.
    /// </summary>
    private static List<KeyValuePair<string, string>> ReadProcessSettings(NativeEngineOptions read)
    {
        var toggles = new List<KeyValuePair<string, string>>();
        if (read.FeatureToggles == null && read.FeatureToggleCount > 0)
        {
            throw NativeApiException.InvalidArgument("options.feature_toggles is NULL but feature_toggle_count is not 0.");
        }

        if (read.FeatureToggleCount > MaxListEntries)
        {
            throw NativeApiException.InvalidArgument($"options.feature_toggle_count {read.FeatureToggleCount} is not valid.");
        }

        for (int i = 0; i < (int)read.FeatureToggleCount; i++)
        {
            var text = Utf8.Read(read.FeatureToggles[i], "options.feature_toggles") ?? throw NativeApiException.InvalidArgument($"options.feature_toggles[{i}] is NULL.");
            try
            {
                toggles.Add(Runtime.FeatureToggles.ParseAssignment(text));
            }
            catch (FormatException exception)
            {
                throw NativeApiException.InvalidArgument($"options.feature_toggles[{i}]: {exception.Message}");
            }
        }

        void Typed(string field, string name, string? value)
        {
            if (value is null)
            {
                return;
            }

            if (toggles.Any(toggle => toggle.Key == name))
            {
                throw NativeApiException.InvalidArgument($"options.{field} and options.feature_toggles both set {name}.");
            }

            toggles.Add(new KeyValuePair<string, string>(name, value));
        }

        var library = Utf8.Read(read.VulkanLibrary, "options.vulkan_library");
        if (library is not null && string.IsNullOrWhiteSpace(library))
        {
            throw NativeApiException.InvalidArgument("options.vulkan_library is empty.");
        }

        Typed("vulkan_library", "SHARPLIGHT_VULKAN_LIBRARY", library);
        if (read.VulkanDevices == null && read.VulkanDeviceCount > 0)
        {
            throw NativeApiException.InvalidArgument("options.vulkan_devices is NULL but vulkan_device_count is not 0.");
        }

        if (read.VulkanDeviceCount > MaxListEntries)
        {
            throw NativeApiException.InvalidArgument($"options.vulkan_device_count {read.VulkanDeviceCount} is not valid.");
        }

        if (read.VulkanDeviceCount > 0)
        {
            var indices = new ReadOnlySpan<uint>(read.VulkanDevices, (int)read.VulkanDeviceCount).ToArray();
            if (indices.Any(index => index > int.MaxValue))
            {
                throw NativeApiException.InvalidArgument("options.vulkan_devices has an index above INT32_MAX.");
            }

            Typed("vulkan_devices", "SHARPLIGHT_VK_DEVICES", string.Join(',', indices.Distinct().Order()));
        }

        if (read.DeviceMemoryLimit > long.MaxValue || read.MaxAllocation > long.MaxValue)
        {
            throw NativeApiException.InvalidArgument("options.device_memory_limit and max_allocation must be below 2^63.");
        }

        Typed("device_memory_limit", Runtime.DeviceMemoryLimits.DeviceMemoryVariable, read.DeviceMemoryLimit > 0 ? read.DeviceMemoryLimit.ToString(System.Globalization.CultureInfo.InvariantCulture) : null);
        Typed("max_allocation", Runtime.DeviceMemoryLimits.MaxAllocationVariable, read.MaxAllocation > 0 ? read.MaxAllocation.ToString(System.Globalization.CultureInfo.InvariantCulture) : null);
        return toggles;
    }

    /// <summary>Runs <paramref name="call"/> with the model and its engine, holding both.</summary>
    private static void OnModel(nint model, Action<NativeEngine, NativeModel> call)
        => NativeHandles.Models.Use(model, m => NativeHandles.Engines.Use(m.Engine, e => call(e, m)));

    /// <summary>Runs <paramref name="body"/> with the call's progress sink, which is closed before the call returns.</summary>
    private static void Run(NativeCallOptions call, Action<ProgressSink?> body)
    {
        var sink = call.Progress == null ? null : new ProgressSink(call.Progress, call.ProgressUserData);
        try
        {
            body(sink);
        }
        finally
        {
            sink?.Close();
        }
    }

    /// <summary>The token of a cancellation handle (none for 0).</summary>
    private static CancellationToken Cancellation(nint handle)
        => handle == 0 ? CancellationToken.None : NativeHandles.Cancellations.Use(handle, source => source.Token);

    private static NativeChatRequest ReadChatRequest(void* request)
        => request == null
            ? throw NativeApiException.InvalidArgument("The request is NULL.")
            : ReadSized<NativeChatRequest>(request, *(uint*)request, "sharplight_chat_request");

    private static NativeCallOptions ReadCallOptions(void* options, string name)
        => options == null ? default : ReadSized<NativeCallOptions>(options, *(uint*)options, name);

    /// <summary>Reads <c>sharplight_model_options</c> into hosting options; every value is checked here.</summary>
    internal static Hosting.HostedModelOptions ReadModelOptions(void* options)
    {
        if (options == null)
        {
            throw NativeApiException.InvalidArgument("The model options are NULL.");
        }

        var read = ReadSized<NativeModelOptions>(options, *(uint*)options, "sharplight_model_options");
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        var path = Utf8.Read(read.Path, "options.path");
        if (string.IsNullOrWhiteSpace(path))
        {
            throw NativeApiException.InvalidArgument("options.path is required.");
        }

        if (read.ContextLength < 0 || read.Slots < 0 || read.KvTokens < 0 || read.BatchTokens < 0)
        {
            throw NativeApiException.InvalidArgument("options.context_length, slots, kv_tokens and batch_tokens must not be negative.");
        }

        if (read.ImageTokens < 0 || read.DefaultImageTokens < 0)
        {
            throw NativeApiException.InvalidArgument("options.image_tokens and default_image_tokens must not be negative.");
        }

        if ((read.Flags & ~ModelCpuOffload) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        var kvType = Utf8.Read(read.KvType, "options.kv_type");
        if (kvType is not null && Tensors.DataType.TryGet(kvType) is null)
        {
            throw NativeApiException.InvalidArgument($"options.kv_type '{kvType}' is not a data type (e.g. f16, bf16, q8_0).");
        }

        var task = Utf8.Read(read.Task, "options.task");
        // Every task kind of the runtime (#1485): "chat" (or NULL) is a language model, the others are task models of their kind, hosted as the
        // server hosts them (embedding kinds as embedding models, reranking as a reranker).
        var kind = task switch
        {
            null or "chat" => Llm.Serving.Hosting.HostedModelKind.Chat,
            _ when Hosting.Loaders.TaskKindClients.Handles(task) => Hosting.Loaders.TaskKindClients.HostedKind(task),
            _ => throw NativeApiException.InvalidArgument(
                $"options.task '{task}' is not a task of the C API (\"chat\", {string.Join(", ", Hosting.Loaders.TaskKindClients.ClientTypes.Keys.Order(StringComparer.Ordinal).Select(name => $"\"{name}\""))})."),
        };

        return new Hosting.HostedModelOptions
        {
            Name = "model",
            Kind = kind,
            Task = kind == Llm.Serving.Hosting.HostedModelKind.Chat ? null : task,
            Path = Path.GetFullPath(path),
            Device = Utf8.Read(read.Device, "options.device"),
            ContextLength = read.ContextLength > 0 ? read.ContextLength : null,
            Slots = read.Slots > 0 ? read.Slots : null,
            KvCacheTokens = read.KvTokens > 0 ? read.KvTokens : null,
            KvCacheType = kvType,
            BatchTokens = read.BatchTokens > 0 ? read.BatchTokens : null,
            CpuOffload = (read.Flags & ModelCpuOffload) != 0,
            Projector = Utf8.Read(read.Projector, "options.projector"),
            // The image budgets of a vision chat model (#2704), as the hosting JSON's imageTokens / defaultImageTokens (#2383).
            ImageTokens = read.ImageTokens > 0 ? read.ImageTokens : null,
            DefaultImageTokens = read.DefaultImageTokens > 0 ? read.DefaultImageTokens : null,
        };
    }

    /// <summary>Like <see cref="Guard(byte**, Action, bool)"/> for a function with a result, which is cleared first and required.</summary>
    private static int Guard(byte** error, nint* result, string name, Action body)
    {
        if (result == null)
        {
            return Guard(error, () => throw NativeApiException.InvalidArgument($"{name} is NULL."));
        }

        *result = 0;
        return Guard(error, body);
    }

    /// <summary>Runs an export: refuses calls from callbacks and turns every exception into a status and a message.</summary>
    private static int Guard(byte** error, Action body, bool fromCallback = false)
    {
        if (error != null)
        {
            *error = null;
        }

        try
        {
            if (NativeCallbacks.InCallback && !fromCallback)
            {
                throw new NativeApiException(NativeStatus.InvalidState, "The API cannot be called from a callback.");
            }

            body();
            return (int)NativeStatus.Ok;
        }
        catch (Exception exception)
        {
            return Fail(exception, error);
        }
    }

    private static int Fail(Exception exception, byte** error)
    {
        try
        {
            var (status, message) = NativeErrors.Describe(exception);
            if (error != null)
            {
                *error = Utf8.Allocate(message);
            }

            return (int)status;
        }
        catch (Exception)
        {
            // No memory for the message.
            return (int)NativeStatus.OutOfMemory;
        }
    }

    /// <summary>
    /// Copies an options struct of the host's size: fields the host does not know stay 0, and fields this library does not know must be 0
    /// (the host asks for something an older library cannot do).
    /// </summary>
    private static T ReadSized<T>(void* source, uint size, string name)
        where T : unmanaged
    {
        // 1 MiB: a garbage size must not read through the host's memory.
        if (size < 2 * sizeof(uint) || size > 1 << 20)
        {
            throw NativeApiException.InvalidArgument($"{name}.struct_size {size} is not valid.");
        }

        T result = default;
        var bytes = new ReadOnlySpan<byte>(source, (int)size);
        var known = bytes[..Math.Min(sizeof(T), bytes.Length)];
        known.CopyTo(new Span<byte>(&result, sizeof(T)));
        if (bytes[known.Length..].ContainsAnyExcept((byte)0))
        {
            throw NativeApiException.InvalidArgument($"{name} has fields this library (Sharplight {NativeVersion.Text}) does not know; it is older than the host's header.");
        }

        return result;
    }
}
