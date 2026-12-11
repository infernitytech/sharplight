using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Audio;
using Sharplight.Embeddings;
using Sharplight.Models;
using Sharplight.Speech;

namespace Sharplight.Native;

/// <summary>
/// The audio task functions of <c>include/sharplight.h</c> (#1489): voice activity, spoken-language identification (#2872), audio embeddings and zero-shot
/// classification, source separation, neural codecs, music and audio generation.
/// </summary>
internal static unsafe partial class Exports
{
    /// <summary>Flags <c>SHARPLIGHT_VAD_*</c>.</summary>
    private const uint VadNoPad = 1;
    private const uint VadSplitAtLast = 2;

    /// <summary>Flag <c>SHARPLIGHT_AUDIO_EMBED_NO_NORMALIZE</c>.</summary>
    private const uint AudioEmbedNoNormalize = 1;

    /// <summary>Flag <c>SHARPLIGHT_SEPARATION_OVERLAP</c>.</summary>
    private const uint SeparationOverlap = 1;

    /// <summary>Flags <c>SHARPLIGHT_MUSIC_*</c>.</summary>
    private const uint MusicSeed = 1;
    private const uint MusicGreedy = 2;

    /// <summary>Flag <c>SHARPLIGHT_AUDIO_GENERATION_SEED</c>.</summary>
    private const uint AudioGenerationSeed = 1;

    /// <summary>Codes of one decode at most (2^31 values do not fit an array).</summary>
    private const long MaxCodes = int.MaxValue;

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_detect_voice", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelDetectVoice(nint model, float* samples, nuint frames, uint sampleRate, uint channels, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            using var recording = ReadRecording(samples, frames, sampleRate, channels, "to analyze");
            var audio = recording.Audio;
            var read = options == null ? default : ReadSized<NativeVadOptions>(options, *(uint*)options, "sharplight_vad_options");
            var detection = VadOptions(read);
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<IVoiceActivityDetector, nint>(m, ModelKinds.VoiceActivity, cancellation, (detector, token) =>
            {
                // The probabilities once, segmented as the detector's DetectAsync does, so the result carries both.
                using var probabilities = detector.GetProbabilitiesAsync(audio, token).GetAwaiter().GetResult();
                long analyzed = (long)Math.Round(audio.FrameCount * (double)detector.SampleRate / audio.SampleRate);
                var segments = SpeechSegmentation.FromProbabilities(probabilities.Span, detector.FrameSamples, detector.SampleRate, analyzed, detection);
                return (nint)NativeAudioResults.VoiceActivity(segments, probabilities.Span, detector.FrameSamples, detector.SampleRate, audio.SampleRate,
                    audio.FrameCount, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    /// <summary>Reads <c>sharplight_vad_options</c>; every value is checked here.</summary>
    private static VoiceActivityDetectionOptions VadOptions(NativeVadOptions read)
    {
        if ((read.Flags & ~(VadNoPad | VadSplitAtLast)) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        if (!(read.Threshold is >= 0f and <= 1f))
        {
            throw NativeApiException.InvalidArgument($"options.threshold {read.Threshold} is not between 0 and 1 (0 = 0.5).");
        }

        if (!(read.NegativeThreshold is >= 0f and <= 1f))
        {
            throw NativeApiException.InvalidArgument($"options.negative_threshold {read.NegativeThreshold} is not between 0 and 1 (0 = the default).");
        }

        var defaults = new VoiceActivityDetectionOptions();
        return defaults with
        {
            Threshold = read.Threshold > 0 ? read.Threshold : defaults.Threshold,
            NegativeThreshold = read.NegativeThreshold > 0 ? read.NegativeThreshold : null,
            MinSpeechDuration = read.MinSpeechMs > 0 ? TimeSpan.FromMilliseconds(read.MinSpeechMs) : defaults.MinSpeechDuration,
            MaxSpeechDuration = read.MaxSpeechMs > 0 ? TimeSpan.FromMilliseconds(read.MaxSpeechMs) : defaults.MaxSpeechDuration,
            MinSilenceDuration = read.MinSilenceMs > 0 ? TimeSpan.FromMilliseconds(read.MinSilenceMs) : defaults.MinSilenceDuration,
            SpeechPad = (read.Flags & VadNoPad) != 0 ? TimeSpan.Zero : read.SpeechPadMs > 0 ? TimeSpan.FromMilliseconds(read.SpeechPadMs) : defaults.SpeechPad,
            UseLongestSilenceAtMaxSpeech = (read.Flags & VadSplitAtLast) == 0,
        };
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_identify_language", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelIdentifyLanguage(nint model, float* samples, nuint frames, uint sampleRate, uint channels, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            using var recording = ReadRecording(samples, frames, sampleRate, channels, "to identify");
            var audio = recording.Audio;
            var read = options == null ? default : ReadSized<NativeLanguageIdOptions>(options, *(uint*)options, "sharplight_language_id_options");
            if (read.Flags != 0 || read.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} or options.reserved {read.Reserved} is not 0.");
            }

            if (read.TopK < 0)
            {
                throw NativeApiException.InvalidArgument($"options.top_k {read.TopK} is negative.");
            }

            var identification = new SpokenLanguageIdentificationOptions
            {
                TopK = read.TopK,
                Candidates = read.CandidateCount == 0 ? null : ReadTexts(read.Candidates, read.CandidateCount, "options.candidates"),
            };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<ISpokenLanguageIdentifier, nint>(m, ModelKinds.SpokenLanguageIdentification, cancellation, (identifier, token) =>
            {
                var identified = identifier.IdentifyAsync(audio, identification, token).GetAwaiter().GetResult();
                return (nint)NativeAudioResults.Classification(identified.Languages, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_embed_audio", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEmbedAudio(nint model, float* samples, nuint frames, uint sampleRate, uint channels, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            using var recording = ReadRecording(samples, frames, sampleRate, channels, "to embed");
            var audio = recording.Audio;
            var (embedding, cancellation, output) = AudioEmbeddingOptions(options);
            OnModel(model, (e, m) => *result = e.OnTask<IAudioEmbedder, nint>(m, ModelKinds.AudioEmbedding, cancellation, (embedder, token) =>
            {
                using var embedded = embedder.EmbedAudioAsync(audio, embedding, token).GetAwaiter().GetResult();
                return (nint)NativeTaskResults.Embedding(new TextEmbeddingResult([embedded.Embedding], [0]), Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_embed_audio_text", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEmbedAudioText(nint model, byte** texts, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadTexts(texts, count, "texts");
            var (embedding, cancellation, output) = AudioEmbeddingOptions(options);
            OnModel(model, (e, m) => *result = e.OnTask<IAudioEmbedder, nint>(m, ModelKinds.AudioEmbedding, cancellation, (embedder, token) =>
            {
                var embeddings = new ReadOnlyMemory<float>[inputs.Length];
                for (int i = 0; i < inputs.Length; i++)
                {
                    embeddings[i] = embedder.EmbedTextAsync(inputs[i], embedding, token).GetAwaiter().GetResult().Embedding;
                }

                return (nint)NativeTaskResults.Embedding(new TextEmbeddingResult(embeddings, new int[inputs.Length]), Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    /// <summary>Reads <c>sharplight_audio_embedding_options</c> (may be null); every value is checked here.</summary>
    private static (AudioEmbeddingOptions Options, CancellationToken Cancellation, NativeOutput Output) AudioEmbeddingOptions(void* options)
    {
        var read = options == null ? default : ReadSized<NativeAudioEmbeddingOptions>(options, *(uint*)options, "sharplight_audio_embedding_options");
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        if ((read.Flags & ~AudioEmbedNoNormalize) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        var embedding = new AudioEmbeddingOptions { Normalize = (read.Flags & AudioEmbedNoNormalize) == 0, LongAudio = LongAudio(read.LongAudio) };
        return (embedding, Cancellation(read.Cancellation), NativeOutput.Read(read.Output, "options.output"));
    }

    /// <summary>Reads <c>SHARPLIGHT_LONG_AUDIO_*</c>.</summary>
    private static LongAudioMode LongAudio(int value) => value switch
    {
        0 => LongAudioMode.First,
        1 => LongAudioMode.Average,
        2 => LongAudioMode.Fusion,
        _ => throw NativeApiException.InvalidArgument($"options.long_audio {value} is not a SHARPLIGHT_LONG_AUDIO_* value."),
    };

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_classify_audio", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelClassifyAudio(nint model, float* samples, nuint frames, uint sampleRate, uint channels, byte** labels, nuint labelCount, void* options,
        nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            using var recording = ReadRecording(samples, frames, sampleRate, channels, "to classify");
            var audio = recording.Audio;
            var candidates = ReadTexts(labels, labelCount, "labels");
            var read = options == null ? default : ReadSized<NativeAudioClassificationOptions>(options, *(uint*)options, "sharplight_audio_classification_options");
            if (read.Flags != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            if (read.TopK < 0)
            {
                throw NativeApiException.InvalidArgument($"options.top_k {read.TopK} is negative.");
            }

            var classification = new AudioClassificationOptions { TopK = read.TopK, LongAudio = LongAudio(read.LongAudio) };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<IAudioEmbedder, nint>(m, ModelKinds.AudioEmbedding, cancellation, (embedder, token) =>
            {
                var classified = embedder.ClassifyZeroShotAsync(audio, candidates, classification, token).GetAwaiter().GetResult();
                return (nint)NativeAudioResults.Classification(classified.Predictions, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_separate_audio", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelSeparateAudio(nint model, float* samples, nuint frames, uint sampleRate, uint channels, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            using var recording = ReadRecording(samples, frames, sampleRate, channels, "to separate");
            var audio = recording.Audio;
            var read = options == null ? default : ReadSized<NativeSeparationOptions>(options, *(uint*)options, "sharplight_separation_options");
            if (read.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument("options.reserved is not 0.");
            }

            if ((read.Flags & ~SeparationOverlap) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            var separation = new AudioSeparationOptions();
            if ((read.Flags & SeparationOverlap) != 0)
            {
                if (!(read.Overlap is >= 0f and < 1f))
                {
                    throw NativeApiException.InvalidArgument($"options.overlap {read.Overlap} is not between 0 and under 1.");
                }

                separation = separation with { Overlap = read.Overlap };
            }

            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IAudioSeparator, nint>(m, ModelKinds.AudioSeparation, cancellation, (separator, token) =>
            {
                var stems = NativeAudioTasks.Separate(separator, audio, separation, read.OnProgress, read.UserData, started, token);
                try
                {
                    return (nint)NativeAudioResults.Separation(stems, Stopwatch.GetElapsedTime(started), output);
                }
                finally
                {
                    foreach (var stem in stems)
                    {
                        stem.Dispose();
                    }
                }
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_encode_audio", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEncodeAudio(nint model, float* samples, nuint frames, uint sampleRate, uint channels, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            using var recording = ReadRecording(samples, frames, sampleRate, channels, "to encode");
            var audio = recording.Audio;
            var read = CodecOptions(options);
            if (read.Codebooks < 0)
            {
                throw NativeApiException.InvalidArgument($"options.codebooks {read.Codebooks} is negative.");
            }

            var encoding = new AudioCodecOptions { Codebooks = read.Codebooks > 0 ? read.Codebooks : null };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<IAudioCodec, nint>(m, ModelKinds.AudioCodec, cancellation, (codec, token) =>
            {
                using var codes = codec.EncodeAsync(audio, encoding, token).GetAwaiter().GetResult();
                return (nint)NativeAudioResults.Codes(codes, codec, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_decode_audio", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelDecodeAudio(nint model, void* codes, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var input = ReadCodes(codes);
            var read = CodecOptions(options);
            if (read.Codebooks != 0)
            {
                throw NativeApiException.InvalidArgument("options.codebooks is not 0: a decode uses the codebooks of the codes.");
            }

            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IAudioCodec, nint>(m, ModelKinds.AudioCodec, cancellation, (codec, token) =>
            {
                if (input.Codebooks > codec.CodebookCount)
                {
                    throw NativeApiException.InvalidArgument($"codes.codebooks {input.Codebooks} is more than the codec's {codec.CodebookCount}.");
                }

                foreach (int code in input.Values.Span)
                {
                    if ((uint)code >= (uint)codec.CodebookSize)
                    {
                        throw NativeApiException.InvalidArgument($"codes.codes has {code}, which is not in [0, {codec.CodebookSize}).");
                    }
                }

                using var audio = codec.DecodeAsync(input, token).GetAwaiter().GetResult();
                return (nint)NativeAudioResults.Audio(audio, 0, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    private static NativeAudioCodecOptions CodecOptions(void* options)
    {
        var read = options == null ? default : ReadSized<NativeAudioCodecOptions>(options, *(uint*)options, "sharplight_audio_codec_options");
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        if (read.Flags != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        return read;
    }

    /// <summary>Checks and copies a host's <c>sharplight_audio_codes</c>.</summary>
    private static CodecCodes ReadCodes(void* codes)
    {
        if (codes == null)
        {
            throw NativeApiException.InvalidArgument("codes is NULL.");
        }

        var read = ReadSized<NativeAudioCodes>(codes, *(uint*)codes, "sharplight_audio_codes");
        if (read.Codebooks == 0 || read.Frames == 0)
        {
            throw NativeApiException.InvalidArgument($"codes has {read.Codebooks} codebooks and {read.Frames} frames: there is nothing to decode.");
        }

        if ((ulong)read.Frames > MaxCodes || (long)read.Codebooks * (long)read.Frames > MaxCodes)
        {
            throw NativeApiException.InvalidArgument($"codes has {read.Codebooks} x {read.Frames} codes, too many for one call.");
        }

        if (read.Codes == null)
        {
            throw NativeApiException.InvalidArgument("codes.codes is NULL.");
        }

        if (read.ScaleCount > (nuint)read.Frames)
        {
            throw NativeApiException.InvalidArgument($"codes.scale_count {read.ScaleCount} is more than the frames ({read.Frames}).");
        }

        if (read.Scales == null && read.ScaleCount > 0)
        {
            throw NativeApiException.InvalidArgument("codes.scales is NULL but scale_count is not 0.");
        }

        int count = checked((int)read.Codebooks * (int)read.Frames);
        var values = new ReadOnlySpan<int>(read.Codes, count).ToArray();
        var scales = new ReadOnlySpan<float>(read.Scales, (int)read.ScaleCount).ToArray();
        return new CodecCodes((int)read.Codebooks, (int)read.Frames, values, scales);
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_generate_music", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGenerateMusic(nint model, byte* prompt, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var text = ReadPrompt(prompt);
            var read = options == null ? default : ReadSized<NativeMusicOptions>(options, *(uint*)options, "sharplight_music_options");
            var (request, music) = MusicOptions(read, text);
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IMusicGenerator, nint>(m, ModelKinds.MusicGeneration, cancellation, (generator, token) =>
            {
                var sized = request with { Duration = Duration(read.DurationMs, generator.MaxDuration) };
                using var generated = NativeAudioTasks.GenerateMusic(generator, sized, music, read.OnProgress, read.OnAudio, read.UserData, started, token);
                return (nint)NativeAudioResults.Audio(generated.Audio, generated.Seed, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    /// <summary>Reads <c>sharplight_music_options</c> into a request and options; every value is checked here.</summary>
    private static (MusicGenerationRequest Request, MusicGenerationOptions Options) MusicOptions(NativeMusicOptions read, string prompt)
    {
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        if ((read.Flags & ~(MusicSeed | MusicGreedy)) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        if (!(read.GuidanceScale >= 0f && float.IsFinite(read.GuidanceScale)))
        {
            throw NativeApiException.InvalidArgument($"options.guidance_scale {read.GuidanceScale} is negative or not finite.");
        }

        if (!(read.Temperature >= 0f && float.IsFinite(read.Temperature)))
        {
            throw NativeApiException.InvalidArgument($"options.temperature {read.Temperature} is negative or not finite.");
        }

        if (read.TopK < -1)
        {
            throw NativeApiException.InvalidArgument($"options.top_k {read.TopK} is not -1 (every code), 0 (the default) or positive.");
        }

        if (!(read.TopP is >= 0f and <= 1f))
        {
            throw NativeApiException.InvalidArgument($"options.top_p {read.TopP} is not between 0 and 1.");
        }

        AudioBuffer? melody = null;
        if (read.MelodySamples != null || read.MelodyFrames > 0)
        {
            var samples = ReadAudio(read.MelodySamples, read.MelodyFrames, read.MelodySampleRate, read.MelodyChannels);
            if (samples.Length == 0)
            {
                throw NativeApiException.InvalidArgument("options.melody_frames is 0: the melody is empty.");
            }

            melody = new AudioBuffer(samples, (int)read.MelodySampleRate, (int)read.MelodyChannels);
        }

        var request = new MusicGenerationRequest { Prompt = prompt, Melody = melody };
        var options = new MusicGenerationOptions
        {
            GuidanceScale = read.GuidanceScale > 0 ? read.GuidanceScale : null,
            Greedy = (read.Flags & MusicGreedy) != 0,
            Temperature = read.Temperature > 0 ? read.Temperature : null,
            TopK = read.TopK switch { 0 => null, -1 => 0, var k => k },
            TopP = read.TopP > 0 ? read.TopP : null,
            Seed = (read.Flags & MusicSeed) != 0 ? unchecked((long)read.Seed) : null,
        };
        return (request, options);
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_generate_audio", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelGenerateAudio(nint model, byte* prompt, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var text = ReadPrompt(prompt);
            var read = options == null ? default : ReadSized<NativeAudioGenerationOptions>(options, *(uint*)options, "sharplight_audio_generation_options");
            var (request, generation) = AudioGenerationOptions(read, text);
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IAudioGenerator, nint>(m, ModelKinds.AudioGeneration, cancellation, (generator, token) =>
            {
                var sized = request with { Duration = Duration(read.DurationMs, generator.MaxDuration) };
                using var generated = NativeAudioTasks.GenerateAudio(generator, sized, generation, read.OnProgress, read.UserData, started, token);
                return (nint)NativeAudioResults.Audio(generated.Audio, generated.Seed, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    /// <summary>Reads <c>sharplight_audio_generation_options</c> into a request and options; every value is checked here.</summary>
    private static (AudioGenerationRequest Request, AudioGenerationOptions Options) AudioGenerationOptions(NativeAudioGenerationOptions read, string prompt)
    {
        if ((read.Flags & ~AudioGenerationSeed) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        if (read.Steps < 0)
        {
            throw NativeApiException.InvalidArgument($"options.steps {read.Steps} is negative.");
        }

        if (!(read.GuidanceScale >= 0f && float.IsFinite(read.GuidanceScale)))
        {
            throw NativeApiException.InvalidArgument($"options.guidance_scale {read.GuidanceScale} is negative or not finite.");
        }

        if (!(read.Shift >= 0f && float.IsFinite(read.Shift)))
        {
            throw NativeApiException.InvalidArgument($"options.shift {read.Shift} is negative or not finite.");
        }

        var negative = Utf8.Read(read.NegativePrompt, "options.negative_prompt");
        var lyrics = Utf8.Read(read.Lyrics, "options.lyrics");
        var language = Utf8.Read(read.Language, "options.language");
        var request = new AudioGenerationRequest
        {
            Prompt = prompt,
            NegativePrompt = string.IsNullOrWhiteSpace(negative) ? null : negative,
            Lyrics = string.IsNullOrWhiteSpace(lyrics) ? null : lyrics,
            Language = string.IsNullOrWhiteSpace(language) ? null : language,
        };
        var options = new AudioGenerationOptions
        {
            Steps = read.Steps > 0 ? read.Steps : null,
            GuidanceScale = read.GuidanceScale > 0 ? read.GuidanceScale : null,
            Shift = read.Shift > 0 ? read.Shift : null,
            Seed = (read.Flags & AudioGenerationSeed) != 0 ? unchecked((long)read.Seed) : null,
        };
        return (request, options);
    }

    /// <summary>A generation's duration: 0 = 10 s or the model's longest when that is shorter; more than the model's longest is an error.</summary>
    private static TimeSpan Duration(uint milliseconds, TimeSpan max)
    {
        var limit = max > TimeSpan.Zero ? max : TimeSpan.MaxValue;
        if (milliseconds == 0)
        {
            return TimeSpan.FromSeconds(10) < limit ? TimeSpan.FromSeconds(10) : limit;
        }

        var duration = TimeSpan.FromMilliseconds(milliseconds);
        return duration <= limit
            ? duration
            : throw NativeApiException.InvalidArgument($"options.duration_ms {milliseconds} is more than the model's longest, {max.TotalMilliseconds:0} ms.");
    }

    private static string ReadPrompt(byte* prompt)
    {
        var text = Utf8.Read(prompt, "prompt") ?? throw NativeApiException.InvalidArgument("prompt is NULL.");
        return string.IsNullOrWhiteSpace(text) ? throw NativeApiException.InvalidArgument("prompt is empty: there is nothing to generate.") : text;
    }

    /// <summary>Checks and copies a whole recording (not empty) into a pooled buffer; the call disposes it after writing its result.</summary>
    private static NativeRecording ReadRecording(float* samples, nuint frames, uint sampleRate, uint channels, string purpose)
    {
        var copy = ReadAudioPooled(samples, frames, sampleRate, channels);
        if (copy.Length == 0)
        {
            copy.Dispose();
            throw NativeApiException.InvalidArgument($"frames is 0: there is no recording {purpose}.");
        }

        return new NativeRecording(copy, new AudioBuffer(copy.Memory, (int)sampleRate, (int)channels));
    }
}
