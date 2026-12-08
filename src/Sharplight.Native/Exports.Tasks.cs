using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Sharplight.Classification;
using Sharplight.Embeddings;
using Sharplight.Models;
using Sharplight.Speech;

namespace Sharplight.Native;

/// <summary>The task functions of <c>include/sharplight.h</c> beyond chat and speech recognition (#1485): embeddings, reranking, text classification, speech synthesis.</summary>
internal static unsafe partial class Exports
{
    /// <summary>Flags <c>SHARPLIGHT_EMBED_*</c>.</summary>
    private const uint EmbedQuery = 1;
    private const uint EmbedDocument = 2;
    private const uint EmbedNoTruncate = 4;

    /// <summary>Flag <c>SHARPLIGHT_RERANK_NO_TRUNCATE</c> / <c>SHARPLIGHT_CLASSIFY_NO_TRUNCATE</c>.</summary>
    private const uint NoTruncate = 1;

    /// <summary>Flag <c>SHARPLIGHT_SPEECH_SEED</c>.</summary>
    private const uint SpeechSeed = 1;

    /// <summary>Texts of one call at most: a garbage count must not read through the host's memory.</summary>
    private const nuint MaxTexts = 1 << 20;

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_embed", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEmbed(nint model, byte** texts, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadTexts(texts, count, "texts");
            var read = options == null ? default : ReadSized<NativeEmbeddingOptions>(options, *(uint*)options, "sharplight_embedding_options");
            if (read.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument("options.reserved is not 0.");
            }

            if ((read.Flags & ~(EmbedQuery | EmbedDocument | EmbedNoTruncate)) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            if ((read.Flags & (EmbedQuery | EmbedDocument)) == (EmbedQuery | EmbedDocument))
            {
                throw NativeApiException.InvalidArgument("options.flags has both SHARPLIGHT_EMBED_QUERY and SHARPLIGHT_EMBED_DOCUMENT.");
            }

            if (read.Dimensions < 0)
            {
                throw NativeApiException.InvalidArgument($"options.dimensions {read.Dimensions} is negative.");
            }

            var prompt = Utf8.Read(read.Prompt, "options.prompt");
            var embedding = new TextEmbeddingOptions
            {
                InputType = (read.Flags & EmbedQuery) != 0 ? EmbeddingInputType.Query : (read.Flags & EmbedDocument) != 0 ? EmbeddingInputType.Document : null,
                Prompt = string.IsNullOrWhiteSpace(prompt) ? null : prompt,
                Dimensions = read.Dimensions > 0 ? read.Dimensions : null,
                Truncate = (read.Flags & EmbedNoTruncate) == 0,
            };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = (nint)e.OnTask<ITextEmbedder, nint>(m, ModelKinds.TextEmbedding, cancellation, (embedder, token) =>
            {
                if (embedding.Dimensions > embedder.Dimensions)
                {
                    throw NativeApiException.InvalidArgument($"options.dimensions {embedding.Dimensions} is more than the model's {embedder.Dimensions}.");
                }

                // Pooled models (one vector per text, its length known before the call) write straight into the result or the host's memory
                // (#1531); per-token models (pooling "none") return rows of their own lengths and are copied.
                if (embedder is TextEmbedderClient { OneVectorPerText: true } && inputs.Length > 0)
                {
                    return (nint)NativeTaskResults.EmbeddingInto(inputs.Length, embedding.Dimensions ?? embedder.Dimensions,
                        memory => embedder.EmbedIntoAsync(inputs, memory, embedding, token).GetAwaiter().GetResult(), started, output);
                }

                using var embeddings = embedder.EmbedAsync(inputs, embedding, token).GetAwaiter().GetResult();
                return (nint)NativeTaskResults.Embedding(embeddings, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_rerank", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelRerank(nint model, byte* query, byte** documents, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var text = Utf8.Read(query, "query") ?? throw NativeApiException.InvalidArgument("query is NULL.");
            var inputs = ReadTexts(documents, count, "documents");
            var read = options == null ? default : ReadSized<NativeRerankOptions>(options, *(uint*)options, "sharplight_rerank_options");
            if ((read.Flags & ~NoTruncate) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            var instruction = Utf8.Read(read.Instruction, "options.instruction");
            var reranking = new TextRerankingOptions
            {
                Instruction = string.IsNullOrWhiteSpace(instruction) ? null : instruction,
                Truncate = (read.Flags & NoTruncate) == 0,
            };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<ITextReranker, nint>(m, ModelKinds.TextReranking, cancellation, (reranker, token) =>
            {
                var ranking = reranker.RerankAsync(text, inputs, reranking, token).GetAwaiter().GetResult();
                return (nint)NativeTaskResults.Rerank(ranking, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_classify_text", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelClassifyText(nint model, byte** texts, byte** pairs, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadTexts(texts, count, "texts");
            var second = pairs == null ? null : ReadTexts(pairs, count, "pairs");
            var read = options == null ? default : ReadSized<NativeClassificationOptions>(options, *(uint*)options, "sharplight_classification_options");
            if (read.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument("options.reserved is not 0.");
            }

            if ((read.Flags & ~NoTruncate) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            if (read.TopK < 0)
            {
                throw NativeApiException.InvalidArgument($"options.top_k {read.TopK} is negative.");
            }

            var classification = new TextClassificationOptions { TopK = read.TopK, Truncate = (read.Flags & NoTruncate) == 0 };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<ITextClassifier, nint>(m, ModelKinds.TextClassification, cancellation, (classifier, token) =>
            {
                var classified = second is null
                    ? classifier.ClassifyAsync(inputs, classification, token).GetAwaiter().GetResult()
                    : classifier.ClassifyPairsAsync(inputs, second, classification, token).GetAwaiter().GetResult();
                return (nint)NativeTaskResults.Classification(classified, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_synthesize_speech", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelSynthesizeSpeech(nint model, byte* text, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var words = Utf8.Read(text, "text") ?? throw NativeApiException.InvalidArgument("text is NULL.");
            if (string.IsNullOrWhiteSpace(words))
            {
                throw NativeApiException.InvalidArgument("text is empty: there is nothing to speak.");
            }

            var read = options == null ? default : ReadSized<NativeSpeechOptions>(options, *(uint*)options, "sharplight_speech_options");
            var speech = SpeechOptions(read);
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<ISpeechSynthesizer, nint>(m, ModelKinds.SpeechSynthesis, cancellation, (synthesizer, token)
                => (nint)NativeSpeechSynthesis.Run(synthesizer, words, speech, read.OnAudio, read.UserData, started, output, token)));
        });
    }

    /// <summary>Reads <c>sharplight_speech_options</c> into synthesis options; every value is checked here.</summary>
    private static SpeechSynthesisOptions SpeechOptions(NativeSpeechOptions read)
    {
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        if ((read.Flags & ~SpeechSeed) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        if (read.Speed != 0 && !(read.Speed is >= 0.25f and <= 4f))
        {
            throw NativeApiException.InvalidArgument($"options.speed {read.Speed} is not between 0.25 and 4 (0 = 1).");
        }

        var voiceName = Utf8.Read(read.Voice, "options.voice");
        SpeechVoice? voice = string.IsNullOrWhiteSpace(voiceName) ? null : SpeechVoice.Named(voiceName);
        if (read.VoiceSamples != null || read.VoiceFrames > 0)
        {
            if (voice is not null)
            {
                throw NativeApiException.InvalidArgument("options.voice and options.voice_samples are both set; give a voice name or a reference recording.");
            }

            var recording = ReadAudio(read.VoiceSamples, read.VoiceFrames, read.VoiceSampleRate, read.VoiceChannels);
            if (recording.Length == 0)
            {
                throw NativeApiException.InvalidArgument("options.voice_frames is 0: the reference recording is empty.");
            }

            voice = SpeechVoice.FromRecording(new Audio.AudioBuffer(recording, (int)read.VoiceSampleRate, (int)read.VoiceChannels),
                Utf8.Read(read.VoiceText, "options.voice_text"));
        }

        var language = Utf8.Read(read.Language, "options.language");
        var instructions = Utf8.Read(read.Instructions, "options.instructions");
        var defaults = new SpeechSynthesisOptions();
        return defaults with
        {
            Voice = voice,
            Language = string.IsNullOrWhiteSpace(language) ? null : language,
            Instructions = string.IsNullOrWhiteSpace(instructions) ? null : instructions,
            Speed = read.Speed > 0 ? read.Speed : 1f,
            Sampling = (read.Flags & SpeechSeed) != 0 ? defaults.Sampling with { Seed = unchecked((long)read.Seed) } : defaults.Sampling,
        };
    }

    /// <summary>Checks and copies <paramref name="count"/> UTF-8 strings (none of them NULL).</summary>
    private static string[] ReadTexts(byte** texts, nuint count, string name)
    {
        if (count == 0)
        {
            throw NativeApiException.InvalidArgument($"count is 0: there are no {name}.");
        }

        if (count > MaxTexts)
        {
            throw NativeApiException.InvalidArgument($"count {count} is more than {MaxTexts} {name} in one call.");
        }

        if (texts == null)
        {
            throw NativeApiException.InvalidArgument($"{name} is NULL.");
        }

        var result = new string[(int)count];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = Utf8.Read(texts[i], $"{name}[{i}]") ?? throw NativeApiException.InvalidArgument($"{name}[{i}] is NULL.");
        }

        return result;
    }
}
