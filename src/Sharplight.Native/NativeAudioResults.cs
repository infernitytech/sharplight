using Sharplight.Audio;
using Sharplight.Tasks;

namespace Sharplight.Native;

/// <summary>Writes the result structs of the audio task functions (#1489), each in one allocation (<see cref="NativeBlock"/>).</summary>
internal static unsafe class NativeAudioResults
{
    /// <summary>A <c>sharplight_audio_result</c> of <paramref name="audio"/>.</summary>
    public static NativeAudioResult* Audio(AudioBuffer audio, long seed, TimeSpan total, NativeOutput output)
    {
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeAudioResult>(1);
        int samples = block.ReserveOutput<float>(audio.Samples.Length);
        block.Allocate();
        var values = block.At<float>(samples);
        audio.Samples.Span.CopyTo(new Span<float>(values, audio.Samples.Length));
        var result = block.At<NativeAudioResult>(header);
        *result = new NativeAudioResult
        {
            StructSize = (uint)sizeof(NativeAudioResult),
            Channels = (uint)audio.Channels,
            Frames = (nuint)audio.FrameCount,
            DurationMs = audio.Duration.TotalMilliseconds,
            TotalMs = total.TotalMilliseconds,
            Samples = values,
            SampleRate = (uint)audio.SampleRate,
            Seed = unchecked((ulong)seed),
        };
        return result;
    }

    /// <summary>
    /// A <c>sharplight_vad_result</c>: the segments (found at the detector's rate, <paramref name="detectorRate"/>) in milliseconds and in frames of the
    /// input audio, each with the mean probability of its frames, and the probabilities themselves.
    /// </summary>
    public static NativeVadResult* VoiceActivity(IReadOnlyList<SpeechSegment> segments, ReadOnlySpan<float> probabilities, int frameSamples, int detectorRate,
        int inputRate, long inputFrames, TimeSpan total)
    {
        var block = new NativeBlock();
        int header = block.Reserve<NativeVadResult>(1);
        int entries = block.Reserve<NativeVoiceSegment>(segments.Count);
        int values = block.Reserve<float>(probabilities.Length);
        block.Allocate();
        var first = block.At<NativeVoiceSegment>(entries);
        double scale = (double)inputRate / detectorRate;
        for (int i = 0; i < segments.Count; i++)
        {
            var segment = segments[i];
            first[i] = new NativeVoiceSegment
            {
                StructSize = (uint)sizeof(NativeVoiceSegment),
                Probability = MeanProbability(probabilities, segment, frameSamples),
                StartMs = segment.Start.TotalMilliseconds,
                EndMs = segment.End.TotalMilliseconds,
                StartFrame = (ulong)Math.Max(0, Math.Min(inputFrames, (long)Math.Round(segment.StartSample * scale))),
                EndFrame = (ulong)Math.Max(0, Math.Min(inputFrames, (long)Math.Round(segment.EndSample * scale))),
            };
        }

        var copied = block.At<float>(values);
        probabilities.CopyTo(new Span<float>(copied, probabilities.Length));
        var result = block.At<NativeVadResult>(header);
        *result = new NativeVadResult
        {
            StructSize = (uint)sizeof(NativeVadResult),
            SegmentSize = (uint)sizeof(NativeVoiceSegment),
            SegmentCount = (nuint)segments.Count,
            Segments = first,
            ProbabilityCount = (nuint)probabilities.Length,
            Probabilities = copied,
            FrameMs = 1000.0 * frameSamples / detectorRate,
            DurationMs = 1000.0 * inputFrames / inputRate,
            TotalMs = total.TotalMilliseconds,
        };
        return result;
    }

    /// <summary>The mean probability of the frames a segment (in samples at the detector's rate) overlaps.</summary>
    private static float MeanProbability(ReadOnlySpan<float> probabilities, SpeechSegment segment, int frameSamples)
    {
        int from = (int)Math.Clamp(segment.StartSample / frameSamples, 0, probabilities.Length);
        int to = (int)Math.Clamp((segment.EndSample + frameSamples - 1) / frameSamples, from, probabilities.Length);
        if (to == from)
        {
            return 0f;
        }

        double sum = 0;
        for (int i = from; i < to; i++)
        {
            sum += probabilities[i];
        }

        return (float)(sum / (to - from));
    }

    /// <summary>A <c>sharplight_audio_classification_result</c>, best label first.</summary>
    public static NativeAudioClassificationResult* Classification(IReadOnlyList<LabelScore> predictions, TimeSpan total)
    {
        var block = new NativeBlock();
        int header = block.Reserve<NativeAudioClassificationResult>(1);
        int labels = block.Reserve<NativeLabelScore>(predictions.Count);
        var names = predictions.Select(prediction => block.Reserve(prediction.Label)).ToArray();
        block.Allocate();
        var scores = block.At<NativeLabelScore>(labels);
        for (int i = 0; i < predictions.Count; i++)
        {
            scores[i] = new NativeLabelScore
            {
                StructSize = (uint)sizeof(NativeLabelScore),
                Index = predictions[i].Index,
                Score = predictions[i].Score,
                Logit = predictions[i].Logit,
                Label = block.Put(names[i], predictions[i].Label),
            };
        }

        var result = block.At<NativeAudioClassificationResult>(header);
        *result = new NativeAudioClassificationResult
        {
            StructSize = (uint)sizeof(NativeAudioClassificationResult),
            LabelSize = (uint)sizeof(NativeLabelScore),
            LabelCount = (nuint)predictions.Count,
            Labels = scores,
            TotalMs = total.TotalMilliseconds,
        };
        return result;
    }

    /// <summary>A <c>sharplight_separation_result</c>: the stems in the model's order.</summary>
    public static NativeSeparationResult* Separation(IReadOnlyList<SeparatedStem> stems, TimeSpan total, NativeOutput output)
    {
        var block = new NativeBlock(output);
        int header = block.Reserve<NativeSeparationResult>(1);
        int entries = block.Reserve<NativeAudioStem>(stems.Count);
        var samples = stems.Select(stem => block.ReserveOutput<float>(stem.Audio.Samples.Length)).ToArray();
        var names = stems.Select(stem => block.Reserve(stem.Name)).ToArray();
        block.Allocate();
        var first = block.At<NativeAudioStem>(entries);
        for (int i = 0; i < stems.Count; i++)
        {
            var audio = stems[i].Audio;
            var values = block.At<float>(samples[i]);
            audio.Samples.Span.CopyTo(new Span<float>(values, audio.Samples.Length));
            first[i] = new NativeAudioStem
            {
                StructSize = (uint)sizeof(NativeAudioStem),
                Channels = (uint)audio.Channels,
                Frames = (nuint)audio.FrameCount,
                Name = block.Put(names[i], stems[i].Name),
                Samples = values,
                SampleRate = (uint)audio.SampleRate,
            };
        }

        var result = block.At<NativeSeparationResult>(header);
        *result = new NativeSeparationResult
        {
            StructSize = (uint)sizeof(NativeSeparationResult),
            StemSize = (uint)sizeof(NativeAudioStem),
            StemCount = (nuint)stems.Count,
            Stems = first,
            TotalMs = total.TotalMilliseconds,
        };
        return result;
    }

    /// <summary>A <c>sharplight_audio_codes</c> of <paramref name="codes"/>, with the codec's shape.</summary>
    public static NativeAudioCodes* Codes(CodecCodes codes, IAudioCodec codec, TimeSpan total)
    {
        var block = new NativeBlock();
        int header = block.Reserve<NativeAudioCodes>(1);
        int values = block.Reserve<int>(codes.Values.Length);
        int scales = block.Reserve<float>(codes.Scales.Length);
        block.Allocate();
        var codeValues = block.At<int>(values);
        codes.Values.Span.CopyTo(new Span<int>(codeValues, codes.Values.Length));
        var scaleValues = block.At<float>(scales);
        codes.Scales.Span.CopyTo(new Span<float>(scaleValues, codes.Scales.Length));
        var result = block.At<NativeAudioCodes>(header);
        *result = new NativeAudioCodes
        {
            StructSize = (uint)sizeof(NativeAudioCodes),
            Codebooks = (uint)codes.Codebooks,
            Frames = (nuint)codes.Frames,
            Codes = codeValues,
            ScaleCount = (nuint)codes.Scales.Length,
            Scales = scaleValues,
            FrameRate = codec.FrameRate,
            TotalMs = total.TotalMilliseconds,
            SampleRate = (uint)codec.SampleRate,
            Channels = (uint)codec.Channels,
            CodebookCount = (uint)codec.CodebookCount,
            CodebookSize = (uint)codec.CodebookSize,
        };
        return result;
    }
}
