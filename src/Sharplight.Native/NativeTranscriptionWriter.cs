using System.Runtime.InteropServices;
using Sharplight.Speech;

namespace Sharplight.Native;

/// <summary>Writes a <c>sharplight_transcription_result</c> into one native allocation: the header, the segment structs, then the strings.</summary>
internal static unsafe class NativeTranscriptionWriter
{
    /// <summary>The result of <paramref name="transcription"/>; <paramref name="wait"/> is the time spent waiting for the model, <paramref name="total"/> the call's.</summary>
    public static NativeTranscriptionResult* Write(SpeechRecognitionResult transcription, TimeSpan wait, TimeSpan total)
    {
        var segments = transcription.Segments;
        int size = sizeof(NativeTranscriptionResult) + segments.Count * sizeof(NativeTranscriptionSegment)
            + SizeOf(transcription.Text) + SizeOf(transcription.Language)
            + segments.Sum(s => SizeOf(s.Text) + SizeOf(s.Language) + SizeOf(s.Speaker));
        var block = (byte*)NativeMemory.AllocZeroed((nuint)size);
        var result = (NativeTranscriptionResult*)block;
        var first = (NativeTranscriptionSegment*)(result + 1);
        byte* text = (byte*)(first + segments.Count);
        for (int i = 0; i < segments.Count; i++)
        {
            var segment = segments[i];
            first[i] = new NativeTranscriptionSegment
            {
                StructSize = (uint)sizeof(NativeTranscriptionSegment),
                StartMs = segment.Start.TotalMilliseconds,
                EndMs = segment.End.TotalMilliseconds,
                Text = Put(segment.Text, ref text),
                Language = Put(segment.Language, ref text),
                Speaker = Put(segment.Speaker, ref text),
            };
        }

        *result = new NativeTranscriptionResult
        {
            StructSize = (uint)sizeof(NativeTranscriptionResult),
            SegmentSize = (uint)sizeof(NativeTranscriptionSegment),
            SegmentCount = (nuint)segments.Count,
            DurationMs = transcription.Duration.TotalMilliseconds,
            WaitMs = wait.TotalMilliseconds,
            TotalMs = total.TotalMilliseconds,
            Text = Put(transcription.Text, ref text),
            Language = Put(transcription.Language, ref text),
            Segments = segments.Count > 0 ? first : null,
        };
        return result;
    }

    private static int SizeOf(string? text) => text is null ? 0 : Utf8.SizeOf(text);

    private static byte* Put(string? text, ref byte* next)
    {
        if (text is null)
        {
            return null;
        }

        var start = next;
        next += Utf8.Write(text, start);
        return start;
    }
}
