using Sharplight.Models;
using Sharplight.Speech;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>
/// Overlapping chunks of recognizers without timestamp tokens (#1461): the chunk ranges around their cuts (<see cref="WaveformChunking"/>) and the
/// word alignment that joins their texts (<see cref="OverlapTextMerge"/>) — no word lost, doubled or glued, wherever the cut lands.
/// </summary>
public sealed class OverlapTextMergeTests
{
    private const string Sentence =
        "Wir haben die Ergebnisse besprochen und wollen den Ablauf verbessern können. Bitte gebt mir bis Freitag Bescheid, ob ihr damit "
        + "einverstanden seid. Danach planen wir den nächsten Termin mit allen Beteiligten.";

    /// <summary>
    /// Two chunks of a sentence, cut after every word in turn: the earlier chunk hears the shared words and one cut-off word after them, the
    /// later one a cut-off word and the shared words before its own; the join is the sentence.
    /// </summary>
    [Fact]
    public void Join_keeps_every_word_once_for_every_cut()
    {
        string[] words = Sentence.Split(' ');
        for (int cut = 1; cut < words.Length - 1; cut++)
        {
            for (int shared = 1; shared <= 3; shared++)
            {
                int aEnd = Math.Min(words.Length, cut + shared);
                int bStart = Math.Max(0, cut - shared);
                // The edges hear half a word: "damit" cut into "da" / "mit", capitalized as a sentence start in the later chunk.
                var a = words[..aEnd].ToList();
                a.Add("Ein");
                var b = new List<string> { "Mit" };
                b.AddRange(words[bStart..]);
                b[1] = char.ToUpperInvariant(b[1][0]) + b[1][1..];
                double seconds = 0.4;
                var (keep, skip, matches) = OverlapTextMerge.Align(a, a.Count * seconds, b, b.Count * seconds, 2 * shared * seconds);
                string joined = OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), unspaced: false);
                Assert.True(matches > 0, $"cut {cut}, shared {shared}: no aligned word");
                Assert.Equal(Sentence, joined);
            }
        }
    }

    /// <summary>Words differ in punctuation and capitals between the chunks; the text switches chunks at the middle aligned word.</summary>
    [Fact]
    public void Align_ignores_case_and_punctuation()
    {
        var a = OverlapTextMerge.Words("we can store it in the database. The", false);
        var b = OverlapTextMerge.Words("In the database, the backup runs nightly.", false);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, 3, b, 3, 2);
        Assert.Equal(4, matches);
        Assert.Equal("we can store it in the database, the backup runs nightly.",
            OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), false));
    }

    /// <summary>A silent shared stretch aligns nothing: both texts are kept whole, and the continuation is not capitalized.</summary>
    [Fact]
    public void Silent_overlap_joins_whole_without_a_capitalized_continuation()
    {
        var a = OverlapTextMerge.Words("Bitte gebt mir bis Freitag Bescheid, ob ihr damit", false);
        var b = OverlapTextMerge.Words("Einverstanden seid. Wir sind einverstanden.", false);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, 4, b, 4, 2);
        Assert.Equal((a.Count, 0, 0), (keep, skip, matches));
        Assert.Equal("einverstanden seid. Wir sind einverstanden.", OverlapTextMerge.Continue(Sentence[..20], "Einverstanden seid. Wir sind einverstanden."));
        Assert.Equal("Freitag kommt.", OverlapTextMerge.Continue("bis", "Freitag kommt."));
        Assert.Equal("Bescheid.", OverlapTextMerge.Continue("Danke.", "Bescheid."));
    }

    /// <summary>Repeated phrases elsewhere in a chunk do not pull the switch point away from the shared audio.</summary>
    [Fact]
    public void Repeated_words_far_from_the_cut_are_not_aligned()
    {
        string head = string.Join(' ', Enumerable.Repeat("und dann", 20));
        var a = OverlapTextMerge.Words(head + " kam der Wolf und dann", false);
        var b = OverlapTextMerge.Words("Wolf und dann fraß er die Großmutter", false);
        var (keep, skip, _) = OverlapTextMerge.Align(a, 20, b, 4, 2);
        Assert.Equal(head + " kam der Wolf und dann fraß er die Großmutter", OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), false));
    }

    /// <summary>
    /// The earlier chunk misheard its last words ("ask not." for "ask what", canary-1b-v2 at a 14 s cut): the longer match of its earlier
    /// "ask not what your country can do for" seconds before the shared audio is not taken; the text continues after the words heard in both.
    /// </summary>
    [Fact]
    public void Misheard_edge_does_not_pull_the_match_to_an_earlier_phrase()
    {
        var a = OverlapTextMerge.Words("Before he says, like a shampooer in a Turkish bath, Next Man And so my fellow Americans, ask not what your country can do for you, ask not.", false);
        var b = OverlapTextMerge.Words("You ask what you can do for your country.", false);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, 13.55, b, 3.85, 1.4);
        Assert.Equal(2, matches);
        Assert.EndsWith("ask not what your country can do for you, ask what you can do for your country.",
            OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), false));
    }

    /// <summary>Unspaced languages align character by character and join without a space.</summary>
    [Fact]
    public void Unspaced_text_aligns_by_character()
    {
        var a = OverlapTextMerge.Words("今日は良い天気で", true);
        var b = OverlapTextMerge.Words("天気ですね。", true);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, 2, b, 2, 1);
        Assert.Equal(3, matches);
        Assert.Equal("今日は良い天気ですね。", OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), true));
    }

    /// <summary>
    /// Chunks with an overlap: each but the last reaches the overlap past its cut, each but the first starts the overlap before it, none is longer
    /// than the chunk length, and the cuts cover the recording without gaps.
    /// </summary>
    [Theory]
    [InlineData(31.0, 0.0)]
    [InlineData(55.0, 5.0)]
    [InlineData(95.5, 5.0)]
    public void Overlapping_chunks_share_the_audio_around_each_cut(double seconds, double search)
    {
        const int rate = 16000;
        var random = new Random(1461);
        var samples = new float[(int)(seconds * rate)];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = (float)(random.NextDouble() - 0.5) * (1 + MathF.Sin(i / 3000f));
        }

        var chunking = WaveformChunking.From(new Dictionary<string, object>
        {
            [SpeechKeys.ChunkSeconds] = 30f,
            [SpeechKeys.ChunkSearchSeconds] = (float)search,
            [SpeechKeys.ChunkOverlapSeconds] = 1f,
        }, rate)!;
        Assert.Equal(rate, chunking.OverlapSamples);
        var chunks = chunking.Split(samples);
        Assert.True(chunks.Count >= 2);
        Assert.Equal(0, chunks[0].Start);
        Assert.Equal(samples.Length, chunks[^1].End);
        for (int i = 0; i < chunks.Count; i++)
        {
            Assert.True(chunks[i].End - chunks[i].Start <= 30 * rate, $"chunk {i} {chunks[i]}");
            if (i > 0)
            {
                int shared = chunks[i - 1].End - chunks[i].Start;
                Assert.True(shared is >= rate and <= 2 * rate, $"chunks {i - 1} and {i} share {shared} samples");
                Assert.True(chunks[i].Start > chunks[i - 1].Start + (20 * rate));
            }
        }
    }

    /// <summary>A pause in the outer half of the overlap: the earlier chunk ends in it, so it does not end inside a word.</summary>
    [Fact]
    public void Chunk_edges_lie_in_a_pause_near_the_cut()
    {
        const int rate = 16000;
        var samples = new float[45 * rate];
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = MathF.Sin(i * 0.05f) * 0.3f * (1 + (i % 7919 / 7919f));
        }

        // The quietest stretch at 26.0-26.2 s (the cut, searched in 24-29 s) and a quieter one at 26.7-26.9 s, past it.
        for (int i = (int)(26.0 * rate); i < 26.2 * rate; i++)
        {
            samples[i] *= 0.01f;
        }

        for (int i = (int)(26.7 * rate); i < 26.9 * rate; i++)
        {
            samples[i] *= 0.05f;
        }

        var chunking = WaveformChunking.From(new Dictionary<string, object>
        {
            [SpeechKeys.ChunkSeconds] = 30f,
            [SpeechKeys.ChunkSearchSeconds] = 5f,
            [SpeechKeys.ChunkOverlapSeconds] = 1f,
        }, rate)!;
        var chunks = chunking.Split(samples);
        Assert.Equal(2, chunks.Count);
        Assert.InRange(chunks[0].End, (int)(26.7 * rate), (int)(26.9 * rate));
        Assert.InRange(chunks[1].Start, (int)(25.0 * rate), (int)(25.5 * rate));
    }

    /// <summary>A word repeated in the earlier chunk's tail is matched where the shared audio puts it, not at its earlier occurrence.</summary>
    [Fact]
    public void Repeated_word_is_matched_at_the_shared_audio()
    {
        var a = OverlapTextMerge.Words("ask not what your country can do for you, ask what you can do for your coun", false);
        var b = OverlapTextMerge.Words("your country.", false);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, 13, b, 2.4, 1.2);
        Assert.Equal(1, matches);
        Assert.Equal("ask not what your country can do for you, ask what you can do for your country.",
            OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), false));
    }

    /// <summary>Without an overlap the chunks meet at their cuts, as before (Cohere Transcribe's chunking).</summary>
    [Fact]
    public void Without_overlap_chunks_meet_at_the_cut()
    {
        var samples = new float[16000 * 70];
        var chunking = WaveformChunking.From(new Dictionary<string, object> { [SpeechKeys.ChunkSeconds] = 30.0 }, 16000)!;
        Assert.Equal(0, chunking.OverlapSamples);
        var chunks = chunking.Split(samples);
        Assert.Equal(3, chunks.Count);
        Assert.Equal(0, chunks[0].Start);
        Assert.Equal(samples.Length, chunks[^1].End);
        for (int i = 1; i < chunks.Count; i++)
        {
            Assert.Equal(chunks[i - 1].End, chunks[i].Start);
            Assert.True(chunks[i - 1].End - chunks[i - 1].Start is > 16000 * 29 and <= 16000 * 30);
        }
    }
}
