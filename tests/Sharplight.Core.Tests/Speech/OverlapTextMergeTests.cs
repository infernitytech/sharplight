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
                // The edges hear part of a word: the earlier chunk the next word without its last letter, the later chunk the word before its
                // first one without its first letter, capitalized as a sentence start.
                var a = words[..aEnd].ToList();
                if (aEnd < words.Length)
                {
                    a.Add(words[aEnd][..^1]);
                }

                var b = new List<string>();
                if (bStart > 0)
                {
                    string part = words[bStart - 1][1..];
                    b.Add(char.ToUpperInvariant(part[0]) + part[1..]);
                }

                b.AddRange(words[bStart..]);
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
        // "your", and the cut-off "coun" with "country" (a resembling pair, #2266).
        Assert.Equal(2, matches);
        Assert.Equal("ask not what your country can do for you, ask what you can do for your country.",
            OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), false));
    }

    /// <summary>
    /// The chunks of whisper.cpp's sample gb0 around 79 s (canary-180m-flash, 30 s chunks; #2251): the cut lies in the pause between two
    /// sentences, the chunks share no word, and the "of" of "guardians of our democracy." is not the "of" of "All of us". Both texts are kept whole.
    /// </summary>
    [Fact]
    public void Common_word_of_two_sentences_is_not_a_switch_point()
    {
        var a = OverlapTextMerge.Words("And every ballot they cast is a reminder that our founding principles are alive and well. Voting is one of the great "
            + "privileges of American citizenship, and it has always required brave defenders. As you head to the polls next week, remember the "
            + "sacrifices that have been made by generations of Americans in uniform to preserve our way of life. From Bunker Hill to Baghdad, the "
            + "men and women of American armed forces have been devoted guardians of our democracy.", false);
        var b = OverlapTextMerge.Words("All of us owe them and their families a special debt of gratitude on election day. Americans should also "
            + "remember the important example that our elections set throughout the world. Young democracies from Georgia and Ukraine to "
            + "Afghanistan and Iraq can look to the United States for proof that self government can endure, and nations that still live under "
            + "tyranny and oppression can find hope and inspiration in our commitment to liberty.", false);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, 28.45, b, 25.35, 1.1);
        Assert.Equal((a.Count, 0, 0), (keep, skip, matches));
        Assert.Contains("guardians of our democracy. All of us owe them", OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), false));
    }

    /// <summary>
    /// A word both chunks have near the cut, but in different places of the recording (seams of long recordings recognized by Canary): the
    /// words the switch would drop are confirmed by neither chunk, so no word is dropped (a doubled word shows, a dropped one does not).
    /// </summary>
    /// <param name="earlier">The end of the earlier chunk's text.</param>
    /// <param name="later">The start of the later chunk's text.</param>
    [Theory]
    [InlineData("the men and women have been devoted guardians of our democracy.", "All of us owe them and their families a special debt")]
    [InlineData("the end of the day.", "Most of the people went home after that")]
    [InlineData("debris was seen falling from the skies above Texas.", "The Columbia is lost. There are no survivors.")]
    [InlineData("the difficulties of navigating the fierce outer atmosphere of the Earth.", "These astronauts knew the dangers and they faced them")]
    [InlineData("These astronauts knew the dangers and they faced them willingly.", "knowing they had a high and noble purpose in life.")]
    [InlineData("because of their courage we will miss them all the more.", "All Americans today are thinking as well of the families")]
    [InlineData("You're not alone. Our entire nation grieves with you.", "And those you loved will always have the respect")]
    [InlineData("On board was a crew of seven. Colonel Rick Husband.", "Lieutenant Colonel Michael Anderson, Commander Laurel Clark, Captain David Brown")]
    [InlineData("Lift your eyes and look to the heavens. Who created all these?", "He who brings out the starry hosts one by one")]
    // Ambiguous: "did not" twice, the earlier chunk's three words after it unlike the later chunk's. Both are kept.
    [InlineData("The crew of the shuttle Columbia did not reach the shuttle.", "did not return safely to Earth. Yet we can pray")]
    public void Repeated_word_of_different_places_drops_no_word(string earlier, string later)
    {
        var a = OverlapTextMerge.Words(earlier, false);
        var b = OverlapTextMerge.Words(later, false);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, a.Count / 2.8, b, b.Count / 2.8, 1.1);
        Assert.Equal((a.Count, 0, 0), (keep, skip, matches));
    }

    /// <summary>
    /// Chunks that do share words, with a word misheard or cut off at an edge (seams of the same recordings): the aligned words reach one
    /// chunk's edge, or the words beyond them resemble their counterparts, so the text switches chunks and keeps each word once.
    /// </summary>
    /// <param name="earlier">The end of the earlier chunk's text.</param>
    /// <param name="later">The start of the later chunk's text.</param>
    /// <param name="expected">The joined text.</param>
    [Theory]
    [InlineData("each of them has an equal share in choosing the path that our country will take.", "take and every ballot they cast is a reminder",
        "each of them has an equal share in choosing the path that our country will take. and every ballot they cast is a reminder")]
    [InlineData("May God bless the grieving families and make out.", "And may God continue to bless America.",
        "May God bless the grieving families and may God continue to bless America.")]
    [InlineData("debris was seen falling from the skies above Texas. The Columbias lost.", "The Columbia is lost. There are no survivors.",
        "debris was seen falling from the skies above Texas. The Columbia is lost. There are no survivors.")]
    [InlineData("ask not what your country can do for you.", "You ask what you can do for your country.",
        "ask not what your country can do for you. ask what you can do for your country.")]
    [InlineData("Next man. And so my fellow Americans ask the", "Ask not what your country can do for you",
        "Next man. And so my fellow Americans ask not what your country can do for you")]
    [InlineData("Commander William McCool, Dr. Kulpna Shavla, and Dr.", "and Elon Ramon, a colonel in the Israeli Air Force",
        "Commander William McCool, Dr. Kulpna Shavla, and Elon Ramon, a colonel in the Israeli Air Force")]
    [InlineData("To the families who have been given this sudden shock and grief.", "in grief. You're not alone. Our entire nation",
        "To the families who have been given this sudden shock and grief. You're not alone. Our entire nation")]
    // The shared word spelled differently (canary-1b-v2 on transcribe.cpp's whole-earth sample, #2266): once, not "Catalogue. catalog".
    [InlineData("hippie fold. It was one of the bibles of my generation. It was called the Whole Earth Catalogue.", "catalog and then when it had run its course",
        "hippie fold. It was one of the bibles of my generation. It was called the Whole Earth Catalogue. and then when it had run its course")]
    [InlineData("the quick brown fox jumps over the lazy dog and the cat", "the lazy dog and the cat sat on the mat",
        "the quick brown fox jumps over the lazy dog and the cat sat on the mat")]
    public void Shared_words_at_a_chunk_edge_are_kept_once(string earlier, string later, string expected)
    {
        var a = OverlapTextMerge.Words(earlier, false);
        var b = OverlapTextMerge.Words(later, false);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, a.Count / 2.8, b, b.Count / 2.8, 1.1);
        Assert.True(matches > 0, "no aligned word");
        Assert.Equal(expected, OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), false));
    }

    /// <summary>
    /// Two shared words between unrelated words at both edges: the alignment reaches neither chunk's edge and nothing confirms it, so both
    /// texts are kept (a doubled word shows, a dropped one does not); three shared words are enough to switch.
    /// </summary>
    [Fact]
    public void Unconfirmed_words_at_both_edges_need_more_shared_words()
    {
        var a = OverlapTextMerge.Words("we walked to the end of the north.", false);
        var b = OverlapTextMerge.Words("Kings of the south rode out at dawn", false);
        Assert.Equal((a.Count, 0, 0), OverlapTextMerge.Align(a, 3, b, 3, 1.1));

        a = OverlapTextMerge.Words("we walked to the end of the road ahead", false);
        b = OverlapTextMerge.Words("Kings end of the road and rode out at dawn", false);
        var (keep, skip, matches) = OverlapTextMerge.Align(a, 3, b, 3, 1.1);
        Assert.Equal(4, matches);
        Assert.Equal("we walked to the end of the road and rode out at dawn", OverlapTextMerge.Join(a.Take(keep).Concat(b.Skip(skip)), false));
    }

    /// <summary>Words that may be one spoken word: a cut-off start or end, or a few letters apart; short or unrelated words are not.</summary>
    /// <param name="x">A word key.</param>
    /// <param name="y">Another word key.</param>
    /// <param name="expected">True when they resemble each other.</param>
    [Theory]
    [InlineData("fo", "fox", true)]
    [InlineData("ick", "quick", true)]
    [InlineData("columbias", "columbia", true)]
    [InlineData("booths", "boosts", true)]
    [InlineData("make", "may", true)]
    [InlineData("our", "us", false)]
    [InlineData("democracy", "owe", false)]
    [InlineData("all", "guardians", false)]
    [InlineData("in", "and", false)]
    [InlineData("a", "all", false)]
    [InlineData("", "all", false)]
    public void Resembles_takes_cut_off_and_misheard_words(string x, string y, bool expected)
    {
        Assert.Equal(expected, OverlapTextMerge.Resembles(x, y));
        Assert.Equal(expected, OverlapTextMerge.Resembles(y, x));
    }

    /// <summary>
    /// The loud seconds an empty chunk is decoded again for (#2266): none in silence or steady low noise, the voiced part of a stretch with
    /// pauses (10 dB windows above -50 dBFS and 12 dB above its quietest window).
    /// </summary>
    [Fact]
    public void Loud_seconds_count_the_voiced_windows()
    {
        const int rate = 16000;
        var random = new Random(2266);
        var samples = new float[10 * rate];
        Assert.Equal(0, WaveformChunking.LoudSeconds(samples, 0, samples.Length, rate / 10, rate));
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = (float)(random.NextDouble() - 0.5) * 0.002f;
        }

        Assert.Equal(0, WaveformChunking.LoudSeconds(samples, 0, samples.Length, rate / 10, rate));
        // 4 s of "speech" at about -20 dBFS over the noise.
        for (int i = 3 * rate; i < 7 * rate; i++)
        {
            samples[i] += MathF.Sin(i * 0.07f) * 0.15f;
        }

        Assert.Equal(4.0, WaveformChunking.LoudSeconds(samples, 0, samples.Length, rate / 10, rate), 3);

        // #2888: a stretch of speech alone has no quiet window to measure the noise floor in; with the floor of the longer stretch it counts.
        for (int i = 5 * rate; i < 7 * rate; i++)
        {
            samples[i] += MathF.Sin(i * 0.11f) * 0.3f * (1 + MathF.Sin(i * 0.0004f));
        }

        Assert.True(WaveformChunking.LoudSeconds(samples, 5 * rate, 7 * rate, rate / 10, rate) < 2.0);
        Assert.Equal(2.0, WaveformChunking.LoudSeconds(samples, 0, 5 * rate, 7 * rate, rate / 10, rate), 3);
        Assert.Equal(4.0, WaveformChunking.LoudSeconds(samples, 0, 0, samples.Length, rate / 10, rate), 3);
        Assert.Equal(0, WaveformChunking.LoudSeconds(samples, 0, 8 * rate, samples.Length, rate / 10, rate));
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
