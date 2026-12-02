using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Tokenizers;

namespace Sharplight.Architectures;

/// <summary>
/// The text side of Kyutai's delayed-streams TTS (<c>moshi.models.tts</c>): the script's words as entries (<c>script_to_entries</c>) and the state machine that feeds them
/// into the text stream as the model asks for them (<c>StateMachine.process</c>): the model predicts <c>new_word</c> (0) or <c>pad</c> (3); on a new word the next entry's
/// tokens are queued and fed one per step, and with a second text stream the tokens of the word <see cref="SecondStreamAhead"/> entries ahead go into it,
/// muxed as <c>(second + 1) · card + first</c>.
/// </summary>
internal sealed partial class MoshiTtsMachine
{
    /// <summary>The token that asks for the next word.</summary>
    public const int NewWord = 0;

    /// <summary>The padding token.</summary>
    public const int Pad = 3;

    /// <summary>The token that starts the main speaker's turn.</summary>
    public const int MainSpeaker = 1;

    /// <summary>The token that starts the other speaker's turn.</summary>
    public const int OtherSpeaker = 2;

    /// <summary>The value embedded as exactly zero.</summary>
    public const int Zero = -1;

    /// <summary>Creates the machine.</summary>
    /// <param name="card">The text cardinality with the initial token (text card + 1), the factor of the second stream in a muxed token.</param>
    /// <param name="secondStreamAhead">How many entries ahead the second text stream runs (0: no second stream).</param>
    /// <param name="maxPadding">The most pads in a row before a new word is forced (<c>from_checkpoint_info</c>'s 8).</param>
    /// <param name="initialPadding">The pads forced at the start (2).</param>
    public MoshiTtsMachine(int card, int secondStreamAhead, int maxPadding = 8, int initialPadding = 2)
    {
        Card = card;
        SecondStreamAhead = secondStreamAhead;
        MaxPadding = maxPadding;
        InitialPadding = initialPadding;
    }

    /// <summary>The text cardinality with the initial token.</summary>
    public int Card { get; }

    /// <summary>How many entries ahead the second text stream runs (0: none).</summary>
    public int SecondStreamAhead { get; }

    /// <summary>The most pads in a row.</summary>
    public int MaxPadding { get; }

    /// <summary>The pads forced at the start.</summary>
    public int InitialPadding { get; }

    /// <summary>One word to speak (or, without tokens, a pause of <see cref="Padding"/> steps).</summary>
    /// <param name="Tokens">The word's text tokens.</param>
    /// <param name="Text">The word.</param>
    /// <param name="Padding">Steps during which no new word may start once this one is consumed.</param>
    public sealed record Entry(int[] Tokens, string Text, int Padding);

    /// <summary>
    /// <c>script_to_entries</c> for a single turn of the main speaker: <c>’</c> becomes <c>'</c>, <c>:</c> a space, parentheses go; the text splits at white space and at
    /// <c>&lt;break time="1.5s"/&gt;</c> tags (pauses); the first word gets the main speaker's token when <paramref name="multiSpeaker"/>.
    /// </summary>
    /// <param name="text">The text.</param>
    /// <param name="tokenizer">The text tokenizer (SentencePiece; each word is encoded alone).</param>
    /// <param name="frameRate">Frames per second (pause lengths).</param>
    /// <param name="multiSpeaker">Whether the model takes speaker tokens (models with a voice condition).</param>
    /// <param name="paddingBetween">Pads forced after each word beyond its tokens (<c>simple_generate</c> passes 1).</param>
    public static List<Entry> Entries(string text, ITokenizer tokenizer, double frameRate, bool multiSpeaker, int paddingBetween = 1)
    {
        var entries = new List<Entry>();
        bool first = true;
        void Add(string word)
        {
            var tokens = new List<int>(tokenizer.Encode(word, addSpecial: false, parseSpecial: false));
            if (first)
            {
                if (multiSpeaker)
                {
                    tokens.Insert(0, MainSpeaker);
                }

                first = false;
            }

            int padding = paddingBetween > 0 ? Math.Max(0, paddingBetween + tokens.Count - 1) : 0;
            entries.Add(new Entry([.. tokens], word, padding));
        }

        string line = text.Replace('’', '\'').Replace(':', ' ').Replace("(", "", StringComparison.Ordinal).Replace(")", "", StringComparison.Ordinal);
        while (line.Length > 0)
        {
            var match = Event().Match(line);
            if (!match.Success)
            {
                break;
            }

            string word = line[..match.Index];
            line = line[(match.Index + match.Length)..];
            if (word.Length > 0)
            {
                Add(word);
            }

            if (match.Groups[1].Success)
            {
                double seconds = double.Parse(match.Groups[1].Value, CultureInfo.InvariantCulture);
                entries.Add(new Entry([], "", (int)Math.Round(seconds * frameRate, MidpointRounding.ToEven)));
            }
        }

        if (line.Length > 0)
        {
            Add(line);
        }

        return entries;
    }

    /// <summary>A new generation's state.</summary>
    /// <param name="entries">The entries to speak.</param>
    public State Start(IEnumerable<Entry> entries) => new(entries, InitialPadding);

    /// <summary>
    /// <c>StateMachine.process</c>: the text stream's next input after the model predicted <paramref name="token"/> at <paramref name="step"/> (anything but a new word or a pad
    /// counts as a pad).
    /// </summary>
    /// <param name="step">The step.</param>
    /// <param name="state">The generation's state.</param>
    /// <param name="token">The predicted text token.</param>
    /// <returns>The next text input (muxed with the second stream when there is one).</returns>
    public int Process(int step, State state, int token)
    {
        if (token is not NewWord and not Pad)
        {
            token = Pad;
        }

        if (state.Queued.Count > 0 || state.ForcedPadding > 0)
        {
            token = Pad;
        }
        else if (state.RemainingPadding <= 0)
        {
            token = NewWord;
        }

        if (token == NewWord)
        {
            if (state.Entries.Count > 0)
            {
                var entry = state.Entries.Dequeue();
                state.ConsumptionTimes.Add(step);
                if (entry.Tokens.Length > 0)
                {
                    state.Transcript.Add((entry.Text, step));
                    foreach (int t in entry.Tokens)
                    {
                        state.Queued.Enqueue(t);
                    }

                    if (SecondStreamAhead > 0)
                    {
                        foreach (int t in state.TokensAhead(SecondStreamAhead))
                        {
                            state.LookaheadQueued.Enqueue(t);
                        }
                    }

                    state.RemainingPadding = MaxPadding;
                }
                else
                {
                    token = Pad;
                }

                state.ForcedPadding = entry.Padding;
            }
            else
            {
                token = Pad;
                if (SecondStreamAhead > 0 && state.EndStep is null)
                {
                    token = NewWord;
                }

                state.EndStep ??= step;
            }
        }

        int output;
        if (token == Pad)
        {
            if (state.RemainingPadding > 0)
            {
                state.RemainingPadding--;
            }

            if (state.ForcedPadding > 0)
            {
                state.ForcedPadding--;
            }

            output = state.Queued.Count > 0 ? state.Queued.Dequeue() : Pad;
        }
        else
        {
            output = NewWord;
        }

        if (SecondStreamAhead > 0)
        {
            int second = Zero;
            if (output == NewWord)
            {
                second = NewWord;
                output = state.Queued.Count > 0 ? state.Queued.Dequeue() : Pad;
            }
            else if (state.LookaheadQueued.Count > 0)
            {
                second = state.LookaheadQueued.Dequeue();
            }

            output = ((second + 1) * Card) + output;
        }

        return output;
    }

    [GeneratedRegex("""(?:<break\s+time="([0-9]+(?:.[0-9]*)?)s"\s*/?>)|(?:\s+)""", RegexOptions.CultureInvariant)]
    private static partial Regex Event();

    /// <summary>The state of one generation (<c>moshi.models.tts.State</c>).</summary>
    internal sealed class State
    {
        public State(IEnumerable<Entry> entries, int initialPadding)
        {
            Entries = new Queue<Entry>(entries);
            RemainingPadding = initialPadding;
            ForcedPadding = initialPadding;
        }

        public Queue<Entry> Entries { get; }

        public int RemainingPadding { get; set; }

        public int ForcedPadding { get; set; }

        public Queue<int> Queued { get; } = new();

        public Queue<int> LookaheadQueued { get; } = new();

        /// <summary>The step at which the model asked for a word past the last one (the end of the speech), or <see langword="null"/>.</summary>
        public int? EndStep { get; set; }

        /// <summary>The steps at which the entries were consumed.</summary>
        public List<int> ConsumptionTimes { get; } = [];

        /// <summary>The words with the step at which each was consumed.</summary>
        public List<(string Word, int Step)> Transcript { get; } = [];

        // The tokens of the lookahead-th remaining entry with tokens (State.get_tokens_ahead).
        public int[] TokensAhead(int lookahead)
        {
            foreach (var entry in Entries)
            {
                if (entry.Tokens.Length > 0 && --lookahead == 0)
                {
                    return entry.Tokens;
                }
            }

            return [];
        }
    }
}
