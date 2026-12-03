using Sharplight.Audio;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// What the clients of the moshi-package models (<see cref="MoshiConversation"/>, <see cref="MoshiSpeechRecognizer"/>) share: the Mimi encode of whole windows, the host-side
/// embedding tables of the token streams and one temporal-transformer step over a composed embedding row.
/// </summary>
internal static class MoshiStreams
{
    /// <summary>Frames of earlier audio the encoder sees before the frames it encodes (Mimi's encoder transformer looks 125 frames back).</summary>
    public const int EncodeContextFrames = 128;

    /// <summary>
    /// The Mimi codes of frames <c>[context, context + count)</c> of <paramref name="samples"/> (the frames before them are the encoder's context), in runs of at most
    /// <see cref="MoshiAdapter.CodecMaxFrames"/> frames with up to <see cref="EncodeContextFrames"/> frames of context each.
    /// </summary>
    /// <param name="model">The loaded model.</param>
    /// <param name="encoder">The compiled codec encoder (compiled on first use).</param>
    /// <param name="samples">24 kHz samples, a whole number of frames.</param>
    /// <param name="context">The leading frames that are context only.</param>
    /// <param name="count">The frames to encode.</param>
    /// <param name="codebooks">The codebooks to return per frame.</param>
    /// <param name="cancellationToken">Stops between encoder runs.</param>
    /// <returns>Per frame, the codes of the first <paramref name="codebooks"/> codebooks.</returns>
    public static int[][] Encode(TaskModel model, ref CompiledModel? encoder, float[] samples, int context, int count, int codebooks, CancellationToken cancellationToken)
    {
        encoder ??= model.CompileComponent(MoshiAdapter.CodecEncoderRole, AudioCodecGraphs.EncodeGraph, null, cancellationToken: cancellationToken);
        var component = model.Description.Component(MoshiAdapter.CodecEncoderRole);
        int frameSamples = component.ConfigValue(AudioCodecGraphs.SamplesPerFrameKey, 1920);
        int rowSamples = component.ConfigValue(AudioCodecGraphs.PositionsDenominatorKey, 960);
        var result = new int[count][];
        int maxNew = MoshiAdapter.CodecMaxFrames - EncodeContextFrames;
        for (int done = 0; done < count; done += maxNew)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int first = context + done;
            int n = Math.Min(maxNew, count - done);
            int lead = Math.Min(EncodeContextFrames, first);
            int frames = lead + n;
            var segment = samples.AsSpan((first - lead) * frameSamples, frames * frameSamples).ToArray();
            encoder.SetInput<float>(Input(encoder, AudioCodecGraphs.AudioInput), segment);
            SetPositions(encoder, segment.Length / rowSamples);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = segment.Length;
            encoder.Run(parameters);
            var codes = new int[frames];
            for (int f = 0; f < n; f++)
            {
                result[done + f] = new int[codebooks];
            }

            for (int q = 0; q < codebooks; q++)
            {
                encoder.GetOutput<int>(AudioCodecGraphs.CodesName(q), codes);
                for (int f = 0; f < n; f++)
                {
                    result[done + f][q] = codes[lead + f];
                }
            }
        }

        return result;
    }

    /// <summary>Sets the row positions and the single-sequence attention spans of the codec's transformer.</summary>
    public static void SetPositions(CompiledModel compiled, int rows)
    {
        var positions = new int[rows];
        var spans = new int[2 * rows];
        for (int i = 0; i < rows; i++)
        {
            positions[i] = i;
            spans[(2 * i) + 1] = rows;
        }

        compiled.SetInput<int>(Input(compiled, AudioCodecGraphs.PositionsInput), positions);
        compiled.SetInput<int>(Input(compiled, AudioCodecGraphs.SpansInput), spans);
    }

    /// <summary>The graph input named <paramref name="name"/>.</summary>
    public static Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(i => i.Input!.Name == name);

    /// <summary>Whether a compiled graph has the input (graphs of older packages may lack newer inputs).</summary>
    public static bool HasInput(CompiledModel compiled, string name) => compiled.Graph.Inputs.Any(i => i.Input!.Name == name);

    /// <summary>One temporal-transformer step over a composed embedding row; returns the text logits.</summary>
    public static float[] Process(InferenceSession session, float[] row)
    {
        var prompt = new MultimodalPrompt
        {
            Tokens = new int[1],
            ImageIndex = new int[1],
            ImageRow = [0],
            Positions = [session.RopePosition],
            PositionAxes = 1,
            NextPosition = session.RopePosition + 1,
        };
        return session.Process(prompt, [row]);
    }

    /// <summary>The sum of the embedding rows of one step's stream tokens (text first, then the audio streams in order).</summary>
    public static float[] Compose(Tables tables, ReadOnlySpan<int> input)
    {
        var row = new float[tables.Hidden];
        Add(row, tables.TextRow(input[0]));
        for (int s = 1; s < input.Length; s++)
        {
            Add(row, tables.AudioRow(s - 1, input[s]));
        }

        return row;
    }

    private static void Add(Span<float> target, ReadOnlySpan<float> values)
    {
        for (int i = 0; i < target.Length; i++)
        {
            target[i] += values[i];
        }
    }

    /// <summary>The host-side embedding tables (rows read on demand from the model's weights).</summary>
    internal sealed class Tables
    {
        private const string Prefix = MoshiAdapter.Architecture + ".";
        private readonly WeightInfo _text;
        private readonly WeightInfo[] _audio;

        public Tables(ModelDefinition definition, int streams)
        {
            var w = definition.Weights;
            _text = w[Prefix + "text_embedding.weight"];
            _audio = [.. Enumerable.Range(0, streams).Select(s => w[$"{Prefix}audio_embedding.{s}.weight"])];
            Hidden = (int)_text.Shape[1].Fixed;
        }

        public int Hidden { get; }

        public float[] TextRow(int token) => WeightConversions.ReadFloats(_text, (long)token * Hidden, Hidden);

        public float[] AudioRow(int stream, int token) => WeightConversions.ReadFloats(_audio[stream], (long)token * Hidden, Hidden);
    }
}
