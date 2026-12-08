using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Speech;

/// <summary>
/// The device memory the speech recognizers hold after their warm-up (<see cref="SpeechRecognizerWarmUp"/>) and a long request, for their factories'
/// <see cref="ITaskClientFactory.EstimateFootprint"/> (#2469). Each mirrors what its recognizer compiles on the file request path; graphs of other
/// paths (live transcription, word alignment) compile beside them when such a request comes and are not counted.
/// </summary>
internal static class SpeechFootprints
{
    /// <summary>
    /// <see cref="EncoderDecoderSpeechRecognizer"/> (Whisper, Moonshine, Canary): the encoder component's first graph at its built bounds
    /// (<see cref="SpeechEncoder"/>) and the decoder component's first graph with its KV cache (<see cref="SpeechEncoderDecoder"/>).
    /// </summary>
    /// <param name="model">The model, loaded with or without devices.</param>
    public static ModelFootprint EncoderDecoder(TaskModel model)
        => new GraphFootprint(model)
            .Hold(ModelComponentRoles.Encoder, FirstGraph(model, ModelComponentRoles.Encoder))
            .Hold(ModelComponentRoles.Decoder, FirstGraph(model, ModelComponentRoles.Decoder))
            .Total;

    /// <summary>
    /// <see cref="FrameSpeechRecognizer"/> (CTC and transducers): the encoder component's first graph at its built bounds (<see cref="SpeechEncoder"/>)
    /// and, for transducers, the prediction and joint graphs (<see cref="TransducerNetwork"/>).
    /// </summary>
    /// <param name="model">The model, loaded with or without devices.</param>
    public static ModelFootprint Frame(TaskModel model)
    {
        var sum = new GraphFootprint(model).Hold(ModelComponentRoles.Encoder, FirstGraph(model, ModelComponentRoles.Encoder));
        var decoder = model.Description.Component(ModelComponentRoles.Decoder);
        if (!FrameDecodingSettings.From(decoder).IsCtc)
        {
            sum.Hold(ModelComponentRoles.Decoder, WellKnown.TransducerPredictGraph).Hold(ModelComponentRoles.Decoder, WellKnown.TransducerJointGraph);
        }

        return sum.Total;
    }

    /// <summary>
    /// Audio language models (<see cref="AudioLanguageSpeechRecognizer"/>, <see cref="CausalAudioSpeechRecognizer"/>, VibeVoice-ASR): an audio encoder
    /// graph at its built bounds and the single-sequence session of the <see cref="LlmModel"/> view over <see cref="WellKnown.DecodeMultimodalGraph"/>
    /// (<c>LlmModel.CreateSession</c>): its KV cache of the view's context (<see cref="LlmModel.ViewContextLength"/>) and passes of
    /// <see cref="TaskLoadOptions.MaxBatchTokens"/> rows (the automatic choice's most when that is 0).
    /// </summary>
    /// <param name="model">The model, loaded with or without devices.</param>
    /// <param name="encoderRole">The audio encoder's component role.</param>
    /// <param name="encoderGraph">The encoder graph the recognizer compiles, or null for the component's first.</param>
    public static ModelFootprint AudioLanguage(TaskModel model, string encoderRole, string? encoderGraph = null)
    {
        int rows = model.Options.MaxBatchTokens > 0 ? model.Options.MaxBatchTokens : LlmModel.AutomaticMaxBatchTokens;
        return new GraphFootprint(model)
            .Hold(encoderRole, encoderGraph ?? FirstGraph(model, encoderRole))
            .HoldSession(WellKnown.DecodeMultimodalGraph, LlmModel.ViewContextLength(model), rows)
            .Total;
    }

    private static string FirstGraph(TaskModel model, string role) => model.Description.Component(role).Graphs[0];
}
