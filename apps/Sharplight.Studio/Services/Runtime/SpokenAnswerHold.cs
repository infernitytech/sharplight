using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>What a <see cref="ChatVoice"/> holds for the audio of an answer (#1180): disposing it stops the spoken answer, then lets go of the model's lease.</summary>
/// <param name="answer">The spoken answer.</param>
/// <param name="lease">A hold on the model's lease.</param>
internal sealed class SpokenAnswerHold(ChatSpokenAnswer answer, IDisposable lease) : IDisposable
{
    /// <summary>Stops the answer and releases the lease.</summary>
    public void Dispose()
    {
        try
        {
            answer.Dispose();
        }
        finally
        {
            lease.Dispose();
        }
    }
}
