namespace Sharplight.Vision;

/// <summary>The shared entry of the text recognizer clients: argument checks, then the recognition on the thread pool under the client's lock.</summary>
internal static class TextRecognitionRuns
{
    /// <summary>Validates the arguments and runs <paramref name="recognize"/> off the caller's thread, one call at a time per <paramref name="gate"/>.</summary>
    /// <param name="image">The image to read; validated here.</param>
    /// <param name="options">The recognition options, or <see langword="null"/> for the defaults.</param>
    /// <param name="gate">The client's lock, serializing its calls (its compiled graphs hold the inputs and outputs of one run).</param>
    /// <param name="recognize">The blocking recognition, called with the lock held.</param>
    /// <param name="cancellationToken">Cancels the call if it has not started yet.</param>
    /// <returns>The result of <paramref name="recognize"/>.</returns>
    public static Task<TextRecognitionResult> RunAsync(RgbImage image, TextRecognitionOptions? options, object gate,
        Func<RgbImage, TextRecognitionOptions, CancellationToken, TextRecognitionResult> recognize, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(image);
        image.Validate();
        options ??= new TextRecognitionOptions();
        cancellationToken.ThrowIfCancellationRequested();
        return Task.Run(() =>
        {
            lock (gate)
            {
                return recognize(image, options, cancellationToken);
            }
        }, cancellationToken);
    }
}
