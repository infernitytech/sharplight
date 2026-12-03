namespace Sharplight.Speech;

/// <summary>
/// A <see cref="VoiceLibrary"/> has no room for a voice: saving it would exceed <see cref="VoiceLibrary.MaxVoices"/> or <see cref="VoiceLibrary.MaxBytes"/>.
/// </summary>
public sealed class VoiceLibraryFullException : IOException
{
    /// <summary>Creates the exception.</summary>
    public VoiceLibraryFullException()
    {
    }

    /// <summary>Creates the exception with a message.</summary>
    /// <param name="message">What is full.</param>
    public VoiceLibraryFullException(string message)
        : base(message)
    {
    }

    /// <summary>Creates the exception with a message and its cause.</summary>
    /// <param name="message">What is full.</param>
    /// <param name="innerException">The cause.</param>
    public VoiceLibraryFullException(string message, Exception innerException)
        : base(message, innerException)
    {
    }
}
