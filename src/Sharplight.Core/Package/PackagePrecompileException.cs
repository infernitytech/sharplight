namespace Sharplight.Package;

/// <summary>
/// The device or profile a <see cref="PackagePrecompiler"/> call was given alone could not be compiled for (a driver or compiler error);
/// nothing was stored. Runs over several devices report such devices in <see cref="PackagePrecompileReport.Failures"/> instead.
/// </summary>
public sealed class PackagePrecompileException : Exception
{
    /// <summary>Creates the exception.</summary>
    public PackagePrecompileException()
    {
    }

    /// <summary>Creates the exception with a message.</summary>
    /// <param name="message">What failed.</param>
    public PackagePrecompileException(string message)
        : base(message)
    {
    }

    /// <summary>Creates the exception with a message and the error that caused it.</summary>
    /// <param name="message">What failed.</param>
    /// <param name="innerException">The compilation error.</param>
    public PackagePrecompileException(string message, Exception innerException)
        : base(message, innerException)
    {
    }
}
