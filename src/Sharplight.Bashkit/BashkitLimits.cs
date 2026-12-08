namespace Sharplight.Bashkit;

/// <summary>Resource limits of a shell (<c>limits</c> of bashkit's configuration). Unset values keep those of the <see cref="BashkitProfile"/>.</summary>
public sealed class BashkitLimits
{
    /// <summary>The longest one run may take; the run then fails with <see cref="BashkitStatus.ExecutionError"/>. Unlike cancellation
    /// this also interrupts a long builtin such as <c>sleep</c>.</summary>
    public TimeSpan? Timeout { get; set; }

    /// <summary>The longest parsing one script may take.</summary>
    public TimeSpan? ParserTimeout { get; set; }

    /// <summary>The most commands one run may execute. Also what a run is charged against the session's command budget when the shell
    /// renews its session (<see cref="BashkitShellOptions.RenewSession"/>): a lower value means fewer renewals.</summary>
    public int? MaxCommands { get; set; }

    /// <summary>The longest script, in bytes.</summary>
    public long? MaxInputBytes { get; set; }

    /// <summary>The most bytes of stdout and of stderr one run keeps; more is cut and flagged as truncated.</summary>
    public long? MaxOutputBytes { get; set; }
}
