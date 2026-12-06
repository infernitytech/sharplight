using System.Collections.Concurrent;

namespace Sharplight.Runtime;

/// <summary>
/// The process-wide feature toggles: the diagnostic, tuning and A/B switches of the engine (kernel choices, fusions, scheduler
/// policies, CPU paths, ...). Every switch has a name such as <c>SHARPLIGHT_NO_DUAL</c>; the engine (and Sharplight Server's scheduler) reads them only through
/// the readers (<c>Read</c>, <c>ReadBool</c>, <c>ReadInt</c>: one syntax for on / off and numbers everywhere). A value set from code
/// (<see cref="Set"/> / <see cref="Apply"/>, or <c>SharplightHostingOptions.FeatureToggles</c>, applied before the host's devices open) takes
/// precedence over the environment variable of the same name, which stays the fallback for command-line experiments. Toggles are not
/// part of the API promise: a choice an application makes per deployment or model is a typed option (provider, device or load options).
/// </summary>
/// <remarks>
/// <para>
/// Names are case-insensitive and may leave out the <c>SHARPLIGHT_</c> prefix (<c>no_dual</c> = <c>SHARPLIGHT_NO_DUAL</c>). Values
/// have the syntax documented for the switch (usually <c>0</c> / <c>1</c>); the defaults are the shipped behavior.
/// </para>
/// <para>
/// Most switches are read once per process (static state of the kernels and lowerings), so set them before the first device opens or
/// model loads. Changing a toggle that has already been read to another value throws <see cref="InvalidOperationException"/>
/// instead of being silently ignored; setting the value already in effect is always allowed, so several loads may carry the same toggles.
/// </para>
/// <para>
/// New switches must be read through the internal readers, never with <see cref="Environment.GetEnvironmentVariable(string)"/>
/// (<c>tools/check-feature-toggles.py</c> enforces it); a switch that callers are meant to choose per model belongs on an options object
/// as a typed property, with the toggle at most as an override for measurements.
/// </para>
/// </remarks>
public static class FeatureToggles
{
    /// <summary>The prefix of every toggle name (and of its environment variable).</summary>
    internal const string Prefix = "SHARPLIGHT_";

    private static readonly Lock s_lock = new();
    private static readonly ConcurrentDictionary<string, string> s_overrides = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<string, string?> s_read = new(StringComparer.Ordinal);

    /// <summary>The canonical name of a toggle: upper case, with the <c>SHARPLIGHT_</c> prefix.</summary>
    /// <param name="name">A toggle name, with or without the prefix.</param>
    internal static string Normalize(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        string upper = name.Trim().ToUpperInvariant();
        return upper.StartsWith(Prefix, StringComparison.Ordinal) ? upper : Prefix + upper;
    }

    /// <summary>
    /// Whether <paramref name="name"/> can name a toggle: ASCII letters, digits and underscores, with or without the prefix. The registry
    /// does not know which names the engine reads, so a misspelled one is valid and has no effect.
    /// </summary>
    /// <param name="name">A toggle name, or null.</param>
    public static bool IsValidName(string? name)
        => !string.IsNullOrWhiteSpace(name) && name.Trim().All(c => char.IsAsciiLetterOrDigit(c) || c == '_');

    /// <summary>Parses <c>NAME=VALUE</c>, the syntax of the command-line tools' <c>--toggle</c>; the value may be empty (the switch reads as unset).</summary>
    /// <param name="assignment">The text, e.g. <c>NO_DUAL=1</c>.</param>
    /// <returns>The canonical name (<see cref="Normalize"/>) and the value.</returns>
    /// <exception cref="FormatException">There is no <c>=</c>, or the name is not valid.</exception>
    public static KeyValuePair<string, string> ParseAssignment(string assignment)
    {
        ArgumentNullException.ThrowIfNull(assignment);
        int separator = assignment.IndexOf('=', StringComparison.Ordinal);
        if (separator < 0 || !IsValidName(assignment[..separator]))
        {
            throw new FormatException($"'{assignment}' is not a feature toggle: expected NAME=VALUE, e.g. NO_DUAL=1.");
        }

        return new KeyValuePair<string, string>(Normalize(assignment[..separator]), assignment[(separator + 1)..].Trim());
    }

    /// <summary>
    /// The value of a toggle: the one set from code, else the environment variable of that name; null when neither is set. The value
    /// is recorded as read, so a later <see cref="Set"/> to another value fails.
    /// </summary>
    /// <param name="name">The toggle name, with or without the prefix.</param>
    public static string? Read(string name)
    {
        string key = Normalize(name);
        string? value = Effective(key);
        s_read[key] = value;
        return value;
    }

    /// <summary>
    /// The value of an on / off toggle (as <see cref="Read"/>): true for <c>1</c>, <c>true</c>, <c>on</c> or <c>yes</c>, false for <c>0</c>,
    /// <c>false</c>, <c>off</c> or <c>no</c> (case-insensitive, surrounding blanks ignored), null when the toggle is unset, empty or holds
    /// another value. Every on / off switch of the engine parses with it, so the same spellings mean the same everywhere.
    /// </summary>
    /// <param name="name">The toggle name, with or without the prefix.</param>
    public static bool? ReadBool(string name) => ParseBool(Read(name));

    /// <summary>
    /// The value of an integer toggle (as <see cref="Read"/>, invariant culture, surrounding blanks ignored), or null when the toggle is
    /// unset, empty or not an integer. A malformed value is ignored like an unset one instead of failing the first read.
    /// </summary>
    /// <param name="name">The toggle name, with or without the prefix.</param>
    public static int? ReadInt(string name)
        => int.TryParse(Read(name)?.Trim(), System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int value)
            ? value : null;

    /// <summary>
    /// The value of a 64-bit integer toggle (as <see cref="ReadInt"/>), or null when the toggle is unset, empty or not an integer.
    /// </summary>
    /// <param name="name">The toggle name, with or without the prefix.</param>
    public static long? ReadLong(string name)
        => long.TryParse(Read(name)?.Trim(), System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out long value)
            ? value : null;

    /// <summary>
    /// The value of a floating-point toggle (as <see cref="Read"/>, invariant culture, surrounding blanks ignored), or null when the toggle is
    /// unset, empty or not a finite number.
    /// </summary>
    /// <param name="name">The toggle name, with or without the prefix.</param>
    public static double? ReadDouble(string name)
        => double.TryParse(Read(name)?.Trim(), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double value)
            && double.IsFinite(value) ? value : null;

    /// <summary>The on / off syntax of <see cref="ReadBool"/> applied to <paramref name="value"/>.</summary>
    /// <param name="value">A toggle value, or null.</param>
    public static bool? ParseBool(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "1" or "true" or "on" or "yes" => true,
        "0" or "false" or "off" or "no" => false,
        _ => null,
    };

    /// <summary>The value a toggle currently has (as <see cref="Read"/>), without recording it as read.</summary>
    /// <param name="name">The toggle name, with or without the prefix.</param>
    public static string? Peek(string name) => Effective(Normalize(name));

    /// <summary>
    /// Sets a toggle for the process; it takes precedence over the environment variable. A null value removes the setting (the
    /// environment variable applies again); an empty string hides the environment variable (the switch reads as unset).
    /// </summary>
    /// <param name="name">The toggle name, with or without the prefix.</param>
    /// <param name="value">The value, or null to remove the setting.</param>
    /// <exception cref="InvalidOperationException">The toggle was already read with another value.</exception>
    public static void Set(string name, string? value)
    {
        string key = Normalize(name);
        lock (s_lock)
        {
            ThrowIfRead(key, value);
            if (value is null)
            {
                s_overrides.TryRemove(key, out _);
            }
            else
            {
                s_overrides[key] = value;
            }
        }
    }

    /// <summary>
    /// Sets every toggle of <paramref name="toggles"/> (see <see cref="Set"/>), or none of them when one cannot change any more; null or
    /// empty does nothing.
    /// </summary>
    /// <param name="toggles">Toggle names and values, e.g. an options object's <c>FeatureToggles</c>.</param>
    /// <exception cref="InvalidOperationException">A toggle was already read with another value.</exception>
    public static void Apply(IEnumerable<KeyValuePair<string, string>>? toggles)
    {
        if (toggles is null)
        {
            return;
        }

        var normalized = toggles.Select(t => (Key: Normalize(t.Key), t.Value)).ToList();
        lock (s_lock)
        {
            foreach (var (key, value) in normalized)
            {
                ThrowIfRead(key, value);
            }

            foreach (var (key, value) in normalized)
            {
                Set(key, value);
            }
        }
    }

    /// <summary>The toggles set from code (canonical names), for logs and diagnostics.</summary>
    public static IReadOnlyDictionary<string, string> Configured
        => new Dictionary<string, string>(s_overrides, StringComparer.Ordinal);

    /// <summary>The toggles read so far with a value (canonical names), i.e. the switches in effect, for logs and diagnostics.</summary>
    public static IReadOnlyDictionary<string, string> InEffect
        => s_read.Where(e => !string.IsNullOrEmpty(e.Value)).ToDictionary(e => e.Key, e => e.Value!, StringComparer.Ordinal);

    private static void ThrowIfRead(string key, string? value)
    {
        string? effective = value ?? Environment.GetEnvironmentVariable(key);
        if (s_read.TryGetValue(key, out string? seen) && !string.Equals(seen ?? "", effective ?? "", StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"Feature toggle {key} was already read as '{seen}' in this process and cannot change to '{effective}': " +
                "toggles are process-wide and mostly read once, so set them before the first device opens or model loads.");
        }
    }

    private static string? Effective(string key)
        => s_overrides.TryGetValue(key, out string? value) ? (value.Length == 0 ? null : value) : Environment.GetEnvironmentVariable(key);
}
