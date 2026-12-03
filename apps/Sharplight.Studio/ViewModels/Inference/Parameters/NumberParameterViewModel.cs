using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;

namespace Sharplight.Studio.ViewModels.Inference.Parameters;

/// <summary>A numeric parameter chosen with a slider.</summary>
internal sealed partial class NumberParameterViewModel : ParameterViewModel
{
    private double _default;

    /// <param name="key">The stable name presets store the value under.</param>
    /// <param name="label">Shown next to the slider.</param>
    /// <param name="hint">One line of explanation, or empty.</param>
    /// <param name="minimum">The lowest value.</param>
    /// <param name="maximum">The highest value.</param>
    /// <param name="step">The step of the slider; 1 makes the parameter an integer.</param>
    /// <param name="defaultValue">The initial value.</param>
    public NumberParameterViewModel(string key, string label, string hint, double minimum, double maximum, double step, double defaultValue)
        : base(key, label, hint)
    {
        Minimum = minimum;
        Maximum = maximum;
        Step = step;
        _default = defaultValue;
        Value = defaultValue;
    }

    /// <summary>The lowest value.</summary>
    public double Minimum { get; private set; }

    /// <summary>The highest value.</summary>
    public double Maximum { get; private set; }

    /// <summary>The step of the slider.</summary>
    public double Step { get; private set; }

    /// <summary>The number format of the shown value.</summary>
    public string Format => Step >= 1 ? "0" : Step >= 0.1 ? "0.0" : "0.00";

    /// <summary>The value.</summary>
    [ObservableProperty]
    public partial double Value { get; set; }

    /// <summary>The value as an integer.</summary>
    public int IntValue => (int)Math.Round(Value);

    /// <inheritdoc/>
    public override string Serialize() => Value.ToString("R", CultureInfo.InvariantCulture);

    /// <inheritdoc/>
    public override void Deserialize(string text)
    {
        if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value))
        {
            Value = Math.Clamp(value, Minimum, Maximum);
        }
    }

    /// <inheritdoc/>
    public override void Reset() => Value = _default;

    /// <summary>The value <see cref="Reset"/> sets.</summary>
    public double DefaultValue => _default;

    /// <summary>Changes the range and step (a model with other limits); the value and the default are clamped into the range and snapped to the step.</summary>
    /// <param name="minimum">The lowest value.</param>
    /// <param name="maximum">The highest value.</param>
    /// <param name="step">The step from <paramref name="minimum"/>.</param>
    public void SetRange(double minimum, double maximum, double step)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maximum, minimum);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(step);
        Minimum = minimum;
        Maximum = maximum;
        Step = step;
        _default = Snap(_default);
        OnPropertyChanged(nameof(Minimum));
        OnPropertyChanged(nameof(Maximum));
        OnPropertyChanged(nameof(Step));
        OnPropertyChanged(nameof(Format));
        Value = Snap(Value);
    }

    private double Snap(double value) => Math.Round(Math.Clamp(Minimum + (Math.Round((value - Minimum) / Step) * Step), Minimum, Maximum), 6);

    /// <summary>Replaces the default (a page takes it from the chosen model); the value follows when it still is the old default, so a value the user chose stays.</summary>
    /// <param name="value">The new default, clamped to the range.</param>
    public void SetDefault(double value)
    {
        value = Math.Clamp(value, Minimum, Maximum);
        bool follows = Value == _default;
        _default = value;
        if (follows)
        {
            Value = value;
        }
    }
}
