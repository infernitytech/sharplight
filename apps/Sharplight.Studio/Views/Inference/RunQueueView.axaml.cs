using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace Sharplight.Studio.Views.Inference;

/// <summary>The run queue of an inference page: queued and running runs with progress and cancel.</summary>
internal sealed partial class RunQueueView : UserControl
{
    /// <summary>Below this window height the open list would cover most of the page's result, so it is folded once.</summary>
    internal const double FoldBelowWindowHeight = 760;

    private TopLevel? _topLevel;
    private bool _wasShort;

    public RunQueueView()
    {
        InitializeComponent();
        RunsToggle.IsCheckedChanged += (_, _) => UpdateChevron();
    }

    /// <inheritdoc/>
    protected override void OnAttachedToVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnAttachedToVisualTree(e);
        _topLevel = TopLevel.GetTopLevel(this);
        if (_topLevel is not null)
        {
            _topLevel.SizeChanged += OnTopLevelSizeChanged;
            Fold(_topLevel.Bounds.Height);
        }
    }

    /// <inheritdoc/>
    protected override void OnDetachedFromVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnDetachedFromVisualTree(e);
        if (_topLevel is not null)
        {
            _topLevel.SizeChanged -= OnTopLevelSizeChanged;
            _topLevel = null;
        }
    }

    private void OnTopLevelSizeChanged(object? sender, SizeChangedEventArgs e) => Fold(e.NewSize.Height);

    /// <summary>Folds the list when the window becomes short; the header unfolds it again and stays as the user left it.</summary>
    private void Fold(double windowHeight)
    {
        bool isShort = windowHeight > 0 && windowHeight < FoldBelowWindowHeight;
        if (isShort && !_wasShort)
        {
            RunsToggle.IsChecked = false;
        }

        _wasShort = isShort;
    }

    private void UpdateChevron()
    {
        string key = RunsToggle.IsChecked == true ? "IconChevronDown" : "IconChevronRight";
        if (this.TryFindResource(key, out object? geometry) && geometry is Geometry path)
        {
            RunsChevron.Data = path;
        }
    }
}
