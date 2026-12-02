using Avalonia.Controls;
using Avalonia.Controls.Primitives;

namespace Sharplight.Studio.Views;

/// <summary>The statistics dashboard.</summary>
internal sealed partial class StatsPage : UserControl
{
    /// <summary>Below this width of the tile row the six tiles go into two rows of three.</summary>
    internal const double TwoRowTileWidth = 1000;

    public StatsPage()
    {
        InitializeComponent();
        TileList.SizeChanged += (_, _) => UpdateTileColumns();
        TileList.ContainerPrepared += (_, _) => UpdateTileColumns();
    }

    private void UpdateTileColumns()
    {
        if (TileList.ItemsPanelRoot is not UniformGrid grid)
        {
            return;
        }

        int columns = TileList.Bounds.Width < TwoRowTileWidth ? 3 : 6;
        if (grid.Columns != columns)
        {
            grid.Columns = columns;
        }
    }
}
