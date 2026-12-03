namespace Sharplight.Vision;

/// <summary>An image converted to the inputs of the vision-encode graph (see <see cref="VisionParameters"/>).</summary>
internal sealed class PreprocessedImage
{
    /// <summary>Size of the resized image in pixels.</summary>
    public required int Width { get; init; }
    /// <summary>Height of the resized image in pixels.</summary>
    public required int Height { get; init; }
    /// <summary>
    /// Width in pixels of the image as given, before any resize (0 when the image did not come through <see cref="VisionPreprocessor.Process"/>);
    /// Kimi K3.1's prompt names it (<see cref="VisionParameters.KimiK31ImagePrompt"/>).
    /// </summary>
    public int OriginalWidth { get; internal set; }
    /// <summary>Height in pixels of the image as given, before any resize (see <see cref="OriginalWidth"/>).</summary>
    public int OriginalHeight { get; internal set; }
    /// <summary>Patch grid (rows × columns of patches).</summary>
    public required int GridHeight { get; init; }
    /// <summary>Number of patch columns.</summary>
    public required int GridWidth { get; init; }
    /// <summary>Output token grid after spatial merging.</summary>
    public required int MergedHeight { get; init; }
    /// <summary>Number of output token columns after spatial merging.</summary>
    public required int MergedWidth { get; init; }
    /// <summary>Normalized patch values [N, PatchDim], merge-window order (window by window with windowed attention), each patch flattened in (channel, frame, row, col) order.</summary>
    public required float[] Patches { get; init; }
    /// <summary>(row, col) of each patch in the patch grid [N, 2].</summary>
    public required int[] Positions { get; init; }
    /// <summary>Bilinear taps into the learned position grid [N, 4] (row-major grid index) and their weights [N, 4].</summary>
    public required int[] EmbeddingIndex { get; init; }
    /// <summary>The weights of the taps in <see cref="EmbeddingIndex"/> [N, 4].</summary>
    public required float[] EmbeddingWeight { get; init; }
    /// <summary>
    /// Windowed attention only (else empty): first patch and patch count of each patch's attention window [N, 2]; with <see cref="TrunkOrder"/>
    /// first trunk row and row count of each trunk row's view [S, 2].
    /// </summary>
    public int[] WindowSpans { get; init; } = [];
    /// <summary>
    /// Towers with class rows in the trunk only (<see cref="VisionParameters.ClassRowPerView"/>, else empty): per trunk row, its row in
    /// [patches | class row] [S]; every view is its class row followed by its patches (<see cref="VisionParameters.TrunkOrderInput"/>).
    /// </summary>
    public int[] TrunkOrder { get; init; } = [];
    /// <summary>With <see cref="TrunkOrder"/> only (else empty): per patch, its trunk row [N] (<see cref="VisionParameters.PatchRowsInput"/>).</summary>
    public int[] PatchRows { get; init; } = [];
    /// <summary>Towers with a ViT merger only (else empty): first patch and patch count (4) of each patch's 2×2 window [N, 2].</summary>
    public int[] VitMergerSpans { get; init; } = [];
    /// <summary>Towers with a ViT merger only (else empty): first merged row and row count of each merged row's view [P, 2], P = N / 4.</summary>
    public int[] MergedWindowSpans { get; init; } = [];
    /// <summary>
    /// Towers with convolution layers only (else empty): per patch, the rows of its k×k neighbours, N outside the grid [N, k²]
    /// (<see cref="VisionParameters.ConvNeighborsInput"/>).
    /// </summary>
    public int[] ConvNeighbors { get; init; } = [];
    /// <summary>Windowed attention only (else empty): for each output token in merge-window raster order, its index in window order [M].</summary>
    public int[] WindowOrder { get; init; } = [];
    /// <summary>
    /// Two-stage towers of fixed-size views (<see cref="VisionParameters.Sam"/>) only: columns of the local tile grid, 0 without tiles. The
    /// views are then in <see cref="Patches"/> as normalized channels-first pixels, the global view (<see cref="Width"/> = <see cref="Height"/>)
    /// first, then the tiles in raster order; the position inputs are empty, <see cref="MergedHeight"/> is 1 and <see cref="MergedWidth"/> the
    /// number of embedding rows (layout rows included). Tiled towers (<see cref="VisionParameters.TileSize"/>, Idefics3) also set the tile grid; their
    /// views are patchified one after the other (tiles, then the overview), see <see cref="VisionPreprocessor"/>.
    /// </summary>
    public int TileColumns { get; init; }
    /// <summary>Two-stage and tiled towers only: rows of the local tile grid, 0 without tiles.</summary>
    public int TileRows { get; init; }

    /// <summary>
    /// Towers with row separators or boundary rows only (else empty): for each output row, its row in the encoder's table [merged rows | separator |
    /// begin | end] (<see cref="VisionParameters.LayoutInput"/>).
    /// </summary>
    public int[] Layout { get; init; } = [];

    /// <summary>
    /// Towers with a perceiver resampler only (<see cref="VisionParameters.ResamplerQueries"/>, else empty): for each output row, its learned query
    /// [R] (<see cref="VisionParameters.ResamplerQueriesInput"/>); every view gives one output row per query, views in order.
    /// </summary>
    public int[] ResamplerQueries { get; init; } = [];
    /// <summary>With <see cref="ResamplerQueries"/> only (else empty): first patch and patch count of each output row's view [R, 2].</summary>
    public int[] ResamplerSpans { get; init; } = [];

    /// <summary>
    /// Towers whose views differ in size (<see cref="VisionPreprocessor"/>'s views of LFM2-VL and MiniCPM-V) only, else empty: per view in output
    /// order, its grid of output rows (rows, columns) [views, 2].
    /// </summary>
    public int[] ViewGrids { get; init; } = [];

    /// <summary>Number of patches (N).</summary>
    public int PatchCount => GridHeight * GridWidth;
    /// <summary>Rows of the tower's trunk (S): the patches plus, with <see cref="TrunkOrder"/>, one class row per view.</summary>
    public int TrunkRowCount => TrunkOrder.Length > 0 ? TrunkOrder.Length : PatchCount;
    /// <summary>Number of embeddings the encoder produces (and language-model positions the image occupies as rows).</summary>
    public int TokenCount => ResamplerQueries.Length > 0 ? ResamplerQueries.Length : Layout.Length > 0 ? Layout.Length : MergedHeight * MergedWidth;
}
