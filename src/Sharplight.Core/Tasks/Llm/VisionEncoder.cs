using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Vision;

namespace Sharplight.Llm;

/// <summary>
/// A compiled <see cref="WellKnown.VisionEncodeGraph"/> plus the generic image preprocessing driven by the model's
/// canonical <see cref="VisionParameters"/>: raw RGB pixels in, one embedding row per merged image patch out (plus separator and boundary
/// rows for towers that have them, see <see cref="PreprocessedImage.TokenCount"/>).
/// Create with <see cref="LlmModel.CreateVisionEncoder"/>.
/// </summary>
public sealed class VisionEncoder : IDisposable
{
    private readonly CompiledModel _compiled;
    private readonly CompiledModel? _tile;
    private readonly RunParameters _run = new();
    private readonly Value? _patches, _positions, _embIndex, _embWeight;
    private readonly Value? _windowSpans, _windowOrder, _layout, _trunkOrder, _patchRows, _vitSpans, _mergedSpans, _convNeighbors, _resamplerQueries, _resamplerSpans;
    private readonly string _output = VisionParameters.EmbeddingsOutput;

    /// <summary>
    /// The pool <see cref="Encode(RgbImage)"/> rents its results from: the model's <see cref="Tasks.TaskModel.BufferPool"/>
    /// (<see cref="Tasks.TaskLoadOptions.BufferPool"/>), else <see cref="Sharplight.BufferPool.Shared"/>.
    /// </summary>
    public BufferPool BufferPool { get; private set; } = BufferPool.Shared;

    /// <summary>The model the encoder belongs to.</summary>
    public ModelDefinition Definition { get; }
    /// <summary>Canonical vision-tower parameters (patch size, merge unit, image statistics).</summary>
    internal VisionParameters Parameters { get; }

    /// <summary>The image placeholder of the model's chat template (one per image in a prompt, e.g. <c>&lt;|image_pad|&gt;</c>).</summary>
    public string ImageToken => Parameters.ImageToken;

    /// <summary>The image preprocessing used by <see cref="Preprocess"/>.</summary>
    internal VisionPreprocessor Preprocessor { get; }
    /// <summary>Largest number of patches one image may have (the compiled bound).</summary>
    public int MaxPatches { get; }
    /// <summary>The compiled vision graph.</summary>
    public CompiledModel Compiled => _compiled;

    /// <summary>
    /// The architecture's prompt assembly for images (from the <see cref="ArchitectureCatalog"/> the model was loaded with), or
    /// <see langword="null"/> when the architecture has none.
    /// </summary>
    internal IMultimodalArchitecture? Multimodal { get; }

    /// <summary>Default bound on the output tokens of one image when <see cref="ImageTokenLimits.MaxTokens"/> is not set.</summary>
    internal const int DefaultMaxTokens = 1024;

    /// <summary>
    /// Compiles the vision encoder of a built model onto devices. <paramref name="limits"/> bound the image size: the encoder
    /// handles images of up to <c>MaxTokens</c> output tokens, larger images are resized to fit. Without <c>MaxTokens</c> the bound is the
    /// model's own pixel budget (<see cref="VisionParameters.MaxPixels"/>) where that is below <see cref="DefaultMaxTokens"/>, else
    /// <see cref="DefaultMaxTokens"/>.
    /// </summary>
    internal static VisionEncoder Create(ModelDefinition def, IReadOnlyList<DeviceSlot> devices, DeviceSlot? fallback = null, ImageTokenLimits? limits = null,
        IReadOnlySet<string>? disabledFeatures = null, Func<IComputeDevice, ICompilationCache?>? cacheFor = null, IMultimodalArchitecture? multimodal = null,
        MatrixPrecision? matrixPrecision = null, CancellationToken cancellationToken = default, BufferPool? pool = null)
    {
        var encoder = CreateCore(def, devices, fallback, limits, disabledFeatures, cacheFor, multimodal, matrixPrecision, cancellationToken);
        encoder.BufferPool = pool ?? BufferPool.Shared;
        return encoder;
    }

    private static VisionEncoder CreateCore(ModelDefinition def, IReadOnlyList<DeviceSlot> devices, DeviceSlot? fallback, ImageTokenLimits? limits,
        IReadOnlySet<string>? disabledFeatures, Func<IComputeDevice, ICompilationCache?>? cacheFor, IMultimodalArchitecture? multimodal,
        MatrixPrecision? matrixPrecision, CancellationToken cancellationToken)
    {
        var precision = matrixPrecision ?? MatrixPrecision.Strict;
        var p = VisionParameters.Of(def) ?? throw new NotSupportedException("This model has no vision tower (for GGUF models pass the projector file as the \"mmproj\" auxiliary file).");
        if (p.Sam is not null)
        {
            // Fixed-size views: static graphs, one run per view.
            CompiledModel CompileView(string graph) => CompiledModel.Compile(def.Graph(graph), new PlacementOptions
            {
                Devices = devices,
                Fallback = fallback,
                Compile = new CompileOptions { MaxTokens = 1, ContextLength = 1, DisabledFeatures = disabledFeatures ?? new HashSet<string>(), MatrixPrecision = precision, CacheFor = cacheFor, CancellationToken = cancellationToken },
            });
            var global = CompileView(WellKnown.VisionEncodeGraph);
            var tile = def.Graphs.ContainsKey(SamParameters.TileGraph) ? CompileView(SamParameters.TileGraph) : null;
            return new VisionEncoder(def, p, global, tile, new VisionPreprocessor(p), 0, multimodal);
        }

        int maxTokens = TokenBound(p, limits, out bool modelBudget);

        // The preprocessor resizes within maxTokens; the compiled bounds also hold the padding of a navit resize.
        int resizeTokens = maxTokens;
        maxTokens = p.PaddedTokenBound(resizeTokens);
        int maxPatches = maxTokens * p.MergeUnit;
        var compiled = CompiledModel.Compile(def.Graph(WellKnown.VisionEncodeGraph), new PlacementOptions
        {
            Devices = devices,
            Fallback = fallback,
            Compile = new CompileOptions
            {
                // Rows of the largest activation: the patches, plus the class rows of a tower with one per view.
                MaxTokens = p.ClassRowPerView ? maxPatches + maxTokens : maxPatches,
                ContextLength = 1,
                SymbolBounds = new Dictionary<string, long>
                {
                    [VisionParameters.PatchSymbol] = maxPatches,
                    [VisionParameters.MergedSymbol] = maxTokens,
                    // At most one separator per merged token plus the two boundary rows.
                    [VisionParameters.OutputSymbol] = 2L * maxTokens + 2,
                    // At most one class row per view, and every view has at least one merged token.
                    [VisionParameters.TrunkSymbol] = maxPatches + (long)maxTokens,
                    [VisionParameters.VitMergedSymbol] = maxPatches / 4,
                },
                DisabledFeatures = disabledFeatures ?? new HashSet<string>(),
                MatrixPrecision = precision,
                CacheFor = cacheFor,
                CancellationToken = cancellationToken,
            },
        });
        var pre = new VisionPreprocessor(p, new ImageTokenLimits(limits?.MinTokens, modelBudget ? null : resizeTokens));
        return new VisionEncoder(def, p, compiled, null, pre, maxPatches, multimodal);
    }

    /// <summary>
    /// Output tokens per image the encoder is compiled for: <c>MaxTokens</c> of <paramref name="limits"/>, else the model's pixel budget where it is below
    /// <see cref="DefaultMaxTokens"/> (<paramref name="modelBudget"/>: the preprocessor then keeps max_pixels itself, as the reference processor; #145),
    /// else <see cref="DefaultMaxTokens"/>; tiled towers get room for their largest grid, fixed-square towers (<see cref="VisionParameters.ImageSize"/>,
    /// which never resize below it) for their square (PaliGemma 896²: 4096 tokens; #148).
    /// </summary>
    internal static int TokenBound(VisionParameters p, ImageTokenLimits? limits, out bool modelBudget)
    {
        int maxTokens = limits?.MaxTokens ?? DefaultMaxTokens;
        modelBudget = false;
        if (limits?.MaxTokens is null && p.TileSize <= 0 && p.MaxPixels > 0)
        {
            long unit = (long)p.PatchSize * p.SpatialMergeSize * p.PatchSize * p.SpatialMergeSize;
            long budgetTokens = (p.MaxPixels + unit - 1) / unit;
            if (budgetTokens <= maxTokens)
            {
                maxTokens = (int)budgetTokens;
                modelBudget = true;
            }
        }

        if (p.TileSize > 0)
        {
            // Tiled towers (Idefics3): the image size follows the tile grid, not the token limits; room for the largest grid.
            maxTokens = Math.Max(maxTokens, p.MaxTiledTokens);
        }
        else if (p.ImageSize > 0 && p.PatchSize > 0)
        {
            int side = p.ImageSize / (p.PatchSize * Math.Max(1, p.SpatialMergeSize));
            maxTokens = Math.Max(maxTokens, p.OutputTokenCount(side, side));
        }

        return maxTokens;
    }

    /// <summary>
    /// Wraps an already compiled <see cref="WellKnown.VisionEncodeGraph"/> (an image generator's text encoder component, compiled through the
    /// task model) with the generic preprocessing; <paramref name="maxTokens"/> bounds the output tokens of an image.
    /// </summary>
    internal static VisionEncoder FromCompiled(ModelDefinition def, CompiledModel compiled, int maxTokens, IMultimodalArchitecture multimodal)
    {
        var p = VisionParameters.Of(def) ?? throw new NotSupportedException("This model has no vision tower.");
        return new VisionEncoder(def, p, compiled, null, new VisionPreprocessor(p, new ImageTokenLimits(null, maxTokens)), maxTokens * p.MergeUnit, multimodal);
    }

    private VisionEncoder(ModelDefinition def, VisionParameters p, CompiledModel compiled, CompiledModel? tile, VisionPreprocessor pre, int maxPatches,
        IMultimodalArchitecture? multimodal)
    {
        Definition = def;
        Multimodal = multimodal;
        Parameters = p;
        _compiled = compiled;
        _tile = tile;
        Preprocessor = pre;
        MaxPatches = maxPatches;
        var g = compiled.Graph;
        _patches = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.PatchesInput);
        _positions = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.PositionsInput);
        _embIndex = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.EmbeddingIndexInput);
        _embWeight = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.EmbeddingWeightInput)!;
        _windowSpans = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.WindowSpansInput);
        _windowOrder = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.WindowOrderInput);
        _layout = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.LayoutInput);
        _trunkOrder = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.TrunkOrderInput);
        _patchRows = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.PatchRowsInput);
        _vitSpans = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.VitMergerSpansInput);
        _mergedSpans = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.MergedSpansInput);
        _convNeighbors = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.ConvNeighborsInput);
        _resamplerQueries = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.ResamplerQueriesInput);
        _resamplerSpans = g.Inputs.FirstOrDefault(v => v.Input!.Name == VisionParameters.ResamplerSpansInput);
    }

    /// <summary>Width of one embedding row: the language model's hidden size, times 1 + the number of DeepStack layers.</summary>
    public int EmbeddingSize => Parameters.EmbeddingWidth;

    /// <summary>Resizes, normalizes and patchifies an image (see <see cref="VisionPreprocessor"/>).</summary>
    internal PreprocessedImage Preprocess(RgbImage image) => Preprocessor.Process(image);

    /// <summary>
    /// Resizes, normalizes and patchifies an image within at most <paramref name="maxTokens"/> output tokens (a per-request budget, #2115; capped by the
    /// compiled bound), or within the compiled bound when null.
    /// </summary>
    internal PreprocessedImage PreprocessWithin(RgbImage image, int? maxTokens) => (maxTokens is int n ? Preprocessor.Within(n) : Preprocessor).Process(image);

    /// <summary>
    /// Most output tokens one image becomes (the compiled per-image bound, <see cref="LlmLoadOptions.ImageTokens"/>; larger images are scaled down),
    /// or null for towers whose images have a fixed size or tile grid.
    /// </summary>
    public int? MaxImageTokens => Parameters.Sam is null && Parameters.TileSize <= 0 && Parameters.TileLayout.Length == 0 && Parameters.ImageSize <= 0 ? Preprocessor.TokenBudget : null;

    /// <summary>
    /// Preprocesses and encodes an image: [tokens, <see cref="EmbeddingSize"/>] row-major, rented from <see cref="BufferPool"/>. The caller
    /// owns the result and disposes it once the rows are consumed (uploaded to the decoder).
    /// </summary>
    public PooledBuffer<float> Encode(RgbImage image) => Encode(Preprocess(image));

    /// <summary>Preprocesses and encodes an image into a fresh array (callers that keep the rows; tests).</summary>
    internal float[] EncodeToArray(RgbImage image) => EncodeToArray(Preprocess(image));

    /// <summary>Encodes a preprocessed image into a buffer rented from <see cref="BufferPool"/> (the caller disposes it).</summary>
    /// <exception cref="InvalidOperationException">The image has more patches than the encoder was compiled for.</exception>
    internal PooledBuffer<float> Encode(PreprocessedImage image)
    {
        if (Parameters.Sam is not null)
        {
            var views = BufferPool.Rent<float>(checked(image.TokenCount * EmbeddingSize));
            try
            {
                EncodeViews(image, views.Span);
                return views;
            }
            catch
            {
                views.Dispose();
                throw;
            }
        }

        int rows = RunTower(image);
        var result = BufferPool.Rent<float>(checked(rows * EmbeddingSize));
        try
        {
            _compiled.GetOutput<float>(_output, result.Span);
            return result;
        }
        catch
        {
            result.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Encodes a preprocessed image into a fresh array: for callers that keep the rows (the serving engine's media cache, embedder and scorer
    /// batches), where a pooled buffer would only add a copy.
    /// </summary>
    /// <exception cref="InvalidOperationException">The image has more patches than the encoder was compiled for.</exception>
    internal float[] EncodeToArray(PreprocessedImage image)
    {
        if (Parameters.Sam is not null)
        {
            var views = new float[(long)image.TokenCount * EmbeddingSize];
            EncodeViews(image, views);
            return views;
        }

        int rows = RunTower(image);
        var result = new float[(long)rows * EmbeddingSize];
        _compiled.GetOutput<float>(_output, result);
        return result;
    }

    /// <summary>Sets the tower's inputs for <paramref name="image"/> and runs it; returns the output rows.</summary>
    private int RunTower(PreprocessedImage image)
    {
        int n = image.PatchCount;
        int merged = n / Parameters.MergeUnit;
        if (n > MaxPatches)
        {
            throw new InvalidOperationException($"The image has {n} patches but the encoder was compiled for at most {MaxPatches}; lower the image resolution or raise the image token limit.");
        }

        _compiled.SetInput<float>(_patches!, image.Patches);
        _compiled.SetInput<int>(_positions!, image.Positions);
        if (_embIndex is not null)
        {
            // Dense position weights (VisionParameters.DensePositionWeights) have no tap indices.
            _compiled.SetInput<int>(_embIndex, image.EmbeddingIndex);
        }

        _compiled.SetInput<float>(_embWeight!, image.EmbeddingWeight);
        if (_windowSpans is not null && _windowOrder is not null)
        {
            if (image.WindowSpans.Length != 2 * n || image.WindowOrder.Length != merged)
            {
                throw new ArgumentException("The image was not preprocessed for this encoder's windowed attention (window spans and order missing).", nameof(image));
            }

            _compiled.SetInput<int>(_windowSpans, image.WindowSpans);
            _compiled.SetInput<int>(_windowOrder, image.WindowOrder);
        }
        else if (_windowSpans is not null)
        {
            // Tiled towers: one attention window per tile (with a class token per view: over the trunk rows, which the trunk order places).
            if (image.WindowSpans.Length != 2 * image.TrunkRowCount)
            {
                throw new ArgumentException("The image was not preprocessed for this encoder's tiles (window spans missing).", nameof(image));
            }

            _compiled.SetInput<int>(_windowSpans, image.WindowSpans);
        }

        if ((_trunkOrder is not null) != (image.TrunkOrder.Length > 0) || image.PatchRows.Length != (_patchRows is null ? 0 : n))
        {
            throw new ArgumentException("The image was not preprocessed for this encoder's class rows (trunk order or patch rows missing).", nameof(image));
        }

        if (_trunkOrder is not null)
        {
            // Class rows in the trunk (tiled InternViT: one per view; Inkling 2: one).
            int trunk = image.TrunkRowCount;
            if (trunk > MaxPatches + MaxPatches / Parameters.MergeUnit)
            {
                throw new InvalidOperationException($"The image has {trunk} trunk rows but the encoder was compiled for at most {MaxPatches + MaxPatches / Parameters.MergeUnit}.");
            }

            _compiled.SetInput<int>(_trunkOrder, image.TrunkOrder);
            _compiled.SetInput<int>(_patchRows!, image.PatchRows);
            _run.Symbols[VisionParameters.TrunkSymbol] = trunk;
        }

        if (_vitSpans is not null)
        {
            // The ViT merger's 2×2 windows and, after it, the views over the merged rows.
            if (image.VitMergerSpans.Length != 2 * n || image.MergedWindowSpans.Length != n / 2)
            {
                throw new ArgumentException("The image was not preprocessed for this encoder's ViT merger (window spans missing).", nameof(image));
            }

            _compiled.SetInput<int>(_vitSpans, image.VitMergerSpans);
            _compiled.SetInput<int>(_mergedSpans!, image.MergedWindowSpans);
            _run.Symbols[VisionParameters.VitMergedSymbol] = n / 4;
        }

        if (_convNeighbors is not null)
        {
            // The convolution layers' k×k neighbours of every patch.
            int taps = Parameters.ConvKernelSize * Parameters.ConvKernelSize;
            if (image.ConvNeighbors.Length != taps * n)
            {
                throw new ArgumentException("The image was not preprocessed for this encoder's convolution layers (neighbour rows missing).", nameof(image));
            }

            _compiled.SetInput<int>(_convNeighbors, image.ConvNeighbors);
        }

        int rows = merged;
        if (_layout is not null)
        {
            if (image.Layout.Length == 0)
            {
                throw new ArgumentException("The image was not preprocessed for this encoder's output layout (row separators / boundary rows).", nameof(image));
            }

            _compiled.SetInput<int>(_layout, image.Layout);
            rows = image.Layout.Length;
            _run.Symbols[VisionParameters.OutputSymbol] = rows;
        }

        if (_resamplerQueries is not null)
        {
            // The perceiver resampler: one output row per learned query and view.
            if (image.ResamplerQueries.Length == 0 || image.ResamplerSpans.Length != 2 * image.ResamplerQueries.Length)
            {
                throw new ArgumentException("The image was not preprocessed for this encoder's resampler (query rows missing).", nameof(image));
            }

            _compiled.SetInput<int>(_resamplerQueries, image.ResamplerQueries);
            _compiled.SetInput<int>(_resamplerSpans!, image.ResamplerSpans);
            rows = image.ResamplerQueries.Length;
            _run.Symbols[VisionParameters.OutputSymbol] = rows;
        }

        _run.Symbols[VisionParameters.PatchSymbol] = n;
        _run.Symbols[VisionParameters.MergedSymbol] = merged;
        _compiled.Run(_run);
        return rows;
    }

    /// <summary>
    /// Two-stage towers: encodes the global view and each tile, then lays the rows out (see <see cref="SamParameters"/>): the tiles stitched
    /// into one grid with a newline after each row, the global grid with a newline after each row, the view separator; without newlines
    /// (<see cref="SamParameters.Newlines"/>) the tiles' rows one tile after the other, the global view's, the separator (if
    /// <see cref="SamParameters.Separator"/>).
    /// </summary>
    private void EncodeViews(PreprocessedImage image, Span<float> result)
    {
        var sam = Parameters.Sam!;
        int width = EmbeddingSize;
        int globalLen = 3 * sam.GlobalSize * sam.GlobalSize;
        int tileLen = 3 * sam.TileSize * sam.TileSize;
        int tiles = image.TileColumns * image.TileRows;
        if (image.Patches.Length != globalLen + tiles * tileLen || image.TokenCount != image.MergedWidth || image.MergedHeight != 1)
        {
            throw new ArgumentException("The image was not preprocessed for this encoder's views (global view and tiles).", nameof(image));
        }

        if (result.Length != image.TokenCount * width)
        {
            throw new ArgumentException("The destination does not hold the image's rows.", nameof(result));
        }

        int row = 0;
        var newline = new float[width];
        var separator = new float[width];
        if (tiles > 0)
        {
            var model = _tile ?? _compiled;
            int ft = sam.FeatureSide(sam.TileSize, Parameters.PatchSize);
            var views = new float[tiles][];
            for (int t = 0; t < tiles; t++)
            {
                views[t] = RunView(model, image.Patches.AsSpan(globalLen + t * tileLen, tileLen), ft * ft, newline, separator);
            }

            if (!sam.Newlines)
            {
                foreach (var v in views)
                {
                    v.CopyTo(result[(row * width)..]);
                    row += ft * ft;
                }
            }

            for (int tr = 0; tr < image.TileRows && sam.Newlines; tr++)
            {
                for (int y = 0; y < ft; y++)
                {
                    for (int tc = 0; tc < image.TileColumns; tc++)
                    {
                        views[tr * image.TileColumns + tc].AsSpan(y * ft * width, ft * width).CopyTo(result[(row * width)..]);
                        row += ft;
                    }

                    newline.CopyTo(result[(row++ * width)..]);
                }
            }
        }

        int f = sam.FeatureSide(sam.GlobalSize, Parameters.PatchSize);
        var globalRows = RunView(_compiled, image.Patches.AsSpan(0, globalLen), f * f, newline, separator);
        for (int y = 0; y < f; y++)
        {
            globalRows.AsSpan(y * f * width, f * width).CopyTo(result[(row * width)..]);
            row += f;
            if (sam.Newlines)
            {
                newline.CopyTo(result[(row++ * width)..]);
            }
        }

        if (sam.Separator)
        {
            separator.CopyTo(result[(row++ * width)..]);
        }

        // Rented memory: rows a layout leaves unwritten are zero, as in a fresh array.
        result[(row * width)..].Clear();

    }

    private float[] RunView(CompiledModel model, ReadOnlySpan<float> pixels, int rows, float[] newline, float[] separator)
    {
        var input = model.Graph.Inputs.First(v => v.Input!.Name == SamParameters.PixelsInput);
        model.SetInput<float>(input, pixels);
        model.Run(_run);
        var embeddings = new float[(long)rows * EmbeddingSize];
        model.GetOutput<float>(VisionParameters.EmbeddingsOutput, embeddings);
        if (Parameters.Sam!.Newlines)
        {
            model.GetOutput<float>(SamParameters.NewlineOutput, newline);
        }

        if (Parameters.Sam!.Separator)
        {
            model.GetOutput<float>(SamParameters.SeparatorOutput, separator);
        }

        return embeddings;
    }

    /// <summary>Releases the device memory of the encoder.</summary>
    public void Dispose()
    {
        _compiled.Dispose();
        _tile?.Dispose();
    }
}
