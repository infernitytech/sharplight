using System.Runtime.InteropServices;
using Sharplight.Vision;

namespace Sharplight.Studio.Services.Documents;

/// <summary>
/// Renders the pages of PDF files to RGB images with PDFium (BSD-3-Clause / Apache-2.0, the binaries of the bblanchon.PDFium packages,
/// Apache-2.0): Search indexes PDF pages as images for visual retrieval models (ColPali, ColQwen2) and shows them as thumbnails. PDFium is
/// not thread-safe, so every call into it holds one process-wide lock; a document stays open between pages, so a long encode does not
/// block other renders. When the native library is missing (<see cref="IsAvailable"/> false) callers index PDFs by their text.
/// </summary>
internal static partial class PdfPageRenderer
{
    private const string Library = "pdfium";
    private const int RenderAnnotations = 0x01;
    private static readonly Lock s_lock = new();
    private static readonly Lazy<bool> s_available = new(Initialize);

    /// <summary>The resolution pages are rendered at for the index, in dots per inch, unless <see cref="MaxPixels"/> is reached first.</summary>
    public const int Dpi = 150;

    /// <summary>The longest side of a page image rendered for the index (an A4 page at <see cref="Dpi"/> is 1240 × 1754; larger pages, such as
    /// posters or drawings, are scaled down to it).</summary>
    public const int MaxPixels = 2000;

    /// <summary>Whether PDFium could be loaded on this machine.</summary>
    public static bool IsAvailable => s_available.Value;

    /// <summary>Whether the path names a PDF file.</summary>
    /// <param name="path">The file.</param>
    public static bool IsPdf(string path) => string.Equals(Path.GetExtension(path), ".pdf", StringComparison.OrdinalIgnoreCase);

    /// <summary>Opens a PDF file.</summary>
    /// <param name="path">The file.</param>
    /// <exception cref="NotSupportedException">PDFium is not available (<see cref="IsAvailable"/>).</exception>
    /// <exception cref="IOException">The file cannot be read.</exception>
    /// <exception cref="InvalidDataException">The file is not a PDF PDFium reads, or it needs a password.</exception>
    public static PdfDocumentHandle Open(string path)
    {
        if (!IsAvailable)
        {
            throw new NotSupportedException("PDFium is not available on this machine.");
        }

        lock (s_lock)
        {
            nint document = FPDF_LoadDocument(path, null);
            if (document == 0)
            {
                throw Failure(FPDF_GetLastError());
            }

            return new PdfDocumentHandle(document, FPDF_GetPageCount(document));
        }
    }

    /// <summary>Renders one page of a PDF file as PNG for a thumbnail or a chat model; null when PDFium is missing or the page cannot be read.</summary>
    /// <param name="path">The file.</param>
    /// <param name="page">The page number (1-based).</param>
    /// <param name="maxPixels">The longest side of the image.</param>
    public static ImageInput? TryRender(string path, int page, int maxPixels = MaxPixels)
    {
        if (!IsAvailable || page < 1 || !File.Exists(path))
        {
            return null;
        }

        try
        {
            using var document = Open(path);
            return page <= document.PageCount ? document.Render(page - 1, Dpi, maxPixels) : null;
        }
        catch (Exception failure) when (failure is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private static bool Initialize()
    {
        if (!NativeLibrary.TryLoad(Library, typeof(PdfPageRenderer).Assembly, null, out _))
        {
            return false;
        }

        try
        {
            lock (s_lock)
            {
                FPDF_InitLibrary();
            }

            return true;
        }
        catch (Exception failure) when (failure is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            return false;
        }
    }

    private static Exception Failure(uint error) => error switch
    {
        2 => new IOException("The PDF file cannot be opened."),
        4 => new InvalidDataException("The PDF needs a password."),
        5 => new InvalidDataException("The PDF uses an unsupported security scheme."),
        6 => new InvalidDataException("The PDF page cannot be read."),
        _ => new InvalidDataException("The file is not a PDF PDFium can read."),
    };

    /// <summary>An open PDF document. Dispose to close it.</summary>
    internal sealed class PdfDocumentHandle : IDisposable
    {
        private nint _document;

        internal PdfDocumentHandle(nint document, int pageCount)
        {
            _document = document;
            PageCount = pageCount;
        }

        /// <summary>The number of pages.</summary>
        public int PageCount { get; }

        /// <summary>Renders a page on white (annotations included) as 8-bit RGB.</summary>
        /// <param name="index">The page (0-based).</param>
        /// <param name="dpi">The resolution.</param>
        /// <param name="maxPixels">The longest side of the image; the page is scaled down to it.</param>
        /// <exception cref="InvalidDataException">The page cannot be read.</exception>
        public ImageInput Render(int index, int dpi = Dpi, int maxPixels = MaxPixels)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(index);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, PageCount);
            lock (s_lock)
            {
                ObjectDisposedException.ThrowIf(_document == 0, this);
                nint page = FPDF_LoadPage(_document, index);
                if (page == 0)
                {
                    throw Failure(6);
                }

                nint bitmap = 0;
                try
                {
                    float width = FPDF_GetPageWidthF(page), height = FPDF_GetPageHeightF(page);
                    if (!(width > 0 && height > 0))
                    {
                        throw Failure(6);
                    }

                    double scale = Math.Min(dpi / 72.0, maxPixels / Math.Max(width, height));
                    int w = Math.Max(1, (int)Math.Round(width * scale)), h = Math.Max(1, (int)Math.Round(height * scale));
                    bitmap = FPDFBitmap_Create(w, h, 0);
                    if (bitmap == 0)
                    {
                        throw new InvalidDataException($"PDFium could not allocate a {w} × {h} page image.");
                    }

                    FPDFBitmap_FillRect(bitmap, 0, 0, w, h, 0xFFFFFFFF);
                    FPDF_RenderPageBitmap(bitmap, page, 0, 0, w, h, 0, RenderAnnotations);
                    return ToRgb(bitmap, w, h);
                }
                finally
                {
                    if (bitmap != 0)
                    {
                        FPDFBitmap_Destroy(bitmap);
                    }

                    FPDF_ClosePage(page);
                }
            }
        }

        /// <inheritdoc/>
        public void Dispose()
        {
            lock (s_lock)
            {
                if (_document != 0)
                {
                    FPDF_CloseDocument(_document);
                    _document = 0;
                }
            }
        }

        private static ImageInput ToRgb(nint bitmap, int width, int height)
        {
            // FPDFBitmap_Create without alpha makes BGRx rows of FPDFBitmap_GetStride bytes.
            nint buffer = FPDFBitmap_GetBuffer(bitmap);
            int stride = FPDFBitmap_GetStride(bitmap);
            var row = new byte[stride];
            var rgb = new byte[checked(width * height * 3)];
            for (int y = 0; y < height; y++)
            {
                Marshal.Copy(buffer + (y * stride), row, 0, stride);
                int o = y * width * 3;
                for (int x = 0; x < width; x++)
                {
                    rgb[o + (x * 3)] = row[(x * 4) + 2];
                    rgb[o + (x * 3) + 1] = row[(x * 4) + 1];
                    rgb[o + (x * 3) + 2] = row[x * 4];
                }
            }

            return new ImageInput(width, height, rgb);
        }
    }

    [LibraryImport(Library)]
    private static partial void FPDF_InitLibrary();

    [LibraryImport(Library, StringMarshalling = StringMarshalling.Utf8)]
    private static partial nint FPDF_LoadDocument(string path, string? password);

    [LibraryImport(Library)]
    private static partial void FPDF_CloseDocument(nint document);

    [LibraryImport(Library)]
    private static partial uint FPDF_GetLastError();

    [LibraryImport(Library)]
    private static partial int FPDF_GetPageCount(nint document);

    [LibraryImport(Library)]
    private static partial nint FPDF_LoadPage(nint document, int index);

    [LibraryImport(Library)]
    private static partial void FPDF_ClosePage(nint page);

    [LibraryImport(Library)]
    private static partial float FPDF_GetPageWidthF(nint page);

    [LibraryImport(Library)]
    private static partial float FPDF_GetPageHeightF(nint page);

    [LibraryImport(Library)]
    private static partial nint FPDFBitmap_Create(int width, int height, int alpha);

    [LibraryImport(Library)]
    private static partial int FPDFBitmap_FillRect(nint bitmap, int left, int top, int width, int height, uint color);

    [LibraryImport(Library)]
    private static partial void FPDF_RenderPageBitmap(nint bitmap, nint page, int startX, int startY, int sizeX, int sizeY, int rotate, int flags);

    [LibraryImport(Library)]
    private static partial nint FPDFBitmap_GetBuffer(nint bitmap);

    [LibraryImport(Library)]
    private static partial int FPDFBitmap_GetStride(nint bitmap);

    [LibraryImport(Library)]
    private static partial void FPDFBitmap_Destroy(nint bitmap);
}
