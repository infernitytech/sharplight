using System.Text;

namespace Sharplight.Studio.Services.Documents;

/// <summary>
/// <c>sharplight-studio --pdf-check</c> (#720): checks that the PDFium library of the published app sits next to the executable and loads,
/// by rendering page 1 of a small generated PDF (a black rectangle on a 200 × 100 point page) with <see cref="PdfPageRenderer"/>. Prints one
/// line and returns 0 when it rendered as expected, 1 otherwise. Studio itself never needs it to pass: without PDFium, Search indexes PDFs by
/// their text. CI runs it on every runtime's publish output and packages (packaging/smoke/studio-pdfium-check.sh).
/// </summary>
internal static class PdfCheckCommand
{
    /// <summary>The PDFium library's file name on this OS.</summary>
    public static string LibraryFileName =>
        OperatingSystem.IsWindows() ? "pdfium.dll" : OperatingSystem.IsMacOS() ? "libpdfium.dylib" : "libpdfium.so";

    /// <summary>Runs the check.</summary>
    /// <param name="output">Where the result line goes.</param>
    public static int Run(TextWriter output)
    {
        string library = Path.Combine(AppContext.BaseDirectory, LibraryFileName);
        if (!File.Exists(library))
        {
            output.WriteLine($"pdfium: FAILED, {LibraryFileName} is not next to the executable ({AppContext.BaseDirectory})");
            return 1;
        }

        if (!PdfPageRenderer.IsAvailable)
        {
            output.WriteLine($"pdfium: FAILED, {library} does not load");
            return 1;
        }

        try
        {
            string? problem = RenderProblem(out int width, out int height);
            if (problem is not null)
            {
                output.WriteLine($"pdfium: FAILED, {problem} ({library})");
                return 1;
            }

            output.WriteLine($"pdfium: ok, rendered page 1 at {width} × {height} with {library}");
            return 0;
        }
        catch (Exception error)
        {
            output.WriteLine($"pdfium: FAILED, {error.GetType().Name}: {error.Message} ({library})");
            return 1;
        }
    }

    /// <summary>Renders page 1 of <see cref="RectanglePdf"/> and checks it.</summary>
    /// <param name="width">The rendered width.</param>
    /// <param name="height">The rendered height.</param>
    /// <returns>Null when the page rendered as expected, else what is wrong.</returns>
    internal static string? RenderProblem(out int width, out int height)
    {
        string folder = Path.Combine(Path.GetTempPath(), $"sharplight-pdf-check-{Environment.ProcessId}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(folder);
        try
        {
            string pdf = Path.Combine(folder, "check.pdf");
            File.WriteAllBytes(pdf, RectanglePdf());
            using var document = PdfPageRenderer.Open(pdf);
            var page = document.Render(0);
            (width, height) = (page.Width, page.Height);

            // 200 × 100 points at 150 dpi; the rectangle covers x 20-100, y 20-80 points (PDF y runs upwards).
            return (page.Width, page.Height) != (417, 208) ? $"page image is {page.Width} × {page.Height}, expected 417 × 208"
                : Pixel(page, 10, 10) != 255 ? "the page corner is not white"
                : Pixel(page, 125, 104) != 0 ? "the rectangle is not black"
                : Pixel(page, 312, 104) != 255 ? "the right half is not white"
                : null;
        }
        finally
        {
            try
            {
                Directory.Delete(folder, true);
            }
            catch (IOException)
            {
            }
            catch (UnauthorizedAccessException)
            {
            }
        }
    }

    private static int Pixel(Sharplight.Vision.ImageInput page, int x, int y)
    {
        var rgb = page.Rgb.Span;
        int o = ((y * page.Width) + x) * 3;
        return rgb[o] == rgb[o + 1] && rgb[o] == rgb[o + 2] ? rgb[o] : -1;
    }

    /// <summary>A one-page PDF (200 × 100 points) with a black rectangle at x 20-100, y 20-80 points, with a correct cross-reference table.</summary>
    internal static byte[] RectanglePdf()
    {
        const string content = "0 0 0 rg 20 20 80 60 re f\n";
        string[] objects =
        [
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R /Resources << >> >>",
            $"<< /Length {content.Length} >>\nstream\n{content}endstream",
        ];
        var pdf = new StringBuilder("%PDF-1.4\n");
        var offsets = new List<int>();
        for (int i = 0; i < objects.Length; i++)
        {
            offsets.Add(pdf.Length);
            pdf.Append($"{i + 1} 0 obj\n{objects[i]}\nendobj\n");
        }

        int xref = pdf.Length;
        pdf.Append($"xref\n0 {objects.Length + 1}\n0000000000 65535 f \n");
        foreach (int offset in offsets)
        {
            pdf.Append($"{offset:D10} 00000 n \n");
        }

        pdf.Append($"trailer\n<< /Size {objects.Length + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n");
        return Encoding.ASCII.GetBytes(pdf.ToString());
    }
}
