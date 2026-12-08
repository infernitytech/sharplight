using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Sharplight.Runtime;
using Sharplight.Storage;

namespace Sharplight.Studio.Services.Documents;

/// <summary>
/// Converts word-processing documents and presentations (DOCX, PPTX, ODT, ODP, DOC, PPT, RTF) to PDF with a LibreOffice installed on the machine
/// (<c>soffice --headless --convert-to pdf</c>, #2171), so Search can index their laid-out pages as images for visual retrieval models
/// (ColPali, ColQwen2) like PDF pages: layout (slide composition, tables, charts, columns) carries meaning that the extracted text loses. The PDF
/// of a file is kept in a cache folder keyed by the file's path, size and modification time, so thumbnails and *Ask* render the pages again without
/// a second conversion. LibreOffice is not shipped with Studio (MPL; it is run as a separate program): <see cref="EnvironmentVariable"/> names it,
/// else the usual install places and the <c>PATH</c> are searched. Each Studio process uses one LibreOffice profile of its own (a folder
/// beside the PDFs with macros off and untrusted referer links blocked, deleted by a later process once its own has ended); conversions run one at a time, since one profile cannot be shared by two
/// LibreOffice processes. Spreadsheets are not converted: their pages are cut by the print layout, and their tables are indexed better as text.
/// </summary>
internal static class OfficePageConverter
{
    /// <summary>The switch (environment variable or Studio feature toggle) with the <c>soffice</c> program; <see cref="Disabled"/> turns conversion off.</summary>
    public const string EnvironmentVariable = "SHARPLIGHT_STUDIO_LIBREOFFICE";

    /// <summary>The value of <see cref="EnvironmentVariable"/> that turns conversion off.</summary>
    public const string Disabled = "none";

    /// <summary>The longest one conversion may take before LibreOffice is killed.</summary>
    public static readonly TimeSpan Timeout = TimeSpan.FromMinutes(3);

    /// <summary>The most bytes of converted PDFs kept in the cache; the least recently used are deleted beyond it.</summary>
    public const long MaxCacheBytes = 2L << 30;

    // Hidden slides stay in the PDF: slide n of the file is page n, as the text extractor numbers them.
    private const string PresentationFilter = """pdf:impress_pdf_Export:{"ExportHiddenSlides":{"type":"boolean","value":"true"}}""";

    private const string Settings =
        """
        <?xml version="1.0" encoding="UTF-8"?>
        <oor:items xmlns:oor="http://openoffice.org/2001/registry" xmlns:xs="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
        <item oor:path="/org.openoffice.Office.Common/Security/Scripting"><prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop></item>
        <item oor:path="/org.openoffice.Office.Common/Security/Scripting"><prop oor:name="DisableMacrosExecution" oor:op="fuse"><value>true</value></prop></item>
        <item oor:path="/org.openoffice.Office.Common/Security/Scripting"><prop oor:name="BlockUntrustedRefererLinks" oor:op="fuse"><value>true</value></prop></item>
        </oor:items>
        """;

    private const string ProfilePrefix = "libreoffice-profile-";

    private static readonly HashSet<string> s_presentations = new(StringComparer.OrdinalIgnoreCase) { ".pptx", ".ppt", ".odp" };
    private static readonly HashSet<string> s_documents = new(StringComparer.OrdinalIgnoreCase) { ".docx", ".doc", ".odt", ".rtf" };
    private static readonly SemaphoreSlim s_gate = new(1, 1);
    private static readonly Lazy<string?> s_program = new(() => Locate(FeatureToggles.Read(EnvironmentVariable)));
    private static string? s_profile;
    private static string? s_cacheDirectory;

    /// <summary>
    /// The folder the converted PDFs and the LibreOffice profiles are kept in: <c>studio/pages</c> in the cache folder of the storage layout, so
    /// it follows the storage mode and Settings > Storage measures and clears it with the other caches (tests point it elsewhere).
    /// </summary>
    internal static string CacheDirectory
    {
        get => s_cacheDirectory ??= Path.Combine(StorageLayout.Resolve(StorageEnvironment.Process).CacheDirectory, "studio", "pages");
        set => s_cacheDirectory = value;
    }

    /// <summary>The <c>soffice</c> program, or null when LibreOffice is not installed or turned off.</summary>
    public static string? Program => s_program.Value;

    /// <summary>Whether LibreOffice is installed (the program exists; it is not started until the first conversion).</summary>
    public static bool IsAvailable => Program is not null;

    /// <summary>The extensions this converter renders.</summary>
    public static IEnumerable<string> Extensions => s_documents.Concat(s_presentations);

    /// <summary>Whether the path names a document or presentation this converter renders (by extension; spreadsheets are not).</summary>
    /// <param name="path">The file.</param>
    public static bool IsConvertible(string path)
    {
        string extension = Path.GetExtension(path);
        return s_documents.Contains(extension) || s_presentations.Contains(extension);
    }

    /// <summary>Whether the path names a presentation (its pages are slides).</summary>
    /// <param name="path">The file.</param>
    public static bool IsPresentation(string path) => s_presentations.Contains(Path.GetExtension(path));

    /// <summary>Finds <c>soffice</c>.</summary>
    /// <param name="configured">The configured program, <see cref="Disabled"/>, or null to search.</param>
    /// <returns>The program, or null when there is none.</returns>
    public static string? Locate(string? configured)
    {
        if (!string.IsNullOrWhiteSpace(configured))
        {
            return string.Equals(configured, Disabled, StringComparison.OrdinalIgnoreCase) || !File.Exists(configured) ? null : configured;
        }

        string name = OperatingSystem.IsWindows() ? "soffice.exe" : "soffice";
        var candidates = (Environment.GetEnvironmentVariable("PATH") ?? "").Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Select(folder => Path.Combine(folder, name));
        if (OperatingSystem.IsWindows())
        {
            // LibreOffice's install folder (read only), by the variables Windows names its program folders with.
            candidates = candidates.Concat(new[] { "ProgramFiles", "ProgramW6432", "ProgramFiles(x86)" }
                .Select(Environment.GetEnvironmentVariable).Where(folder => !string.IsNullOrWhiteSpace(folder)).Distinct(StringComparer.OrdinalIgnoreCase)
                .Select(folder => Path.Combine(folder!, "LibreOffice", "program", name)));
        }
        else if (OperatingSystem.IsMacOS())
        {
            candidates = candidates.Append("/Applications/LibreOffice.app/Contents/MacOS/soffice");
        }
        else
        {
            candidates = candidates.Concat(["/usr/lib/libreoffice/program/soffice", "/usr/lib64/libreoffice/program/soffice", "/opt/libreoffice/program/soffice"]);
        }

        return candidates.FirstOrDefault(File.Exists);
    }

    /// <summary>The cached PDF of a file, converting it when the cache has none for the file's current size and modification time.</summary>
    /// <param name="path">The document or presentation.</param>
    /// <param name="cancellationToken">Stops the conversion (LibreOffice is killed).</param>
    /// <returns>The path of the PDF.</returns>
    /// <exception cref="NotSupportedException">LibreOffice is not available, or the file's type is not converted.</exception>
    /// <exception cref="InvalidDataException">LibreOffice cannot convert the file.</exception>
    /// <exception cref="IOException">The file cannot be read, or LibreOffice did not finish in time.</exception>
    public static async Task<string> ConvertAsync(string path, CancellationToken cancellationToken)
    {
        if (Program is not { } program)
        {
            throw new NotSupportedException("LibreOffice is not installed on this machine.");
        }

        if (!IsConvertible(path))
        {
            throw new NotSupportedException($"{Path.GetExtension(path)} files are not converted to pages.");
        }

        string cached = CachePath(path);
        await s_gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (File.Exists(cached))
            {
                Touch(cached);
                return cached;
            }

            // A version LibreOffice could not convert is not tried again (the indexer keeps its text, and would otherwise retry on every run).
            string failed = Path.ChangeExtension(cached, ".failed");
            if (File.Exists(failed))
            {
                throw new InvalidDataException("LibreOffice could not convert this version of the file: " + File.ReadAllText(failed));
            }

            Directory.CreateDirectory(CacheDirectory);
            string folder = Path.Combine(CacheDirectory, "convert-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(folder);
            try
            {
                // A copy with a plain name: LibreOffice names its output after the input, and the original stays untouched (no lock file beside it).
                string input = Path.Combine(folder, "document" + Path.GetExtension(path).ToLowerInvariant());
                File.Copy(path, input);
                string output = Path.Combine(folder, "out");
                try
                {
                    await RunAsync(program, input, output, IsPresentation(path), cancellationToken).ConfigureAwait(false);
                }
                catch (InvalidDataException failure)
                {
                    File.WriteAllText(failed, failure.Message);
                    throw;
                }

                string pdf = Path.Combine(output, "document.pdf");
                File.Move(pdf, cached, overwrite: true);
            }
            finally
            {
                TryDelete(folder);
            }

            Prune(cached);
            return cached;
        }
        finally
        {
            s_gate.Release();
        }
    }

    /// <summary>The cached PDF of a file, converting it when needed; null when LibreOffice is missing or the file cannot be converted.</summary>
    /// <param name="path">The document or presentation.</param>
    public static string? TryConvert(string path)
    {
        if (!IsAvailable || !IsConvertible(path) || !File.Exists(path))
        {
            return null;
        }

        try
        {
            return ConvertAsync(path, CancellationToken.None).GetAwaiter().GetResult();
        }
        catch (Exception failure) when (failure is IOException or InvalidDataException or NotSupportedException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>The cache file for a file's current version: a hash of its full path, size and modification time.</summary>
    /// <param name="path">The document.</param>
    internal static string CachePath(string path)
    {
        var info = new FileInfo(path);
        string key = string.Create(CultureInfo.InvariantCulture, $"{Path.GetFullPath(path)}\n{info.Length}\n{info.LastWriteTimeUtc.Ticks}");
        string hash = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(key)))[..32];
        return Path.Combine(CacheDirectory, hash + ".pdf");
    }

    private static async Task RunAsync(string program, string input, string output, bool presentation, CancellationToken cancellationToken)
    {
        var start = new ProcessStartInfo(program)
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = Path.GetDirectoryName(input)!,
        };
        foreach (string argument in (string[])["--headless", "--invisible", "--norestore", "--nolockcheck", "--nodefault", "--nologo",
            "-env:UserInstallation=" + new Uri(Profile() + Path.DirectorySeparatorChar).AbsoluteUri,
            "--convert-to", presentation ? PresentationFilter : "pdf", "--outdir", output, input])
        {
            start.ArgumentList.Add(argument);
        }

        Process process;
        try
        {
            process = Process.Start(start) ?? throw new IOException("LibreOffice did not start.");
        }
        catch (System.ComponentModel.Win32Exception failure)
        {
            throw new IOException($"LibreOffice '{program}' cannot be started: {failure.Message}", failure);
        }

        using (process)
        {
            process.StandardInput.Close();
            var stdout = process.StandardOutput.ReadToEndAsync(CancellationToken.None);
            var stderr = process.StandardError.ReadToEndAsync(CancellationToken.None);
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            timeout.CancelAfter(Timeout);
            try
            {
                await process.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                Kill(process);
                cancellationToken.ThrowIfCancellationRequested();
                throw new IOException($"LibreOffice did not convert the file within {Timeout.TotalMinutes:0} minutes.");
            }

            string log = ((await stderr.ConfigureAwait(false)) + " " + (await stdout.ConfigureAwait(false))).Trim();
            string pdf = Path.Combine(output, "document.pdf");
            if (process.ExitCode != 0 || !File.Exists(pdf) || new FileInfo(pdf).Length == 0)
            {
                throw new InvalidDataException(
                    $"LibreOffice cannot convert the file (exit code {process.ExitCode}){(log.Length == 0 ? null : ": " + (log.Length <= 300 ? log : log[^300..]))}.");
            }
        }
    }

    // The process's LibreOffice profile: created on the first conversion with the security settings, reused after that (a first start takes seconds).
    internal static string Profile()
    {
        string profile = Path.Combine(CacheDirectory, ProfilePrefix + Environment.ProcessId.ToString(CultureInfo.InvariantCulture));
        if (s_profile != profile || !Directory.Exists(profile))
        {
            DeleteAbandonedProfiles();
            Directory.CreateDirectory(Path.Combine(profile, "user"));
            File.WriteAllText(Path.Combine(profile, "user", "registrymodifications.xcu"), Settings);
            s_profile = profile;
        }

        return s_profile;
    }

    // Profiles of Studio processes that have ended (the folder's name ends with the process id): nothing deletes them at exit.
    private static void DeleteAbandonedProfiles()
    {
        try
        {
            foreach (string folder in Directory.EnumerateDirectories(CacheDirectory, ProfilePrefix + "*"))
            {
                if (int.TryParse(Path.GetFileName(folder).AsSpan(ProfilePrefix.Length), NumberStyles.None, CultureInfo.InvariantCulture, out int id)
                    && id != Environment.ProcessId && !IsRunning(id))
                {
                    TryDelete(folder);
                }
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            // Left for the next process.
        }
    }

    private static bool IsRunning(int processId)
    {
        try
        {
            using var process = Process.GetProcessById(processId);
            return !process.HasExited;
        }
        catch (ArgumentException)
        {
            return false;
        }
        catch (Exception failure) when (failure is InvalidOperationException or System.ComponentModel.Win32Exception)
        {
            // Not ours to look at: it runs.
            return true;
        }
    }

    private static void Touch(string file)
    {
        try
        {
            File.SetLastWriteTimeUtc(file, DateTime.UtcNow);
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            // Only the pruning order suffers.
        }
    }

    /// <summary>Deletes the least recently used PDFs while the cache holds more than <see cref="MaxCacheBytes"/>; never <paramref name="keep"/>.</summary>
    private static void Prune(string keep)
    {
        try
        {
            var folder = new DirectoryInfo(CacheDirectory);
            foreach (var marker in folder.GetFiles("*.failed").Where(file => file.LastWriteTimeUtc < DateTime.UtcNow.AddDays(-30)))
            {
                marker.Delete();
            }

            var files = folder.GetFiles("*.pdf").OrderBy(file => file.LastWriteTimeUtc).ToList();
            long total = files.Sum(file => file.Length);
            foreach (var file in files)
            {
                if (total <= MaxCacheBytes)
                {
                    break;
                }

                if (!string.Equals(file.FullName, Path.GetFullPath(keep), StringComparison.Ordinal))
                {
                    total -= file.Length;
                    file.Delete();
                }
            }
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            // A cache: the next conversion prunes again.
        }
    }

    private static void Kill(Process process)
    {
        try
        {
            process.Kill(entireProcessTree: true);
        }
        catch (Exception failure) when (failure is InvalidOperationException or System.ComponentModel.Win32Exception)
        {
            // Ended meanwhile.
        }
    }

    private static void TryDelete(string folder)
    {
        try
        {
            Directory.Delete(folder, recursive: true);
        }
        catch (Exception failure) when (failure is IOException or UnauthorizedAccessException)
        {
            // A temporary folder inside the cache.
        }
    }
}
