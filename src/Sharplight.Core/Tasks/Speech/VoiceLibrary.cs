using System.Collections.Concurrent;
using System.Text;
using System.Text.Json;
using Sharplight.Storage;

namespace Sharplight.Speech;

/// <summary>
/// The saved voices of an application: one folder per voice in the layout's <c>voices</c> data folder (<see cref="StorageLayout.GetDataDirectory(string)"/>),
/// holding <c>voice.json</c> (name, architecture, reference text, where each tensor lies) and <c>tensors.bin</c> (the raw arrays). A voice is
/// the conditioning of one model family (<see cref="VoiceProfile.Architecture"/>); the library lists the voices of every family. A library can be bounded
/// (<see cref="MaxVoices"/>, <see cref="MaxBytes"/>; a multi-tenant server's per-tenant libraries, #1206): <see cref="Save"/> then refuses a voice that does not fit.
/// </summary>
public sealed class VoiceLibrary
{
    /// <summary>The folder name of the voices inside the data directory.</summary>
    public const string DirectoryName = "voices";

    private const string ManifestFile = "voice.json";
    private const string TensorFile = "tensors.bin";

    // Saves into one folder are serialized across the library instances that open it (a server opens one per request), so two concurrent saves cannot both pass the bounds.
    private static readonly ConcurrentDictionary<string, object> s_gates = new(StringComparer.Ordinal);

    /// <summary>Opens the library of a storage layout (in its <c>voices</c> data folder).</summary>
    /// <param name="layout">Where the application keeps its files.</param>
    public VoiceLibrary(StorageLayout layout)
        : this(DirectoryOf(layout))
    {
    }

    /// <summary>Opens the library in a folder.</summary>
    /// <param name="directory">The folder.</param>
    public VoiceLibrary(string directory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        Root = directory;
    }

    private VoiceLibrary()
    {
        Root = string.Empty;
        MaxVoices = 0;
        MaxBytes = 0;
    }

    /// <summary>
    /// A library without a folder that holds no voice and refuses every save (<see cref="VoiceLibraryFullException"/>): built-in voices only, e.g. for
    /// a request with saved voices off (#1225, #1236). Its <see cref="Root"/> is empty and it touches no file.
    /// </summary>
    public static VoiceLibrary Empty { get; } = new();

    /// <summary>The folder that holds the voices (empty for <see cref="Empty"/>).</summary>
    public string Root { get; }

    private bool IsEmpty => Root.Length == 0;

    /// <summary>
    /// The most voices the library holds, or <see langword="null"/> for no bound: <see cref="Save"/> refuses a new voice (not the replacement of a saved one)
    /// beyond it with <see cref="VoiceLibraryFullException"/>.
    /// </summary>
    public int? MaxVoices { get; init; }

    /// <summary>
    /// The most bytes the saved voices take on disk together (<see cref="SizeInBytes()"/>), or <see langword="null"/> for no bound: <see cref="Save"/> refuses a voice
    /// that would exceed it with <see cref="VoiceLibraryFullException"/> (a replaced voice's bytes are freed first). Voices of voice-cloning codecs are large:
    /// MiniCPM-o 4.5's token2wav caches take about 33 MB per second of recording.
    /// </summary>
    public long? MaxBytes { get; init; }

    /// <summary>The bytes the saved voices take on disk (their tensors and descriptions).</summary>
    public long SizeInBytes()
    {
        if (!Directory.Exists(Root))
        {
            return 0;
        }

        long total = 0;
        foreach (string folder in Directory.EnumerateDirectories(Root))
        {
            total += FolderSize(folder);
        }

        return total;
    }

    /// <summary>The bytes a saved voice takes on disk, or 0 when none of that name is saved.</summary>
    /// <param name="name">The voice's name.</param>
    public long SizeOf(string name) => IsEmpty ? 0 : FolderSize(FolderOf(name));

    /// <summary>
    /// Checks that a voice of that name and size fits the bounds (<see cref="MaxVoices"/>, <see cref="MaxBytes"/>), e.g. before taking a voice from a recording,
    /// which costs a model pass; <see cref="Save"/> checks again with the voice's real size.
    /// </summary>
    /// <param name="name">The voice's name (a saved voice of that name is replaced, so it does not count).</param>
    /// <param name="bytes">The voice's size in bytes, 0 when not known yet.</param>
    /// <exception cref="VoiceLibraryFullException">The voice does not fit.</exception>
    public void EnsureRoomFor(string name, long bytes = 0)
    {
        if (MaxVoices is null && MaxBytes is null)
        {
            return;
        }

        bool replaces = Contains(name);
        if (MaxVoices is { } voices && !replaces && List().Count >= voices)
        {
            throw new VoiceLibraryFullException($"The voice library is full: it holds at most {voices} voices; delete one first.");
        }

        if (MaxBytes is { } limit)
        {
            long used = SizeInBytes() - (replaces ? SizeOf(name) : 0);
            if (used + bytes > limit || (bytes == 0 && used >= limit))
            {
                throw new VoiceLibraryFullException(
                    $"The voice library is full: its voices may take {Megabytes(limit)} MB, {Megabytes(used)} MB are used" + (bytes > 0 ? $" and the voice needs {Megabytes(bytes)} MB." : "."));
            }
        }
    }

    /// <summary>The names of the saved voices, in alphabetical order.</summary>
    /// <param name="architecture">Only the voices of this architecture family, or <see langword="null"/> for all.</param>
    public IReadOnlyList<string> List(string? architecture = null)
    {
        if (!Directory.Exists(Root))
        {
            return [];
        }

        var names = new List<string>();
        foreach (string folder in Directory.EnumerateDirectories(Root))
        {
            if (TryReadManifest(folder) is { } manifest && (architecture is null || manifest.Architecture == architecture))
            {
                names.Add(manifest.Name);
            }
        }

        names.Sort(StringComparer.OrdinalIgnoreCase);
        return names;
    }

    /// <summary>Whether a voice of that name is saved.</summary>
    /// <param name="name">The voice's name.</param>
    public bool Contains(string name) => !IsEmpty && File.Exists(Path.Combine(FolderOf(name), ManifestFile));

    /// <summary>Saves a voice (replacing one of the same name).</summary>
    /// <param name="voice">The voice.</param>
    /// <exception cref="VoiceLibraryFullException">The voice does not fit the library's bounds (<see cref="MaxVoices"/>, <see cref="MaxBytes"/>).</exception>
    public void Save(VoiceProfile voice) => SaveBounded(voice, replaces: null);

    private void SaveBounded(VoiceProfile voice, string? replaces)
    {
        ArgumentNullException.ThrowIfNull(voice);
        if (IsEmpty)
        {
            throw new VoiceLibraryFullException("This voice library holds no voices: saved voices are off.");
        }

        if (MaxVoices is null && MaxBytes is null)
        {
            Write(voice);
            return;
        }

        lock (s_gates.GetOrAdd(Path.GetFullPath(Root), _ => new object()))
        {
            if (replaces is null || Contains(voice.Name))
            {
                EnsureRoomFor(voice.Name, voice.Tensors.Values.Sum(tensor => (long)tensor.Data.Length));
            }
            else if (MaxBytes is { } limit)
            {
                // A rename: the voice takes the old one's place (count and bytes), so only a larger voice can exceed the bound.
                long used = SizeInBytes() - SizeOf(replaces);
                long bytes = voice.Tensors.Values.Sum(tensor => (long)tensor.Data.Length);
                if (used + bytes > limit)
                {
                    throw new VoiceLibraryFullException($"The voice library is full: its voices may take {Megabytes(limit)} MB.");
                }
            }

            Write(voice);
        }
    }

    private void Write(VoiceProfile voice)
    {
        string folder = FolderOf(voice.Name);
        Directory.CreateDirectory(folder);
        var manifest = new VoiceProfileManifest
        {
            Name = voice.Name,
            Architecture = voice.Architecture,
            ReferenceText = voice.ReferenceText,
            Created = voice.Created,
            SampleRate = voice.SampleRate,
        };
        string temporary = Path.Combine(folder, TensorFile + ".tmp");
        using (var stream = File.Create(temporary))
        {
            long offset = 0;
            foreach (var (name, tensor) in voice.Tensors.OrderBy(pair => pair.Key, StringComparer.Ordinal))
            {
                stream.Write(tensor.Data.Span);
                manifest.Tensors[name] = new VoiceTensorEntry { DataType = tensor.DataType, Shape = [.. tensor.Shape], Offset = offset, Length = tensor.Data.Length };
                offset += tensor.Data.Length;
            }
        }

        File.Move(temporary, Path.Combine(folder, TensorFile), overwrite: true);
        File.WriteAllText(Path.Combine(folder, ManifestFile), JsonSerializer.Serialize(manifest, SpeechJsonContext.Default.VoiceProfileManifest), Encoding.UTF8);
    }

    /// <summary>Reads a saved voice.</summary>
    /// <param name="name">The voice's name.</param>
    /// <exception cref="FileNotFoundException">No voice of that name is saved.</exception>
    public VoiceProfile Load(string name)
    {
        ThrowIfEmpty(name);
        string folder = FolderOf(name);
        var manifest = TryReadManifest(folder) ?? throw new FileNotFoundException($"No saved voice named '{name}'.", folder);
        using var stream = File.OpenRead(Path.Combine(folder, TensorFile));
        var tensors = new Dictionary<string, VoiceTensor>(StringComparer.Ordinal);
        foreach (var (key, entry) in manifest.Tensors)
        {
            var data = new byte[entry.Length];
            stream.Seek(entry.Offset, SeekOrigin.Begin);
            stream.ReadExactly(data);
            tensors[key] = new VoiceTensor(entry.DataType, entry.Shape, data);
        }

        return new VoiceProfile
        {
            Name = manifest.Name,
            Architecture = manifest.Architecture,
            ReferenceText = manifest.ReferenceText,
            Created = manifest.Created,
            SampleRate = manifest.SampleRate,
            Tensors = tensors,
        };
    }

    /// <summary>
    /// Opens a saved voice without reading its tensors: each is a source that reads its range of <c>tensors.bin</c> on demand, for clients that stream
    /// large conditioning from the file (MiniCPM-o 4.5's token2wav caches) instead of holding it in memory (<see cref="Load"/>).
    /// </summary>
    /// <param name="name">The voice's name.</param>
    /// <exception cref="FileNotFoundException">No voice of that name is saved.</exception>
    internal (string Name, string Architecture, DateTimeOffset Created, IReadOnlyDictionary<string, Models.IWeightSource> Tensors) Open(string name)
    {
        ThrowIfEmpty(name);
        string folder = FolderOf(name);
        var manifest = TryReadManifest(folder) ?? throw new FileNotFoundException($"No saved voice named '{name}'.", folder);
        string path = Path.Combine(folder, TensorFile);
        var tensors = new Dictionary<string, Models.IWeightSource>(StringComparer.Ordinal);
        foreach (var (key, entry) in manifest.Tensors)
        {
            tensors[key] = new Models.FileRangeWeightSource(path, entry.Offset, entry.Length);
        }

        return (manifest.Name, manifest.Architecture, manifest.Created, tensors);
    }

    /// <summary>The architecture family of a saved voice, or <see langword="null"/> when none of that name is saved.</summary>
    /// <param name="name">The voice's name.</param>
    public string? ArchitectureOf(string name) => IsEmpty ? null : TryReadManifest(FolderOf(name))?.Architecture;

    /// <summary>Deletes a saved voice; nothing happens when there is none.</summary>
    /// <param name="name">The voice's name.</param>
    /// <returns>Whether a voice was deleted.</returns>
    public bool Delete(string name)
    {
        if (IsEmpty)
        {
            return false;
        }

        string folder = FolderOf(name);
        if (!Directory.Exists(folder))
        {
            return false;
        }

        Directory.Delete(folder, recursive: true);
        return true;
    }

    /// <summary>Renames a saved voice.</summary>
    /// <param name="name">The current name.</param>
    /// <param name="newName">The new name.</param>
    /// <exception cref="IOException">A voice with the new name exists.</exception>
    public void Rename(string name, string newName)
    {
        if (Contains(newName) && !string.Equals(FolderOf(name), FolderOf(newName), StringComparison.Ordinal))
        {
            throw new IOException($"A voice named '{newName}' exists.");
        }

        var voice = Load(name).Renamed(newName);
        SaveBounded(voice, replaces: name);
        if (!string.Equals(FolderOf(name), FolderOf(newName), StringComparison.Ordinal))
        {
            Delete(name);
        }
    }

    private void ThrowIfEmpty(string name)
    {
        if (IsEmpty)
        {
            throw new FileNotFoundException($"No saved voice named '{name}'.");
        }
    }

    private static long FolderSize(string folder)
        => Directory.Exists(folder) ? new DirectoryInfo(folder).EnumerateFiles().Sum(file => file.Length) : 0;

    private static string Megabytes(long bytes) => (bytes / 1e6).ToString("0.#", System.Globalization.CultureInfo.InvariantCulture);

    private static string DirectoryOf(StorageLayout layout)
    {
        ArgumentNullException.ThrowIfNull(layout);
        return layout.GetDataDirectory(DirectoryName);
    }

    private string FolderOf(string name)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        var builder = new StringBuilder(name.Length);
        foreach (char c in name.Trim())
        {
            builder.Append(char.IsLetterOrDigit(c) || c is '-' or '_' ? c : '_');
        }

        return Path.Combine(Root, builder.ToString());
    }

    private static VoiceProfileManifest? TryReadManifest(string folder)
    {
        string path = Path.Combine(folder, ManifestFile);
        if (!File.Exists(path) || !File.Exists(Path.Combine(folder, TensorFile)))
        {
            return null;
        }

        try
        {
            return JsonSerializer.Deserialize(File.ReadAllText(path), SpeechJsonContext.Default.VoiceProfileManifest);
        }
        catch (JsonException)
        {
            return null;
        }
    }
}
