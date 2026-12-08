using System.Collections.ObjectModel;
using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Audio;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Platform;
using Sharplight.Video;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.Studio.ViewModels.Video;

/// <summary>
/// The reference media of a reference-to-video model on the Video page (MiniMax H3's reference checkpoint): pictures, videos and audio
/// clips in the order the request sends them, added from files (picker or drop), removed and reordered. The model's limits
/// (<see cref="VideoGenerationCapabilities.MaxReferences"/> and the per-kind ones) are enforced when files are added and explained in
/// <see cref="LimitsText"/>; every item shows the tag the prompt names it by.
/// </summary>
internal sealed partial class VideoReferenceListViewModel : ObservableObject
{
    /// <summary>The most seconds kept of an audio reference (the generator cuts sound to the generated duration, which is shorter).</summary>
    internal const int MaxAudioSeconds = 30;

    private const int ThumbnailHeight = 96;
    private const int WaveformWidth = 160;

    private static readonly string[] s_audioExtensions = [".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus"];
    private static readonly FileFilter s_audioFiles = new("Audio files", [.. s_audioExtensions.Select(extension => "*" + extension)]);

    private readonly IPlatformServices _platform;
    private readonly Action<string> _notice;
    private readonly VideoDecoderCatalog _decoders;
    private readonly IAudioFileDecoder _audio;
    private VideoGenerationCapabilities _limits = new();

    /// <param name="platform">The file picker.</param>
    /// <param name="notice">Receives what to tell the user when a file cannot be used (and an empty text when files were taken).</param>
    /// <param name="decoders">Reads reference videos (their first frame for the thumbnail).</param>
    /// <param name="audio">Reads reference audio files.</param>
    public VideoReferenceListViewModel(IPlatformServices platform, Action<string> notice, VideoDecoderCatalog decoders, IAudioFileDecoder audio)
    {
        _platform = platform;
        _notice = notice;
        _decoders = decoders;
        _audio = audio;
    }

    /// <summary>The references in request order.</summary>
    public ObservableCollection<VideoReferenceItemViewModel> Items { get; } = [];

    /// <summary>There is at least one reference.</summary>
    public bool HasItems => Items.Count > 0;

    /// <summary>Reference videos can be read (the bundled decoder is available).</summary>
    public bool CanReadVideos => _decoders.IsAvailable;

    /// <summary>What the model takes: the limits per kind and in total, and how the prompt names a reference.</summary>
    [ObservableProperty]
    public partial string LimitsText { get; private set; } = "";

    /// <summary>How many references there are of how many allowed, per kind.</summary>
    public string CountText => Items.Count == 0
        ? "No references yet."
        : $"{Items.Count} of {_limits.MaxReferences} · pictures {Count(VideoReferenceKind.Image)} / {_limits.MaxReferenceImages} · videos {Count(VideoReferenceKind.Video)} / {_limits.MaxReferenceVideos} · audio {Count(VideoReferenceKind.Audio)} / {_limits.MaxReferenceAudio}";

    /// <summary>Why the list as it is cannot be sent, or empty: sound alone is no reference, the model needs a picture or a video beside it.</summary>
    public string Problem => Items.Count > 0 && Items.All(item => item.Kind == VideoReferenceKind.Audio) ? "Add a picture or a video beside the reference audio." : "";

    /// <summary>Raised after the list changed (items added, removed or moved).</summary>
    public event EventHandler? Changed;

    /// <summary>Takes the limits of the chosen model; references beyond them are removed from the end.</summary>
    /// <param name="capabilities">What the model accepts.</param>
    public void SetLimits(VideoGenerationCapabilities capabilities)
    {
        _limits = capabilities;
        LimitsText = capabilities.MaxReferences == 0
            ? ""
            : $"Up to {capabilities.MaxReferenceImages} pictures, {capabilities.MaxReferenceVideos} videos and {capabilities.MaxReferenceAudio} audio clips, {capabilities.MaxReferences} in total. "
              + "Name them in the prompt by their tags, for example: the woman from <Picture 1> sings the tune of <Audio 1>. A video's sound track counts as its own <Audio n>.";
        bool removed = false;
        for (int i = Items.Count - 1; i >= 0; i--)
        {
            if (Items.Count > capabilities.MaxReferences || Count(Items[i].Kind) > LimitOf(Items[i].Kind))
            {
                Items.RemoveAt(i);
                removed = true;
            }
        }

        if (removed || Items.Count == 0)
        {
            Renumber();
        }
    }

    /// <summary>The kind a file is added as (by its extension), or null when it is none of picture, video and audio.</summary>
    /// <param name="path">A file.</param>
    internal VideoReferenceKind? KindOf(string path)
    {
        string extension = Path.GetExtension(path);
        return ImageFiles.IsImage(path) ? VideoReferenceKind.Image
            : s_audioExtensions.Contains(extension, StringComparer.OrdinalIgnoreCase) ? VideoReferenceKind.Audio
            : _decoders.FileExtensions.Contains(extension, StringComparer.OrdinalIgnoreCase) ? VideoReferenceKind.Video
            : null;
    }

    /// <summary>
    /// Adds files as references, in order, each as the kind of its extension. A file over a limit, of an unknown kind or unreadable is left
    /// out and named in the notice; the others are added.
    /// </summary>
    /// <param name="paths">Picture, video and audio files.</param>
    public async Task AddFilesAsync(IReadOnlyList<string> paths)
    {
        var problems = new List<string>();
        foreach (string path in paths)
        {
            string name = Path.GetFileName(path);
            if (KindOf(path) is not { } kind)
            {
                problems.Add($"{name} is not a picture, video or audio file Studio can read.");
                continue;
            }

            if (Items.Count >= _limits.MaxReferences)
            {
                problems.Add($"{name} was not added: the model takes at most {_limits.MaxReferences} references.");
                continue;
            }

            if (Count(kind) >= LimitOf(kind))
            {
                problems.Add($"{name} was not added: the model takes at most {LimitOf(kind)} {NounOf(kind)}.");
                continue;
            }

            try
            {
                Items.Add(await Task.Run(() => ReadAsync(kind, path)).ConfigureAwait(true));
                Renumber();
            }
            catch (Exception error) when (error is IOException or InvalidDataException or NotSupportedException or UnauthorizedAccessException or PlatformNotSupportedException)
            {
                problems.Add($"{name} cannot be read: {error.Message}");
            }
        }

        _notice(string.Join(" ", problems));
    }

    /// <summary>Opens the file picker for pictures, videos or audio clips (several at once).</summary>
    /// <param name="which"><c>picture</c>, <c>video</c> or <c>audio</c>.</param>
    [RelayCommand]
    private async Task AddAsync(string? which)
    {
        FileFilter filter = which switch
        {
            "video" => new FileFilter("Videos", [.. _decoders.FileExtensions.Select(extension => "*" + extension)]),
            "audio" => s_audioFiles,
            _ => ImageFiles.Filter,
        };
        var files = await _platform.PickFilesAsync($"Add reference {which ?? "picture"}s", [filter], allowMultiple: true);
        if (files.Count > 0)
        {
            await AddFilesAsync(files);
        }
    }

    /// <summary>Removes a reference.</summary>
    /// <param name="item">The reference.</param>
    [RelayCommand]
    private void Remove(VideoReferenceItemViewModel? item)
    {
        // The media are not disposed here: a queued or running generation may still read them.
        if (item is not null && Items.Remove(item))
        {
            Renumber();
        }
    }

    /// <summary>Moves a reference one place towards the start (the order is the order of the request and of the tags).</summary>
    /// <param name="item">The reference.</param>
    [RelayCommand]
    private void MoveUp(VideoReferenceItemViewModel? item) => Move(item, -1);

    /// <summary>Moves a reference one place towards the end.</summary>
    /// <param name="item">The reference.</param>
    [RelayCommand]
    private void MoveDown(VideoReferenceItemViewModel? item) => Move(item, 1);

    /// <summary>Removes every reference.</summary>
    [RelayCommand]
    public void Clear()
    {
        if (Items.Count == 0)
        {
            return;
        }

        Items.Clear();
        Renumber();
    }

    private void Move(VideoReferenceItemViewModel? item, int by)
    {
        int index = item is null ? -1 : Items.IndexOf(item);
        int target = index + by;
        if (index >= 0 && target >= 0 && target < Items.Count)
        {
            Items.Move(index, target);
            Renumber();
        }
    }

    private int Count(VideoReferenceKind kind) => Items.Count(item => item.Kind == kind);

    private int LimitOf(VideoReferenceKind kind) => kind switch
    {
        VideoReferenceKind.Image => _limits.MaxReferenceImages,
        VideoReferenceKind.Video => _limits.MaxReferenceVideos,
        _ => _limits.MaxReferenceAudio,
    };

    private static string NounOf(VideoReferenceKind kind) => kind switch
    {
        VideoReferenceKind.Image => "reference pictures",
        VideoReferenceKind.Video => "reference videos",
        _ => "reference audio clips",
    };

    /// <summary>Numbers the tags per kind in list order (a video with sound takes the next audio number too) and tells who listens.</summary>
    private void Renumber()
    {
        int pictures = 0;
        int videos = 0;
        int sounds = 0;
        for (int i = 0; i < Items.Count; i++)
        {
            var item = Items[i];
            item.Tag = item.Kind switch
            {
                VideoReferenceKind.Image => $"<Picture {++pictures}>",
                VideoReferenceKind.Video => item.HasSound ? $"<Video {++videos}> <Audio {++sounds}>" : $"<Video {++videos}>",
                _ => $"<Audio {++sounds}>",
            };
            item.IsFirst = i == 0;
            item.IsLast = i == Items.Count - 1;
        }

        OnPropertyChanged(nameof(HasItems));
        OnPropertyChanged(nameof(CountText));
        OnPropertyChanged(nameof(Problem));
        Changed?.Invoke(this, EventArgs.Empty);
    }

    private async Task<VideoReferenceItemViewModel> ReadAsync(VideoReferenceKind kind, string path)
    {
        if (!File.Exists(path))
        {
            throw new FileNotFoundException("the file does not exist.", path);
        }

        switch (kind)
        {
            case VideoReferenceKind.Image:
                RgbImage image = ImageFiles.Read(path);
                return new VideoReferenceItemViewModel(kind, path, $"{image.Width} × {image.Height}", Thumbnail(image), image: image);
            case VideoReferenceKind.Audio:
                AudioBuffer sound = ReadAudio(path);
                string channels = sound.Channels == 1 ? "mono" : sound.Channels == 2 ? "stereo" : $"{sound.Channels} channels";
                return new VideoReferenceItemViewModel(kind, path, $"{Seconds(sound.Duration)} · {channels}", Waveform(sound), audio: sound);
            default:
                if (!_decoders.TryFind(out IVideoDecoder? decoder))
                {
                    throw new PlatformNotSupportedException("the bundled FFmpeg libraries are missing from this installation.");
                }

                VideoInfo info = await decoder.ProbeAsync(path).ConfigureAwait(false);
                byte[] thumbnail;
                await using (var frames = decoder.ReadFramesAsync(path, new VideoDecodeOptions { MaxFrames = 1 }).GetAsyncEnumerator())
                {
                    if (!await frames.MoveNextAsync().ConfigureAwait(false))
                    {
                        throw new InvalidDataException("the video has no frames.");
                    }

                    using RgbImage first = frames.Current.DetachImage();
                    thumbnail = Thumbnail(first);
                }

                bool hasSound = info.AudioCodec is not null;
                return new VideoReferenceItemViewModel(kind, path, $"{info.Width} × {info.Height} · {Seconds(info.Duration)}{(hasSound ? " · with sound" : "")}", thumbnail,
                    hasSound: hasSound);
        }
    }

    /// <summary>The first <see cref="MaxAudioSeconds"/> of an audio file.</summary>
    private AudioBuffer ReadAudio(string path)
    {
        using IAudioReader reader = _audio.OpenReader(path);
        int channels = reader.Info.Channels;
        var samples = new float[(long)reader.Info.SampleRate * MaxAudioSeconds * channels];
        int frames = 0;
        while (frames * channels < samples.Length && reader.Read(samples.AsSpan(frames * channels)) is > 0 and var read)
        {
            frames += read;
        }

        if (frames == 0)
        {
            throw new InvalidDataException("the file has no sound.");
        }

        return new AudioBuffer(samples.AsMemory(0, frames * channels), reader.Info.SampleRate, channels);
    }

    private static string Seconds(TimeSpan duration) => duration.TotalSeconds.ToString("0.0", CultureInfo.InvariantCulture) + " s";

    /// <summary>The picture scaled to the thumbnail height, as a PNG.</summary>
    private static byte[] Thumbnail(RgbImage image)
    {
        if (image.Height <= ThumbnailHeight)
        {
            return ImageFiles.ToPng(image);
        }

        int width = Math.Max(1, (int)Math.Round(image.Width * (double)ThumbnailHeight / image.Height));
        using RgbImage small = FrameResampler.Resize(image, width, ThumbnailHeight);
        return ImageFiles.ToPng(small);
    }

    /// <summary>The sound's peaks per column on a dark ground, as a PNG.</summary>
    private static byte[] Waveform(AudioBuffer sound)
    {
        var rgb = new byte[WaveformWidth * ThumbnailHeight * 3];
        rgb.AsSpan().Fill(28);
        ReadOnlySpan<float> samples = sound.Samples.Span;
        int perColumn = Math.Max(1, samples.Length / WaveformWidth);
        for (int x = 0; x < WaveformWidth; x++)
        {
            int start = Math.Min(samples.Length, x * perColumn);
            float peak = 0;
            foreach (float sample in samples.Slice(start, Math.Min(perColumn, samples.Length - start)))
            {
                peak = Math.Max(peak, Math.Abs(sample));
            }

            int half = Math.Clamp((int)Math.Round(Math.Min(1f, peak) * (ThumbnailHeight / 2 - 2)), 1, ThumbnailHeight / 2 - 2);
            for (int y = ThumbnailHeight / 2 - half; y < ThumbnailHeight / 2 + half; y++)
            {
                int at = (y * WaveformWidth + x) * 3;
                rgb[at] = 150;
                rgb[at + 1] = 130;
                rgb[at + 2] = 240;
            }
        }

        return ImageFiles.ToPng(new RgbImage(WaveformWidth, ThumbnailHeight, rgb));
    }
}
