using Sharplight.Studio.Models;

namespace Sharplight.Studio.ViewModels.Chat;

/// <summary>An attachment in the composer or in a sent message.</summary>
internal sealed class AttachmentViewModel
{
    public AttachmentViewModel(AttachmentRecord record, int estimatedTokens = 0)
    {
        Record = record;
        EstimatedTokens = record.TokenCount > 0 ? record.TokenCount : estimatedTokens;
    }

    /// <summary>The attachment.</summary>
    public AttachmentRecord Record { get; }

    /// <summary>File name.</summary>
    public string Name => Record.Name;

    /// <summary>True for images.</summary>
    public bool IsImage => Record.Kind is AttachmentKind.Image or AttachmentKind.GeneratedImage;

    /// <summary>True for recordings (sent to the model's chat audio tower).</summary>
    public bool IsAudio => Record.Kind == AttachmentKind.Audio;

    /// <summary>True for videos (sampled into frames for the model's vision tower).</summary>
    public bool IsVideo => Record.Kind == AttachmentKind.Video;

    /// <summary>True for documents.</summary>
    public bool IsDocument => Record.Kind == AttachmentKind.Document;

    /// <summary>Image bytes for the thumbnail.</summary>
    public byte[]? ImageData => Record.Data;

    /// <summary>Tokens the document takes (counted when sent, estimated before).</summary>
    public int EstimatedTokens { get; }

    /// <summary>Second line of the chip.</summary>
    public string Detail
    {
        get
        {
            if (IsImage)
            {
                return ByteFormat.Format(Record.Data?.LongLength ?? 0);
            }

            if (IsVideo)
            {
                return ByteFormat.Format(Record.Data?.LongLength ?? 0);
            }

            if (IsAudio)
            {
                return Record.DurationSeconds is { } seconds ? FormatDuration(seconds) : ByteFormat.Format(Record.Data?.LongLength ?? 0);
            }

            var tokens = $"{ByteFormat.Count(EstimatedTokens)} tokens";
            return Record.Truncated ? tokens + " · truncated" : tokens;
        }
    }

    /// <summary>A recording's length as <c>m:ss</c> (<c>0:07</c>, <c>12:30</c>).</summary>
    internal static string FormatDuration(double seconds)
    {
        var time = TimeSpan.FromSeconds(Math.Max(0, Math.Round(seconds)));
        return time.TotalHours >= 1 ? time.ToString(@"h\:mm\:ss", System.Globalization.CultureInfo.InvariantCulture)
            : $"{(int)time.TotalMinutes}:{time.Seconds:00}";
    }
}
