using Avalonia;
using Avalonia.Headless;
using Avalonia.Input;
using Avalonia.Logging;
using Avalonia.Media.Imaging;
using Avalonia.VisualTree;
using Sharplight.Audio;
using Sharplight.Studio.Controls;
using Sharplight.Studio.Models;
using Sharplight.Studio.Platform;
using Sharplight.Studio.Services.Audio;
using Sharplight.Studio.ViewModels.Audio;
using Sharplight.Studio.Views;

namespace Sharplight.Studio.Tests;

/// <summary>
/// Studio's shared audio player (#506): the engine player follows the transport (seek, pause) and the shared volume, the hub keeps one
/// player at a time and saves the volume, the view model plays / pauses / seeks / stops, and the view renders and seeks on a click.
/// </summary>
public sealed class AudioPlayerTests
{
    private static readonly string? s_screenshots = Environment.GetEnvironmentVariable("SHARPLIGHT_STUDIO_SCREENSHOTS");

    private static AudioBuffer Ramp(int frames, int sampleRate = 16000) => new(Enumerable.Range(0, frames).Select(i => (i % 100) / 100f).ToArray(), sampleRate, 1);

    private static async Task WaitFor(Func<bool> condition)
    {
        for (int i = 0; i < 300 && !condition(); i++)
        {
            await Task.Delay(10, TestContext.Current.CancellationToken);
        }

        Assert.True(condition());
    }

    [Fact]
    public async Task EnginePlayer_ScalesBySharedVolume_AndMutes()
    {
        using var services = new TestServices();
        var hub = new AudioPlaybackHub { Volume = 0.5 };
        var player = new EngineAudioPlayer(services.AudioDevices, services.Settings, hub);
        var audio = Ramp(4000);

        await player.PlayAsync(audio, new AudioTransport(), TestContext.Current.CancellationToken);
        float[] written = [.. services.AudioDevices.Output!.Written];
        Assert.Equal(4000, written.Length);
        Assert.Equal(0.125f, hub.Gain, 6);
        for (int i = 0; i < written.Length; i++)
        {
            Assert.Equal(audio.Samples.Span[i] * 0.125f, written[i], 6);
        }

        hub.ToggleMuteCommand.Execute(null);
        Assert.Equal("IconSpeakerMuted", hub.VolumeIcon);
        await player.PlayAsync(audio, new AudioTransport(), TestContext.Current.CancellationToken);
        Assert.All(services.AudioDevices.Output!.Written, sample => Assert.Equal(0f, sample));

        // Moving the slider unmutes.
        hub.Volume = 1;
        Assert.False(hub.IsMuted);
        Assert.Equal(1f, hub.Gain);
    }

    [Fact]
    public async Task EnginePlayer_StartsAtTheTransportsPosition_AndReportsTheEnd()
    {
        using var services = new TestServices();
        var player = new EngineAudioPlayer(services.AudioDevices, services.Settings, new AudioPlaybackHub());
        var audio = Ramp(16000);
        var transport = new AudioTransport(TimeSpan.FromSeconds(0.25));

        await player.PlayAsync(audio, transport, TestContext.Current.CancellationToken);

        var written = services.AudioDevices.Output!.Written;
        Assert.Equal(12000, written.Count);
        Assert.Equal(audio.Samples.Span[4000], written[0]);
        Assert.Equal(1.0, transport.Position.TotalSeconds, 6);
    }

    [Fact]
    public async Task EnginePlayer_HoldsWhilePaused_AndContinuesAfterwards()
    {
        using var services = new TestServices();
        var player = new EngineAudioPlayer(services.AudioDevices, services.Settings, new AudioPlaybackHub());
        var transport = new AudioTransport { IsPaused = true };

        Task playing = player.PlayAsync(Ramp(1600), transport, TestContext.Current.CancellationToken);
        await WaitFor(() => services.AudioDevices.Output is not null);
        await Task.Delay(80, TestContext.Current.CancellationToken);
        Assert.False(playing.IsCompleted);
        Assert.Empty(services.AudioDevices.Output!.Written);
        Assert.False(services.AudioDevices.Output.Started);

        transport.IsPaused = false;
        await playing.WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken);
        Assert.Equal(1600, services.AudioDevices.Output.Written.Count);
    }

    [Fact]
    public async Task EnginePlayer_StreamsAtTheSharedVolume()
    {
        using var services = new TestServices();
        var hub = new AudioPlaybackHub { Volume = 0.5 };
        var player = new EngineAudioPlayer(services.AudioDevices, services.Settings, hub);

        await player.PlayStreamAsync(Chunks(), TestContext.Current.CancellationToken);

        Assert.Equal(3000, services.AudioDevices.Output!.Written.Count);
        Assert.All(services.AudioDevices.Output.Written, sample => Assert.Equal(0.125f, sample, 6));

        static async IAsyncEnumerable<AudioBuffer> Chunks()
        {
            for (int i = 0; i < 3; i++)
            {
                await Task.Yield();
                yield return new AudioBuffer(Enumerable.Repeat(1f, 1000).ToArray(), 16000, 1);
            }
        }
    }

    [Fact]
    public void Hub_SavesTheVolume_AndHandsTheOutputToOnePlayer()
    {
        using var services = new TestServices(new AppSettings { PlaybackVolume = 0.4 });
        var hub = new AudioPlaybackHub(services.Settings);
        Assert.Equal(0.4, hub.Volume);

        hub.Volume = 0.7;
        hub.IsMuted = true;
        Assert.Equal(0.7, services.Settings.Current.PlaybackVolume);
        Assert.True(services.Settings.Current.PlaybackMuted);
        Assert.Equal(0f, hub.Gain);

        hub.Volume = 3;
        Assert.Equal(1, hub.Volume);

        var first = new object();
        var second = new object();
        int firstReleased = 0;
        hub.Claim(first, () => firstReleased++);
        hub.Claim(first, () => firstReleased++);
        Assert.Equal(0, firstReleased);
        hub.Claim(second, () => { });
        Assert.Equal(1, firstReleased);
        hub.Release(first);
        hub.Claim(first, () => { });
        Assert.Equal(1, firstReleased);
    }

    [Fact]
    public async Task Player_LoadsPlaysPausesSeeksAndStops()
    {
        using var services = new TestServices();
        string path = Path.Combine(services.Directory, "clip.wav");
        TestWav.Write(path, Ramp(32000));
        using var player = new AudioPlayerViewModel(services.Services);
        Assert.False(player.TogglePlayCommand.CanExecute(null));

        Assert.True(await player.LoadAsync(path));
        Assert.True(player.HasAudio);
        Assert.Equal(2.0, player.Duration, 6);
        Assert.Equal("0:00", player.PositionText);
        Assert.Equal("0:02", player.DurationText);
        Assert.NotNull(player.Peaks);
        Assert.Equal(1f, player.Peaks!.Max());

        // Seeking before playing starts there.
        player.Position = 0.5;
        services.Audio.PlayGate = new TaskCompletionSource();
        Task playing = player.TogglePlayCommand.ExecuteAsync(null);
        await WaitFor(() => services.Audio.LastTransport is not null);
        var transport = services.Audio.LastTransport!;
        Assert.Equal(0.5, transport.Position.TotalSeconds, 6);
        Assert.True(player.IsPlaying);
        Assert.Equal("IconPause", player.PlayIcon);

        // Pause, seek while paused, resume.
        await player.TogglePlayCommand.ExecuteAsync(null);
        Assert.True(transport.IsPaused);
        Assert.True(player.IsPaused);
        Assert.False(player.IsPlaying);
        player.SkipForwardCommand.Execute(null);
        Assert.Equal(2.0, player.Position, 6);
        Assert.True(transport.TakeSeek(out var seek));
        Assert.Equal(2.0, seek.TotalSeconds, 6);
        player.Position = 1.25;
        player.SkipBackwardCommand.Execute(null);
        Assert.Equal(0, player.Position);
        await player.TogglePlayCommand.ExecuteAsync(null);
        Assert.False(transport.IsPaused);
        Assert.True(player.IsPlaying);

        player.IsLooping = true;
        Assert.True(transport.Loop);

        // The end: the player stops at the end, and playing again starts over.
        services.Audio.PlayGate.SetResult();
        await playing;
        Assert.False(player.IsPlaying);
        Assert.False(player.IsPaused);
        Assert.Equal(2.0, player.Position, 6);
        services.Audio.PlayGate = null;
        await player.TogglePlayCommand.ExecuteAsync(null);
        Assert.Equal(2, services.Audio.Played.Count);

        player.Stop();
        Assert.Equal(0, player.Position);
    }

    [Fact]
    public async Task Player_StartingAnotherPausesTheFirst()
    {
        using var services = new TestServices();
        using var first = new AudioPlayerViewModel(services.Services);
        using var second = new AudioPlayerViewModel(services.Services);
        first.Load(Ramp(16000));
        second.Load(Ramp(16000));
        services.Audio.PlayGate = new TaskCompletionSource();

        Task one = first.TogglePlayCommand.ExecuteAsync(null);
        await WaitFor(() => first.IsPlaying);
        Task two = second.TogglePlayCommand.ExecuteAsync(null);
        await WaitFor(() => second.IsPlaying);

        Assert.True(first.IsPaused);
        Assert.False(first.IsPlaying);

        first.Stop();
        second.Stop();
        await Task.WhenAll(one, two).WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken);
        Assert.False(second.IsPlaying);
    }

    [Fact]
    public async Task Player_WithoutAnOutput_OpensTheFileInTheSystemPlayer()
    {
        using var services = new TestServices();
        services.Audio.IsAvailable = false;
        string path = Path.Combine(services.Directory, "clip.wav");
        TestWav.Write(path, Ramp(1600));
        using var player = new AudioPlayerViewModel(services.Services);
        Assert.True(await player.LoadAsync(path));

        await player.TogglePlayCommand.ExecuteAsync(null);

        Assert.Contains("No audio device", player.Message, StringComparison.Ordinal);
        Assert.True(player.HasMessage);
        Assert.Equal([path], services.Platform.Opened);
        Assert.Empty(services.Audio.Played);
    }

    [Fact]
    public async Task Player_ReportsAFileItCannotRead()
    {
        using var services = new TestServices();
        string path = Path.Combine(services.Directory, "broken.wav");
        await File.WriteAllTextAsync(path, "not audio", TestContext.Current.CancellationToken);
        using var player = new AudioPlayerViewModel(services.Services);

        Assert.False(await player.LoadAsync(path));
        Assert.False(player.HasAudio);
        Assert.Contains("could not be read", player.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Peaks_AreScaledToTheLoudest_AndFollowTheAudio()
    {
        var audio = new AudioBuffer(new[] { 0.1f, -0.2f, 0.05f, 0.4f }, 4, 1);
        Assert.Equal([0.5f, 1f], WaveformPeaks.Of(audio, 2));
        Assert.Equal(4, WaveformPeaks.Of(audio, 100).Length);
        Assert.Empty(WaveformPeaks.Of(new AudioBuffer(Array.Empty<float>(), 4, 1), 10));
        Assert.Equal("1:02:05", AudioFormat.Clock(TimeSpan.FromSeconds(3725)));
        Assert.Equal("12:40", AudioFormat.Clock(TimeSpan.FromSeconds(760)));
    }

    [Fact]
    public Task View_RendersAndSeeksOnAClick() => HeadlessApp.RunAsync(async () =>
    {
        var sink = new BindingErrorSink();
        Logger.Sink = sink;
        using var services = new TestServices(dispatcher: new AvaloniaDispatcher());
        new ThemeService(Application.Current!).Apply(AppTheme.Dark, "Violet");
        var player = new AudioPlayerViewModel(services.Services);
        player.Load(new AudioBuffer(Enumerable.Range(0, 48000).Select(i => MathF.Sin(i * 0.05f) * (i % 16000) / 16000f).ToArray(), 16000, 1));
        var window = new Avalonia.Controls.Window { Width = 720, Height = 120, Content = new AudioPlayerView { DataContext = player, Margin = new Thickness(12) } };
        window.Show();
        try
        {
            await HeadlessApp.RenderAsync(window);
            var timeline = window.GetVisualDescendants().OfType<WaveformTimeline>().Single();
            Assert.True(timeline.Bounds.Width > 100, $"{timeline.Bounds}");
            Assert.All(window.GetVisualDescendants().OfType<Avalonia.Controls.Shapes.Path>(), path => Assert.NotNull(path.Data));

            var middle = timeline.TranslatePoint(new Point(timeline.Bounds.Width / 2, timeline.Bounds.Height / 2), window)!.Value;
            window.MouseDown(middle, MouseButton.Left);
            window.MouseUp(middle, MouseButton.Left);
            await HeadlessApp.RenderAsync(window);
            Assert.Equal(1.5, player.Position, 1);
            Assert.Equal("0:01", player.PositionText);
            Assert.True(sink.Messages.Count == 0, string.Join("\n", sink.Messages.Distinct()));

            using var captured = window.CaptureRenderedFrame();
            Assert.NotNull(captured);
            if (s_screenshots is not null)
            {
                Directory.CreateDirectory(s_screenshots);
                captured.Save(Path.Combine(s_screenshots, "studio-audio-player.png"), new PngBitmapEncoderOptions());
            }
        }
        finally
        {
            window.Close();
            player.Dispose();
        }
    });
}
