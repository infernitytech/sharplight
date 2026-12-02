using System.Threading.Channels;
using Sharplight.Audio;

namespace Sharplight.Studio.Services.Audio;

/// <summary>A running live capture: a background loop drains the input device every few milliseconds into a channel of buffers.</summary>
internal sealed class CaptureStream : IAudioStream
{
    private static readonly TimeSpan s_pollInterval = TimeSpan.FromMilliseconds(20);

    private readonly IAudioInput _input;
    private readonly Channel<AudioBuffer> _buffers = Channel.CreateUnbounded<AudioBuffer>(new UnboundedChannelOptions { SingleReader = true, SingleWriter = true });
    private readonly CancellationTokenSource _stop = new();
    private readonly Task _loop;
    private long _frames;
    private int _stopped;

    /// <param name="input">The started input device; the stream owns it.</param>
    public CaptureStream(IAudioInput input)
    {
        _input = input;
        _loop = Task.Run(DrainAsync);
    }

    /// <inheritdoc/>
    public IAsyncEnumerable<AudioBuffer> Buffers => _buffers.Reader.ReadAllAsync();

    /// <inheritdoc/>
    public double CapturedSeconds => Interlocked.Read(ref _frames) / (double)_input.SampleRate;

    /// <inheritdoc/>
    public void Stop()
    {
        if (Interlocked.Exchange(ref _stopped, 1) == 0)
        {
            _stop.Cancel();
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        Stop();
        _loop.GetAwaiter().GetResult();
        _stop.Dispose();
    }

    private async Task DrainAsync()
    {
        try
        {
            using var timer = new PeriodicTimer(s_pollInterval);
            try
            {
                while (await timer.WaitForNextTickAsync(_stop.Token).ConfigureAwait(false))
                {
                    Drain();
                }
            }
            catch (OperationCanceledException)
            {
                // Stopped.
            }

            _input.Stop();
            Drain();
            _buffers.Writer.TryComplete();
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or NotSupportedException)
        {
            _buffers.Writer.TryComplete(error);
        }
        finally
        {
            _input.Dispose();
        }
    }

    private void Drain()
    {
        var chunk = new float[4096 * _input.Channels];
        int frames;
        while ((frames = _input.Read(chunk)) > 0)
        {
            Interlocked.Add(ref _frames, frames);
            _buffers.Writer.TryWrite(new AudioBuffer(chunk.AsSpan(0, frames * _input.Channels).ToArray(), _input.SampleRate, _input.Channels));
        }
    }
}
