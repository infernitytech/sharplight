"""Demucs reference stems from the demucs package's apply_model (split=True, overlap=0.25, shifts=0). Writes into ~/models/audio-models/refs.

  reference_demucs.py                  htdemucs (KeighBee/demucs: config.json + model.safetensors, a third-party conversion) on jfk.wav as 44.1 kHz stereo:
                                       demucs_in.f32 / demucs_out.f32
  reference_demucs.py htdemucs_ft ...  folders in the demucs package's Hub layout (adefossez/HTDemucs-ft, HTDemucs-6s, HTDemucs: <name>.yaml + one
                                       <signature>.safetensors per model, loaded with demucs.hf.load_safetensors_model into a BagOfModels as get_model does)
                                       on a synthetic 10 s music mix (demucs_mix_in.f32, written when missing): demucs_<name>_out.f32

The original .th checkpoints hold pickled classes and are never loaded. Tensors are channel-major: [channels, samples] in, [stems, channels, samples] out."""
import os, sys, json, math
ROOT = os.path.expanduser("~/models/audio-models")
AUDIO = os.path.expanduser("~/models/audio")
REFS = ROOT + "/refs"
os.makedirs(REFS, exist_ok=True)
import numpy as np, soundfile as sf, torch, yaml
from scipy.signal import resample_poly
from demucs.apply import apply_model, BagOfModels
torch.set_num_threads(8)
SR = 44100


def jfk(seconds=10):
    a, sr = sf.read(AUDIO + '/jfk.wav', dtype='float32')
    if a.ndim == 1:
        a = np.stack([a, a], 1)
    g = math.gcd(SR, sr)
    return resample_poly(a, SR // g, sr // g, axis=0).astype('float32')[: SR * seconds]


def synthetic_mix(seconds=10):
    """Voice (jfk.wav) over drums, bass, plucked guitar and piano-like tones, panned apart; deterministic."""
    rng = np.random.default_rng(863)
    n = SR * seconds
    t = np.arange(n) / SR
    out = np.zeros((n, 2), np.float32)

    def add(signal, pan):
        out[:, 0] += signal * math.cos(pan * math.pi / 2)
        out[:, 1] += signal * math.sin(pan * math.pi / 2)

    beat = 0.5
    drums = np.zeros(n)
    for k in range(int(seconds / beat)):
        s = int(k * beat * SR)
        m = min(n - s, int(0.4 * SR))
        tt = np.arange(m) / SR
        drums[s:s + m] += np.sin(2 * np.pi * (50 + 120 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 8) * 0.8  # kick
        h = int((k * beat + beat / 2) * SR)
        if h < n:
            mh = min(n - h, int(0.08 * SR))
            drums[h:h + mh] += rng.standard_normal(mh) * np.exp(-np.arange(mh) / SR * 60) * 0.25  # hi-hat
        if k % 2 == 1:
            ms = min(n - s, int(0.2 * SR))
            drums[s:s + ms] += rng.standard_normal(ms) * np.exp(-np.arange(ms) / SR * 20) * 0.4  # snare
    add(drums, 0.5)

    notes = [55.0, 55.0, 73.42, 82.41, 65.41, 65.41, 49.0, 61.74]
    bass = np.zeros(n)
    for k in range(int(seconds / 1.0) * 2):
        s = int(k * 0.5 * SR)
        m = min(n - s, int(0.5 * SR))
        tt = np.arange(m) / SR
        f = notes[k % len(notes)]
        bass[s:s + m] += (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * np.minimum(1, tt * 50) * np.exp(-tt * 2) * 0.5
    add(bass, 0.5)

    def pluck(f, m):
        period = int(SR / f)
        buf = rng.uniform(-1, 1, period)
        y = np.zeros(m)
        for i in range(m):
            y[i] = buf[i % period]
            buf[i % period] = 0.996 * 0.5 * (buf[i % period] + buf[(i + 1) % period])
        return y

    guitar = np.zeros(n)
    chord = [196.0, 246.94, 293.66, 392.0]
    for k in range(int(seconds / 2)):
        for j, f in enumerate(chord if k % 2 == 0 else [174.61, 220.0, 261.63, 349.23]):
            s = int((k * 2 + j * 0.03) * SR)
            m = min(n - s, int(1.9 * SR))
            guitar[s:s + m] += pluck(f, m) * 0.25
    add(guitar, 0.2)

    voice = jfk(seconds)[:, 0]
    add(np.pad(voice, (0, n - len(voice))) * 1.5, 0.45)
    out = out / np.abs(out).max() * 0.8

    # Piano-like chords (slightly inharmonic partials, faster decay of the upper ones), centered: htdemucs_6s gives them to its piano stem.
    piano = np.zeros(n)
    chords = [[261.63, 329.63, 392.0], [220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 246.94, 293.66]]
    for k in range(seconds):
        s = int(k * SR)
        m = min(n - s, int(2.0 * SR))
        tt = np.arange(m) / SR
        for f in chords[k % len(chords)]:
            for h in range(1, 12):
                fh = f * h * math.sqrt(1 + 0.0004 * h * h)
                piano[s:s + m] += np.sin(2 * np.pi * fh * tt) / h ** 1.2 * np.exp(-tt * (1.5 + 0.6 * h)) * np.minimum(1, tt * 1000)
    out += (piano / np.abs(piano).max() * 0.3)[:, None]
    return (out / max(1, np.abs(out).max() / 0.95)).astype('float32')


def hub_bag(folder):
    from demucs.hf import load_safetensors_model
    yamls = [f for f in os.listdir(folder) if f.endswith('.yaml')]
    with open(os.path.join(folder, yamls[0])) as f:
        bag = yaml.safe_load(f)
    models = [load_safetensors_model(os.path.join(folder, sig + '.safetensors')) for sig in bag['models']]
    return BagOfModels(models, bag.get('weights'), bag.get('segment'))


def run(model, mix):
    model.eval()
    with torch.no_grad():
        return apply_model(model, torch.from_numpy(mix.T.copy())[None], shifts=0, split=True, overlap=0.25, progress=False, device='cpu')[0]


if len(sys.argv) == 1:
    from safetensors.torch import load_file
    from demucs.htdemucs import HTDemucs
    cfg = json.load(open(ROOT + '/htdemucs/config.json'))
    model = HTDemucs(**cfg)
    model.load_state_dict(load_file(ROOT + '/htdemucs/model.safetensors'))
    x = jfk()
    x.T.astype('<f4').tofile(REFS + '/demucs_in.f32')
    out = run(model, x)
    print(out.shape)
    out.numpy().astype('<f4').tofile(REFS + '/demucs_out.f32')
else:
    mix_path = REFS + '/demucs_mix_in.f32'
    if os.path.exists(mix_path):
        mix = np.fromfile(mix_path, '<f4').reshape(2, -1).T.copy()
    else:
        mix = synthetic_mix()
        mix.T.astype('<f4').tofile(mix_path)
    for name in sys.argv[1:]:
        bag = hub_bag(os.path.join(ROOT, name))
        out = run(bag, mix)
        print(name, bag.sources, out.shape, [float(out[s].pow(2).mean().sqrt()) for s in range(out.shape[0])])
        out.numpy().astype('<f4').tofile(f'{REFS}/demucs_{name}_out.f32')
