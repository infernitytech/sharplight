Import stand-ins for the reference scripts of this folder (make_chatterbox_reference.py, make_chatterbox_clone_reference.py, make_f5tts_reference.py,
make_xtts_reference.py), which
put this folder first on sys.path: a minimal torchaudio (load, Resample, an HTK MelSpectrogram with torchaudio's buffer names, the mel helpers vocos
imports) for torch builds that have no torchaudio, empty wandb / datasets modules that the F5-TTS package imports for training only, and for
coqui-tts an importable torchcodec (it only checks that the package exists) and ko_speech_tools (Korean romanization, unused for English).
make_f5tts_reference.py and make_f5tts_mel24.py (#1645) import the stand-in torchaudio from here first (its load reads the wav through soundfile;
torchaudio >= 2.9 needs torchcodec and FFmpeg for that), then move this folder to the end of sys.path: an installed datasets / wandb wins,
the stand-ins (datasets also stubs load_dataset, which f5-tts 1.2.0 imports) only fill in for a venv without them.
compliance.kaldi.fbank (make_chatterbox_clone_reference.py) delegates to torchaudio's own pure-torch compliance/kaldi.py, taken from a torchaudio
wheel and named by the environment variable SL_TORCHAUDIO_KALDI.
make_xtts_clone_reference.py needs the real torchaudio (MelSpectrogram with the Slaney norm, functional.resample): it puts the unpacked
torchaudio wheel named by SL_TORCHAUDIO_DIR ahead of these stand-ins.
make_cosyvoice3_reference.py appends this folder to sys.path (installed packages win) for lightning (Matcha-TTS's logger helper) and pyworld
(CosyVoice's training-time F0 extraction), which loading the release's cosyvoice3.yaml imports but inference does not use.
