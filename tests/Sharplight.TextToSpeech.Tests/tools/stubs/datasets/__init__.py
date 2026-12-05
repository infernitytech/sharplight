"""Stub: the F5-TTS reference never loads datasets (only for venvs without the real package; the scripts append stubs/ to sys.path)."""


class Dataset:  # noqa: D101
    pass


def load_dataset(*args, **kwargs):
    raise NotImplementedError("datasets stub")


def load_from_disk(*args, **kwargs):
    raise NotImplementedError("datasets stub")
