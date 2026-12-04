"""The project's artifact store for the nightly scripts (#1360): `mgent artifact` or, for tests and dry runs, a local folder.

SHARPLIGHT_NIGHTLY_STORE_DIR=<folder> replaces the store with that folder (names map to paths below it; a directory is packed as
<name>.tar.gz like `mgent artifact put` does). Outside an agent session `mgent` takes the server and project from MGENT_SERVER /
MGENT_PROJECT and the enrolled machine's credentials (docs/nightly-tests.md).
"""

import os
import shutil
import subprocess
import tarfile
from pathlib import Path


class Store:
    def available(self):
        raise NotImplementedError

    def ls(self, prefix):
        """Names below prefix (empty list when the store can't be read)."""
        raise NotImplementedError

    def get(self, name, dest):
        """Downloads name to the file dest; True on success."""
        raise NotImplementedError

    def put(self, path, name, message):
        """Uploads a file (or a directory as <name>.tar.gz); True on success."""
        raise NotImplementedError


class MgentStore(Store):
    def __init__(self, executable=None):
        self.executable = executable or shutil.which("mgent")

    def available(self):
        return self.executable is not None

    def ls(self, prefix):
        if not self.available():
            return []
        try:
            done = subprocess.run([self.executable, "artifact", "ls", prefix], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return []
        if done.returncode != 0:
            return []
        return parse_ls(done.stdout, prefix)

    def get(self, name, dest):
        if not self.available():
            return False
        try:
            return subprocess.run([self.executable, "artifact", "get", name, str(dest)], capture_output=True,
                                  timeout=600).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def put(self, path, name, message):
        if not self.available():
            return False
        try:
            return subprocess.run([self.executable, "artifact", "put", str(path), name, "-m", message], timeout=1800).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False


class FolderStore(Store):
    """A local folder standing in for the store (tests, dry runs)."""

    def __init__(self, root):
        self.root = Path(root)

    def available(self):
        return True

    def ls(self, prefix):
        if not self.root.exists():
            return []
        names = (p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())
        return sorted(n for n in names if n.startswith(prefix))

    def get(self, name, dest):
        source = self.root / name
        if not source.is_file():
            return False
        shutil.copyfile(source, dest)
        return True

    def put(self, path, name, message):
        path = Path(path)
        if path.is_dir():
            name = name if name.endswith(".tar.gz") else name + ".tar.gz"
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(target, "w:gz") as archive:
                archive.add(path, arcname=path.name)
        else:
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        return True


def parse_ls(text, prefix=""):
    """Names from `mgent artifact ls` output: one artifact per line, the name first, then size, date, uploader and description;
    a closing "N artifact(s), <size>" line."""
    names = []
    for line in text.splitlines():
        fields = line.split()
        if not fields or (len(fields) > 1 and fields[1].startswith("artifact")):
            continue
        if fields[0].startswith(prefix):
            names.append(fields[0])
    return names


def open_store():
    folder = os.environ.get("SHARPLIGHT_NIGHTLY_STORE_DIR")
    return FolderStore(folder) if folder else MgentStore()
