"""Stage a writable copy for notebooks that assume a flat project directory."""
from pathlib import Path
from shutil import copytree, copy2
from tempfile import TemporaryDirectory
import os


def prepare(repo):
    runs = repo / "runs"
    runs.mkdir(exist_ok=True)
    name = os.environ.get("SEM_RUN", "default")
    if not name.isidentifier():
        raise ValueError("SEM_RUN must be a Python identifier")
    dest = runs / name
    if not dest.exists():
        with TemporaryDirectory(dir=runs) as tmp:
            staged = Path(tmp) / "workspace"
            copytree(repo / "data", staged)
            copytree(repo / "results", staged / "results")
            copy2(repo / "augmentation.py", staged)
            staged.rename(dest)
    return dest


if __name__ == "__main__":
    print(prepare(Path(__file__).resolve().parents[1]))
