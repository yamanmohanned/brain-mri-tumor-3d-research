"""Pack the project CODE (no data, no weights, no secrets) into one zip for Colab, so training does not need a push to GitHub.

    python scripts/make_code_zip.py            ->  dist/braintumor_code.zip
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("braintumor", "configs")
FILES = ("pyproject.toml", "requirements.txt")
SUFFIXES = {".py", ".yaml", ".yml", ".json", ".toml", ".txt", ".qss", ".svg", ".png", ".ico"}


def make(out: str | Path = ROOT / "dist" / "braintumor_code.zip") -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    members = [ROOT / f for f in FILES if (ROOT / f).is_file()]
    for folder in FOLDERS:
        members += [p for p in sorted((ROOT / folder).rglob("*")) if p.is_file() and p.suffix in SUFFIXES and "__pycache__" not in p.parts]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "no-git"
    digest = hashlib.sha256()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in members:
            name = p.relative_to(ROOT).as_posix()
            digest.update(name.encode() + p.read_bytes())
            zf.write(p, name)
        zf.writestr("CODE_VERSION.txt", f"{head[:12]}+files-{digest.hexdigest()[:12]}\n")
    return out


if __name__ == "__main__":
    path = make(*sys.argv[1:2])
    print(f"{path}  ({path.stat().st_size / 1024:.0f} KiB)")
