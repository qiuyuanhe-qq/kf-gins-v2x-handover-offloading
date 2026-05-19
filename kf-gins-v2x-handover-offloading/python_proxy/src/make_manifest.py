"""Create a SHA-256 manifest for GitHub/Zenodo release verification."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

DEFAULT_INCLUDE = [
    "*.md",
    "LICENSE",
    "CITATION.cff",
    ".gitignore",
    ".github/workflows/*.yml",
    "scripts/*.sh",
    "scripts/*.md",
    "python_proxy/configs/*.json",
    "python_proxy/src/*.py",
    "python_proxy/requirements.txt",
    "python_proxy/data/berlin_v2x/raw/PUT_OFFICIAL_PARQUET_FILES_HERE.txt",
    "python_proxy/results/official_csv/*.csv",
    "python_proxy/results/manuscript_figs/*.png",
    "python_proxy/results/manuscript_figs/*.pdf",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(".."))
    ap.add_argument("--out", type=Path, default=Path("../MANIFEST.sha256"))
    ap.add_argument("--include", nargs="*", default=DEFAULT_INCLUDE)
    args = ap.parse_args()
    repo = args.repo.resolve()
    files: list[Path] = []
    for pattern in args.include:
        files.extend(sorted(repo.glob(pattern)))
    unique = []
    seen = set()
    for path in files:
        if path.is_file() and path.resolve() not in seen and path.name != args.out.name:
            unique.append(path)
            seen.add(path.resolve())
    lines = ["# SHA-256 manifest for KF-GINS GitHub-ready package", "# Format: <sha256>  <relative-path>"]
    for path in unique:
        rel = path.relative_to(repo).as_posix()
        lines.append(f"{sha256(path)}  {rel}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(unique)} file hashes to {args.out}")


if __name__ == "__main__":
    main()
