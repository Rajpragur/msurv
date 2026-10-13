"""Fetch and verify the pinned benchmark checkpoint on explicit request."""

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

REPO = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
MODEL_DIR = Path.home() / ".cache" / "msurv" / f"SmolLM2-135M-{REVISION}"
FILES = {
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
}
CONVERTER_FILES = (
    "generation_config.json", "merges.txt", "special_tokens_map.json",
    "tokenizer_config.json", "vocab.json",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory):
    for filename, expected in FILES.items():
        path = directory / filename
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"missing or mismatched {path}; run python -m bench.checkpoint")


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for filename in (*FILES, *CONVERTER_FILES):
        destination = directory / filename
        if destination.is_file() and (filename not in FILES or sha256(destination) == FILES[filename]):
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}"
        temporary = destination.with_suffix(destination.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        if filename in FILES and sha256(temporary) != FILES[filename]:
            raise ValueError(f"invalid SHA-256 for {filename}")
        temporary.replace(destination)
    verify(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    download(args.model_dir)
    print(args.model_dir)


if __name__ == "__main__":
    main()
