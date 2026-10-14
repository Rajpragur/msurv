"""Fetch and verify the pinned benchmark checkpoint on explicit request."""

import argparse
import hashlib
import shutil
import tempfile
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
CONVERTER_FILES = {
    "generation_config.json": "2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059",
    "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "special_tokens_map.json": "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3",
    "tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
    "vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
}
GGUF_SHA256 = "cd8ee11b8c3c70546b0d1c3702e292d402638fadc198854629715c238d559346"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory):
    for filename, expected in FILES.items():
        path = directory / filename
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"missing or mismatched {path}; run python -m bench.checkpoint")


def verify_gguf(path):
    if not path.is_file():
        raise ValueError(f"missing pinned float32 GGUF at {path}; run make model")
    if sha256(path) != GGUF_SHA256:
        raise ValueError(f"GGUF checksum mismatch at {path}; move it aside before running make model")
    return GGUF_SHA256


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for filename, expected in (FILES | CONVERTER_FILES).items():
        destination = directory / filename
        if destination.is_file() and sha256(destination) == expected:
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{filename}"
        with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=directory) as staging:
            temporary = Path(staging) / filename
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            if sha256(temporary) != expected:
                raise ValueError(f"invalid SHA-256 for {filename}")
            temporary.replace(destination)
    verify(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()
    directory = args.model_dir.expanduser().resolve()
    try:
        download(directory)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(directory)


if __name__ == "__main__":
    main()
