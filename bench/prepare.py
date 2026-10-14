"""Prepare pinned local safetensors and the matching float32 llama.cpp GGUF."""

import argparse
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from bench.checkpoint import MODEL_DIR, download, verify_gguf

LLAMA_REVISION = "7347430f4466d4f55cfb841974ee64b80fc18d93"
LLAMA_SOURCE = Path.home() / ".cache" / "msurv" / "tools" / f"llama.cpp-{LLAMA_REVISION[:9]}"


def get_converter():
    converter = LLAMA_SOURCE / "convert_hf_to_gguf.py"
    if converter.is_file() and (LLAMA_SOURCE / "gguf-py" / "gguf").is_dir():
        return converter

    LLAMA_SOURCE.parent.mkdir(parents=True, exist_ok=True)
    # Extract in a temporary sibling so an interrupted download cannot be reused.
    with tempfile.TemporaryDirectory(dir=LLAMA_SOURCE.parent) as staging:
        staging = Path(staging)
        archive = staging / "source.tar.gz"
        url = f"https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_REVISION}"
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--output", str(archive), url], check=True)
        with tarfile.open(archive, "r:gz") as source:
            source.extractall(staging, filter="data")
        extracted = staging / f"llama.cpp-{LLAMA_REVISION}"
        if not (extracted / "convert_hf_to_gguf.py").is_file():
            raise ValueError(f"converter archive is missing its entry point for {LLAMA_REVISION}")
        try:
            extracted.rename(LLAMA_SOURCE)
        except OSError:
            # Another preparer may have installed the pinned converter first.
            if not converter.is_file() or not (LLAMA_SOURCE / "gguf-py" / "gguf").is_dir():
                raise
    return converter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--converter-python", default=sys.executable)
    args = parser.parse_args()
    directory = args.model_dir.expanduser().resolve()
    try:
        download(directory)
        destination = directory / "model-f32.gguf"
        if destination.exists():
            digest = verify_gguf(destination)
        else:
            converter = get_converter()
            with tempfile.TemporaryDirectory(prefix=".convert-", dir=directory) as staging:
                temporary = Path(staging) / destination.name
                subprocess.run([
                    args.converter_python, str(converter), str(directory),
                    "--outtype", "f32", "--outfile", str(temporary),
                ], check=True)
                digest = verify_gguf(temporary)
                temporary.replace(destination)
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"{destination}\nSHA-256 {digest}")


if __name__ == "__main__":
    main()
