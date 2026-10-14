import hashlib
import io
import subprocess
import sys
from pathlib import Path

import pytest

from bench import checkpoint, prepare


def test_download_preserves_existing_asset_on_checksum_failure(tmp_path, monkeypatch):
    destination = tmp_path / "fixture.safetensors"
    destination.write_bytes(b"prior contents")
    payload = b"pinned checkpoint fixture"
    monkeypatch.setattr(checkpoint, "FILES", {destination.name: hashlib.sha256(payload).hexdigest()})
    monkeypatch.setattr(checkpoint, "CONVERTER_FILES", {})
    monkeypatch.setattr(checkpoint.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"wrong"))

    with pytest.raises(ValueError, match="invalid SHA-256"):
        checkpoint.download(tmp_path)

    assert destination.read_bytes() == b"prior contents"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize(("module", "args"), [
    ("bench.generate", ["Example prompt"]),
    ("bench.prefix_session", []),
])
def test_generation_reports_missing_assets_without_loading_model(tmp_path, module, args):
    proc = subprocess.run(
        [sys.executable, "-m", module, "--model-dir", str(tmp_path), *args],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 1
    assert "run python -m bench.checkpoint" in proc.stderr
    assert "Traceback" not in proc.stderr


def test_failed_conversion_leaves_no_partial_gguf(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["prepare", "--model-dir", str(tmp_path)])
    monkeypatch.setattr(prepare, "download", lambda directory: None)
    monkeypatch.setattr(prepare, "get_converter", lambda: tmp_path / "convert_hf_to_gguf.py")

    def interrupted_converter(args, *, check):
        output = Path(args[args.index("--outfile") + 1])
        output.write_bytes(b"partial GGUF")
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(prepare.subprocess, "run", interrupted_converter)
    with pytest.raises(SystemExit) as error:
        prepare.main()

    assert error.value.code == 1
    assert "non-zero exit status" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
