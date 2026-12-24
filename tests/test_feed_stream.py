"""The camera simulator: complete files only, nothing overwritten, source left alone."""
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "feed_stream.py"


def _feed(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args), "--interval", "0", "--api", "http://127.0.0.1:9"],
                          capture_output=True, text=True, timeout=30)


def test_feeds_a_folder_with_subfolders(tmp_path):
    source, inbox = tmp_path / "source", tmp_path / "inbox"
    (source / "sub").mkdir(parents=True)
    for name in ("a.jpg", "b.PNG", "sub/a.jpg", "notes.txt"):
        (source / name).write_bytes(name.encode())
    r = _feed(source, "--inbox", inbox)
    assert r.returncode == 0 and "Fed 3 images" in r.stdout and "Could not reach the backend" in r.stdout
    assert {p.read_bytes() for p in inbox.iterdir()} == {b"a.jpg", b"b.PNG", b"sub/a.jpg"}  # same name kept twice
    assert not list(inbox.glob("*.part")) and (source / "a.jpg").exists()


def test_count_and_empty_folder(tmp_path):
    source, inbox = tmp_path / "source", tmp_path / "inbox"
    source.mkdir()
    assert _feed(source, "--inbox", inbox).returncode == 1
    for i in range(5):
        (source / f"{i}.jpg").write_bytes(b"x")
    _feed(source, "--inbox", inbox, "--count", "2")
    assert sorted(p.name for p in inbox.iterdir()) == ["0.jpg", "1.jpg"]
