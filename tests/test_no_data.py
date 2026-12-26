"""This package must hold code and measured numbers only: no scan voxels, no masks, no pictures of the scrolls. It must also hold no path of
the computer that made it, and no email address.

`problems(folder)` looks at every file. As a test it leaves out the folders that .gitignore names, because `maskmend` writes its own output there."""
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
CHARTS = {"figures/holdout_7um.png"}                           # bars and dots of measured numbers, no scan data
TEXT = {".py", ".md", ".json", ".csv", ".txt", ".sh", ".gitignore", "LICENSE"}
OUTPUT = {"patches", "out", "work", ".git", "__pycache__", ".pytest_cache", ".DS_Store"}
LIMIT = 300_000
PRIVATE = re.compile(r"/home/[a-z]|/roo[t]/|/tm[p]/|/Users/[A-Za-z]|scratch" + r"pad|[\w.+-]+@[\w-]+\.[A-Za-z]{2,}")


def problems(folder, skip=()):
    bad = []
    if skip:                                                   # a virtual environment that the user made in this folder
        skip = set(skip) | {p.parent.name for p in Path(folder).glob("*/pyvenv.cfg")}
    for p in sorted(Path(folder).rglob("*")):
        rel = p.relative_to(folder)
        if set(rel.parts) & set(skip) or (p.is_dir() and p.suffix != ".zarr"):
            continue
        name = rel.as_posix()
        if p.is_dir():
            bad.append(f"{name}: zarr folder")
        elif p.is_symlink():
            bad.append(f"{name}: link")
        elif p.stat().st_size > LIMIT:
            bad.append(f"{name}: larger than {LIMIT} bytes")
        elif name in CHARTS:
            continue
        elif (p.suffix or p.name) not in TEXT:
            bad.append(f"{name}: this file type is not allowed")
        else:
            raw = p.read_bytes()
            try:
                t = raw.decode()
            except UnicodeDecodeError:
                bad.append(f"{name}: not a text file")
                continue
            if "\0" in t or re.search(r"[A-Za-z0-9+/=]{400,}", t):
                bad.append(f"{name}: looks like packed data")
            if m := PRIVATE.search(t):
                bad.append(f"{name}: local path or email address: {m[0]}")
    return bad


def test_this_folder():
    if (R / "make_public.py").exists():                        # the private working folder: look at the copy that is made for the public
        assert not (R / "public").exists() or problems(R / "public") == []
    else:
        assert problems(R, OUTPUT) == []


def test_the_check_itself(tmp_path):
    (tmp_path / "ok.py").write_text("x = 1\n")
    assert problems(tmp_path) == []
    (tmp_path / "mask.npz").write_bytes(b"PK")
    (tmp_path / "slab.png").write_bytes(b"\x89PNG")
    (tmp_path / "big.csv").write_text("1,2,3\n" * 60000)
    (tmp_path / "hidden.txt").write_text("QUJD" * 200)
    (tmp_path / "raw.txt").write_bytes(b"\xff\x00\x80")
    (tmp_path / "v.zarr").mkdir()
    assert len(problems(tmp_path)) == 6
    (tmp_path / "patches").mkdir()                             # output of the tool and a virtual environment: skipped here, but never when public/ is built
    (tmp_path / "patches" / "a.npz").write_bytes(b"PK")
    (tmp_path / "myenv").mkdir()
    (tmp_path / "myenv" / "pyvenv.cfg").write_text("")
    assert len(problems(tmp_path, OUTPUT)) == 6 and len(problems(tmp_path)) == 8
    for i, t in enumerate(("/home" + "/me/x", "/tmp" + "/some/x", "the scratch" + "pad", "me" + "@example.org")):
        (tmp_path / f"p{i}.md").write_text(t)
    assert len(problems(tmp_path, OUTPUT)) == 10


if __name__ == "__main__":
    found = problems(sys.argv[1] if len(sys.argv) > 1 else R)
    print("\n".join(found) or "no data found")
    sys.exit(bool(found))
