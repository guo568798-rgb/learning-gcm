"""Verify the public release and report the 14 optional external inputs.

Run with Python 3.9+ from any directory. No network access or packages needed.
Exit 0 means the published files passed their checks (even when inputs have
not yet been restored). Exit 1 means a manifest, integrity, or path error.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path


MANIFEST = "PUBLIC-MANIFEST.sha256"
LINE = re.compile(r"([0-9a-fA-F]{64})  (.+)")
DEVICE = re.compile(r"(?i)(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])(?:\..*)?")
EXTERNAL = (
    "nanjing/data/nanjing_jja_1951_2025.dly",
    "nanjing/data/hefei_jja_1956_2012.dly",
    "nanjing/results/CHM00058238_daily.csv",
    "nanjing/results/CHM00058321_daily.csv",
    "subseasonal/data/nanjing_daily.csv",
    *("subseasonal/data/rmm_{}_{}.csv".format(y, min(2007, y + 4))
      for y in range(1979, 2008, 5)),
    "volcano/data/RSS_TLS.txt",
    "volcano/data/RSS_TLT.txt",
    "sounding/58238_2014071112_uwyo.txt",
)


def checked_path(root, name):
    """Resolve a forward-slash relative path and reject escapes and drive paths."""
    bits = name.split("/")
    if (not name or any(p in ("", ".", "..") for p in bits)
            or any(c in name for c in '\\:<>"|?*') or any(ord(c) < 32 for c in name)
            or any(p.endswith((" ", ".")) or DEVICE.fullmatch(p) for p in bits)):
        raise ValueError(f"unsafe relative path {name!r}")
    result = root.joinpath(*bits).resolve(strict=False)
    try:
        result.relative_to(root)
    except ValueError:
        raise ValueError(f"path leaves release directory: {name!r}") from None
    return result


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def v2_prefix(names):
    markers = ("subseasonal/source_audit.json", "sounding/profile_qc.csv",
               "volcano/results/summary.json")
    prefixes = {n[:-len(marker)] for n in names for marker in markers
                if n == marker or n.endswith("/" + marker)}
    if len(prefixes) > 1:
        raise ValueError("ambiguous v2 project directory in the manifest")
    return next(iter(prefixes), "atmospheric-research-projects/")


def check(root):
    root = root.resolve()
    errors, names, passed = [], set(), 0
    manifest_path = checked_path(root, MANIFEST)
    expected = manifest_path.read_text(encoding="utf-8-sig").splitlines()
    if not expected:
        raise ValueError("empty public manifest")
    for i, line in enumerate(expected, 1):
        match = LINE.fullmatch(line)
        if not match:
            errors.append(f"line {i}: expected a SHA-256 digest, two spaces, and a relative path")
            continue
        digest, name = match.groups()
        try:
            path = checked_path(root, name)
            if path == manifest_path or name in names:
                raise ValueError(f"self-reference or duplicate entry: {name!r}")
            names.add(name)
            if not path.is_file():
                raise ValueError(f"missing published file: {name}")
            if sha256(path) != digest.lower():
                raise ValueError(f"SHA-256 mismatch: {name}")
            passed += 1
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(f"line {i}: {exc}")
    print(f"Published files verified: {passed}/{len(expected)}")
    for error in errors:
        print("ERROR:", error, file=sys.stderr)
    prefix = v2_prefix(names)
    missing = 0
    print("External inputs (presence only):")
    for name in EXTERNAL:
        rel = prefix + name
        try:
            available = checked_path(root, rel).is_file()
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append(str(exc))
            print("ERROR:", exc, file=sys.stderr)
            available = False
        print(f"  [{'present' if available else 'missing'}] {rel}")
        missing += not available
    print(f"External inputs present: {len(EXTERNAL)-missing}/{len(EXTERNAL)}")
    if missing:
        print("Restore missing inputs with restore_external_inputs.py before running the full test suite.")
    else:
        print("All external input paths are present. This check does not verify their contents.")
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="research directory containing PUBLIC-MANIFEST.sha256")
    args = parser.parse_args()
    try:
        return check(args.root)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
