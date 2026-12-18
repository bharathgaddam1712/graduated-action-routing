"""Rebuild or verify a standalone, timestamp-independent EMC² source ZIP."""

import argparse
import hashlib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "emc2"
DEST = ROOT / "downloads" / "emc2.zip"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--robustness", action="store_true")
    args = parser.parse_args()
    dest = DEST.with_name("first-action-v2.zip") if args.robustness else DEST
    files = [
        p
        for pattern in ("*.py", "*.sh", "*.md", "requirements.txt", "tests/*.py")
        for p in SOURCE.glob(pattern)
    ]
    if args.robustness:
        files.extend(
            p
            for ext in ("*.py", "*.md", "*.sh")
            for p in (SOURCE / "robustness").glob(ext)
        )
    # Windows and POSIX Path ordering disagree about the case of README.md.
    files.sort(key=lambda p: p.relative_to(ROOT).as_posix().casefold())
    data = {
        p.relative_to(ROOT).as_posix(): p.read_bytes().replace(b"\r\n", b"\n")
        for p in files
    }
    if not args.check:
        with zipfile.ZipFile(dest, "w") as archive:
            for name, body in data.items():
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (
                    0o100755 if name.endswith(".sh") else 0o100644
                ) << 16
                archive.writestr(
                    info, body, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                )
    with zipfile.ZipFile(dest) as archive:
        if (
            archive.testzip()
            or archive.namelist() != list(data)
            or any(archive.read(n) != body for n, body in data.items())
        ):
            raise SystemExit("ZIP and source differ")
    checksum = hashlib.sha256(dest.read_bytes()).hexdigest() + f"  {dest.name}\n"
    path = dest.with_suffix(".zip.sha256")
    if not args.check:
        path.write_text(checksum, encoding="ascii", newline="\n")
    if path.read_text(encoding="ascii") != checksum:
        raise SystemExit("Bad checksum")
    print(len(data), "verified files", checksum.strip())


if __name__ == "__main__":
    main()
