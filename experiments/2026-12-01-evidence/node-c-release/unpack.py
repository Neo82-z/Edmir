"""Verify the Node C public release and optionally extract it into a new directory."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verified_members(archive, records):
    names = archive.namelist()
    if len(names) != len(records) or set(names) != set(records):
        raise ValueError("ZIP members and manifest disagree")
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or path.as_posix() != name or ".." in path.parts or "\\" in name or ":" in name:
            raise ValueError(f"invalid release member: {name}")
        data = archive.read(name)
        if digest(data) != records[name]["public_sha256"]:
            raise ValueError(f"public file digest differs: {name}")
        yield name, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", help="new output directory; omit to verify only")
    args = parser.parse_args()
    manifest_bytes = (HERE / "publication-manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    archive_path = HERE / "node-c-receipts.zip"
    if manifest["archive"] != archive_path.name or digest(archive_path.read_bytes()) != manifest["archive_sha256"]:
        raise ValueError("archive SHA-256 differs")
    with ZipFile(archive_path) as archive:
        members = verified_members(archive, manifest["files"])
        if args.destination is None:
            for _ in members:
                pass
        else:
            target = args.destination.absolute()
            if target.exists() or target.is_symlink():
                parser.error("destination already exists; use a new directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                staged = Path(tmp) / "verified"
                staged.mkdir()
                for name,data in members:
                    p = staged / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(data)
                (staged / "publication-manifest.json").write_bytes(manifest_bytes)
                staged.rename(target)
    print(f"Verified {len(manifest['files'])} public JSON files")


if __name__ == "__main__":
    main()
