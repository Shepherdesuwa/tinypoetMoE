#!/usr/bin/env python3
"""Fetch and verify pinned corpora used by mixed pretraining."""
import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.error import URLError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.loader import load, project_path
from core.files import sha256, write_json


def download(url, path):
    subprocess.run(
        ["curl", "--http1.1", "--fail", "--location", "--silent", "--show-error",
         "--retry", "2", "--connect-timeout", "20",
         "--speed-time", "45", "--speed-limit", "4096", "--max-time", "600",
         "--output", str(path), url],
        check=True,
    )


def file_inventory(repository, revision):
    url = f"https://api.github.com/repos/{repository}/git/trees/{revision}?recursive=1"
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers={"User-Agent": "TinyPoet-MoE"}), timeout=30) as response:
                tree = json.load(response)
            break
        except (OSError, URLError, json.JSONDecodeError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    if tree.get("truncated"):
        raise ValueError(f"Truncated source inventory for {repository}")
    return {row["path"]: row for row in tree["tree"] if row["type"] == "blob"}


def wanted(source, path):
    if path in {"LICENSE", "README.md", "NOTICE_KANRIPO.md", "catalog.csv", "SOURCES.md", "REPORT.md"}:
        return True
    if "patterns" in source:
        return any(fnmatchcase(path, pattern) for pattern in source["patterns"])
    if source["directory"] == "shiyun-corpus":
        return path.startswith("data/poems.") and path.endswith(".jsonl")
    return path.startswith("KR") and path.endswith(".txt")


def check_blob(path, expected):
    length = path.stat().st_size
    blob = hashlib.sha1(f"blob {length}\0".encode())
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            blob.update(chunk)
            digest.update(chunk)
    if length != expected["size"] or blob.hexdigest() != expected["sha"]:
        raise ValueError(f"Git blob mismatch: {path.name}")
    return {"sha256": digest.hexdigest(), "git_blob": blob.hexdigest(), "bytes": length}


def unpack(archive, output, expected):
    with tarfile.open(archive, "r|gz") as contents:
        for item in contents:
            _, _, name = item.name.partition("/")
            if name not in expected or not item.isfile():
                continue
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with contents.extractfile(item) as stream, path.open("wb") as dest:
                while block := stream.read(1 << 20):
                    dest.write(block)


def fetch(source, root, files_only, jobs):
    root.mkdir(parents=True, exist_ok=True)
    archives = root / ".source_downloads"
    archives.mkdir(exist_ok=True)
    key = f"{source['directory']}-{source['revision']}"
    with (archives / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fetch_locked(source, root, archives, key, files_only, jobs)


def fetch_locked(source, root, archives, key, files_only, jobs):
    repository, revision = source["repository"], source["revision"]
    output = root / source["directory"]
    if output.exists():
        manifest = json.loads((output / "SOURCE.json").read_text(encoding="utf-8"))
        if manifest["revision"] != revision:
            raise ValueError(f"Source directory already exists with another revision: {output}")
        for file, info in manifest["files"].items():
            if sha256(output / file) != info["sha256"]:
                raise ValueError(f"Existing source file has changed: {output / file}")
        print(f"{repository}: {len(manifest['files'])} files already verified", flush=True)
        return
    expected = {file: item for file, item in file_inventory(repository, revision).items()
                if wanted(source, file)}
    if not expected or "LICENSE" not in expected or len(expected) < source.get("min_files", 1):
        raise ValueError(f"Missing licensed source data for {repository}")
    archive = archives / f"{key}.tar.gz"
    archive_url = f"https://codeload.github.com/{repository}/tar.gz/{revision}"
    stage = archives / f"{key}.files"
    stage.mkdir(exist_ok=True)
    if not files_only:
        try:
            if not archive.is_file():
                partial = archive.with_suffix(".part")
                download(archive_url, partial)
                partial.rename(archive)
            unpack(archive, stage, expected)
        except (OSError, subprocess.CalledProcessError, tarfile.TarError) as error:
            print(f"{repository}: using individual pinned files after archive error: {error}", flush=True)

    def ensure(file):
        if ".." in PurePosixPath(file).parts or PurePosixPath(file).is_absolute():
            raise ValueError(f"Unexpected path in source inventory: {file}")
        path = stage / file
        if path.is_file():
            try:
                return file, check_blob(path, expected[file])
            except ValueError:
                pass
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{repository}/{revision}/{quote(file)}"
        for attempt in range(4):
            try:
                download(url, path)
                return file, check_blob(path, expected[file])
            except (subprocess.CalledProcessError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)

    with ThreadPoolExecutor(max_workers=jobs) as workers:
        manifest = {}
        for file, signature in workers.map(ensure, sorted(expected)):
            manifest[file] = signature
            if len(manifest) % 200 == 0:
                print(f"{repository}: {len(manifest)}/{len(expected)} files verified", flush=True)
    write_json(stage / "SOURCE.json", {
        **source,
        "origin": f"https://github.com/{repository}",
        "license_basis": f"https://github.com/{repository}/blob/{revision}/LICENSE",
        "files": manifest,
    })
    stage.rename(output)
    print(f"{repository}: verified {len(manifest)} files, {sum(row['bytes'] for row in manifest.values()):,} bytes",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--source", action="append", help="fetch only this configured directory")
    parser.add_argument("--files-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=5, help="concurrent pinned files per source")
    args = parser.parse_args()
    config = load("mixed_sources", args.config or project_path("configs/pretraining/sources.yaml"))
    root = project_path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    sources = [source for source in config["sources"] if not args.source or source["directory"] in args.source]
    if not sources or args.jobs < 1 or (args.source and len(sources) != len(set(args.source))):
        parser.error("specify existing source directories and a positive --jobs count")
    with ThreadPoolExecutor(max_workers=len(sources)) as workers:
        futures = [workers.submit(fetch, source, root, args.files_only, args.jobs) for source in sources]
        failures = []
        for future in as_completed(futures):
            if error := future.exception():
                print(f"Download failed: {error}", file=sys.stderr, flush=True)
                failures.append(error)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
