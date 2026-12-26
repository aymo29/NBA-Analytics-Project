"""Read-only access to the versioned public-demo SQLite snapshot."""

import json
from functools import lru_cache
import gzip
import hashlib
import os
from pathlib import Path
import sqlite3
import shutil
import tempfile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = PROJECT_ROOT / "data/dashboard/nba_analytics.sqlite"


def _file_sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


@lru_cache(maxsize=4)
def unpack_snapshot(archive, expected_hash):
    """Verify and stream the compressed league-wide snapshot to a local cache."""
    destination = Path(tempfile.gettempdir()) / f"nba-analytics-{expected_hash}.sqlite"
    if destination.is_file() and _file_sha256(destination) == expected_hash:
        return destination
    temporary_path = None
    try:
        with gzip.open(archive, "rb") as source:
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                shutil.copyfileobj(source, temporary)
        if _file_sha256(temporary_path) != expected_hash:
            raise ValueError("The public snapshot does not match its manifest.")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


def connect_snapshot(path=SNAPSHOT_PATH):
    path = Path(path).resolve()
    if not path.is_file():
        archive = path.with_suffix(".sqlite.gz")
        manifest = path.parent / "snapshot_manifest.json"
        if not archive.is_file() or not manifest.is_file():
            raise FileNotFoundError(
                "The dashboard snapshot is missing. Build it with "
                "python -m src.export_dashboard_snapshot."
            )
        expected_hash = json.loads(manifest.read_text())["database_sha256"]
        path = unpack_snapshot(str(archive), expected_hash)
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def _read_query(query, parameters, path):
    connection = connect_snapshot(path)
    try:
        return pd.read_sql_query(
            query.replace("%s", "?"), connection,
            params=tuple(parameters) if parameters is not None else (),
        )
    finally:
        connection.close()


@lru_cache(maxsize=64)
def _cached_query(query, parameters, database_version):
    return _read_query(query, parameters, SNAPSHOT_PATH)


def run_query(query, parameters=None, path=SNAPSHOT_PATH):
    parameters = tuple(parameters) if parameters is not None else ()
    manifest = Path(path).parent / "snapshot_manifest.json"
    if Path(path).resolve() == SNAPSHOT_PATH.resolve() and manifest.is_file():
        version = json.loads(manifest.read_text())["database_sha256"]
        return _cached_query(query, parameters, version).copy()
    return _read_query(query, parameters, path)


def snapshot_info(path=SNAPSHOT_PATH):
    frame = run_query("SELECT metadata_json FROM dashboard_metadata", path=path)
    if len(frame) != 1:
        raise ValueError("The dashboard snapshot has invalid version metadata.")
    return json.loads(frame.iloc[0]["metadata_json"])
