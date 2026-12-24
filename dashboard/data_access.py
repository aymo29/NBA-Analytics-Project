"""Read-only access to the versioned public-demo SQLite snapshot."""

import json
from functools import lru_cache
import gzip
import hashlib
import os
from pathlib import Path
import sqlite3
import tempfile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = PROJECT_ROOT / "data/dashboard/nba_analytics.sqlite"


@lru_cache(maxsize=4)
def unpack_snapshot(archive, expected_hash):
    """Materialize the committed compressed database once per process/version."""
    destination = Path(tempfile.gettempdir()) / f"nba-analytics-{expected_hash}.sqlite"
    if destination.is_file() and hashlib.sha256(destination.read_bytes()).hexdigest() == expected_hash:
        return destination
    payload = gzip.decompress(Path(archive).read_bytes())
    if hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError("The public snapshot does not match its manifest.")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary.write(payload)
        temporary_path = Path(temporary.name)
    os.replace(temporary_path, destination)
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


def run_query(query, parameters=None, path=SNAPSHOT_PATH):
    connection = connect_snapshot(path)
    try:
        return pd.read_sql_query(
            query.replace("%s", "?"), connection,
            params=tuple(parameters) if parameters is not None else (),
        )
    finally:
        connection.close()


def snapshot_info(path=SNAPSHOT_PATH):
    frame = run_query("SELECT metadata_json FROM dashboard_metadata", path=path)
    if len(frame) != 1:
        raise ValueError("The dashboard snapshot has invalid version metadata.")
    return json.loads(frame.iloc[0]["metadata_json"])
