"""Generated images as PNG files, their metadata and Léa's decisions in SQLite (block 8)."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

import configurations

TABLE = """CREATE TABLE IF NOT EXISTS generations (
    id INTEGER PRIMARY KEY,
    config INTEGER NOT NULL,  -- dataset index, see configurations.encode
    path TEXT,
    versions TEXT NOT NULL,  -- JSON, one entry per model file
    checked INTEGER NOT NULL,  -- result of the automatic check
    created TEXT NOT NULL,
    accepted INTEGER,  -- NULL until reviewed
    reviewer TEXT,
    reviewed TEXT,
    request_id TEXT  -- X-Request-ID of the API call that made it, see the API logs
)"""


def connect(db: Path) -> sqlite3.Connection:
    """Open the database, creating its folder and its table on first use."""
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    con.execute(TABLE)
    columns = [row["name"] for row in con.execute("PRAGMA table_info(generations)")]
    if "request_id" not in columns:  # database made before the column existed
        con.execute("ALTER TABLE generations ADD COLUMN request_id TEXT")
    return con


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def record(
    db: Path,
    folder: Path,
    image: np.ndarray,
    config: tuple[int, ...],
    versions: dict[str, str],
    checked: bool,
    request_id: str | None = None,
) -> int:
    """Save one generated image, uint8 (64, 64, 3), and its row; return the row id."""
    folder.mkdir(parents=True, exist_ok=True)
    with closing(connect(db)) as con, con:
        row = con.execute(
            "INSERT INTO generations (config, versions, checked, created, request_id)"
            " VALUES (?, ?, ?, ?, ?)",
            (configurations.encode(config), json.dumps(versions), checked, now(), request_id),
        ).lastrowid
        path = folder / f"{row}.png"
        Image.fromarray(image).save(path)
        con.execute("UPDATE generations SET path = ? WHERE id = ?", (str(path), row))
    return row


def review(db: Path, generation: int, accepted: bool, reviewer: str) -> None:
    with closing(connect(db)) as con, con:
        done = con.execute(
            "UPDATE generations SET accepted = ?, reviewer = ?, reviewed = ?"
            " WHERE id = ? AND accepted IS NULL",
            (accepted, reviewer, now(), generation),
        ).rowcount
    if done == 0:
        raise ValueError(f"generation {generation} does not exist or is already reviewed")


def history(db: Path) -> list[dict]:
    """Every generation, newest first."""
    with closing(connect(db)) as con:
        rows = con.execute("SELECT * FROM generations ORDER BY id DESC").fetchall()
    return [
        dict(
            row,
            versions=json.loads(row["versions"]),
            checked=bool(row["checked"]),
            accepted=None if row["accepted"] is None else bool(row["accepted"]),
        )
        for row in rows
    ]


def pending(db: Path) -> list[dict]:
    """Generations waiting for a review decision."""
    return [row for row in history(db) if row["accepted"] is None]
