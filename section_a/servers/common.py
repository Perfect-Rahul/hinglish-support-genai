"""Shared helpers for the MCP servers: DB access, ID normalisation, IST time parsing."""
from __future__ import annotations

import logging
import os
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
ROOT = Path(__file__).resolve().parents[1]

logging.basicConfig(level=logging.WARNING)  # keep stdio servers quiet on stderr


def db_path() -> Path:
    return Path(os.environ.get("DATA_DB") or ROOT / "data" / "saathi_mart.db")


def docs_dir() -> Path:
    return Path(os.environ.get("DOCS_DIR") or ROOT / "data" / "docs")


def connect() -> sqlite3.Connection:
    path = db_path()
    if not path.exists():
        raise FileNotFoundError(f"DATA_DB not found: {path}")
    con = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def rows(con: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    return [dict(r) for r in con.execute(sql, params).fetchall()]


def parse_ts(value: str | None) -> datetime | None:
    """ISO 8601 -> aware datetime. Naive values are read as IST; 'Z' is accepted."""
    if value is None or str(value).strip() == "":
        return None
    s = str(value).strip().replace("Z", "+00:00")
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return datetime.fromisoformat(s).replace(tzinfo=IST)
    dt = datetime.fromisoformat(s)
    return dt if dt.tzinfo else dt.replace(tzinfo=IST)


def parse_as_of(value: str | None) -> datetime:
    """Request time. Falls back to 'now' in IST only when it is missing."""
    try:
        dt = parse_ts(value)
    except ValueError:
        dt = None
    return dt or datetime.now(IST)


def tier_active(valid_until: str | None, as_of: datetime) -> bool:
    """tier_valid_until on or after as_of. A bare date counts for that whole day (IST)."""
    if not valid_until:
        return False
    s = str(valid_until).strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return date.fromisoformat(s) >= as_of.astimezone(IST).date()
        return parse_ts(s) >= as_of
    except ValueError:
        return False


def find_one(con: sqlite3.Connection, table: str, key: str, raw_id: str) -> tuple[str | None, dict | None]:
    """Look up an ID tolerant of case, stray '#', spaces and a missing letter prefix."""
    if raw_id is None:
        return None, None
    s = str(raw_id).strip().strip("#").strip()
    candidates = [s, s.upper(), s.replace(" ", "").upper()]
    m = re.search(r"(\d+)$", s)
    if m:  # "order 5172" -> try with the table's usual prefix
        prefix = {"orders": "O", "customers": "C", "refunds": "R"}.get(table, "")
        candidates.append(prefix + m.group(1))
    for cand in dict.fromkeys(candidates):
        r = con.execute(f"SELECT * FROM {table} WHERE {key} = ?", (cand,)).fetchone()
        if r:
            return cand, dict(r)
    return None, None


def money(x: float) -> float:
    return round(float(x) + 1e-9, 2)
