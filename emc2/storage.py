"""One writer per shard. Two durable stores with resumable reconciliation."""

import json
import os
import sqlite3
from pathlib import Path

from routing import digest


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(value, f, allow_nan=False, sort_keys=True, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def freeze(roots, name, obj):
    for root in roots:
        path = root / name
        if path.exists():
            if digest(read(path)) != digest(obj):
                raise ValueError(
                    f"Frozen {name} changed. Restore original inputs or use a new run ID."
                )
        else:
            save(path, obj)


def recover(roots, name):
    for root in roots:
        if (root / name).exists():
            value = read(root / name)
            freeze(roots, name, value)
            return value
    raise FileNotFoundError(name)


def lock(roots):
    handles = []
    if os.name == "posix":
        import fcntl

        for root in roots:
            f = (root / "run.lock").open("a+")
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.set_inheritable(f.fileno(), False)
            handles.append(f)
    return handles


def key(row):
    return (row["dataset"], row["id"], row["policy"])


class Journal:
    def __init__(self, roots, stage, rank, identity, readonly=False):
        self.dbs = []
        self.rows = {}
        have = []
        try:
            for root in roots:
                path = root / f"{stage}-{rank}.sqlite"
                if readonly and not path.is_file():
                    raise ValueError(f"Missing shard {path}")
                db = sqlite3.connect(path, timeout=10)
                self.dbs.append(db)
                if not readonly:
                    db.execute("PRAGMA journal_mode=DELETE")
                    db.execute("PRAGMA synchronous=FULL")
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY, fingerprint TEXT)"
                    )
                    db.execute(
                        "CREATE TABLE IF NOT EXISTS episodes (ds TEXT,q TEXT,p TEXT,body TEXT,checksum TEXT,PRIMARY KEY(ds,q,p))"
                    )
                    db.execute("INSERT OR IGNORE INTO meta VALUES(1,?)", (identity,))
                    db.commit()
                if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                    raise ValueError("Checkpoint integrity check failed")
                if db.execute("SELECT fingerprint FROM meta WHERE id=1").fetchone() != (
                    identity,
                ):
                    raise ValueError("Checkpoint identity mismatch")
                keys = set()
                for ds, q, p, body, checksum in db.execute("SELECT * FROM episodes"):
                    row = json.loads(body)
                    k = (ds, q, p)
                    if (
                        key(row) != k
                        or digest(row) != checksum
                        or row["rank"] != rank
                        or row["stage"] != stage
                    ):
                        raise ValueError("Checkpoint row integrity failed")
                    if k in self.rows and self.rows[k] != row:
                        raise ValueError("Checkpoint copies disagree")
                    keys.add(k)
                    self.rows[k] = row
                have.append(keys)
            for db, keys in zip(self.dbs, have):
                for k in self.rows.keys() - keys:
                    if readonly:
                        raise ValueError("Incomplete checkpoint copy")
                    self.insert(db, self.rows[k])
        except BaseException:
            self.close()
            raise

    def insert(self, db, row):
        with db:
            db.execute(
                "INSERT INTO episodes VALUES(?,?,?,?,?)",
                (*key(row), json.dumps(row, allow_nan=False), digest(row)),
            )

    def put(self, row):
        for db in self.dbs:
            self.insert(db, row)
        self.rows[key(row)] = row

    def close(self):
        for db in self.dbs:
            db.close()
