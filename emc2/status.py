import sqlite3
import sys
from pathlib import Path

root = Path(sys.argv[1])
for path in sorted(root.glob("*.sqlite")):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(
            path.name,
            db.execute("select count(*) from episodes").fetchone()[0],
            "committed",
        )
if (root / "STOP").exists():
    print("STOP flag present. Inspect logs before resuming.")
