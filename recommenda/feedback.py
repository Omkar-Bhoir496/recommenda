"""Local SQLite feedback. One current preference per user/item."""
from __future__ import annotations
import sqlite3
from pathlib import Path
from contextlib import contextmanager


class FeedbackStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS feedback (
                user_id TEXT NOT NULL, item_id TEXT NOT NULL,
                action TEXT NOT NULL CHECK(action IN ('like','hide')),
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(user_id, item_id))""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def set(self, user, item, action):
        with self.connect() as db:
            if action == "clear":
                db.execute("DELETE FROM feedback WHERE user_id=? AND item_id=?", (user, item))
            else:
                db.execute("""INSERT INTO feedback(user_id,item_id,action) VALUES(?,?,?)
                    ON CONFLICT(user_id,item_id) DO UPDATE SET action=excluded.action,
                    updated_at=CURRENT_TIMESTAMP""", (user, item, action))

    def get(self, user):
        with self.connect() as db:
            rows = db.execute("SELECT item_id,action FROM feedback WHERE user_id=? ORDER BY item_id", (user,)).fetchall()
        return {"liked": [i for i,a in rows if a=="like"], "hidden": [i for i,a in rows if a=="hide"]}
