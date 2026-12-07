"""SQLite connection manager with WAL mode and directory safety."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional
from utils.config import get_config
from utils.logging import logger


class DatabaseConnection:
    """Manages SQLite database connections and transactions."""

    def __init__(self, db_path: Optional[str] = None):
        if db_path:
            self.db_path = Path(db_path)
        else:
            self.db_path = get_config().get_absolute_db_path()

        # Ensure parent directory exists
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def get_connection(self) -> sqlite3.Connection:
        """Create a configured SQLite connection."""
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=20.0,
            check_same_thread=False
        )
        conn.row_factory = sqlite3.Row
        # Enforce foreign keys and WAL journal mode for concurrency
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    @contextmanager
    def session(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager providing transactional execution."""
        conn = self.get_connection()
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Database transaction error: {e}")
            raise
        finally:
            conn.close()
