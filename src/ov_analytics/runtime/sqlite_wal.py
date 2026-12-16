"""SQLite WAL connection that stays usable after a failed COMMIT."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress

from cv_edge_sdk.runtime.sqlite_wal import SQLiteWalConnection as _SdkSQLiteWalConnection


class SQLiteWalConnection(_SdkSQLiteWalConnection):
    """SDK connection whose outermost `transaction()` rolls back when COMMIT itself fails.

    SQLite can leave the transaction open after a failed COMMIT (busy, full disk, deferred
    constraint). The SDK re-raises without a ROLLBACK, after which every `BEGIN IMMEDIATE` fails
    with "cannot start a transaction within a transaction".
    """

    @contextmanager
    def transaction(self) -> Iterator[None]:
        with self.lock:
            outermost = self._tx_depth == 0
            try:
                with super().transaction():
                    yield
            except BaseException:
                if outermost and not self._closed and self.connection.in_transaction:
                    # A failing ROLLBACK must not mask the error that got us here.
                    with suppress(sqlite3.Error):
                        self.connection.execute("ROLLBACK")
                raise
