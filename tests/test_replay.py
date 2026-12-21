import sqlite3
import unittest

import pandas as pd

from forecast.models import NAMES
from forecast.replay import connect, publish


class PublicationChecks(unittest.TestCase):
    def setUp(self):
        self.db = connect(":memory:")
        self.addCleanup(self.db.close)
        self.history = pd.DataFrame({"A": [4], "B": [8]}, index=pd.to_datetime(["2011-01-03"]))
        self.batch = pd.DataFrame({key: [5.0, 6.0] for key in NAMES}, index=["A", "B"])
        self.batch["week"] = pd.Timestamp("2011-01-10")
        self.batch["last_observation"] = pd.Timestamp("2011-01-03")
        self.run, _ = publish(self.db, self.history, self.batch)

    def test_retry_superseded_batch_preserves_active_version(self):
        updated = self.batch.copy()
        updated.loc["B", "elastic"] = 42
        new, inserted = publish(self.db, self.history, updated, self.run)
        self.assertTrue(inserted)
        self.assertEqual(publish(self.db, self.history, self.batch), (self.run, False))
        self.assertEqual(self.db.execute("SELECT run_id FROM active").fetchone(), (new,))
        self.assertEqual(self.db.execute("SELECT count(*) FROM predictions").fetchone(), (4,))

    def test_stale_writer_cannot_publish(self):
        self.batch.loc["A", "elastic"] = 32
        self.assertRaises(ValueError, publish, self.db, self.history, self.batch)
        self.assertEqual(self.db.execute("SELECT count(*) FROM versions").fetchone(), (1,))

    def test_reject_partial_batch(self):
        self.assertRaises(
            ValueError, publish, self.db, self.history, self.batch.iloc[:1], self.run
        )

    def test_transaction_rolls_back_second_row_failure(self):
        self.db.executescript("""CREATE TRIGGER fail_second BEFORE INSERT ON predictions
        WHEN new.sku='B' BEGIN SELECT RAISE(ABORT,'simulated failure'); END;""")
        self.batch.loc["A", "elastic"] = 39
        self.assertRaises(
            sqlite3.IntegrityError, publish, self.db, self.history, self.batch, self.run
        )
        self.assertEqual(self.db.execute("SELECT count(*) FROM versions").fetchone(), (1,))
        self.assertEqual(self.db.execute("SELECT count(*) FROM predictions").fetchone(), (2,))
        self.assertEqual(self.db.execute("SELECT run_id FROM active").fetchone(), (self.run,))
