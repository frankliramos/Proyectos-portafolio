import csv
import sqlite3
import subprocess
import unittest
from pathlib import Path


PROJECT = Path(__file__).resolve().parent


class MonthlySalesTest(unittest.TestCase):
    def test_completed_orders_and_monthly_revenue_ranking(self):
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        connection.executescript("""
            CREATE TABLE orders (
                order_id INTEGER PRIMARY KEY,
                order_date TEXT NOT NULL,
                channel_id TEXT NOT NULL REFERENCES channels(channel_id),
                status TEXT NOT NULL,
                amount_clp INTEGER NOT NULL
            );
            CREATE TABLE channels (
                channel_id TEXT PRIMARY KEY,
                channel_name TEXT NOT NULL
            );
            PRAGMA foreign_keys = ON;
        """)
        with (PROJECT / "data/channels/channels.csv").open(newline="", encoding="utf-8") as channels:
            rows = csv.reader(channels)
            next(rows)
            connection.executemany("INSERT INTO channels VALUES (?, ?)", rows)
        with (PROJECT / "data/orders/orders.csv").open(newline="", encoding="utf-8") as orders:
            rows = csv.reader(orders)
            next(rows)
            connection.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", rows)

        query = (PROJECT / "sql/02_monthly_sales.sql").read_text(encoding="utf-8")
        self.assertEqual(
            connection.execute(query).fetchall(),
            [
                ("2026-01", "Online", 2, 40000, 1),
                ("2026-01", "Tienda", 1, 30000, 2),
                ("2026-02", "Online", 2, 40000, 1),
                ("2026-02", "Tienda", 2, 40000, 1),
            ],
        )

    def test_bucket_name_may_contain_the_prefix(self):
        result = subprocess.run(
            ["bash", "athena.sh", "--dry-run", "portfolio-sales-demo", "us-east-2"],
            cwd=PROJECT, capture_output=True, text=True, check=True,
        )
        for table in ("orders", "channels"):
            self.assertRegex(
                result.stdout,
                rf"LOCATION \\'s3://portfolio-sales-demo/portfolio-sales/\d{{19}}/data/{table}/",
            )


if __name__ == "__main__":
    unittest.main()
