"""SQL analytics layer powered by DuckDB over Parquet datasets."""

from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd


def run_sql_queries(data_dir: Path, sql_dir: Path) -> dict[str, pd.DataFrame]:
    """Execute all SQL files in sql_dir against Parquet files in data_dir."""
    con = duckdb.connect(database=":memory:")
    results: dict[str, pd.DataFrame] = {}

    for sql_file in sorted(sql_dir.glob("*.sql")):
        query = sql_file.read_text(encoding="utf-8")
        # Rewrite relative parquet filenames to absolute paths inside data_dir
        for parquet_file in data_dir.glob("*.parquet"):
            query = query.replace(f"'{parquet_file.name}'", f"'{parquet_file.as_posix()}'")
        results[sql_file.stem] = con.execute(query).df()

    con.close()
    return results
