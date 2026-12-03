"""Download LendingClub issued-loan data (2007-2013) and save it as one Parquet file.

    python scripts/download_data.py            # -> data/loans_raw.parquet

Source: LendingClub's public loan history, as packaged in the MIT-licensed R package
github.com/kuhnrl30/LendingClubData (one .rda file per issue year, 146 columns). The files are read with
pyreadr, so R is not needed.
"""

from __future__ import annotations

import tempfile
import urllib.request
from pathlib import Path

import pandas as pd
import pyreadr

URL = "https://raw.githubusercontent.com/kuhnrl30/LendingClubData/master/data/LendingClubData_{year}.rda"
YEARS = range(2007, 2014)
OUT = Path(__file__).resolve().parents[1] / "data" / "loans_raw.parquet"


def main() -> None:
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for year in YEARS:
            path = Path(tmp) / f"{year}.rda"
            urllib.request.urlretrieve(URL.format(year=year), path)
            frames.append(next(iter(pyreadr.read_r(path).values())))
            print(f"{year}: {len(frames[-1]):,} loans")
    df = pd.concat(frames, ignore_index=True)
    # R factors arrive as pandas categoricals; store plain strings so DuckDB sees ordinary columns.
    for col in df.select_dtypes("category"):
        df[col] = df[col].astype("string")
    # LendingClub has blanked the id and member_id columns in this extract, so number the loans in file
    # order (issue year, then the order LendingClub published them). Stable across downloads.
    df = pd.concat([pd.Series(range(1, len(df) + 1), name="loan_id"), df], axis=1)
    OUT.parent.mkdir(exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"Saved {OUT} ({len(df):,} loans, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()
