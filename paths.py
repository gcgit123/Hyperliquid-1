"""Where the data file lives.

The data set (xyzPerp.parquet) is not in the repository. Put it in data/ next to this file,
or point the XYZ_DATA environment variable at it.
"""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
_CANDIDATES = [os.environ.get("XYZ_DATA"), HERE / "data" / "xyzPerp.parquet", HERE.parent / "xyzPerp.parquet"]


def find_data() -> str:
    for c in _CANDIDATES:
        if c and Path(c).is_file():
            return str(c)
    raise FileNotFoundError("xyzPerp.parquet not found. Put it in data/ or set the XYZ_DATA environment variable (see README).")


DATA_PATH = find_data()
