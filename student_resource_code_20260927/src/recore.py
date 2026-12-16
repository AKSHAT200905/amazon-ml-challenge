"""Recompute name_core / legal_suffix in cache/{split}/records.parquet from its
name_ascii column (the only input they depend on), without the ~10 min full
renormalization. Used after LEGAL_SUFFIX_MAP changes (2026-09-26: French,
dotted-acronym and Indic legal forms). Writes to a temp file then renames, so
a crash never leaves a half-written records file.

Run: python -u -m src.recore train test
"""
import os
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq

from src.normalization import _strip_legal_suffix


def main():
    for split in sys.argv[1:]:
        t0 = time.time()
        path = f"cache/{split}/records.parquet"
        tab = pq.read_table(path)
        name_ascii = tab.column("name_ascii").to_pandas()
        before = tab.column("name_core").to_pandas()
        core, suffix = _strip_legal_suffix(name_ascii.fillna(""))
        changed = (core.to_numpy() != before.to_numpy()).sum()
        for col, vals in (("name_core", core), ("legal_suffix", suffix)):
            i = tab.schema.get_field_index(col)
            clean = [v if isinstance(v, str) else None for v in vals.tolist()]  # NaN -> null
            tab = tab.set_column(i, col, pa.array(clean, type=pa.string()))
        pq.write_table(tab, path + ".tmp", compression="snappy")
        os.replace(path + ".tmp", path)
        print(f"{split}: name_core changed on {changed}/{len(core)} records in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
