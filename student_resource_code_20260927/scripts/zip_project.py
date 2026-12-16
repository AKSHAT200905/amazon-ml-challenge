"""Zip the whole student_resource folder (code, cache, embeddings, parquet,
models, dataset, logs) for download. ZIP_STORED (no compression): parquet /
npy / safetensors barely compress and deflating ~35 GB would take the 3 CPUs
for an hour. Zip64 for >4 GB members. Written to a .part file then renamed,
so a crash never leaves a truncated archive that looks complete.

  python scripts/zip_project.py            (from the project root)
Output: ../student_resource_<UTC stamp>.zip, progress to stdout.
"""
import os
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(ROOT)
stamp = time.strftime("%Y%m%d_%H%M", time.gmtime())
out = os.path.join(PARENT, f"student_resource_{stamp}.zip")
part = out + ".part"

files = []
for d, _, fs in os.walk(ROOT):
    for f in fs:
        p = os.path.join(d, f)
        if f.endswith((".tmp", ".part")) or not os.path.isfile(p):
            continue
        files.append(p)
total = sum(os.path.getsize(p) for p in files)
print(f"{len(files)} files, {total/2**30:.1f} GiB -> {out}", flush=True)

t0, done, last = time.time(), 0, 0
with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
    for p in files:
        arc = os.path.join("student_resource", os.path.relpath(p, ROOT))
        try:
            z.write(p, arc)
        except OSError as e:
            print(f"skip {p}: {e}", flush=True)
            continue
        done += os.path.getsize(p)
        if done - last > 2 * 2**30:
            last = done
            el = time.time() - t0
            print(f"  {done/2**30:.1f}/{total/2**30:.1f} GiB, {done/2**20/el:.0f} MiB/s", flush=True)
os.replace(part, out)
print(f"DONE {out}: {os.path.getsize(out)/2**30:.1f} GiB in {time.time()-t0:.0f}s", flush=True)
sys.exit(0)
