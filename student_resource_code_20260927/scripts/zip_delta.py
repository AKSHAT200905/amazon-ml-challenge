"""Delta zip: given a name and globs, zip matching files (+ code/config/docs/logs)
into ../<name>_<UTC stamp>.zip. ZIP_STORED, parquet files verified readable,
.part then rename.  python scripts/zip_delta.py <name> <glob> [<glob> ...]"""
import glob, os, sys, time, zipfile
import pyarrow.parquet as pq
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
name, pats = sys.argv[1], sys.argv[2:] + ["src/**", "scripts/**", "config/**", "docs/**", "experiments/**", "logs/**", "tests/**"]
out = f"../{name}_{time.strftime('%Y%m%d_%H%M', time.gmtime())}.zip"
n, k = 0, 0
with zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
    for pat in pats:
        for p in sorted(glob.glob(pat, recursive=True)):
            if not os.path.isfile(p) or p.endswith((".tmp", ".part")) or "__pycache__" in p:
                continue
            if p.endswith(".parquet"):
                try:
                    pq.ParquetFile(p).metadata
                except Exception as e:
                    print("skip", p, e); continue
            z.write(p, "student_resource/" + p); n += os.path.getsize(p); k += 1
os.replace(out + ".part", out)
print(f"DONE {out}: {n/2**30:.2f} GiB, {k} files", flush=True)
