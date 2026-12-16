"""Resume kit for TEST inference on a new instance (see docs/HANDOFF.md §0b).
Kit: code/docs/config/logs + stage-1/blend/band models + cross-encoders + test
candidate parts done so far + test C6/C6x + small train artifacts useful for
refits (OOF scores, CE train scores, labels, folds). Optional second archive:
test records + test embeddings. ZIP_STORED; .part then rename. Test candidate
parts are verified readable before adding (the search is still writing).
  python scripts/zip_resume_kit.py [--with-test-data]
"""
import glob, os, sys, time, zipfile
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
stamp = time.strftime("%Y%m%d_%H%M", time.gmtime())

def add_tree(z, pats):
    n = 0
    for pat in pats:
        for p in sorted(glob.glob(pat, recursive=True)):
            if os.path.isfile(p) and not p.endswith((".tmp", ".part")) and "__pycache__" not in p:
                if p.startswith("cache/test/cand_e5/part-"):
                    try:
                        pq.ParquetFile(p).metadata
                    except Exception as e:
                        print(f"skip unreadable (in progress?) {p}: {e}", flush=True); continue
                z.write(p, os.path.join("student_resource", p)); n += os.path.getsize(p)
    return n

def build(name, pats):
    out = os.path.join(os.path.dirname(ROOT), f"{name}_{stamp}.zip")
    t0 = time.time()
    with zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        n = add_tree(z, pats)
    os.replace(out + ".part", out)
    print(f"DONE {out}: {n/2**30:.2f} GiB in {time.time()-t0:.0f}s", flush=True)

build("resume_kit", [
    "src/**", "scripts/**", "config/**", "docs/**", "tests/**", "utils/**", "experiments/**", "logs/**",
    "docs/GUIDELINES.md", "README.md", "Makefile", "requirements.txt", "Documentation_template.md",
    "cache/models_e5x/**", "cache/models_e5xce/**", "cache/models_e5xband*/**",
    "cache/ce_A/**", "cache/ce_B/**", "cache/ce_A2/**", "cache/ce_B2/**",
    "cache/test/cand_e5/**", "cache/test/cand_c6.parquet", "cache/test/cand_c6x.parquet",
    "cache/train/oof_e5x*.parquet", "cache/train/ce_band_e5s.parquet", "cache/train/ce_scores_e5s_*.parquet",
    "cache/train/labels.parquet", "cache/train/folds.parquet", "cache/train/*.json",
    "cache/train/cand_e5s/_s1_ids.parquet",
])
if "--with-test-data" in sys.argv:
    build("resume_test_data", ["cache/test/records.parquet", "cache/test/records.parquet.manifest.json",
                               "cache/test/emb/*.npy"])
