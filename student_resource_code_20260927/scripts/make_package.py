"""Build ../DeBerta_submission.zip (GUIDELINES.md §5) from a validated output dir. Never uploads.

  nice -n 19 python scripts/make_package.py <output_dir> <band_cfg> [zip_name]
e.g. python scripts/make_package.py output_s3c e5xband2t

Syncs code (src, tests, utils, config) into ../package_build/code/business_entity_resolution, keeping the
package's own path-relative scripts/README; copies <output_dir>/{matching_results,candidate_pairs}.tsv to
package_build/output/; docs/Documentation_filled.md -> Documentation_template.md; writes config/final_choice.txt;
zips with entries output/, code/business_entity_resolution/, Documentation_template.md; verifies the zip
(entries + CRC + md5 of matching_results.tsv).
"""
import hashlib
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PB = os.path.join(os.path.dirname(ROOT), "package_build")
CODE = os.path.join(PB, "code", "business_entity_resolution")
IGN = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
PKG_SCRIPTS = ["env.sh", "run_sub1x.sh", "orchestrate.sh", "conflicts.py", "diff_outputs.py", "sanity_output.py"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(out_dir, band, zip_name="DeBerta_submission.zip"):
    src_out = os.path.join(ROOT, out_dir)
    for f in ["matching_results.tsv", "candidate_pairs.tsv"]:
        assert os.path.getsize(os.path.join(src_out, f)) > 0, f
    assert os.path.exists(os.path.join(ROOT, "config", f"decision_{band}.yaml")), band
    for d in ["src", "tests", "utils", "config"]:
        shutil.copytree(os.path.join(ROOT, d), os.path.join(CODE, d), ignore=IGN, dirs_exist_ok=True)
    for f in ["docs/CONTRACTS.md", "docs/STRATEGY.md", "docs/HANDOFF.md", "docs/GUIDELINES.md", "requirements.txt"]:
        shutil.copy2(os.path.join(ROOT, f), os.path.join(CODE, f))
    shutil.copy2(os.path.join(ROOT, "experiments/experiment_log.md"), os.path.join(CODE, "docs/experiment_log.md"))
    for f in os.listdir(os.path.join(ROOT, "scripts")):           # new portable drivers only; never the box-specific ones
        if f.startswith("pkg_") and f not in PKG_SCRIPTS:
            shutil.copy2(os.path.join(ROOT, "scripts", f), os.path.join(CODE, "scripts", f[4:]))
    shutil.copy2(os.path.join(ROOT, "docs/Documentation_filled.md"), os.path.join(PB, "Documentation_template.md"))
    if os.path.exists(os.path.join(ROOT, "docs/REPRODUCE.md")):
        shutil.copy2(os.path.join(ROOT, "docs/REPRODUCE.md"), os.path.join(CODE, "README.md"))
    os.makedirs(os.path.join(PB, "output"), exist_ok=True)
    for f in ["matching_results.tsv", "candidate_pairs.tsv"]:
        shutil.copy2(os.path.join(src_out, f), os.path.join(PB, "output", f))
    m = md5(os.path.join(src_out, "matching_results.tsv"))
    with open(os.path.join(CODE, "config", "final_choice.txt"), "w") as fh:
        fh.write(f"{band}\n# output dir: {out_dir}; matching_results.tsv md5 {m}\n")
    zp = os.path.join(os.path.dirname(ROOT), zip_name)
    tmp = zp + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for base, _, files in os.walk(PB):
            for f in sorted(files):
                if "__pycache__" in base or f.endswith(".pyc"):
                    continue
                p = os.path.join(base, f)
                z.write(p, os.path.relpath(p, PB))
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        assert bad is None, f"CRC error in {bad}"
        names = set(z.namelist())
        need = {"output/matching_results.tsv", "output/candidate_pairs.tsv", "Documentation_template.md",
                "code/business_entity_resolution/README.md", "code/business_entity_resolution/requirements.txt",
                "code/business_entity_resolution/src/lean_output.py"}
        assert need <= names, need - names
        h = hashlib.md5()
        with z.open("output/matching_results.tsv") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        assert h.hexdigest() == m, "md5 mismatch"
    os.replace(tmp, zp)
    print(f"PACKAGE OK {zp} ({os.path.getsize(zp) / 2**30:.2f} GiB, {len(names)} files); "
          f"output={out_dir} band={band} matching md5 {m}")


if __name__ == "__main__":
    main(*sys.argv[1:])
