"""Memory-lean test outputs, one S1 GROUP at a time (26 Sep: run_e5 infer died
under its 40 GB cap loading 228M scored pairs + 228M candidates as Python
strings -- uncapped it would have OOM-killed the whole container).

A group = one base candidate part + the extra part with the same basename
(block_extra keeps the base chunking): every S1's candidates live in exactly
one group, so each group is decided independently (~12M rows, a few GB).

Score files: cache/test/_gpu_scores_<exp>/NNN.parquet, index = position in
sorted(feat_<tag>/part-*) + sorted(featx_<tag>/part-*) (src/gpu_lgbm.py order),
same row order as those feature parts.

  python -u -m src.lean_output stage1 --exp e5x --tag e5 --out output          # stage-1 file
  python -u -m src.lean_output band --exp e5x --tag e5                         # CE band pairs
Decision rule identical to src.decide.predictions_at_threshold (t1/t2 from
config/decision_<exp>.yaml). Outputs follow GUIDELINES.md sec.5 exactly.
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd
import yaml

from src.decide import predictions_at_threshold

LO, HI = 0.02, 0.98


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def groups(tag, exp):
    base = sorted(glob.glob(f"cache/test/feat_{tag}/part-*.parquet"))
    extra = sorted(glob.glob(f"cache/test/featx_{tag}/part-*.parquet"))
    sdir = f"cache/test/_gpu_scores_{exp}"
    idx = {("b", os.path.basename(f)): i for i, f in enumerate(base)}
    idx.update({("x", os.path.basename(f)): len(base) + i for i, f in enumerate(extra)})
    out = []
    for f in base:
        name = os.path.basename(f)
        g = {"name": name, "scores": [f"{sdir}/{idx[('b', name)]:03d}.parquet"],
             "cands": [f"cache/test/cand_{tag}/{name}"]}
        if ("x", name) in idx:
            g["scores"].append(f"{sdir}/{idx[('x', name)]:03d}.parquet")
            g["cands"].append(f"cache/test/candx_{tag}/{name}")
        out.append(g)
    return out


def _scores(g):
    return pd.concat([pd.read_parquet(f, columns=["s1_id", "cand_id", "p_cal"]) for f in g["scores"]],
                     ignore_index=True)


def write_outputs_lean(tag, exp, out_dir, decide_group):
    """decide_group(g) -> DataFrame[s1_id, id] of accepted pairs for that group."""
    os.makedirs(out_dir, exist_ok=True)
    s1_all = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False)["entity_id"]
    seen = set()
    acc_parts = []
    mpath, cpath = f"{out_dir}/matching_results.tsv", f"{out_dir}/candidate_pairs.tsv"
    n_match = 0
    with open(mpath + ".tmp", "w") as fm, open(cpath + ".tmp", "w") as fc:
        fm.write("source1_entity_id\tmatched_entity_ids\n")
        fc.write("source1_entity_id\tcandidate_entity_ids\n")
        for g in groups(tag, exp):
            t0 = time.time()
            acc = decide_group(g)
            matched = acc.sort_values(["s1_id", "id"]).groupby("s1_id")["id"].agg(",".join)
            c = pd.concat([pd.read_parquet(f, columns=["s1_id", "cand_id"]) for f in g["cands"]]).drop_duplicates()
            cand = c.sort_values(["s1_id", "cand_id"]).groupby("s1_id")["cand_id"].agg(",".join)
            s1s = cand.index
            dup = seen.intersection(s1s)
            if dup:
                raise SystemExit(f"{g['name']}: {len(dup)} S1 already written by another group")
            seen.update(s1s)
            fm.write("".join(f"{s}\t{matched.get(s, '')}\n" for s in s1s))
            fc.write("".join(f"{s}\t{cand[s]}\n" for s in s1s))
            n_match += len(acc)
            if "p_cal" in acc:
                acc_parts.append(acc[["s1_id", "id", "p_cal"]])
            log(f"  {g['name']}: {len(s1s)} S1, {len(acc)} matches, {len(c)} candidates ({time.time()-t0:.0f}s)")
        rest = [s for s in s1_all if s not in seen]            # S1 with no candidates: empty rows
        fm.write("".join(f"{s}\t\n" for s in rest))
        fc.write("".join(f"{s}\t\n" for s in rest))
    os.replace(mpath + ".tmp", mpath)
    os.replace(cpath + ".tmp", cpath)
    if acc_parts:   # accepted pairs + final p, for post-processing (exclusivity)
        pd.concat(acc_parts, ignore_index=True).to_parquet(f"{out_dir}/_accepted.parquet", index=False)
    log(f"{out_dir}: {len(seen) + len(rest)} S1 rows ({len(rest)} without candidates), {n_match} matches")


def cmd_stage1(a):
    cfg = yaml.safe_load(open(f"config/decision_{a.exp}.yaml"))
    t1, t2 = cfg["t1"], cfg["t2"]

    def decide(g):
        sc = _scores(g)
        acc = predictions_at_threshold(sc, t1, t2)
        return acc.merge(sc.rename(columns={"cand_id": "id"})[["s1_id", "id", "p_cal"]], on=["s1_id", "id"], how="left")
    write_outputs_lean(a.tag, a.exp, a.out, decide)


def cmd_band(a):
    parts = []
    for g in groups(a.tag, a.exp):
        s = _scores(g)
        parts.append(s.loc[(s["p_cal"] >= LO) & (s["p_cal"] <= HI), ["s1_id", "cand_id"]])
    band = pd.concat(parts, ignore_index=True)
    out = f"cache/test/ce_band_{a.tag}.parquet"
    band.to_parquet(out, index=False)
    log(f"{out}: {len(band)} band pairs")


def _ce_means(tag, pairs):
    """{col: DataFrame[s1_id, cand_id, col]}: test CE logit = mean of the two cross-fitted models."""
    out = {}
    for col, (ga, gb) in pairs:
        a = pd.read_parquet(f"cache/test/ce_scores_{tag}_{ga}.parquet")
        b = pd.read_parquet(f"cache/test/ce_scores_{tag}_{gb}.parquet")
        m = a.merge(b, on=["s1_id", "cand_id"], suffixes=("_a", "_b"))
        m[col] = (m["ce_logit_a"] + m["ce_logit_b"]) / 2
        out[col] = m[["s1_id", "cand_id", col]]
    return out


def cmd_final(a):
    """Band model (e5xband2t-style) applied group by group [+ optional outer-band model on the
    confident stage-1 pairs], then the t1/t2 decision. Accepted pairs + final p are saved to
    <out>/_accepted.parquet for exclusivity."""
    import lightgbm as lgb
    from src.band_model import SIB_COLS, _logit, sibling_context
    from src.run_e5 import _fill_x
    from src.target_comp import pair_features
    cfg = yaml.safe_load(open(f"config/decision_{a.band}.yaml"))
    bst = lgb.Booster(model_file=f"cache/models_{a.band}/band_lgbm.txt")
    cols = cfg["cols"]
    ocfg = obst = None
    if a.outer:
        ocfg = yaml.safe_load(open(f"config/decision_{a.outer}.yaml"))
        obst = lgb.Booster(model_file=f"cache/models_{a.outer}/outer_lgbm.txt")
        lo_out = ocfg["outer"][0]
    dec = ocfg if ocfg else cfg                                # thresholds of the last layer applied
    ce_sets = [("ce_ab", ("A", "B"))] + ([("ce_ab2", ("A2", "B2"))] if cfg.get("ce2") else []) \
        + ([("ce_ab3", ("A3", "B3"))] if cfg.get("ce3") else [])
    assert not cfg.get("sib2"), "sib2 variant not supported in the lean path"
    ce = _ce_means(a.tag, ce_sets)
    feat_dirs = [f"cache/test/feat_{a.tag}", f"cache/test/featx_{a.tag}"]
    stats = {"band": 0, "outer": 0}

    def with_tc(df):
        tc = pair_features("test", df["s1_id"].to_numpy(), df["cand_id"].to_numpy())
        for c in tc.columns:
            df[c] = tc[c].to_numpy()
        return df

    def decide(g):
        sc = _scores(g)                                        # base rows then extra rows, feature-part order
        p1 = sc["p_cal"].to_numpy()
        p = p1.copy()
        bmask = (p1 >= LO) & (p1 <= HI)
        omask = (((p1 >= lo_out) & (p1 < LO)) | (p1 > HI)) if a.outer else np.zeros(len(p1), bool)
        if bmask.any() or omask.any():
            sib = sibling_context(sc.rename(columns={"p_cal": "p1"})[["s1_id", "cand_id", "p1"]])
            fe = pd.concat([_fill_x(pd.read_parquet(f"{d}/{g['name']}"), i == 1)
                            for i, d in enumerate(feat_dirs) if os.path.exists(f"{d}/{g['name']}")], ignore_index=True)
            assert len(fe) == len(sc) and (fe["cand_id"].to_numpy() == sc["cand_id"].to_numpy()).all(), \
                f"{g['name']}: feature rows not aligned with scores"

            def rows(mask):
                r = fe.loc[mask].copy()
                r["p1"] = p1[mask]
                r["logit_p1"] = _logit(r["p1"])
                for c in SIB_COLS:
                    r[c] = sib[c].to_numpy()[mask]
                return r.reset_index(drop=True)

            if bmask.any():
                band = rows(bmask)
                for col, df in ce.items():
                    band = band.merge(df, on=["s1_id", "cand_id"], how="left")
                if cfg.get("tc"):
                    band = with_tc(band)
                miss = band[[c for c in cols if c.startswith("ce_")]].isna().any(axis=1)
                if miss.any():
                    raise SystemExit(f"{g['name']}: {int(miss.sum())} band pairs without CE scores")
                p[np.flatnonzero(bmask)] = bst.predict(band[cols].to_numpy(np.float32))
                stats["band"] += int(bmask.sum())
            if omask.any():
                outer = with_tc(rows(omask))
                p[np.flatnonzero(omask)] = obst.predict(outer[ocfg["cols"]].to_numpy(np.float32))
                stats["outer"] += int(omask.sum())
        sc = sc.assign(p_cal=p)
        acc = predictions_at_threshold(sc, dec["t1"], dec["t2"])
        return acc.merge(sc.rename(columns={"cand_id": "id"})[["s1_id", "id", "p_cal"]], on=["s1_id", "id"], how="left")

    write_outputs_lean(a.tag, a.exp, a.out, decide)
    log(f"re-scored: band {stats['band']}, outer {stats['outer']}; t1={dec['t1']} t2={dec['t2']}")


def _ce_for_pairs(tag, pairs, groups, part_prefix):
    """Mean CE logit over `groups` for (s1_id, id) pairs; reuses test band scores, scores the rest on GPU."""
    import src.cross_encoder as CE
    q = pairs[["s1_id", "id"]].rename(columns={"id": "cand_id"}).drop_duplicates().reset_index(drop=True)
    texts, vals = None, []
    for g in groups:
        have = pd.read_parquet(f"cache/test/ce_scores_{tag}_{g}.parquet")
        m = q.merge(have, on=["s1_id", "cand_id"], how="left")
        need = m["ce_logit"].isna().to_numpy()
        if need.any():
            texts = texts if texts is not None else CE._texts("test")
            rows = m.loc[need, ["s1_id", "cand_id"]].reset_index(drop=True)
            m.loc[need, "ce_logit"] = CE.score_pairs(f"cache/ce_{g}", rows, texts,
                                                     part_dir=f"cache/test/_ce_{part_prefix}_{g}_{len(rows)}")
        vals.append(m["ce_logit"].to_numpy())
        log(f"  CE {g}: {int(need.sum())} pairs scored now, {int((~need).sum())} reused")
    q["ce"] = np.mean(vals, axis=0)
    return q.rename(columns={"cand_id": "id"})


def _contested_ce(tag, pairs):
    """Mean CE logit for (s1_id, id) pairs: (mean(A,B) + mean(A2,B2)) / 2. Pairs already scored in
    the test band reuse cache/test/ce_scores_<tag>_<g>.parquet; the rest are scored now on the GPU
    (checkpointed under cache/test/_ce_contested_<g>/)."""
    import src.cross_encoder as CE
    q = pairs[["s1_id", "id"]].rename(columns={"id": "cand_id"}).drop_duplicates().reset_index(drop=True)
    texts = None
    vals = {}
    for g in ("A", "B", "A2", "B2"):
        have = pd.read_parquet(f"cache/test/ce_scores_{tag}_{g}.parquet")
        m = q.merge(have, on=["s1_id", "cand_id"], how="left")
        need = m["ce_logit"].isna().to_numpy()
        if need.any():
            texts = texts if texts is not None else CE._texts("test")
            rows = m.loc[need, ["s1_id", "cand_id"]].reset_index(drop=True)
            part_dir = f"cache/test/_ce_contested_{g}_{len(rows)}"
            m.loc[need, "ce_logit"] = CE.score_pairs(f"cache/ce_{g}", rows, texts, part_dir=part_dir)
        vals[g] = m["ce_logit"].to_numpy()
        log(f"  CE {g}: {int(need.sum())} contested pairs scored now, {int((~need).sum())} reused")
    q["ce"] = ((vals["A"] + vals["B"]) / 2 + (vals["A2"] + vals["B2"]) / 2) / 2
    return q.rename(columns={"cand_id": "id"})


def cmd_exclusive(a):
    """Per-record exclusivity (label fact: each S2/S3 record belongs to <= 1 S1). Reads
    <src>/_accepted.parquet; for a record claimed by 2+ S1 keeps only the best claimant, rewrites
    matching_results.tsv into <out> (same S1 rows / order), copies candidate_pairs.tsv.
    Owner score: p (default) or, with --ce-weight w, logit(p) + w * CE (train contested records:
    owner accuracy p 0.565 -> 0.599 overall, 0.768 -> 0.946 when both claimants are confident).
    --drop-margin d: if the best claimant's score beats the runner-up by < d, nobody keeps it."""
    import shutil
    acc = pd.read_parquet(f"{a.src}/_accepted.parquet")
    acc["claims"] = acc.groupby("id")["s1_id"].transform("size")
    cont = acc["claims"] > 1
    if a.ce_weight is not None and cont.any():
        ce = _contested_ce(a.tag, acc.loc[cont])
        acc = acc.merge(ce, on=["s1_id", "id"], how="left")
        lp = np.log(acc["p_cal"].clip(1e-4, 1 - 1e-4) / (1 - acc["p_cal"].clip(1e-4, 1 - 1e-4)))
        acc["score"] = np.where(acc["claims"] > 1, lp + a.ce_weight * acc["ce"].fillna(0), lp)
    else:
        acc["score"] = acc["p_cal"]
    acc = acc.sort_values(["id", "score", "s1_id"], ascending=[True, False, True])
    rank = acc.groupby("id").cumcount()
    keep = rank == 0
    n_drop = 0
    if a.drop_margin is not None:
        second = acc.groupby("id")["score"].transform(lambda x: x.iloc[1] if len(x) > 1 else -np.inf)
        amb = keep & (acc["claims"] > 1) & ((acc["score"] - second) < a.drop_margin)
        n_drop = int(amb.sum())
        keep &= ~amb
    kept = acc[keep]
    log(f"accepted {len(acc)}; pairs on contested records {int(cont.sum())} "
        f"({acc.loc[acc['claims'] > 1, 'id'].nunique()} records); removed {len(acc) - len(kept)} "
        f"(of which {n_drop} ambiguous records dropped entirely)")
    os.makedirs(a.out, exist_ok=True)
    matched = kept.sort_values(["s1_id", "id"]).groupby("s1_id")["id"].agg(",".join)
    src = pd.read_csv(f"{a.src}/matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
    with open(f"{a.out}/matching_results.tsv.tmp", "w") as fm:
        fm.write("source1_entity_id\tmatched_entity_ids\n")
        fm.write("".join(f"{s}\t{matched.get(s, '')}\n" for s in src["source1_entity_id"]))
    os.replace(f"{a.out}/matching_results.tsv.tmp", f"{a.out}/matching_results.tsv")
    if os.path.abspath(a.src) != os.path.abspath(a.out):
        shutil.copyfile(f"{a.src}/candidate_pairs.tsv", f"{a.out}/candidate_pairs.tsv")
    kept[["s1_id", "id", "p_cal"]].to_parquet(f"{a.out}/_accepted.parquet", index=False)
    log(f"{a.out}: {len(src)} S1 rows, {len(kept)} matches after exclusivity")


def cmd_ceveto(a):
    """CE veto on accepted pairs: drop (s, t) when mean CE logit < -threshold. Optional --namesake-only restricts the
    check to S1 that have an exact-name namesake in their country (where the French failure class lives)."""
    import shutil
    acc = pd.read_parquet(f"{a.src}/_accepted.parquet")
    chk = np.ones(len(acc), bool)
    if a.namesake_only:
        r = pd.read_parquet("cache/test/records.parquet", columns=["entity_id", "source", "country", "name_core"])
        s1 = r[r["source"] == "S1"]
        key = s1["country"].fillna("") + "|" + s1["name_core"].fillna("")
        ns = pd.Series((key.map(key.value_counts()) > 1).to_numpy(), index=s1["entity_id"].to_numpy())
        chk = ns.reindex(acc["s1_id"]).fillna(False).to_numpy()
    ce = _ce_for_pairs(a.tag, acc.loc[chk], a.models.split(","), "ceveto")
    acc = acc.merge(ce, on=["s1_id", "id"], how="left")
    drop = (acc["ce"] < -a.threshold).fillna(False).to_numpy()
    s1c = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("entity_id")["country"]
    by = pd.Series(drop).groupby(s1c.reindex(acc["s1_id"]).to_numpy()).agg(["sum", "size"])
    log(f"ceveto thr={a.threshold} models={a.models}: checked {int(chk.sum())}, dropped {int(drop.sum())}; by country "
        f"{ {k: (int(v['sum']), round(v['sum'] / v['size'], 4)) for k, v in by.iterrows()} }")
    kept = acc[~drop][["s1_id", "id", "p_cal"]]
    os.makedirs(a.out, exist_ok=True)
    matched = kept.sort_values(["s1_id", "id"]).groupby("s1_id")["id"].agg(",".join)
    src = pd.read_csv(f"{a.src}/matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
    with open(f"{a.out}/matching_results.tsv.tmp", "w") as fm:
        fm.write("source1_entity_id\tmatched_entity_ids\n")
        fm.write("".join(f"{x}\t{matched.get(x, '')}\n" for x in src["source1_entity_id"]))
    os.replace(f"{a.out}/matching_results.tsv.tmp", f"{a.out}/matching_results.tsv")
    shutil.copyfile(f"{a.src}/candidate_pairs.tsv", f"{a.out}/candidate_pairs.tsv")
    kept.to_parquet(f"{a.out}/_accepted.parquet", index=False)
    acc[["s1_id", "id", "ce"]].dropna().to_parquet(f"{a.out}/_ce_checked.parquet", index=False)


def cmd_veto(a):
    """Same-city namesake veto (src/namesake_veto.py) on <src>/_accepted.parquet -> <out> (same S1 rows)."""
    import shutil
    from src.namesake_veto import VetoIndex, veto_mask
    acc = pd.read_parquet(f"{a.src}/_accepted.parquet")
    drop = veto_mask(VetoIndex("test"), acc["s1_id"].to_numpy(), acc["id"].to_numpy(), delta=a.delta)
    s1c = pd.read_csv("dataset/test/test_source1.tsv", sep="\t", dtype=str, keep_default_na=False).set_index("entity_id")["country"]
    by = pd.Series(drop).groupby(s1c.reindex(acc["s1_id"]).to_numpy()).agg(["sum", "size"])
    log(f"veto delta={a.delta}: dropped {int(drop.sum())} of {len(acc)} accepted pairs; by country "
        f"{ {k: (int(v['sum']), round(v['sum'] / v['size'], 4)) for k, v in by.iterrows()} }")
    kept = acc[~drop]
    os.makedirs(a.out, exist_ok=True)
    matched = kept.sort_values(["s1_id", "id"]).groupby("s1_id")["id"].agg(",".join)
    src = pd.read_csv(f"{a.src}/matching_results.tsv", sep="\t", dtype=str, keep_default_na=False)
    with open(f"{a.out}/matching_results.tsv.tmp", "w") as fm:
        fm.write("source1_entity_id\tmatched_entity_ids\n")
        fm.write("".join(f"{x}\t{matched.get(x, '')}\n" for x in src["source1_entity_id"]))
    os.replace(f"{a.out}/matching_results.tsv.tmp", f"{a.out}/matching_results.tsv")
    shutil.copyfile(f"{a.src}/candidate_pairs.tsv", f"{a.out}/candidate_pairs.tsv")
    kept.to_parquet(f"{a.out}/_accepted.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage1"); s.add_argument("--exp", required=True); s.add_argument("--tag", required=True)
    s.add_argument("--out", default="output")
    b = sub.add_parser("band"); b.add_argument("--exp", required=True); b.add_argument("--tag", required=True)
    f = sub.add_parser("final"); f.add_argument("--exp", required=True); f.add_argument("--tag", required=True)
    f.add_argument("--band", required=True); f.add_argument("--out", default="output_band")
    f.add_argument("--outer", default=None, help="outer-band model name, e.g. e5xband2t_o")
    e = sub.add_parser("exclusive"); e.add_argument("--src", required=True); e.add_argument("--out", required=True)
    e.add_argument("--tag", default="e5"); e.add_argument("--ce-weight", type=float, default=None)
    e.add_argument("--drop-margin", type=float, default=None)
    v = sub.add_parser("veto"); v.add_argument("--src", required=True); v.add_argument("--out", required=True)
    v.add_argument("--delta", type=float, default=0.05)
    c = sub.add_parser("ceveto"); c.add_argument("--src", required=True); c.add_argument("--out", required=True)
    c.add_argument("--tag", default="e5"); c.add_argument("--threshold", type=float, required=True)
    c.add_argument("--models", default="A2,B2"); c.add_argument("--namesake-only", action="store_true")
    a = ap.parse_args()
    {"stage1": cmd_stage1, "band": cmd_band, "final": cmd_final, "exclusive": cmd_exclusive, "veto": cmd_veto,
     "ceveto": cmd_ceveto}[a.cmd](a)


if __name__ == "__main__":
    main()
