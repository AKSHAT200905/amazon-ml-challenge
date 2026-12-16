"""Cross-encoder reranker (STRATEGY sec.10 conditional branch, user-approved
2026-09-26): microsoft/mdeberta-v3-base (MIT, 278M params), fine-tuned as a
pair classifier on "name | address" of the S1 record vs the candidate, raw
text (native script kept -- mDeBERTa is multilingual).

Noise patterns: renamed/DBA businesses, cross-script names, abbreviation and
landmark-style addresses -- pairs where the string features and the
bi-encoder cosine disagree or are all mediocre (the 0.041 gap between E5's
oracle 0.9845 and its 0.943).

Leakage control (GUIDELINES.md sec.3 rule 5): two models, cross-fitted by fold
group. Model A trains on folds {0,1,2} and scores folds {3,4}; model B trains
on {3,4} and scores {0,1,2}. So every train score is out-of-fold. Test pairs
get the mean of A and B. The lockbox is never trained on.

Training pairs are taken straight from the blocked candidates (labels joined
here only): every positive, plus the hardest negatives by the max of the
C2/C3/C6 blocker scores, so training can start before the stage-1 model.

  python -u -m src.cross_encoder train --tag e5s --group A
  python -u -m src.cross_encoder score --split train --tag e5s --group A
  python -u -m src.cross_encoder score --split test --tag e5 --group A   (and B)
"""
import argparse
import glob
import math
import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

BASE = "models/mdeberta-v3-base"
GROUPS = {"A": ({"0", "1", "2"}, {"3", "4"}), "B": ({"3", "4"}, {"0", "1", "2"})}
GROUPS.update({"A2": GROUPS["A"], "B2": GROUPS["B"]})   # band-specialised twins (train with --band)
GROUPS.update({"A3": GROUPS["A"], "B3": GROUPS["B"]})   # 2nd band pair: other seed, --epochs 2 (ensemble)
GROUPS.update({"A4": GROUPS["A"], "B4": GROUPS["B"]})   # namesake specialists: band pairs + synthetic twins (--twins)
MAX_LEN = 96
BATCH = 64
LR = 3e-5
NEG_PER_POS = 3
MAX_TRAIN_PAIRS = 900_000
SCORE_BATCH = 512
CKPT_EVERY = 2000          # train steps between crash checkpoints
SCORE_PART = 1_000_000     # scored pairs per saved part file


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _texts(split):
    rec = pd.read_parquet(f"cache/{split}/records.parquet", columns=["entity_id", "name_raw", "addr_raw"])
    t = rec["name_raw"].fillna("").str.strip() + " | " + rec["addr_raw"].fillna("").str.strip()
    return pd.Series(t.to_numpy(), index=rec["entity_id"].to_numpy())


def _candidates(split, tag, cols):
    files = sorted(glob.glob(f"cache/{split}/cand_{tag}/part-*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def build_train_pairs(tag, train_folds, seed=0):
    folds = pd.read_parquet("cache/train/folds.parquet")
    fold_of = folds.set_index("s1_id")["fold"]
    c = _candidates("train", tag, ["s1_id", "cand_id", "score_c2", "score_c3", "score_c6", "ch_c1"])
    c = c[c["s1_id"].map(fold_of).isin(train_folds)]
    lab = pd.read_parquet("cache/train/labels.parquet").rename(columns={"true_id": "cand_id"})
    lab["label"] = 1
    c = c.merge(lab, on=["s1_id", "cand_id"], how="left")
    c["label"] = c["label"].fillna(0).astype(np.int8)
    c["hard"] = c[["score_c2", "score_c3", "score_c6"]].max(axis=1).fillna(0) + c["ch_c1"].astype(float)
    pos = c[c["label"] == 1]
    neg = c[c["label"] == 0].sort_values("hard", ascending=False)
    n_neg = min(len(neg), NEG_PER_POS * len(pos))
    # 2/3 hardest negatives + 1/3 random ones, so the model also sees easy cases.
    hard = neg.iloc[: 2 * n_neg // 3]
    easy = neg.iloc[2 * n_neg // 3:].sample(n=min(n_neg - len(hard), len(neg) - len(hard)), random_state=seed)
    pairs = pd.concat([pos, hard, easy]).sample(frac=1, random_state=seed)
    if len(pairs) > MAX_TRAIN_PAIRS:
        pairs = pairs.iloc[:MAX_TRAIN_PAIRS]
    return pairs[["s1_id", "cand_id", "label"]].reset_index(drop=True)


def _encode(tok, a, b):
    return tok(a, b, padding=True, truncation="longest_first", max_length=MAX_LEN, return_tensors="pt")


def build_band_pairs(tag, train_folds, seed=1):
    """Band-specialised training set (models A2/B2): exactly the stage-1
    uncertain-band pairs (cache/train/ce_band_<tag>.parquet) of the training
    fold group, with their labels -- the distribution the CE is used on.
    OOF evidence 26 Sep: 85% of remaining errors sit inside this band."""
    folds = pd.read_parquet("cache/train/folds.parquet").set_index("s1_id")["fold"]
    band = pd.read_parquet(f"cache/train/ce_band_{tag}.parquet")
    band = band[band["s1_id"].map(folds).isin(train_folds)]
    lab = pd.read_parquet("cache/train/labels.parquet").rename(columns={"true_id": "cand_id"})
    band = band.merge(lab.assign(label=1), on=["s1_id", "cand_id"], how="left")
    band["label"] = band["label"].fillna(0).astype(np.int8)
    return band.sample(frac=1, random_state=seed)[["s1_id", "cand_id", "label"]].reset_index(drop=True)


def build_twin_pairs(tag, train_folds, n, seed=11):
    """Synthetic same-city namesake negatives (27 Sep; French failure: same name + city, different street).
    For a true train pair (s, t) of the training fold group: twin text = s's NAME + the address of another S1 with
    the same country + locality (digit-free address segments); in half the twins s's house number replaces the
    first number of that address (only the street differs). (twin, t) is labelled 0."""
    import re
    from src.namesake_veto import _locality
    rng = np.random.default_rng(seed)
    folds = pd.read_parquet("cache/train/folds.parquet").set_index("s1_id")["fold"]
    keep = set(pd.read_parquet(f"cache/train/cand_{tag}/_s1_ids.parquet")["s1_id"])
    r = pd.read_parquet("cache/train/records.parquet", columns=["entity_id", "source", "country", "name_raw", "addr_raw"])
    s1 = r[r["source"] == "S1"].copy()
    s1["loc"] = s1["country"].fillna("") + "|" + s1["addr_raw"].fillna("").map(_locality)
    s1 = s1[s1["addr_raw"].fillna("").str.contains(r"\d") & (s1["loc"].str.len() > 3)]
    by = s1.groupby("loc")["entity_id"].agg(list)
    by = by[by.map(len) > 1]
    s1 = s1.set_index("entity_id")
    lab = pd.read_parquet("cache/train/labels.parquet")
    lab = lab[lab["s1_id"].isin(keep) & lab["s1_id"].map(folds).isin(train_folds) & lab["s1_id"].isin(s1.index)]
    lab = lab[lab["s1_id"].map(s1["loc"]).isin(by.index)]
    t_addr = r.set_index("entity_id")["addr_raw"].fillna("").str.strip()
    lab = lab[lab["true_id"].map(t_addr).str.len() > 0]      # no target address -> twin indistinguishable, skip
    lab = lab.sample(n=min(n, len(lab)), random_state=seed)
    a_text = []
    for sid in lab["s1_id"]:
        cands = by[s1.at[sid, "loc"]]
        y = cands[rng.integers(len(cands))]
        for _ in range(5):
            if y != sid:
                break
            y = cands[rng.integers(len(cands))]
        addr = str(s1.at[y, "addr_raw"])
        if rng.random() < 0.5:
            num = re.search(r"\d+", str(s1.at[sid, "addr_raw"]))
            if num:
                addr = re.sub(r"\d+", num.group(0), addr, count=1)
        a_text.append(f"{str(s1.at[sid, 'name_raw']).strip()} | {addr.strip()}")
    return pd.DataFrame({"s1_id": [f"TWIN-{i}" for i in range(len(lab))], "cand_id": lab["true_id"].to_numpy(),
                         "label": np.zeros(len(lab), np.int8), "a_text": a_text})


def cmd_train(args):
    train_folds, _ = GROUPS[args.group]
    out_dir = f"cache/ce_{args.group}"
    if args.band:
        # epochs > 1: the band pairs repeated with a fresh shuffle per epoch (seeded -> resumable)
        pairs = pd.concat([build_band_pairs(args.tag, train_folds, seed=args.seed + e) for e in range(args.epochs)],
                          ignore_index=True)
    else:
        pairs = build_train_pairs(args.tag, train_folds)
    if args.twins:
        tw = build_twin_pairs(args.tag, train_folds, args.twins, seed=args.seed + 100)
        pairs = pd.concat([pairs, tw], ignore_index=True).sample(frac=1, random_state=args.seed).reset_index(drop=True)
        log(f"added {len(tw)} synthetic same-city twin negatives")
    torch.manual_seed(args.seed)
    texts = _texts("train")
    a = texts.reindex(pairs["s1_id"]).fillna("").to_numpy(object)
    if "a_text" in pairs:                          # synthetic twins carry their own S1-side text
        tw = pairs["a_text"].notna().to_numpy()
        a[tw] = pairs.loc[tw, "a_text"].to_numpy()
    a = a.tolist()
    b = texts.reindex(pairs["cand_id"]).fillna("").tolist()
    y = torch.tensor(pairs["label"].to_numpy(), dtype=torch.float32)
    log(f"group {args.group}: {len(pairs)} train pairs ({int(y.sum())} positive)")

    tok = AutoTokenizer.from_pretrained(BASE)
    # fp32 master weights: the checkpoint is stored in fp16 and transformers 5
    # keeps the stored dtype by default; AdamW on fp16 weights went NaN at step 2
    # (2026-09-26, logs/ce_train_A_nan.log). bf16 is used only inside autocast.
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1, dtype=torch.float32).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = math.ceil(len(pairs) / BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    lossf = torch.nn.BCEWithLogitsLoss()
    model.train()
    # Crash safety (container OOM restarts wipe RAM): checkpoint model +
    # optimizer + scheduler every CKPT_EVERY steps on the shared disk; the pair
    # order is seed-deterministic, so a resumed run continues the same epoch.
    os.makedirs(out_dir, exist_ok=True)
    ckpt = f"{out_dir}/_train_ckpt.pt"
    start = 0
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location="cuda", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start = st["step"]
        log(f"resumed from step {start}")
    t0 = time.time()
    for step in range(start, steps):
        sl = slice(step * BATCH, (step + 1) * BATCH)
        enc = _encode(tok, a[sl], b[sl]).to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**enc).logits.squeeze(-1)
        loss = lossf(logits.float(), y[sl].cuda())
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step} -- aborting (checkpoint left untouched)")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % 500 == 0 or step == steps - 1:
            rate = (step + 1 - start) * BATCH / (time.time() - t0)
            log(f"  step {step+1}/{steps} loss={loss.item():.4f} {rate:.0f} pairs/s "
                f"eta {(steps-step-1)*BATCH/max(rate,1)/60:.0f} min")
        if (step + 1) % CKPT_EVERY == 0 and step + 1 < steps:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step + 1}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    log(f"saved {out_dir} in {time.time()-t0:.0f}s")


@torch.inference_mode()
def score_pairs(model_dir, pairs, texts, part_dir):
    """Scores in length-sorted order; every SCORE_PART pairs are saved to
    part_dir as (row, ce_logit), so a crash loses at most one part."""
    os.makedirs(part_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).cuda().eval().to(torch.bfloat16)
    a = texts.reindex(pairs["s1_id"]).fillna("").to_numpy()
    b = texts.reindex(pairs["cand_id"]).fillna("").to_numpy()
    order = np.argsort([len(x) + len(y) for x, y in zip(a, b)], kind="stable")
    t0, done = time.time(), 0
    for pi, p0 in enumerate(range(0, len(order), SCORE_PART)):
        path = f"{part_dir}/part-{pi:04d}.parquet"
        if os.path.exists(path):
            continue
        rows = order[p0: p0 + SCORE_PART]
        s = np.empty(len(rows), dtype=np.float32)
        for i in range(0, len(rows), SCORE_BATCH):
            idx = rows[i: i + SCORE_BATCH]
            enc = _encode(tok, a[idx].tolist(), b[idx].tolist()).to("cuda")
            s[i: i + len(idx)] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
        pd.DataFrame({"row": rows, "ce_logit": s}).to_parquet(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        done += len(rows)
        log(f"  part {pi}: {p0+len(rows)}/{len(order)} ({done/(time.time()-t0):.0f}/s this run)")
    parts = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{part_dir}/part-*.parquet"))])
    out = np.full(len(pairs), np.nan, dtype=np.float32)
    out[parts["row"].to_numpy()] = parts["ce_logit"].to_numpy()
    assert not np.isnan(out).any(), "missing scored parts"
    return out


def cmd_score(args):
    """Scores the pairs listed in cache/{split}/ce_band_{tag}.parquet (s1_id,
    cand_id) -- the band is chosen by the stage-2 driver. Train: only the fold
    group this model did NOT train on. Test: every band pair."""
    band = pd.read_parquet(f"cache/{args.split}/ce_band_{args.tag}.parquet")
    if args.split == "train":
        _, score_folds = GROUPS[args.group]
        fold_of = pd.read_parquet("cache/train/folds.parquet").set_index("s1_id")["fold"]
        band = band[band["s1_id"].map(fold_of).isin(score_folds)]
    band = band.reset_index(drop=True)
    log(f"{args.split}/{args.group}: scoring {len(band)} band pairs")
    s = score_pairs(f"cache/ce_{args.group}", band, _texts(args.split),
                    part_dir=f"cache/{args.split}/_ce_parts_{args.tag}_{args.group}")
    out = band[["s1_id", "cand_id"]].copy()
    out["ce_logit"] = s
    out.to_parquet(f"cache/{args.split}/ce_scores_{args.tag}_{args.group}.parquet", index=False)
    log("done")


def cmd_band(args):
    """Uncertain band = stage-1 calibrated p in [lo, hi]: where the string
    features disagree, which is what the cross-encoder is for. Train: stage-1
    OOF (non-lockbox). Test: stage-1 test scores."""
    src = f"cache/train/oof_{args.exp}.parquet" if args.split == "train" else f"cache/test/scores_{args.exp}.parquet"
    sc = pd.read_parquet(src, columns=["s1_id", "cand_id", "p_cal"])
    band = sc[(sc["p_cal"] >= args.lo) & (sc["p_cal"] <= args.hi)][["s1_id", "cand_id"]]
    out = f"cache/{args.split}/ce_band_{args.tag}.parquet"
    band.to_parquet(out, index=False)
    log(f"{out}: {len(band)} of {len(sc)} pairs in [{args.lo}, {args.hi}]")


def main():
    torch.set_num_threads(1)  # the 3 CPUs belong to the blocking/feature pipeline
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--tag", required=True); t.add_argument("--group", required=True)
    t.add_argument("--band", action="store_true", help="train on the stage-1 band pairs only (use with --group A2 / B2)")
    t.add_argument("--seed", type=int, default=1); t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--twins", type=int, default=0, help="add N synthetic same-city namesake negatives")
    s = sub.add_parser("score"); s.add_argument("--split", required=True); s.add_argument("--tag", required=True)
    s.add_argument("--group", required=True)
    b = sub.add_parser("band"); b.add_argument("--split", required=True); b.add_argument("--tag", required=True)
    b.add_argument("--exp", required=True); b.add_argument("--lo", type=float, default=0.02)
    b.add_argument("--hi", type=float, default=0.98)
    a = ap.parse_args()
    {"train": cmd_train, "score": cmd_score, "band": cmd_band}[a.cmd](a)


if __name__ == "__main__":
    main()
