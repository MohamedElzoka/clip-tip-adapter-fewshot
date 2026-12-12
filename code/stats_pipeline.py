"""Paired statistics for the CLIP few-shot study, computed from saved per-image predictions.

Streaming, low-memory version: one (backbone, dataset) file at a time, compact arrays,
and a class-clustered paired bootstrap done by multinomial class-counts so it is exact
and fast.

Input: predictions_*.csv.gz with columns
    dataset, backbone, method, shots, seed, image_idx, y_true, y_pred

Outputs (in --out-dir):
    table_main.csv        mean/sd per dataset, backbone, method, shots (primary / replication / all)
    tests_mcnemar.csv     paired McNemar (exact binomial) per comparison, seed 0
    tests_bootstrap.csv   class-clustered paired bootstrap CI and p per comparison, seed 0
    tests_holm.csv        Holm correction within each (backbone, comparison) family
    lodo_<backbone>.csv   leave-one-dataset-out regression of 16-shot gain on zero-shot accuracy
"""

import argparse, csv, glob, gzip, json, math, os, sys, collections
import numpy as np

PAIRS = [
    ("tip_adapter", "zeroshot_t10"),
    ("tip_adapter_f", "tip_adapter"),
    ("linear_probe", "tip_adapter_f"),
    ("knn_cosine", "tip_adapter"),
    ("linear_probe", "zeroshot_t10"),
    ("coop", "zeroshot_t10"),
    ("coop", "tip_adapter_f"),
]


def read_file(path):
    """(method, shots, seed) -> (image_idx, y_true, y_pred) arrays, ordered by image_idx.

    The expected dataset/backbone come from the file name, and rows that do not match
    are dropped (a run that dies mid-dataset can leave rows in the next file written).
    """
    base = os.path.basename(path)
    stem = base[len("predictions_"):-len(".csv.gz")]
    backbone, _, dataset = stem.partition("_")
    counts = collections.Counter()
    meta = {"dataset": dataset, "backbone": backbone}
    skipped = 0
    with gzip.open(path, "rt") as f:
        for d in csv.DictReader(f):
            if d["dataset"] != dataset or d["backbone"] != backbone:
                skipped += 1
                continue
            k = (d["method"], int(d["shots"]), int(d["seed"]))
            counts[k] += 1
    if skipped:
        meta["skipped_rows"] = skipped
    if not counts:
        return meta, {}
    arrays = {k: (np.empty(n, np.int32), np.empty(n, np.int16), np.empty(n, np.int16))
              for k, n in counts.items()}
    pos = collections.Counter()
    with gzip.open(path, "rt") as f:
        for d in csv.DictReader(f):
            if d["dataset"] != dataset or d["backbone"] != backbone:
                continue
            k = (d["method"], int(d["shots"]), int(d["seed"]))
            p = pos[k]
            ai, ay, ap = arrays[k]
            ai[p] = int(d["image_idx"]); ay[p] = int(d["y_true"]); ap[p] = int(d["y_pred"])
            pos[k] = p + 1
    out = {}
    for k, (ai, ay, ap) in arrays.items():
        o = np.argsort(ai, kind="stable")
        out[k] = (ai[o], ay[o], ap[o])
    return meta, out


def mcnemar_exact(b, c):
    """Two-sided exact McNemar on discordant counts b and c.

    Binomial tail in log space so it stays exact for large discordant counts.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half_n = n * math.log(0.5)
    acc = None
    for i in range(0, k + 1):
        lg = (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)) + log_half_n
        if acc is None:
            acc = lg
        else:
            hi, lo = (acc, lg) if acc >= lg else (lg, acc)
            acc = hi + math.log1p(math.exp(lo - hi))
    p = 2.0 * math.exp(acc)
    return min(1.0, p)


def class_counts(yt, yp, classes):
    """Per-class correct counts and class sizes, aligned to a fixed class list."""
    inv = np.searchsorted(classes, yt)
    size = np.bincount(inv, minlength=len(classes)).astype(np.float64)
    corr = np.bincount(inv, weights=(yt == yp).astype(np.float64), minlength=len(classes))
    return corr, size


def holm(pvals):
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    adj = [0.0] * n
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (n - rank) * pvals[i])
        running = max(running, val)
        adj[i] = running
    return adj


def lodo_regression(table_rows, backbone="vit-b32", gain_method="tip_adapter_f", base_shots=16,
                    base_method="zeroshot_t10", out_path=None):
    rows_bb = [r for r in table_rows if r["backbone"] == backbone and r.get("split", "all") == "all"]
    zs = {r["dataset"]: float(r["mean_top1"]) for r in rows_bb
          if r["method"] == base_method and int(r["shots"]) == 0}
    gain = {r["dataset"]: float(r["mean_top1"]) - zs[r["dataset"]] for r in rows_bb
            if r["method"] == gain_method and int(r["shots"]) == base_shots and r["dataset"] in zs}
    keys = [k for k in zs if k in gain and not math.isnan(gain[k])]
    if len(keys) < 4:
        print("lodo: not enough datasets for", backbone, sorted(keys))
        return []
    rows = []
    for held in keys:
        train = [k for k in keys if k != held]
        x = np.array([zs[k] for k in train]); y = np.array([gain[k] for k in train])
        A = np.vstack([x, np.ones_like(x)]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = coef[0] * zs[held] + coef[1]
        rows.append(dict(held_out=held, zeroshot=round(zs[held], 3), observed_gain=round(gain[held], 3),
                         predicted_gain=round(float(pred), 3), error=round(float(pred - gain[held]), 3),
                         slope=round(float(coef[0]), 4), intercept=round(float(coef[1]), 4),
                         n_train=len(train)))
    obs = np.array([r["observed_gain"] for r in rows]); prd = np.array([r["predicted_gain"] for r in rows])
    ss_res = float(((obs - prd) ** 2).sum()); ss_tot = float(((obs - obs.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    x = np.array([zs[k] for k in keys]); y = np.array([gain[k] for k in keys])
    r = float(np.corrcoef(x, y)[0, 1])
    print(f"lodo {backbone} {gain_method}({base_shots}) vs {base_method}: pooled OOS R2 = {r2:.3f}, in-sample r = {r:.3f}, n={len(keys)}")
    if out_path:
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["pooled_r2_oos", "in_sample_r"])
            w.writeheader()
            for row in rows:
                row2 = dict(row); row2["pooled_r2_oos"] = round(r2, 4); row2["in_sample_r"] = round(r, 4)
                w.writerow(row2)
        print("wrote", out_path)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    paths = sorted(glob.glob(os.path.join(args.pred_dir, "predictions_*.csv.gz")))
    if not paths:
        print("no prediction files in", args.pred_dir); sys.exit(1)

    table_rows, mcn, boot = [], [], []
    for p in paths:
        meta, cond = read_file(p)
        if not cond:
            print("empty", os.path.basename(p)); continue
        ds, bb = meta["dataset"], meta["backbone"]
        print(f"-- {bb}/{ds}: {len(cond)} conditions"
              + (f" (skipped {meta['skipped_rows']} rows of another dataset)" if meta.get("skipped_rows") else ""))

        # ---- one fixed class list per file, so every condition aligns
        classes = np.unique(np.concatenate([c[1] for c in cond.values()]))
        n_classes = len(classes)
        n_img_mode = collections.Counter(len(c[1]) for c in cond.values()).most_common(1)[0][0]

        # ---- table: per-condition accuracy, aggregated over seeds
        acc = collections.defaultdict(dict)
        cc = {}
        dropped = 0
        for (m, sh, sd), (ai, yt, yp) in cond.items():
            if len(yt) != n_img_mode:
                dropped += 1
                continue
            acc[(m, sh)][sd] = float((yt == yp).mean() * 100.0)
            cc[(m, sh, sd)] = class_counts(yt, yp, classes)
        if dropped:
            print(f"   dropped {dropped} partial conditions (n_images != {n_img_mode})")
        for (m, sh), per_seed in sorted(acc.items()):
            for split in ("primary", "replication", "all"):
                v = [a for sd, a in sorted(per_seed.items())
                     if split == "all" or (sd < 3) == (split == "primary")]
                if not v:
                    continue
                sd_ = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
                table_rows.append(dict(dataset=ds, backbone=bb, method=m, shots=sh, split=split,
                                       mean_top1=round(float(np.mean(v)), 4), sd_top1=round(sd_, 4),
                                       n_seeds=len(v), n_images=n_img_mode))

        # ---- paired tests on seed 0 (same images, same support seed)
        _, size = next(iter(cc.values()))
        rs = np.random.RandomState(2026)
        C = rs.multinomial(n_classes, np.full(n_classes, 1.0 / n_classes), size=args.boot).astype(np.float64)
        denom = C @ size
        def ckey(m, sh):
            return (m, 0, 0) if m.startswith("zeroshot") else (m, sh, 0)

        shots_present = sorted({sh for (m, sh, sd) in cond if sh > 0})
        for sh in shots_present:
            for a, b in PAIRS:
                ka, kb = ckey(a, sh), ckey(b, sh)
                if ka not in cond or kb not in cond or ka not in cc or kb not in cc:
                    continue
                ia, yta, pa = cond[ka]; ib, ytb, pb = cond[kb]
                if len(yta) != len(ytb) or not np.array_equal(yta, ytb):
                    continue
                ca, cb = (pa == yta), (pb == ytb)
                b01 = int(np.sum(~ca & cb)); b10 = int(np.sum(ca & ~cb))
                p_mc = mcnemar_exact(b01, b10)
                mcn.append(dict(dataset=ds, backbone=bb, shots=sh, a=a, b=b,
                                acc_a=round(float(ca.mean() * 100), 4), acc_b=round(float(cb.mean() * 100), 4),
                                n_a_only=b10, n_b_only=b01, p=round(p_mc, 8)))
                corr_a, _ = cc[ka]; corr_b, _ = cc[kb]
                diff = (C @ (corr_a - corr_b)) / denom * 100.0
                obs = float((corr_a.sum() - corr_b.sum()) / size.sum() * 100.0)
                lo, hi = np.percentile(diff, [2.5, 97.5])
                centred = diff - obs
                p_bs = max(float((np.abs(centred) >= abs(obs)).mean()), 1.0 / args.boot)
                boot.append(dict(dataset=ds, backbone=bb, shots=sh, a=a, b=b,
                                 diff_pp=round(obs, 4), ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
                                 p=round(p_bs, 6), n_boot=args.boot, n_classes=n_classes))

    def write_csv(name, data, out_dir=None):
        out_dir = out_dir or args.out_dir
        if not data:
            print("skip", name); return
        with open(os.path.join(out_dir, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            for r in data:
                w.writerow(r)
        print("wrote", name, len(data), "rows")

    write_csv("table_main.csv", table_rows)
    write_csv("tests_mcnemar.csv", mcn)
    write_csv("tests_bootstrap.csv", boot)

    fam = collections.defaultdict(list)
    for r in mcn:
        fam[(r["backbone"], r["a"], r["b"])].append(r)
    out = []
    for key, rs_ in fam.items():
        adj = holm([r["p"] for r in rs_])
        for r, p_adj in zip(rs_, adj):
            r2 = dict(r); r2["p_holm"] = round(p_adj, 8); r2["family_size"] = len(rs_)
            out.append(r2)
    out.sort(key=lambda r: (r["backbone"], r["a"], r["b"], r["dataset"], r["shots"]))
    write_csv("tests_holm.csv", out)
    if out:
        sig = sum(1 for r in out if r["p_holm"] < 0.05)
        print(f"holm: {sig} of {len(out)} comparisons significant at 0.05")

    for backbone in sorted({r["backbone"] for r in table_rows}):
        lodo_regression(table_rows, backbone=backbone,
                        out_path=os.path.join(args.out_dir, f"lodo_{backbone}.csv"))


if __name__ == "__main__":
    main()
