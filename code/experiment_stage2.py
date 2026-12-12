"""CLIP few-shot adaptation study, stage-2 experiment.

Covers, in priority order:
  1. per-image predictions for every condition (so paired tests can be run offline)
  2. extra baselines on the same frozen features: linear probe, kNN (no text branch)
  3. ablations / sensitivity: alpha, beta, fine-tuning epochs, template count, support-pool size
  4. backbones: ViT-B/32, ViT-B/16 (all datasets), ViT-L/14 (two datasets)
  5. shots 1..32, with a support pool of 64 per class so 32 is reachable with distinct draws
  6. per-condition wall clock and inference latency

Everything is written incrementally, so a crash keeps earlier work.
"""

import os, sys, json, time, random, re, traceback, csv, gzip, collections, platform
os.environ["TQDM_DISABLE"] = "1"
try:
    import tqdm as _tqdm
    class _SilentTqdm(_tqdm.tqdm):
        def __init__(self, *a, **k):
            k["disable"] = True
            super().__init__(*a, **k)
    _tqdm.tqdm = _SilentTqdm
    _tqdm.std.tqdm = _SilentTqdm
except Exception:
    pass

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from transformers import CLIPModel, CLIPProcessor

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content/cliprun"
os.makedirs(OUT, exist_ok=True)
DATA_DIR = "/tmp/clipdata"      # kept out of the kernel output on purpose
os.makedirs(DATA_DIR, exist_ok=True)
PRED_DIR = os.path.join(OUT, "predictions")
os.makedirs(PRED_DIR, exist_ok=True)

MINI = False   # pre-flight mode: tiny slice, one backbone, no ablations
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONES = {
    "vit-b32": "openai/clip-vit-base-patch32",
    "vit-b16": "openai/clip-vit-base-patch16",
    "vit-l14": "openai/clip-vit-large-patch14",
}
DATASETS = ["cifar10", "cifar100", "dtd", "eurosat", "pets", "flowers102", "caltech101", "gtsrb", "imagenette"]
L14_DATASETS = ["cifar100", "eurosat"]      # only these two for the large backbone
SHOTS = [1, 2, 4, 8, 16, 32]
SEEDS = [0, 1, 2, 3, 4, 5]   # 0-2 primary analysis, 3-5 independent replication
N_TEST_MAX = 2000
POOL_MAX = 64                                # per class, so 32 shots can draw distinct sets
BETA, ALPHA = 5.5, 1.0
FT_EPOCHS, FT_LR, FT_WD = 20, 1e-3, 1e-4
TEMPLATES = [
    "a photo of a {}.", "a photo of the {}.", "a photo of a small {}.", "a photo of a large {}.",
    "a close-up photo of a {}.", "a bright photo of a {}.", "a cropped photo of a {}.",
    "a photo of a {} in the scene.", "a photo of one {}.", "itap of a {}.",
]
# Official Oxford-102 category names (cat_to_name.json), embedded so the prompts never depend on a
# file path inside the dataset download. Source: raw.githubusercontent.com/ktamer/oxford_flower/master/cat_to_name.json
FLOWERS102_NAMES = {
    "1": "pink primrose", "2": "hard-leaved pocket orchid", "3": "canterbury bells", "4": "sweet pea",
    "5": "english marigold", "6": "tiger lily", "7": "moon orchid", "8": "bird of paradise",
    "9": "monkshood", "10": "globe thistle", "11": "snapdragon", "12": "colt's foot", "13": "king protea",
    "14": "spear thistle", "15": "yellow iris", "16": "globe-flower", "17": "purple coneflower",
    "18": "peruvian lily", "19": "balloon flower", "20": "giant white arum lily", "21": "fire lily",
    "22": "pincushion flower", "23": "fritillary", "24": "red ginger", "25": "grape hyacinth",
    "26": "corn poppy", "27": "prince of wales feathers", "28": "stemless gentian", "29": "artichoke",
    "30": "sweet william", "31": "carnation", "32": "garden phlox", "33": "love in the mist",
    "34": "mexican aster", "35": "alpine sea holly", "36": "ruby-lipped cattleya", "37": "cape flower",
    "38": "great masterwort", "39": "siam tulip", "40": "lenten rose", "41": "barbeton daisy",
    "42": "daffodil", "43": "sword lily", "44": "poinsettia", "45": "bolero deep blue", "46": "wallflower",
    "47": "marigold", "48": "buttercup", "49": "oxeye daisy", "50": "common dandelion", "51": "petunia",
    "52": "wild pansy", "53": "primula", "54": "sunflower", "55": "pelargonium", "56": "bishop of llandaff",
    "57": "gaura", "58": "geranium", "59": "orange dahlia", "60": "pink-yellow dahlia",
    "61": "cautleya spicata", "62": "japanese anemone", "63": "black-eyed susan", "64": "silverbush",
    "65": "californian poppy", "66": "osteospermum", "67": "spring crocus", "68": "bearded iris",
    "69": "windflower", "70": "tree poppy", "71": "gazania", "72": "azalea", "73": "water lily",
    "74": "rose", "75": "thorn apple", "76": "morning glory", "77": "passion flower", "78": "lotus lotus",
    "79": "toad lily", "80": "anthurium", "81": "frangipani", "82": "clematis", "83": "hibiscus",
    "84": "columbine", "85": "desert-rose", "86": "tree mallow", "87": "magnolia", "88": "cyclamen",
    "89": "watercress", "90": "canna lily", "91": "hippeastrum", "92": "bee balm", "93": "ball moss",
    "94": "foxglove", "95": "bougainvillea", "96": "camellia", "97": "mallow", "98": "mexican petunia",
    "99": "bromelia", "100": "blanket flower", "101": "trumpet creeper", "102": "blackberry lily"
}

GTSRB_CLASSES = [
    "speed limit 20 km/h", "speed limit 30 km/h", "speed limit 50 km/h", "speed limit 60 km/h",
    "speed limit 70 km/h", "speed limit 80 km/h", "end of speed limit 80 km/h", "speed limit 100 km/h",
    "speed limit 120 km/h", "no passing", "no passing for heavy vehicles", "right-of-way at intersection",
    "priority road", "yield", "stop", "no vehicles", "trucks prohibited", "no entry",
    "general caution", "dangerous curve left", "dangerous curve right", "double curve",
    "bumpy road", "slippery road", "road narrows right", "road work", "traffic signals",
    "pedestrians", "children crossing", "bicycles crossing", "beware ice or snow", "wild animals crossing",
    "end speed and passing limits", "turn right ahead", "turn left ahead", "ahead only",
    "go straight or right", "go straight or left", "keep right", "keep left",
    "roundabout mandatory", "end of no passing", "end of no passing heavy vehicles",
]
EUROSAT_CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
                   "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]

PRED_ROWS = []      # buffered, flushed per dataset
SUMMARY_ROWS = []
TIMING_ROWS = []


def log(*a):
    print(" ".join(str(x) for x in a), flush=True)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def clean_name(n):
    n = str(n).replace("_", " ").strip()
    n = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n)
    return n.lower()


def tfm():
    return transforms.Compose([
        transforms.Lambda(lambda im: im.convert("RGB")),
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
IMAGENETTE_NAMES = {
    "n01440764": "tench", "n02102040": "english springer", "n02979186": "cassette player",
    "n03000684": "chain saw", "n03028079": "church", "n03394916": "french horn",
    "n03417042": "garbage truck", "n03425413": "gas pump", "n03445777": "golf ball",
    "n03888257": "parachute",
}


def _imagenette(root, t):
    """ImageNet subset (Imagenette-320). Downloaded once, extracted under root."""
    import tarfile, urllib.request
    base = os.path.join(root, "imagenette2-320")
    if not os.path.isdir(base):
        os.makedirs(root, exist_ok=True)
        tar_path = os.path.join(root, "imagenette2-320.tgz")
        if not os.path.isfile(tar_path):
            log("downloading imagenette (~1.4 GB)")
            urllib.request.urlretrieve(IMAGENETTE_URL, tar_path)
        with tarfile.open(tar_path) as tf:
            tf.extractall(root)
    tr = datasets.ImageFolder(os.path.join(base, "train"), transform=t)
    te = datasets.ImageFolder(os.path.join(base, "val"), transform=t)
    # map synset folder names to readable class names
    syn = tr.classes
    readable = [IMAGENETTE_NAMES.get(s, s) for s in syn]
    tr.classes = readable; te.classes = readable
    return tr, te


def flowers_class_names(root):
    """Flowers102 ships cat_to_name.json somewhere under the download root; find it rather than guess."""
    import json as _json, glob as _glob
    cands = sorted(_glob.glob(os.path.join(root, "**", "cat_to_name.json"), recursive=True))
    for p in cands:
        try:
            d = _json.load(open(p))
            names = [d[str(i)] for i in range(1, len(d) + 1)]
            log(f"flowers102: {len(names)} class names from {p} (e.g. {names[:3]})")
            return names
        except Exception as e:
            log("flowers102: could not read", p, repr(e))
    log("WARNING flowers102: cat_to_name.json not found; text prompts will be meaningless")
    return [f"class {i}" for i in range(102)]


def class_names_of(ds):
    if isinstance(ds, torch.utils.data.Subset):
        return class_names_of(ds.dataset)
    if hasattr(ds, "classes") and ds.classes is not None and not str(ds.classes[0]).isdigit():
        return [str(c) for c in ds.classes]
    if hasattr(ds, "categories"):
        return [str(c) for c in ds.categories]
    if hasattr(ds, "class_to_idx"):
        return [k for k, _ in sorted(ds.class_to_idx.items(), key=lambda kv: kv[1])]
    y = get_labels(ds)
    log("WARNING deriving generic class names for", type(ds).__name__)
    return [f"class {i}" for i in range(int(np.max(y)) + 1)]


def get_labels(ds):
    if isinstance(ds, torch.utils.data.Subset):
        return np.asarray(get_labels(ds.dataset))[np.asarray(ds.indices)]
    for attr in ("_labels", "targets", "labels", "y"):
        v = getattr(ds, attr, None)
        if v is not None:
            return np.asarray(v)
    return np.asarray([int(y) for _, y in ds])


def build(name):
    root = DATA_DIR
    t = tfm()
    if name == "cifar10":
        return datasets.CIFAR10(root, True, download=True, transform=t), datasets.CIFAR10(root, False, download=True, transform=t)
    if name == "cifar100":
        return datasets.CIFAR100(root, True, download=True, transform=t), datasets.CIFAR100(root, False, download=True, transform=t)
    if name == "dtd":
        return datasets.DTD(root, split="train", download=True, transform=t), datasets.DTD(root, split="test", download=True, transform=t)
    if name == "pets":
        return datasets.OxfordIIITPet(root, split="trainval", download=True, transform=t), datasets.OxfordIIITPet(root, split="test", download=True, transform=t)
    if name == "eurosat":
        full = datasets.EuroSAT(root, download=True, transform=t)
        y = get_labels(full)
        idx = np.random.RandomState(1234).permutation(len(y))
        cut = int(0.8 * len(y))
        return (torch.utils.data.Subset(full, idx[:cut].tolist()),
                torch.utils.data.Subset(datasets.EuroSAT(root, download=True, transform=t), idx[cut:].tolist()))
    if name == "flowers102":
        return (datasets.Flowers102(root, split="train", download=True, transform=t),
                datasets.Flowers102(root, split="test", download=True, transform=t))
    if name == "caltech101":
        full = datasets.Caltech101(root, download=True, transform=t)
        y = get_labels(full)
        rs = np.random.RandomState(4321)
        tr_idx, te_idx = [], []
        for c in np.unique(y):
            ci = np.where(y == c)[0].copy(); rs.shuffle(ci)
            cut = max(1, int(0.7 * len(ci)))
            tr_idx.extend(ci[:cut].tolist()); te_idx.extend(ci[cut:].tolist())
        return torch.utils.data.Subset(full, tr_idx), torch.utils.data.Subset(full, te_idx)
    if name == "gtsrb":
        return (datasets.GTSRB(root, split="train", download=True, transform=t),
                datasets.GTSRB(root, split="test", download=True, transform=t))
    if name == "imagenette":
        tr, te = _imagenette(root, t)
        return tr, te
    raise ValueError(name)


def _proj(out, proj, dim):
    x = out if torch.is_tensor(out) else getattr(out, "pooler_output", None)
    if x is None:
        raise RuntimeError("unexpected feature output %r" % type(out))
    if x.shape[-1] != dim:
        x = proj(x)
    return x


def extract(model, ds, dtype, dim, bs=128, label=""):
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=0, shuffle=False)
    feats, labs = [], []
    t0 = time.time(); n = 0
    with torch.no_grad():
        for x, y in dl:
            x = x.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE, dtype=dtype, enabled=(DEVICE == "cuda")):
                f = _proj(model.get_image_features(pixel_values=x), model.visual_projection, dim)
            feats.append(F.normalize(f.float(), dim=-1).cpu())
            labs.append(torch.as_tensor(y)); n += len(y)
    dt = time.time() - t0
    log(f"  extracted {n} images in {dt:.1f}s ({n/dt:.0f} img/s) {label}")
    return torch.cat(feats), torch.cat(labs).numpy(), dt, n


def text_feats(model, processor, names, dtype, dim, n_templates=10):
    out = []
    with torch.no_grad():
        for i in range(0, len(names), 64):
            chunk = names[i:i + 64]
            embs = []
            for tpl in TEMPLATES[:n_templates]:
                toks = processor(text=[tpl.format(c) for c in chunk], return_tensors="pt",
                                 padding=True, truncation=True).to(DEVICE)
                with torch.autocast(device_type=DEVICE, dtype=dtype, enabled=(DEVICE == "cuda")):
                    e = _proj(model.get_text_features(**toks), model.text_projection, dim)
                embs.append(F.normalize(e.float(), dim=-1))
            out.append(F.normalize(torch.stack(embs).mean(0), dim=-1).cpu())
    return torch.cat(out)


def acc(pred, y):
    return float((np.asarray(pred) == np.asarray(y)).mean() * 100.0)


def tip_adapter(test_f, s_f, s_y, n_classes, clip_test, beta=BETA, alpha=ALPHA):
    aff = torch.exp(-beta * (1 - test_f @ s_f.T))
    values = F.one_hot(torch.as_tensor(s_y), n_classes).float()
    return clip_test + alpha * aff @ values


def tip_adapter_f(test_f, s_f, s_y, n_classes, clip_sup, clip_test, seed, epochs=FT_EPOCHS,
                  beta=BETA, alpha=ALPHA):
    seed_all(seed)
    keys = torch.nn.Parameter(s_f.clone())
    values = F.one_hot(torch.as_tensor(s_y), n_classes).float()
    yt = torch.as_tensor(s_y)
    opt = torch.optim.Adam([keys], lr=FT_LR, weight_decay=FT_WD)
    for _ in range(epochs):
        k = F.normalize(keys, dim=-1)
        aff = torch.exp(-beta * (1 - s_f @ k.T))
        loss = F.cross_entropy(alpha * aff @ values + clip_sup, yt)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        k = F.normalize(keys, dim=-1)
        aff = torch.exp(-beta * (1 - test_f @ k.T))
        return alpha * aff @ values + clip_test


def linear_probe(s_f, s_y, test_f, n_classes):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
    clf.fit(s_f.numpy(), s_y)
    return clf.predict_proba(test_f.numpy())


def knn_cosine(s_f, s_y, test_f, n_classes, k=16):
    sim = (test_f @ s_f.T).numpy()
    k = min(k, sim.shape[1])
    idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    out = np.zeros((sim.shape[0], n_classes))
    for i in range(sim.shape[0]):
        w = sim[i, idx[i]]
        for j, lab in zip(idx[i], s_y[idx[i]]):
            out[i, lab] += sim[i, j]
    return out


def coop_prepare(processor, names):
    """Token ids for the class suffix of a CoOp prompt: [SOT] [ctx x n_ctx] <class tokens> [EOT]."""
    tok = processor.tokenizer
    sot = tok.bos_token_id
    eot = tok.eos_token_id
    seqs = [tok(f"{n}.", add_special_tokens=False).input_ids for n in names]
    L = max(len(t) for t in seqs)
    suf = torch.full((len(names), L + 1), eot, dtype=torch.long)
    mask = torch.zeros((len(names), L + 1))
    eot_pos = []
    for i, t in enumerate(seqs):
        suf[i, :len(t)] = torch.as_tensor(t)
        suf[i, len(t)] = eot
        mask[i, :len(t) + 1] = 1.0
        eot_pos.append(len(t))
    return sot, suf, mask, torch.as_tensor(eot_pos)


def coop_text_feats(model, ctx, sot, suf, mask, eot_pos, dim):
    tok_emb = model.text_model.embeddings.token_embedding
    pos_w = model.text_model.embeddings.position_embedding.weight
    C = suf.shape[0]
    sot_e = tok_emb(torch.full((C, 1), sot, dtype=torch.long, device=DEVICE))
    ctx_e = ctx.unsqueeze(0).expand(C, -1, -1)
    suf_e = tok_emb(suf.to(DEVICE))
    x = torch.cat([sot_e, ctx_e, suf_e], dim=1)
    x = x + pos_w[:x.shape[1]].unsqueeze(0)
    am = torch.cat([torch.ones(C, 1 + ctx.shape[0], device=DEVICE), mask.to(DEVICE)], dim=1)
    seq = x.shape[1]
    neg = torch.finfo(x.dtype).min / 2
    causal = torch.full((seq, seq), neg, dtype=x.dtype, device=DEVICE).triu(1).unsqueeze(0).unsqueeze(0)
    pad = (1.0 - am).to(x.dtype)[:, None, None, :] * neg
    attn = causal + pad
    out = model.text_model.encoder(inputs_embeds=x, attention_mask=attn).last_hidden_state
    out = model.text_model.final_layer_norm(out)
    idx = torch.arange(C, device=DEVICE)
    pooled = out[idx, 1 + ctx.shape[0] + eot_pos.to(DEVICE)]
    return F.normalize(model.text_projection(pooled).float(), dim=-1)


def coop_train(model, s_f, s_y, sot, suf, mask, eot_pos, dim, seed, n_ctx=16, epochs=50, lr=2e-3):
    """CoOp: learn n_ctx soft context tokens, frozen image features, frozen text encoder otherwise."""
    seed_all(seed)
    ctx = torch.nn.Parameter(torch.randn(n_ctx, model.text_model.config.hidden_size, device=DEVICE) * 0.02)
    opt = torch.optim.Adam([ctx], lr=lr)
    yt = torch.as_tensor(s_y, device=DEVICE)
    s_gpu = s_f.to(DEVICE)
    for _ in range(epochs):
        tf_ = coop_text_feats(model, ctx, sot, suf, mask, eot_pos, dim)
        loss = F.cross_entropy(100.0 * s_gpu @ tf_.T, yt)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return coop_text_feats(model, ctx, sot, suf, mask, eot_pos, dim).cpu()


def record(dataset, backbone, method, shots, seed, y_true, y_pred, secs, note=""):
    n = len(y_true)
    SUMMARY_ROWS.append(dict(dataset=dataset, backbone=backbone, method=method, shots=shots, seed=seed,
                             top1=round(acc(y_pred, y_true), 4), n_test=n, seconds=round(secs, 3), note=note))
    for i in range(n):
        PRED_ROWS.append((dataset, backbone, method, shots, seed, i, int(y_true[i]), int(y_pred[i])))


def support_sel(po_lab, n_classes, shots, seed, pool_size=None):
    """Support indices for one (shots, seed) condition, or None if any class is short.

    A condition is only comparable if every class contributes the same number of
    support images, so a class that cannot supply `shots` disqualifies the whole
    condition instead of silently shrinking the class set.
    """
    sel = []
    for c in range(n_classes):
        idx = np.where(po_lab == c)[0]
        if pool_size is not None:
            idx = idx[:pool_size]
        if len(idx) < shots:
            return None
        sel.extend(np.random.RandomState(1000 * seed + shots).choice(idx, shots, replace=False).tolist())
    return np.array(sorted(sel))


def flush_predictions(tag):
    if not PRED_ROWS:
        return
    p = os.path.join(PRED_DIR, f"predictions_{tag}.csv.gz")
    with gzip.open(p, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "backbone", "method", "shots", "seed", "image_idx", "y_true", "y_pred"])
        w.writerows(PRED_ROWS)
    log(f"wrote {p} ({len(PRED_ROWS)} rows)")
    PRED_ROWS.clear()


def flush_summary():
    if not SUMMARY_ROWS:
        return
    p = os.path.join(OUT, "summary_all.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(SUMMARY_ROWS[0].keys()))
        w.writeheader()
        for r in SUMMARY_ROWS:
            w.writerow(r)
    log(f"wrote {p} ({len(SUMMARY_ROWS)} rows)")


def flush_timing():
    if not TIMING_ROWS:
        return
    p = os.path.join(OUT, "timing.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(TIMING_ROWS[0].keys()))
        w.writeheader()
        for r in TIMING_ROWS:
            w.writerow(r)
    log(f"wrote {p}")


def run_backbone(tag, model_id, dataset_names):
    log(f"=== backbone {tag} ({model_id}) on {dataset_names}")
    t_load = time.time()
    model = CLIPModel.from_pretrained(model_id).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(model_id)
    load_s = time.time() - t_load
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    dim = model.config.projection_dim
    TIMING_ROWS.append(dict(backbone=tag, item="model_load", seconds=round(load_s, 2), note=model_id))
    log(f"  model loaded in {load_s:.1f}s, projection dim {dim}")

    for ds_name in dataset_names:
        t_ds = time.time()
        try:
            try:
                tr, te = build(ds_name)
                if ds_name == "eurosat":
                    names = [clean_name(c) for c in EUROSAT_CLASSES]
                elif ds_name == "gtsrb":
                    names = [clean_name(c) for c in GTSRB_CLASSES]
                elif ds_name == "flowers102":
                    names = [clean_name(FLOWERS102_NAMES[str(i + 1)]) for i in range(102)]
                    log(f"flowers102: using embedded official names, e.g. {names[:3]}")
                else:
                    names = [clean_name(c) for c in class_names_of(tr)]
                n_classes = len(names)
                tr_y = get_labels(tr); te_y = get_labels(te)
            except Exception as e:
                log("DATASET_FAILED", tag, ds_name, repr(e)); traceback.print_exc(); continue

            rs = np.random.RandomState(7)
            te_idx = np.arange(len(te_y))
            if len(te_idx) > N_TEST_MAX:
                te_idx = np.sort(rs.choice(te_idx, N_TEST_MAX, replace=False))
            te_sub = torch.utils.data.Subset(te, te_idx.tolist())
            te_y_sub = np.asarray(te_y)[te_idx]

            pool_idx = []
            for c in range(n_classes):
                ci = np.where(tr_y == c)[0]
                if len(ci):
                    pool_idx.extend(rs.choice(ci, min(len(ci), POOL_MAX), replace=False).tolist())
            pool_idx = np.array(sorted(pool_idx))
            pool_sub = torch.utils.data.Subset(tr, pool_idx.tolist())

            log(f"== {tag}/{ds_name}: classes={n_classes} test={len(te_y_sub)} pool={len(pool_idx)}")
            te_f, te_lab, dt_te, n_te = extract(model, te_sub, dtype, dim, label=f"{tag}/{ds_name} test")
            po_f, po_lab, dt_po, n_po = extract(model, pool_sub, dtype, dim, label=f"{tag}/{ds_name} pool")
            TIMING_ROWS.append(dict(backbone=tag, item=f"features_test_{ds_name}", seconds=round(dt_te, 2), note=f"{n_te} images"))
            TIMING_ROWS.append(dict(backbone=tag, item=f"features_pool_{ds_name}", seconds=round(dt_po, 2), note=f"{n_po} images"))

            txt10 = text_feats(model, processor, names, dtype, dim, 10)
            txt1 = text_feats(model, processor, names, dtype, dim, 1)
            clip10 = 100.0 * te_f @ txt10.T
            clip1 = 100.0 * te_f @ txt1.T

            zs_check = acc(clip10.argmax(1).numpy(), te_lab)
            if n_classes > 5 and zs_check < 5.0:
                log(f"PROMPT_SANITY_WARNING {tag}/{ds_name}: zero-shot {zs_check:.1f}% with {n_classes} classes - class names or prompts are probably wrong")
            # ---- zero-shot, template ablation
            for nm, cl in (("zeroshot_t10", clip10), ("zeroshot_t1", clip1)):
                t0 = time.time()
                record(ds_name, tag, nm, 0, 0, te_lab, cl.argmax(1).numpy(), time.time() - t0)

            # ---- main sweep
            for shots in SHOTS:
                for seed in SEEDS:
                    sel = support_sel(po_lab, n_classes, shots, seed)
                    if sel is None:
                        log("SKIP incomplete support", ds_name, shots, seed); continue
                    s_f, s_y = po_f[sel], po_lab[sel]
                    clip_sup = 100.0 * s_f @ txt10.T

                    t0 = time.time()
                    pred = tip_adapter(te_f, s_f, s_y, n_classes, clip10).argmax(1).numpy()
                    record(ds_name, tag, "tip_adapter", shots, seed, te_lab, pred, time.time() - t0)

                    t0 = time.time()
                    pred = tip_adapter_f(te_f, s_f, s_y, n_classes, clip_sup, clip10, seed).argmax(1).numpy()
                    record(ds_name, tag, "tip_adapter_f", shots, seed, te_lab, pred, time.time() - t0)

                    t0 = time.time()
                    pred = linear_probe(s_f, s_y, te_f, n_classes).argmax(1)
                    record(ds_name, tag, "linear_probe", shots, seed, te_lab, pred, time.time() - t0)

                    t0 = time.time()
                    pred = knn_cosine(s_f, s_y, te_f, n_classes).argmax(1)
                    record(ds_name, tag, "knn_cosine", shots, seed, te_lab, pred, time.time() - t0)

            # ---- CoOp prompt learning on the same frozen image features
            try:
                sot, suf, cmask, eot_pos = coop_prepare(processor, names)
                for shots in SHOTS:
                    for seed in SEEDS:
                        sel = support_sel(po_lab, n_classes, shots, seed)
                        if sel is None:
                            log("SKIP coop incomplete support", ds_name, shots, seed); continue
                        s_f, s_y = po_f[sel], po_lab[sel]
                        t0 = time.time()
                        tf_ = coop_train(model, s_f, s_y, sot, suf, cmask, eot_pos, dim, seed)
                        pred = (100.0 * te_f @ tf_.T).argmax(1).numpy()
                        record(ds_name, tag, "coop", shots, seed, te_lab, pred, time.time() - t0)
            except Exception as e:
                log("COOP_FAILED", tag, ds_name, repr(e)); traceback.print_exc()

            # ---- ablations at 16 shots (3 seeds each)
            shots = 16
            if MINI:
                flush_predictions(f"{tag}_{ds_name}"); flush_summary(); flush_timing()
                log(f"-- {tag}/{ds_name} done in {time.time()-t_ds:.1f}s (mini, ablations skipped)")
                continue
            for seed in SEEDS:
                sel = support_sel(po_lab, n_classes, shots, seed)
                if sel is None:
                    log("SKIP ablations: support per class <", shots, ds_name, seed); continue
                s_f, s_y = po_f[sel], po_lab[sel]
                clip_sup = 100.0 * s_f @ txt10.T
                for beta in [1.0, 3.0, 10.0, 20.0]:
                    t0 = time.time()
                    pred = tip_adapter(te_f, s_f, s_y, n_classes, clip10, beta=beta).argmax(1).numpy()
                    record(ds_name, tag, f"ablate_beta={beta}", shots, seed, te_lab, pred, time.time() - t0, note=f"beta={beta}")
                for alpha in [0.5, 2.0, 5.0]:
                    t0 = time.time()
                    pred = tip_adapter(te_f, s_f, s_y, n_classes, clip10, alpha=alpha).argmax(1).numpy()
                    record(ds_name, tag, f"ablate_alpha={alpha}", shots, seed, te_lab, pred, time.time() - t0, note=f"alpha={alpha}")
                for ep in [5, 10, 40]:
                    t0 = time.time()
                    pred = tip_adapter_f(te_f, s_f, s_y, n_classes, clip_sup, clip10, seed, epochs=ep).argmax(1).numpy()
                    record(ds_name, tag, f"ablate_ft_epochs={ep}", shots, seed, te_lab, pred, time.time() - t0, note=f"epochs={ep}")

            # ---- support-pool size ablation: 16 shots drawn from nested pools of 16/32/64
            for pool_size in [16, 32]:
                for seed in SEEDS:
                    sel = support_sel(po_lab, n_classes, 16, seed, pool_size=pool_size)
                    if sel is None:
                        log("SKIP pool ablation", ds_name, pool_size, seed); continue
                    s_f, s_y = po_f[sel], po_lab[sel]
                    clip_sup = 100.0 * s_f @ txt10.T
                    t0 = time.time()
                    pred = tip_adapter(te_f, s_f, s_y, n_classes, clip10).argmax(1).numpy()
                    record(ds_name, tag, f"ablate_pool={pool_size}", shots, seed, te_lab, pred, time.time() - t0, note=f"pool={pool_size}")

            # ---- latency: per-image encoder cost and per-image adapter scoring cost
            with torch.no_grad():
                one = next(iter(torch.utils.data.DataLoader(te_sub, batch_size=1)))
                x1 = one[0].to(DEVICE)
                for _ in range(3):
                    _ = model.get_image_features(pixel_values=x1)
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(20):
                    _ = model.get_image_features(pixel_values=x1)
                if DEVICE == "cuda":
                    torch.cuda.synchronize()
                enc_ms = (time.time() - t0) / 20 * 1000
            sel = np.arange(min(16 * n_classes, len(po_lab)))
            s_f = po_f[sel]
            t0 = time.time()
            for i in range(200):
                _ = torch.exp(-BETA * (1 - te_f[i:i + 1] @ s_f.T))
            adapter_ms = (time.time() - t0) / 200 * 1000
            TIMING_ROWS.append(dict(backbone=tag, item=f"encoder_ms_per_image_{ds_name}", seconds=round(enc_ms, 3), note="batch 1"))
            TIMING_ROWS.append(dict(backbone=tag, item=f"adapter_ms_per_image_{ds_name}", seconds=round(adapter_ms, 4), note=f"{len(sel)} support"))

            flush_predictions(f"{tag}_{ds_name}")
            flush_summary(); flush_timing()
            log(f"-- {tag}/{ds_name} done in {time.time()-t_ds:.1f}s")

        except Exception:
            log("DATASET_FAILED", tag, ds_name); traceback.print_exc()
            flush_predictions(f"{tag}_{ds_name}"); flush_summary(); flush_timing()
            continue
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()



def smoke_check():
    """Exercise every non-trivial code path on synthetic data before spending GPU time."""
    ok = []
    try:
        n_classes, dim, n_sup = 7, 32, 21
        rs = np.random.RandomState(0)
        te_f = torch.nn.functional.normalize(torch.randn(50, dim), dim=-1)
        s_f = torch.nn.functional.normalize(torch.randn(n_sup, dim), dim=-1)
        s_y = rs.randint(0, n_classes, n_sup)
        clip = 100.0 * torch.randn(50, n_classes)
        clip_sup = 100.0 * torch.randn(n_sup, n_classes)
        p1 = tip_adapter(te_f, s_f, s_y, n_classes, clip)
        assert p1.shape == (50, n_classes), p1.shape
        p2 = tip_adapter_f(te_f, s_f, s_y, n_classes, clip_sup, clip, 0, epochs=2)
        assert p2.shape == (50, n_classes), p2.shape
        p3 = linear_probe(s_f, s_y, te_f, n_classes)
        assert p3.shape == (50, n_classes), p3.shape
        p4 = knn_cosine(s_f, s_y, te_f, n_classes)
        assert p4.shape == (50, n_classes), p4.shape
        y = rs.randint(0, n_classes, 50)
        record("smoke", "smoke", "smoke_method", 1, 0, y, p1.argmax(1).numpy(), 0.0)
        assert len(PRED_ROWS) == 50
        PRED_ROWS.clear(); SUMMARY_ROWS.clear()
        ok.append("all")
    except Exception as e:
        log("SMOKE_FAILED", repr(e)); traceback.print_exc()
    log("SMOKE", ok)
    return ok


def main():
    t_start = time.time()
    seed_all(0)
    smoke_check()
    global DATASETS, SHOTS, SEEDS, N_TEST_MAX, POOL_MAX
    if MINI:
        DATASETS, SHOTS, SEEDS, N_TEST_MAX, POOL_MAX = ["cifar10"], [1], [0], 60, 8
    env = dict(python=platform.python_version(), torch=torch.__version__,
               torchvision=__import__("torchvision").__version__,
               transformers=__import__("transformers").__version__,
               device=DEVICE, gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none",
               shots=SHOTS, seeds=SEEDS, pool_max=POOL_MAX, n_test_max=N_TEST_MAX,
               beta=BETA, alpha=ALPHA, ft_epochs=FT_EPOCHS, templates=len(TEMPLATES),
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(env, open(os.path.join(OUT, "env.json"), "w"), indent=2)
    log("env", json.dumps(env))

    try:
        run_backbone("vit-b32", BACKBONES["vit-b32"], DATASETS)
    except Exception:
        log("BACKBONE_FAILED vit-b32"); traceback.print_exc()
    if MINI:
        flush_predictions("tail"); flush_summary(); flush_timing()
        json.dump(dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), total_seconds=round(time.time()-t_start,1), mini=True),
                  open(os.path.join(OUT, "done.json"), "w"), indent=2)
        log(f"MINI DONE in {time.time()-t_start:.1f}s")
        return
    try:
        run_backbone("vit-b16", BACKBONES["vit-b16"], DATASETS)
    except Exception:
        log("BACKBONE_FAILED vit-b16"); traceback.print_exc()
    try:
        run_backbone("vit-l14", BACKBONES["vit-l14"], L14_DATASETS)
    except Exception:
        log("BACKBONE_FAILED vit-l14"); traceback.print_exc()

    flush_predictions("tail")
    flush_summary(); flush_timing()
    json.dump(dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), total_seconds=round(time.time() - t_start, 1)),
              open(os.path.join(OUT, "done.json"), "w"), indent=2)
    log(f"ALL DONE in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
