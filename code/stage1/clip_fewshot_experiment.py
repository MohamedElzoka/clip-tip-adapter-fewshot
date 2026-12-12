import os, sys, json, time, random, re, traceback, csv, collections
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

OUT = "/content/cliprun"
DRIVE_DIR = "/content/drive/MyDrive"
os.makedirs(OUT, exist_ok=True)
try:
    from google.colab import drive as _drive
    _drive.mount("/content/drive")
except Exception:
    DRIVE_DIR = ""
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "openai/clip-vit-base-patch32"   # CLIP ViT-B/32
SHOTS = [1, 2, 4, 8, 16]
POOL_MAX = 32   # >= max(SHOTS) so 16 shots can draw different support sets per seed
SEEDS = [0, 1, 2]
N_TEST_MAX = 2000
BETA = 5.5
ALPHA = 1.0
FT_EPOCHS = 20
FT_LR = 1e-3
FT_WD = 1e-4

TEMPLATES = [
    "a photo of a {}.",
    "a photo of the {}.",
    "a photo of a small {}.",
    "a photo of a large {}.",
    "a close-up photo of a {}.",
    "a bright photo of a {}.",
    "a cropped photo of a {}.",
    "a photo of a {} in the scene.",
    "a photo of one {}.",
    "itap of a {}.",
]

EUROSAT_CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
                   "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]


def log(*a):
    print(" ".join(str(x) for x in a), flush=True)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def clean_name(n):
    n = str(n).replace("_", " ").strip()
    n = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n)
    return n.lower()


def tfm():
    return transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    ])


def class_names_of(ds):
    if isinstance(ds, torch.utils.data.Subset):
        return class_names_of(ds.dataset)
    if hasattr(ds, "classes") and ds.classes is not None and not str(ds.classes[0]).isdigit():
        return [str(c) for c in ds.classes]
    if hasattr(ds, "class_to_idx"):
        return [k for k, _ in sorted(ds.class_to_idx.items(), key=lambda kv: kv[1])]
    raise RuntimeError("cannot derive class names for %r" % type(ds))


def get_labels(ds):
    if isinstance(ds, torch.utils.data.Subset):
        base = get_labels(ds.dataset)
        return np.asarray(base)[np.asarray(ds.indices)]
    for attr in ("_labels", "targets", "labels"):
        v = getattr(ds, attr, None)
        if v is not None:
            return np.asarray(v)
    return np.asarray([int(y) for _, y in ds])


def build(name):
    root = os.path.join(OUT, "data")
    t = tfm()
    if name == "cifar10":
        return (datasets.CIFAR10(root, True, download=True, transform=t),
                datasets.CIFAR10(root, False, download=True, transform=t))
    if name == "cifar100":
        return (datasets.CIFAR100(root, True, download=True, transform=t),
                datasets.CIFAR100(root, False, download=True, transform=t))
    if name == "dtd":
        return (datasets.DTD(root, split="train", download=True, transform=t),
                datasets.DTD(root, split="test", download=True, transform=t))
    if name == "pets":
        return (datasets.OxfordIIITPet(root, split="trainval", download=True, transform=t),
                datasets.OxfordIIITPet(root, split="test", download=True, transform=t))
    if name == "eurosat":
        full = datasets.EuroSAT(root, download=True, transform=t)
        y = get_labels(full)
        idx = np.random.RandomState(1234).permutation(len(y))
        cut = int(0.8 * len(y))
        return (torch.utils.data.Subset(full, idx[:cut].tolist()),
                torch.utils.data.Subset(datasets.EuroSAT(root, download=True, transform=t), idx[cut:].tolist()))
    raise ValueError(name)


def _proj(out, proj, dim=512):
    """Accept either a projected tensor or a model output object; project only if needed."""
    x = out if torch.is_tensor(out) else getattr(out, "pooler_output", None)
    if x is None:
        raise RuntimeError("unexpected feature output: %r" % type(out))
    if x.shape[-1] != dim:
        x = proj(x)
    return x


def img_feat(model, x):
    return _proj(model.get_image_features(pixel_values=x), model.visual_projection)


def txt_feat(model, toks):
    return _proj(model.get_text_features(**toks), model.text_projection)


def extract(model, ds, dtype, bs=128):
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=2, shuffle=False)
    feats, labs = [], []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=DEVICE, dtype=dtype, enabled=(DEVICE == "cuda")):
                f = img_feat(model, x)
            feats.append(F.normalize(f.float(), dim=-1).cpu())
            labs.append(torch.as_tensor(y))
    return torch.cat(feats), torch.cat(labs).numpy()


def text_feats(model, processor, names, dtype):
    out = []
    with torch.no_grad():
        for i in range(0, len(names), 64):
            chunk = names[i:i + 64]
            embs = []
            for tpl in TEMPLATES:
                toks = processor(text=[tpl.format(c) for c in chunk], return_tensors="pt",
                                 padding=True, truncation=True).to(DEVICE)
                with torch.autocast(device_type=DEVICE, dtype=dtype, enabled=(DEVICE == "cuda")):
                    e = txt_feat(model, toks)
                embs.append(F.normalize(e.float(), dim=-1))
            out.append(F.normalize(torch.stack(embs).mean(0), dim=-1).cpu())
    return torch.cat(out)


def top1(logits, y):
    return float((logits.argmax(1).numpy() == y).mean() * 100.0)


def tip_adapter_fit(test_f, s_f, s_y, n_classes, clip_logits_sup, clip_logits_test, seed):
    """Tip-Adapter-F: fine-tune the cache keys. Support-set pass trains, test pass scores."""
    seed_all(seed)
    keys = torch.nn.Parameter(s_f.clone())
    values = F.one_hot(torch.as_tensor(s_y), n_classes).float()
    yt = torch.as_tensor(s_y)
    opt = torch.optim.Adam([keys], lr=FT_LR, weight_decay=FT_WD)
    for ep in range(FT_EPOCHS):
        k = F.normalize(keys, dim=-1)
        aff = torch.exp(-BETA * (1 - s_f @ k.T))
        logits = ALPHA * aff @ values + clip_logits_sup
        loss = F.cross_entropy(logits, yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        k = F.normalize(keys, dim=-1)
        aff = torch.exp(-BETA * (1 - test_f @ k.T))
        return ALPHA * aff @ values + clip_logits_test


def summarize(results_path):
    rows = list(csv.DictReader(open(results_path)))
    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["dataset"], r["method"], int(r["shots"]))].append(float(r["top1"]))
    p = os.path.join(OUT, "summary.csv")
    with open(p, "w") as f:
        f.write("dataset,method,shots,mean_top1,std_top1,n\n")
        for k in sorted(agg, key=lambda x: (x[0], x[1], x[2])):
            v = agg[k]
            sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            f.write(f"{k[0]},{k[1]},{k[2]},{np.mean(v):.4f},{sd:.4f},{len(v)}\n")
    log("summary written")


def main():
    t_start = time.time()
    seed_all(0)
    log("torch", torch.__version__, "transformers", __import__("transformers").__version__, "device", DEVICE,
        "gpu", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none")
    model = CLIPModel.from_pretrained(MODEL_ID).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32

    results_path = os.path.join(OUT, "results.csv")
    with open(results_path, "w") as f:
        f.write("dataset,n_classes,n_test,method,shots,seed,top1,seconds\n")

    env = {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
           "torchvision": __import__("torchvision").__version__,
           "model": MODEL_ID, "device": DEVICE,
           "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none",
           "beta": BETA, "alpha": ALPHA, "ft_epochs": FT_EPOCHS, "ft_lr": FT_LR,
           "n_test_max": N_TEST_MAX, "seeds": SEEDS, "shots": SHOTS,
           "templates": len(TEMPLATES), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(env, open(os.path.join(OUT, "env.json"), "w"), indent=2)

    for ds_name in ["cifar10", "cifar100", "dtd", "eurosat", "pets"]:
        t_ds = time.time()
        try:
            tr, te = build(ds_name)
            names = [clean_name(c) for c in class_names_of(tr)]
            if ds_name == "eurosat":
                names = [clean_name(c) for c in EUROSAT_CLASSES]
            n_classes = len(names)
            tr_y = get_labels(tr)
            te_y = get_labels(te)
        except Exception as e:
            log("DATASET_FAILED", ds_name, repr(e))
            traceback.print_exc()
            continue

        rs = np.random.RandomState(7)
        te_idx = np.arange(len(te_y))
        if len(te_idx) > N_TEST_MAX:
            te_idx = np.sort(rs.choice(te_idx, N_TEST_MAX, replace=False))
        te_sub = torch.utils.data.Subset(te, te_idx.tolist())
        te_y_sub = np.asarray(te_y)[te_idx]

        pool_idx = []
        for c in range(n_classes):
            ci = np.where(tr_y == c)[0]
            if len(ci) == 0:
                continue
            pool_idx.extend(rs.choice(ci, min(len(ci), POOL_MAX), replace=False).tolist())
        pool_idx = np.array(sorted(pool_idx))
        pool_sub = torch.utils.data.Subset(tr, pool_idx.tolist())

        log(f"== {ds_name}: classes={n_classes} test_used={len(te_y_sub)} support_pool={len(pool_idx)}")
        tf0 = time.time()
        te_f, te_lab = extract(model, te_sub, dtype)
        po_f, po_lab = extract(model, pool_sub, dtype)
        txt_f = text_feats(model, processor, names, dtype)
        log(f"features {ds_name}: {time.time()-tf0:.1f}s  te={tuple(te_f.shape)} pool={tuple(po_f.shape)} txt={tuple(txt_f.shape)}")
        assert te_f.shape[1] == txt_f.shape[1] == 512, (te_f.shape, txt_f.shape)
        assert len(po_lab) == len(pool_idx), (len(po_lab), len(pool_idx))

        clip_logits = 100.0 * te_f @ txt_f.T

        def write(method, shots, seed, acc, secs):
            with open(results_path, "a") as f:
                f.write(f"{ds_name},{n_classes},{len(te_lab)},{method},{shots},{seed},{acc:.4f},{secs:.2f}\n")
            log(f"RESULT {ds_name} {method} shots={shots} seed={seed} top1={acc:.2f} ({secs:.1f}s)")

        t0 = time.time()
        write("zeroshot", 0, 0, top1(clip_logits, te_lab), time.time() - t0)

        for shots in SHOTS:
            for seed in SEEDS:
                sel = []
                for c in range(n_classes):
                    idx = np.where(po_lab == c)[0]
                    if len(idx) < shots:
                        continue
                    sel.extend(np.random.RandomState(1000 * seed + shots).choice(idx, shots, replace=False).tolist())
                sel = np.array(sorted(sel))
                if len(sel) == 0:
                    log("SKIP no support", ds_name, shots, seed)
                    continue
                s_f = po_f[sel]
                s_y = po_lab[sel]
                clip_sup = 100.0 * s_f @ txt_f.T
                t0 = time.time()
                with torch.no_grad():
                    aff = torch.exp(-BETA * (1 - te_f @ s_f.T))
                    values = F.one_hot(torch.as_tensor(s_y), n_classes).float()
                    write("tip_adapter", shots, seed,
                          top1(clip_logits + ALPHA * aff @ values, te_lab), time.time() - t0)
                t0 = time.time()
                try:
                    write("tip_adapter_f", shots, seed,
                          top1(tip_adapter_fit(te_f, s_f, s_y, n_classes, clip_sup, clip_logits, seed), te_lab),
                          time.time() - t0)
                except Exception as e:
                    log("CONDITION_FAILED", ds_name, shots, seed, repr(e))
                    traceback.print_exc()
        log(f"dataset {ds_name} done in {time.time()-t_ds:.1f}s")
        try:
            if os.path.isdir(DRIVE_DIR):
                import shutil
                shutil.copy(results_path, os.path.join(DRIVE_DIR, "clip_tip_adapter_results.csv"))
                log("copied results to Drive")
        except Exception:
            traceback.print_exc()

    log("ALL DONE in %.1fs" % (time.time() - t_start))
    try:
        summarize(results_path)
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()
