"""Distil the shipped model into a small student for the browser. Graphics card job; dry runs work on the processor.

Teacher: DINOv2 ViT-S/14 as published plus the round 5 "looks like" layer (what the site ships).
Student: the same DINOv2 ViT-S/14 cut down to a few transformer blocks (default 4 of 12, started from the teacher's
own weights: Apache 2.0, not trained on ImageNet), or a ViT-Tiny from random weights. A linear layer maps it to the
teacher's 384 numbers. The student learns to give the teacher's embedding for each photo.

Unlabeled training photos: starter adoption photos of folds 2-4, starter Pawpularity photos assigned to folds 2-4,
and the Open Images CC BY photos (train and validation parts only). No label is used.
Teacher embeddings are computed once on the plain photo; the student sees a lightly cropped and flipped copy.

Every epoch: the look-alike score of src/lookalike.py for the student next to the teacher's, same-animal recall,
one line in log.jsonl, last.pt, and best.pt when visitor same breed improves. Re-running resumes.
At the end: export to ONNX and 8-bit, measure the file size, and write TARGET.json.
TARGET: visitor same breed within 0.02 of the teacher, and under 8 MB at 8 bits.

Examples
  python -I src/distill.py --run d_first4
  python -I src/distill.py --run dry_distill --device cpu --subset 96 --val-subset 40 --epochs 2 --batch 16 --workers 2 --steps-per-epoch 3
"""
import argparse
import csv
import datetime
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The processor-only helper modules hide the graphics card when they are imported. This script is the one place that may
# use it, so say so before any of them loads.
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("SHELTER_GPU", "0")
os.environ.setdefault("HF_HOME", os.path.join(ROOT, "models", "hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finetune as FT  # noqa: E402
import lookalike as L  # noqa: E402

RES = os.path.join(ROOT, "results")
ADOPT = os.path.join(ROOT, "data", "petfinder-adoption-prediction")
PAW_DIR = os.path.join(ROOT, "data", "petfinder-pawpularity-score", "train")
OI_DIR = os.path.join(ROOT, "data", "outside", "open_images", "images")
TEACHER_HEAD = os.path.join(ROOT, "models", "head", "lookalike_head_seed0.npy")
TARGET_GAP, TARGET_MB = 0.02, 8.0


def parse():
    a = argparse.ArgumentParser()
    a.add_argument("--run", required=True)
    a.add_argument("--student", default="dinov2_spaced", choices=["dinov2_first", "dinov2_spaced", "vit_tiny_random"])
    a.add_argument("--blocks-kept", type=int, default=4, help="transformer blocks kept from the teacher (dinov2 students)")
    a.add_argument("--img", type=int, default=224)
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--batch", type=int, default=128)
    a.add_argument("--steps-per-epoch", type=int, default=0, help="0 = one pass over the photos")
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--wd", type=float, default=0.05)
    a.add_argument("--seed", type=int, default=2027)
    a.add_argument("--workers", type=int, default=8)
    a.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    a.add_argument("--time-budget-min", type=float, default=0)
    a.add_argument("--subset", type=int, default=0, help="dry run: use only this many training photos (adoption only)")
    a.add_argument("--val-subset", type=int, default=0, help="dry run: use only this many fold-1 pairs and visitor photos")
    a.add_argument("--stop-after-epoch", type=int, default=0, help="testing: stop cleanly after this epoch")
    a.add_argument("--inner", action="store_true", help="also copy the teacher's inner-layer outputs (the teacher then runs on every "
                   "training photo, on the same cropped copy the student sees); needs a dinov2 student")
    a.add_argument("--inner-weight", type=float, default=1.0)
    a.add_argument("--size-limit-mb", type=float, default=TARGET_MB, help="8-bit file size the student must stay under")
    a.add_argument("--species-gap", type=float, default=0.0, help="if above 0: same species must also be within this of the teacher")
    return a.parse_args()


# ---------------------------------------------------------------- students

class Student(torch.nn.Module):
    """Input RGB 0..1 (normalisation baked in). Output: 384 numbers, not normalised, to match the teacher."""

    def __init__(self, kind="dinov2_spaced", blocks_kept=4, img=224):
        super().__init__()
        import timm
        if kind == "vit_tiny_random":
            self.m = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0, img_size=img)
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            self.kept = list(range(len(self.m.blocks)))
        else:
            self.m = timm.create_model(FT.TIMM_NAME, pretrained=True, num_classes=0, img_size=img)
            mean, std = self.m.pretrained_cfg["mean"], self.m.pretrained_cfg["std"]
            n = len(self.m.blocks)
            if kind == "dinov2_first":
                self.kept = list(range(blocks_kept))
            else:   # evenly spread through the teacher, always ending on its last block
                self.kept = sorted({round((i + 1) * n / blocks_kept) - 1 for i in range(blocks_kept)})
            self.m.blocks = torch.nn.Sequential(*[self.m.blocks[i] for i in self.kept])
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.head = torch.nn.Linear(self.m.num_features, 384, bias=False)
        if self.m.num_features == 384:
            with torch.no_grad():
                self.head.weight.copy_(torch.from_numpy(np.load(TEACHER_HEAD)))   # start from the teacher's own layer

    def forward(self, x):
        return self.head(F.normalize(self.m((x - self.mean) / self.std), dim=1))

    def forward_with_inner(self, x):
        """The final embedding and the token outputs of every kept block."""
        m = self.m
        x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed((x - self.mean) / self.std))))
        inner = []
        for blk in m.blocks:
            x = blk(x)
            inner.append(x)
        return self.head(F.normalize(m.forward_head(m.norm(x), pre_logits=True), dim=1)), inner


class Teacher(torch.nn.Module):
    """The shipped model, frozen: DINOv2 ViT-S/14 as published plus the look-alike layer."""

    def __init__(self, img=224):
        super().__init__()
        import timm
        self.m = timm.create_model(FT.TIMM_NAME, pretrained=True, num_classes=0, img_size=img)
        self.register_buffer("mean", torch.tensor(self.m.pretrained_cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(self.m.pretrained_cfg["std"]).view(1, 3, 1, 1))
        self.head = torch.nn.Linear(384, 384, bias=False)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(np.load(TEACHER_HEAD)))
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x, layers):
        m = self.m
        x = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed((x - self.mean) / self.std))))
        inner = {}
        for i, blk in enumerate(m.blocks):
            x = blk(x)
            if i in layers:
                inner[i] = x
        return F.normalize(self.head(F.normalize(m.forward_head(m.norm(x), pre_logits=True), dim=1)), dim=1), inner


# ---------------------------------------------------------------- data

def open_images_parts():
    """The same split as src/visitor_and_petcheck.py: the held-out fifth is never used here."""
    p = os.path.join(RES, "outside", "open_images_used.csv")
    if not os.path.exists(p):
        return []
    oi = pd.read_csv(p).sample(frac=1, random_state=2027).reset_index(drop=True)
    oi["split"] = "train"
    for _, g in oi.groupby("kind"):
        n = len(g)
        oi.loc[g.index[: n // 5], "split"] = "test"
        oi.loc[g.index[n // 5: 2 * n // 5], "split"] = "val"
    return [os.path.join(OI_DIR, f"{i}.jpg") for i in oi.ImageID[oi.split != "test"]]


def teacher_targets(paths, cache_name):
    """Teacher embedding (as published, then the look-alike layer, unit length) for photos without a cached one."""
    import multiprocessing as mp
    import embed_all as E
    cache = os.path.join(RES, "emb", cache_name + ".npy")
    if os.path.exists(cache) and len(np.load(cache, mmap_mode="r")) == len(paths):
        return np.load(cache)
    with mp.Pool(24) as pool:
        e = E.embed_paths(E.make_session(), pool, paths)
    np.save(cache, e)
    return e


def build_training_set(args, ph):
    Wt = np.load(TEACHER_HEAD)
    files = pd.read_csv(os.path.join(RES, "emb", "dinov2_fp32_train_files.csv")).file
    emb = np.load(os.path.join(RES, "emb", "dinov2_fp32_train.npy"))
    fold = files.str.rsplit("-", n=1).str[0].map(pd.read_csv(os.path.join(RES, "folds_v2.csv")).set_index("PetID").fold)
    keep = fold.isin(FT.TRAIN_FOLDS).to_numpy()
    paths = [os.path.join(FT.IMG_DIR, f) for f in files[keep]]
    raw = [emb[keep]]
    counts = {"adoption_photos_folds_2_to_4": int(keep.sum())}
    train_files = set(files[keep])
    if args.subset:
        pick = np.random.RandomState(args.seed).permutation(len(paths))[: args.subset]
        paths, raw = [paths[i] for i in pick], [raw[0][pick]]
        train_files = {os.path.basename(p) for p in paths}
        counts = {"adoption_photos_dry_run": len(paths)}
    else:
        paw = pd.read_csv(os.path.join(RES, "paw_folds.csv"))
        paw = paw[paw.fold.isin(FT.TRAIN_FOLDS)]
        # 428 Pawpularity photos are copies of adoption-TEST photos, the pool the site gallery and the visitor-style
        # score are drawn from. Leave them out so the student never sees a gallery photo.
        cross = pd.read_csv(os.path.join(RES, "cross_set_photo_matches.csv"))
        in_test = set(cross.paw_file[cross.adoption_set == "adoption_test"])
        counts["pawpularity_photos_left_out_as_copies_of_test_photos"] = int(paw.file.isin(in_test).sum())
        paw = paw[~paw.file.isin(in_test)]
        pp = [os.path.join(PAW_DIR, f) for f in paw.file]
        raw.append(teacher_targets(pp, "fp32_paw_folds_2_to_4_no_test_copies"))
        paths += pp
        counts["pawpularity_photos_folds_2_to_4"] = len(pp)
        oi = open_images_parts()
        if oi:
            raw.append(teacher_targets(oi, "fp32_open_images_train_val"))
            paths += oi
        counts["open_images_photos_train_and_val_parts"] = len(oi)
    target = L.l2(L.l2(np.concatenate(raw)) @ Wt.T).astype(np.float32)
    # checks: nothing from the evaluation folds
    pairs = {f: pd.read_csv(os.path.join(RES, f"pairs_fold{f}.csv")) for f in (FT.VAL_FOLD, FT.TEST_FOLD)}
    eval_files = set().union(*[set(p["query"]) | set(p["gallery"]) for p in pairs.values()])
    assert not (train_files & eval_files), "an evaluation photo is in the distillation set"
    tf = ph[ph.file.isin(train_files)]
    assert set(tf.fold.unique()) <= set(FT.TRAIN_FOLDS), "a distillation photo is not in folds 2-4"
    assert not (set(tf.family) & set(ph[ph.file.isin(eval_files)].family)), "a distillation photo duplicates an evaluation photo"
    assert not (set(tf.group) & set(ph[ph.file.isin(eval_files)].group)), "a rescuer group is in both sets"
    counts["total_photos"] = len(paths)
    return paths, target, counts, pairs


class DistilSet(torch.utils.data.Dataset):
    def __init__(self, paths, target, img, bad_log):
        self.paths, self.target, self.img, self.bad_log, self.tf = paths, torch.from_numpy(target), img, bad_log, None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if self.tf is None:
            from torchvision import transforms as T
            self.tf = T.Compose([T.RandomResizedCrop(self.img, scale=(0.5, 1.0), ratio=(0.8, 1.25), interpolation=T.InterpolationMode.BICUBIC),
                                 T.RandomHorizontalFlip(), T.RandomApply([T.ColorJitter(0.1, 0.1, 0.1, 0.0)], p=0.5), T.ToTensor()])
        for j in (i, (i + 1) % len(self.paths), (i + 7) % len(self.paths)):
            try:
                with Image.open(self.paths[j]) as im:
                    return self.tf(im.convert("RGB")), self.target[j]
            except Exception as e:   # unreadable: write it down and use a neighbour
                with open(self.bad_log, "a") as f:
                    f.write(f"{self.paths[j]}\t{type(e).__name__}: {e}\n")
        raise RuntimeError("three unreadable photos in a row")


# ---------------------------------------------------------------- teacher scores, export

def teacher_scores(val_pairs, val_meta, visitor_limit):
    """The teacher's look-alike score on the same photos the student is scored on, from cached embeddings."""
    D = L.frozen_embeddings()
    Wt = np.load(TEACHER_HEAD)
    f = lambda e: L.l2(e @ Wt.T)  # noqa: E731
    n = len(val_pairs)
    out = {"starter": L.starter_score(f(D["e_q1"][:n]), f(D["e_g1"][:n]), val_meta), "visitor": None}
    ox, te = D["ox"], D["te"]
    m = (ox.half == "tuning").to_numpy()
    q, qt, qb = f(D["e_ox"])[m], ox.Type.to_numpy()[m], ox.Breed1.to_numpy()[m]
    g, gt, gb = f(D["e_te"]), te.Type.to_numpy(), te.Breed1.to_numpy()
    if visitor_limit:   # the same thinning as finetune.visitor_sets
        step = max(1, len(q) // visitor_limit)
        q, qt, qb = q[::step][:visitor_limit], qt[::step][:visitor_limit], qb[::step][:visitor_limit]
        g, gt, gb = g[: visitor_limit * 5], gt[: visitor_limit * 5], gb[: visitor_limit * 5]
    out["visitor"], pq = L.visitor_core(q, g, qt, qb, gt, gb, "tuning")
    return out, pq


def export_and_measure(model, args, run_dir, visitor):
    """ONNX full precision and 8-bit, file sizes, and the 8-bit model's visitor score (onnxruntime, processor)."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    model = model.cpu().eval()
    fp32, int8 = os.path.join(run_dir, "student_fp32.onnx"), os.path.join(run_dir, "student_int8.onnx")
    with torch.no_grad():
        torch.onnx.export(model, (torch.rand(2, 3, args.img, args.img),), fp32, input_names=["pixels"], output_names=["embedding"],
                          dynamic_axes={"pixels": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
    quantize_dynamic(fp32, int8, weight_type=QuantType.QUInt8)
    rep = {"onnx_fp32_mb": round(os.path.getsize(fp32) / 1e6, 2), "onnx_int8_mb": round(os.path.getsize(int8) / 1e6, 2)}
    so = ort.SessionOptions()
    so.intra_op_num_threads = 16
    s = ort.InferenceSession(int8, so, providers=["CPUExecutionProvider"])

    def emb(files):
        out = []
        for i in range(0, len(files), 32):
            x = torch.stack([FT.eval_image(p, args.img) for p in files[i:i + 32]]).numpy()
            out.append(s.run(None, {"pixels": x})[0])
        return L.l2(np.concatenate(out))

    if visitor is not None:
        v, _ = L.visitor_core(emb(visitor["q_files"]), emb(visitor["g_files"]), visitor["qt"], visitor["qb"], visitor["gt"], visitor["gb"], "tuning")
        rep["int8_visitor"] = v
    s1 = ort.InferenceSession(int8, providers=["CPUExecutionProvider"], sess_options=_one_thread())
    x1 = torch.rand(1, 3, args.img, args.img).numpy()
    for _ in range(3):
        s1.run(None, {"pixels": x1})
    ts = []
    for _ in range(15):
        t = time.perf_counter()
        s1.run(None, {"pixels": x1})
        ts.append(time.perf_counter() - t)
    rep["int8_ms_per_photo_1_thread"] = round(float(np.median(ts) * 1000), 1)
    return rep


def _one_thread():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return so


# ---------------------------------------------------------------- main

def main():
    args = parse()
    t_start = time.time()
    run_dir = os.path.join(RES, "finetune", args.run)
    os.makedirs(run_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        print("The graphics card was asked for but cannot be used from this process. Stopping rather than running on the processor.")
        return 2
    device = "cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    amp = device == "cuda"
    if device == "cpu":
        torch.set_num_threads(min(16, os.cpu_count() or 4))

    ph, folds = FT.load_tables()
    paths, target, counts, pairs = build_training_set(args, ph)
    print("DATA CHECKS PASSED:", json.dumps(counts), flush=True)
    val_pairs = pairs[FT.VAL_FOLD].head(args.val_subset) if args.val_subset else pairs[FT.VAL_FOLD]
    val_meta = L.starter_meta(val_pairs.PetID)
    visitor = FT.visitor_sets("tuning", args.val_subset)
    teacher, teacher_pq = teacher_scores(val_pairs, val_meta, args.val_subset)
    print("TEACHER:", FT.brief({**teacher, "same_animal_all": {"recall@1": float("nan")}}), flush=True)

    model = Student(args.student, args.blocks_kept, args.img).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"device {device}; student {args.student}, blocks kept {model.kept}; {n_par / 1e6:.2f}M weights "
          f"(about {n_par * 4 / 1e6:.1f} MB at full precision, about {n_par / 1e6:.1f} MB at 8 bits before overheads)", flush=True)

    teacher_net, layer_map = None, None
    if args.inner:
        assert args.student.startswith("dinov2"), "--inner needs a student cut from the teacher"
        teacher_net = Teacher(args.img).to(device).eval()
        n_t, n_s = len(teacher_net.m.blocks), len(model.kept)
        # student block i (1..n) copies the teacher block at the same relative depth: with 6 of 12, blocks 2, 4, ... 12
        layer_map = [round((i + 1) * n_t / n_s) - 1 for i in range(n_s)]
        print(f"inner-layer targets on: student blocks 1..{n_s} copy teacher blocks {[l + 1 for l in layer_map]}", flush=True)

    bad_log = os.path.join(run_dir, "unreadable.txt")
    ds = DistilSet(paths, target, args.img, bad_log)
    batch = min(args.batch, len(ds))
    steps = args.steps_per_epoch or max(1, len(ds) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps * args.epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    eval_batch = max(32, batch * 2)

    start_epoch, best, minutes_before = 0, None, 0.0
    last = os.path.join(run_dir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        for k in ("student", "blocks_kept", "img", "inner"):
            assert ck["args"][k] == getattr(args, k), f"checkpoint is from a different setting ({k})"
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, minutes_before = ck["epoch"], ck["best"], ck["minutes"]
        print(f"RESUMED from {last} after epoch {start_epoch} ({minutes_before:.1f} min so far)", flush=True)
    else:
        with open(os.path.join(run_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=1)
        r0, _ = FT.evaluate(model, val_pairs, val_meta, args.img, device, eval_batch, args.workers, amp, visitor)
        with open(os.path.join(run_dir, "log.jsonl"), "a") as f:
            f.write(json.dumps({"epoch": 0, "note": "student before training", "teacher": teacher, **r0}) + "\n")
        print("epoch 0 (student before training):", FT.brief(r0), flush=True)

    stopped = False
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        gen = torch.Generator()
        gen.manual_seed(args.seed * 1000 + epoch)
        sampler = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=steps * batch, generator=gen)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, sampler=sampler, num_workers=args.workers, drop_last=True,
                                         worker_init_fn=FT.seed_worker, pin_memory=amp)
        t0, losses = time.time(), []
        for step_i, (x, tgt) in enumerate(dl):
            if args.time_budget_min and (time.time() - t_start) / 60 > args.time_budget_min:
                stopped = True
                break
            if step_i % 20 == 0:
                why = FT.safety_stop()
                if why:
                    stopped = True
                    print(f"SAFETY STOP during epoch {epoch}: {why}. Run the same command to resume.", flush=True)
                    open(os.path.join(run_dir, "SAFETY_STOP.txt"), "a").write(why + "\n")
                    break
            x, tgt = x.to(device, non_blocking=True), tgt.to(device)
            with torch.autocast("cuda", enabled=amp):
                if teacher_net is None:
                    z = F.normalize(model(x).float(), dim=1)
                else:
                    tgt, t_inner = teacher_net(x, set(layer_map))          # the teacher on the very same cropped copy
                    tgt = tgt.float()
                    out, s_inner = model.forward_with_inner(x)
                    z = F.normalize(out.float(), dim=1)
                loss = (1 - (z * tgt).sum(1)).mean() + ((z - tgt) ** 2).sum(1).mean()
                if teacher_net is not None:
                    inner = sum((1 - F.cosine_similarity(si.float(), t_inner[l].float(), dim=-1)).mean() for si, l in zip(s_inner, layer_map))
                    loss = loss + args.inner_weight * inner / len(layer_map)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss))
        del dl
        if stopped:
            print(f"TIME BUDGET reached during epoch {epoch}; stopping. Last finished epoch: {epoch - 1}. Run the same command to resume.", flush=True)
            break
        r, _ = FT.evaluate(model, val_pairs, val_meta, args.img, device, eval_batch, args.workers, amp, visitor)
        prim = FT.primary(r)
        gap = FT.primary(teacher) - prim
        minutes = minutes_before + (time.time() - t_start) / 60
        is_best = best is None or prim > best["primary"]
        if is_best:
            best = {"primary": prim, "epoch": epoch, "gap_to_teacher": gap, "scores": r}
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
              "epoch": epoch, "best": best, "minutes": minutes, "args": vars(args)}
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)
        if is_best:
            torch.save({"model": ck["model"], "epoch": epoch, "args": vars(args), "scores": r}, os.path.join(run_dir, "best.pt"))
        with open(os.path.join(run_dir, "log.jsonl"), "a") as f:
            f.write(json.dumps({"epoch": epoch, "loss": float(np.mean(losses)), "epoch_minutes": (time.time() - t0) / 60, "total_minutes": minutes,
                                "gap_to_teacher_visitor_breed": gap, "best": bool(is_best), **r}) + "\n")
        print(f"epoch {epoch}/{args.epochs} loss {np.mean(losses):.4f} {(time.time() - t0) / 60:.1f} min | {FT.brief(r)} | "
              f"gap to teacher {gap:+.3f}{' | BEST' if is_best else ''}", flush=True)
        if args.stop_after_epoch and epoch >= args.stop_after_epoch:
            stopped = True
            print(f"STOP requested after epoch {epoch} (testing). Run the same command without --stop-after-epoch to resume.", flush=True)
            break

    bad = open(bad_log).read().splitlines() if os.path.exists(bad_log) else []
    print(f"unreadable images skipped: {len(set(bad))}", flush=True)
    if stopped:
        print("STOPPED", flush=True)
        return 3 if os.path.exists(os.path.join(run_dir, "SAFETY_STOP.txt")) else 0
    if not os.path.exists(os.path.join(run_dir, "TARGET.json")):
        model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)["model"])
        rep = export_and_measure(model, args, run_dir, visitor)
        int8_breed = rep["int8_visitor"]["same_breed_top6"][0] if "int8_visitor" in rep else None
        gap8 = None if int8_breed is None else FT.primary(teacher) - int8_breed
        sp_gap = None
        if "int8_visitor" in rep and teacher["visitor"]:
            sp_gap = teacher["visitor"]["same_species_top6"][0] - rep["int8_visitor"]["same_species_top6"][0]
        met = bool(gap8 is not None and gap8 <= TARGET_GAP and rep["onnx_int8_mb"] < args.size_limit_mb
                   and (args.species_gap <= 0 or (sp_gap is not None and sp_gap <= args.species_gap)))
        verdict = {"target_met": met, "teacher_visitor_breed": FT.primary(teacher), "student_visitor_breed_best_epoch": best["primary"],
                   "student_8bit_visitor_breed": int8_breed, "gap_8bit": gap8, "allowed_gap": TARGET_GAP, "size_limit_mb": args.size_limit_mb,
                   "species_gap_8bit": sp_gap, "allowed_species_gap": args.species_gap,
                   "best_epoch": best["epoch"], **rep}
        json.dump(verdict, open(os.path.join(run_dir, "TARGET.json"), "w"), indent=1)
        with open(os.path.join(RES, "experiments.csv"), "a", newline="") as f:
            csv.writer(f).writerow([datetime.date.today().isoformat(), FT.code_version(),
                                    ("DRY RUN (tiny subset, processor) " if args.subset else "") + f"distilled student ({args.run}): {args.student}, "
                                    f"blocks {model.kept}; " + ("TARGET MET" if met else "TARGET NOT MET"),
                                    json.dumps(vars(args)), "visitor-style same breed in top 6, Oxford tuning half, 8-bit student",
                                    "" if int8_breed is None else round(int8_breed, 4), round(FT.primary(teacher), 4),
                                    round(minutes_before + (time.time() - t_start) / 60, 2),
                                    f"baseline_score column = the teacher; 8-bit file {rep['onnx_int8_mb']} MB (limit {args.size_limit_mb}); "
                                    f"{rep['int8_ms_per_photo_1_thread']} ms per photo on one thread; best epoch {best['epoch']}; {counts}"])
        print("TARGET:", json.dumps({k: v for k, v in verdict.items() if k != "int8_visitor"}), flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
