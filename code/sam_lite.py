"""sam_lite.py - Phase 5 light promptable segmentation (registry E01-E03), first-pass check (S-infer).

    python p5/sam_lite.py --model mobilesam      # mobilesam fastsam efficientsam
Public weights, no training. KITTI-MOTS training sequences 0016-0020, every 10th frame, car / pedestrian instances with a
box of at least 20 px on both sides, at most 400 instances. Prompt = the ground-truth box.
Metric: mean mask IoU. Reference: the filled box as the mask. Pass: above the reference and the same masks on a second
run. The ground-truth box is given, so this is mask quality only, not detection.
The author code is cloned into ext/ and imported from there (not part of the published repository).
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "p3")]
from p3common import ROOT, finish, make_run, seed  # noqa: E402

KMOTS = Path(os.environ.get("P3_KMOTS", ROOT / "data" / "KITTI_MOTS"))       # KITTI-MOTS: training/image_02, instances
NOTES = {
    "mobilesam": "MobileSAM (Zhang et al. 2023), TinyViT encoder, official repository and mobile_sam.pt (Apache-2.0)",
    "fastsam": "FastSAM-s (Zhao et al. 2023) through the ultralytics package (AGPL-3.0, installed separately); segments "
               "everything at 1024 px, then the mask that fits the box prompt best is taken",
    "efficientsam": "EfficientSAM-Ti (Xiong et al. 2024), official repository and efficient_sam_vitt.pt (Apache-2.0); box "
                    "prompt = two corner points with labels 2 and 3, best mask by predicted IoU",
}


def clone(repo):
    d = Path(os.environ.get("P5_EXT", ROOT / "ext")) / repo.split("/")[1]
    if not d.exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{repo}", str(d)], check=True)
    sys.path.insert(0, str(d))
    return d


def loader(m, dev):
    """Returns predict(image HxWx3 uint8, boxes N x 4 xyxy) -> N x H x W bool."""
    import torch
    if m == "mobilesam":
        d = clone("ChaoningZhang/MobileSAM")
        from mobile_sam import SamPredictor, sam_model_registry
        p = SamPredictor(sam_model_registry["vit_t"](checkpoint=str(d / "weights" / "mobile_sam.pt")).to(dev).eval())

        def f(im, boxes):
            p.set_image(im)
            return np.stack([p.predict(box=b, multimask_output=False)[0][0] for b in boxes])
        return f
    if m == "efficientsam":
        d = clone("yformer/EfficientSAM")
        from efficient_sam.efficient_sam import build_efficient_sam
        net = build_efficient_sam(encoder_patch_embed_dim=192, encoder_num_heads=3,
                                  checkpoint=str(d / "weights" / "efficient_sam_vitt.pt")).to(dev).eval()

        @torch.no_grad()
        def f(im, boxes):
            x = torch.from_numpy(im).to(dev).permute(2, 0, 1)[None].float() / 255
            pts = torch.as_tensor(boxes, dtype=torch.float32, device=dev).view(1, len(boxes), 2, 2)
            lab = torch.tensor([2, 3], device=dev).view(1, 1, 2).expand(1, len(boxes), 2)
            lo, iou = net(x, pts, lab)
            k = iou[0].argmax(1)
            return (lo[0][torch.arange(len(boxes)), k] >= 0).cpu().numpy()
        return f
    from ultralytics import FastSAM
    w = Path(os.environ.get("P5_EXT", ROOT / "ext")) / "FastSAM-s.pt"
    w.parent.mkdir(parents=True, exist_ok=True)
    net = FastSAM(str(w))                                             # downloaded from the ultralytics release if missing

    def f(im, boxes):
        H, W = im.shape[:2]
        r = net.predict(im[..., ::-1].copy(), device=dev, retina_masks=True, imgsz=1024, conf=0.1, iou=0.9,
                        verbose=False)[0]
        out = np.zeros((len(boxes), H, W), bool)
        if r.masks is None:
            return out
        M = r.masks.data.bool().cpu().numpy()
        area = M.sum((1, 2))
        for i, (x0, y0, x1, y1) in enumerate(boxes.astype(int)):       # IoU of mask and prompt box, as in the paper code
            inside = M[:, y0:y1, x0:x1].sum((1, 2))
            out[i] = M[np.argmax(inside / ((x1 - x0) * (y1 - y0) + area - inside))]
        return out
    return f


def frames(cap):
    img_root, ins_root = KMOTS / "training" / "image_02", KMOTS / "instances"
    fs = [(f, ins_root / q / f.name) for q in ("0016", "0017", "0018", "0019", "0020")
          for f in sorted((img_root / q).glob("*.png"))[::10]]
    fs = [x for x in fs if x[1].exists()]
    n = 0
    for k in np.random.default_rng(777).permutation(len(fs)):
        ins = np.asarray(Image.open(fs[k][1])).astype(np.int64)
        gt, bx = [], []
        for v in np.unique(ins):
            if v // 1000 in (1, 2) and v != 10000:
                ys, xs = np.nonzero(ins == v)
                b = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
                if b[2] - b[0] >= 20 and b[3] - b[1] >= 20:
                    gt.append(ins == v), bx.append(b)
        if gt:
            yield np.asarray(Image.open(fs[k][0]).convert("RGB")), np.stack(gt)[:cap - n], np.array(bx, float)[:cap - n]
            n += len(gt)
            if n >= cap:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed()
    run = make_run(f"sam_{a.model}", "EDGE", "S-infer", a.max_min)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f = loader(a.model, dev)
    iou = lambda p, g: (p & g).sum((1, 2)) / np.maximum((p | g).sum((1, 2)), 1)
    I, B, same, nf = [], [], [], 0
    for im, gt, bx in frames(a.n):
        P = f(im, bx)
        if nf < 5:
            same.append(float(iou(P, f(im, bx)).min()) if P.any() else 1.0)
        fill = np.zeros_like(gt)
        for i, (x0, y0, x1, y1) in enumerate(bx.astype(int)):
            fill[i, y0:y1, x0:x1] = True
        I += list(iou(P, gt))
        B += list(iou(fill, gt))
        run.log(nf, mean_iou=float(np.mean(I)))
        nf += 1
    if not I:
        finish(run, "blocked", "data: no KITTI-MOTS frames found", notes=NOTES[a.model])
        print("no frames")
        return
    v, r, rep = float(np.mean(I)), float(np.mean(B)), min(same)
    ok = v > r and rep > 0.99
    finish(run, "pass" if ok else "fail", "above the filled box, repeatable" if ok else
           ("not above the filled box" if v <= r else "masks differ between two runs"),
           "mean mask IoU (box prompt)", round(v, 4), round(r, 4),
           f"{NOTES[a.model]}; {len(I)} instances in {nf} frames, median IoU {np.median(I):.3f}, "
           f"{np.mean(np.array(I) > 0.5):.3f} above 0.5, repeat IoU {rep:.4f}")
    print(f"sam_{a.model}: {'pass' if ok else 'fail'} mIoU {v:.4f} (filled box {r:.4f}), {len(I)} instances, repeat {rep:.4f}")


if __name__ == "__main__":
    main()
