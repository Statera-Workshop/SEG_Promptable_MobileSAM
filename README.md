# SEG_Promptable_MobileSAM

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.segmentation` |
| Learning paradigm (method) | distillation (original training; inference only here) |
| weights_origin | public |
| evidence_level | not_applicable (inference only, not a TrainingRun) |
| S verdict | **pass** (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 5).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | KITTI-MOTS sequences 0016-0020, ground-truth box prompts |
| Verdict | **pass** - above the filled box, repeatable |
| Metric | mean mask IoU (box prompt) = **0.7764** (reference: chance / trivial baseline = 0.6185) |
| Compute | 0.004 GPU-h on one RTX 4090, seed 777 |


## Notes

MobileSAM (Zhang et al. 2023), TinyViT encoder, official repository and mobile_sam.pt (Apache-2.0); 400 instances in 70 frames, median IoU 0.823, 0.940 above 0.5, repeat IoU 1.0000; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/sam_lite.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/sam_lite.py --model mobilesam
python - <<'EOF'
import json; print(json.load(open("runs/sam_mobilesam/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
