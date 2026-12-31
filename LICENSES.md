# Outside models and datasets

Rule (RULES\petfinder-ai-fur-good.md): anything from outside must allow commercial use. Our own stricter rule
for weights: the model's own card must state Apache 2.0, MIT or BSD; if the card is unclear, the model is skipped.

Checked 2026-12-27 by reading each card's README.md on huggingface.co (the raw file, fetched with curl).
"Stated where" quotes the license line in the card's header block.

## Decision (coordinator, 2026-12-27)
From round 3 on we use **DINOv2 ViT-S/14 only**. Its card states Apache 2.0 and it was trained on LVD-142M,
not ImageNet, so the question below about ImageNet-trained weights does not arise for it. The four
ImageNet-trained models (DINO ViT-S/16, MobileNetV4, EfficientNet-Lite0, ConvNeXt nano) were used once, in the
round 2 comparison only, and are dropped from all further work. Nothing shipped in `site\` uses them.

## Smaller student model (trained twice on 2026-12-28, not good enough, NOT shipped): `src\distill.py`
- **Starting weights: the same DINOv2 ViT-S/14** (`vit_small_patch14_dinov2.lvd142m`, card states `license: apache-2.0`,
  trained on LVD-142M, not ImageNet), cut down to a few of its 12 transformer blocks. No other pretrained weights.
  A ViT-Tiny from random weights is available as an option (`--student vit_tiny_random`); it uses no outside weights.
- **Unlabeled photos it learns from:** starter adoption and Pawpularity photos assigned to folds 2 to 4, and the Open
  Images CC BY 2.0 photos (training and validation parts only; the held-out fifth is not used). No labels are used.
- Oxford-IIIT Pet photos are not used for training, only for scoring.

## Models used in the round 2 comparison (as-is, no fine-tuning)

| Name (timm) | Source URL | License | Stated where (exact text) | Trained on (per card) |
|---|---|---|---|---|
| vit_small_patch14_dinov2.lvd142m | https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m | Apache 2.0 | README.md header: `license: apache-2.0` | LVD-142M, self-supervised (DINOv2). Original: github.com/facebookresearch/dinov2 |
| vit_small_patch16_224.dino | https://huggingface.co/timm/vit_small_patch16_224.dino | Apache 2.0 | README.md header: `license: apache-2.0` | ImageNet-1k, self-supervised (DINO) |
| mobilenetv4_conv_medium.e500_r224_in1k | https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r224_in1k | Apache 2.0 | README.md header: `license: apache-2.0` | ImageNet-1k |
| efficientnet_lite0.ra_in1k | https://huggingface.co/timm/efficientnet_lite0.ra_in1k | Apache 2.0 | README.md header: `license: apache-2.0` | ImageNet-1k |
| convnext_nano.in12k_ft_in1k | https://huggingface.co/timm/convnext_nano.in12k_ft_in1k | Apache 2.0 | README.md header: `license: apache-2.0` | ImageNet-12k, then ImageNet-1k |

Weights are downloaded by timm from those pages as safetensors files into `models\hf_cache` (not in git).

## Models checked but not used

| Name (timm) | Source URL | License on card | Why not used |
|---|---|---|---|
| vit_base_patch16_siglip_224.webli | https://huggingface.co/timm/vit_base_patch16_siglip_224.webli | `license: apache-2.0` | Allowed, but about 4 times the size of the others; too heavy for a model that runs in the browser. No small SigLIP was checked. |
| convnext_pico.d1_in1k | https://huggingface.co/timm/convnext_pico.d1_in1k | `license: apache-2.0` | Allowed; convnext_nano chosen instead. |
| mobilenetv4_conv_small.e2400_r224_in1k | https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k | `license: apache-2.0` | Allowed; kept as a smaller fallback. |

Ruled out without fetching a card (from memory, so re-check before relying on it): ConvNeXt V2 and DINOv3 weights,
which I recall carry non-commercial or custom licenses.

## Open point for the Rules Officer
- Four of the five models were trained on ImageNet, whose images come with research-only terms, while the weights
  themselves are published under Apache 2.0. The contest rule speaks of the license of the model, and by that the
  weights pass. If the host reads it as covering training data too, only DINOv2 (LVD-142M) is unaffected by the
  ImageNet question, and its data has its own unknowns. Worth one question to the host before the final entry.
- Only the timm cards were read. The original authors' repositories were not re-read.

## Datasets

| Name | Source | License | Stated where |
|---|---|---|---|
| Contest starter data (petfinder-adoption-prediction, petfinder-pawpularity-score) | Kaggle competition `petfinder-ai-fur-good`, downloaded 2026-12-27 with the Kaggle tool | Contest rules | Coordinator's summary in RULES\petfinder-ai-fur-good.md; the rules pages themselves are not saved yet |

| Oxford-IIIT Pet Dataset (7,390 photos; 999 used) | https://www.robots.ox.ac.uk/~vgg/data/pets/ (images.tar.gz and annotations.tar.gz from thor.robots.ox.ac.uk, downloaded 2026-12-27) | CC BY-SA 4.0 | Dataset page, section "License", read 2026-12-27: "The dataset is available to download for commercial/research purposes under a Creative Commons Attribution-ShareAlike 4.0 International License. The copyright remains with the original owners of the images." |
| Open Images V7, validation split (2,343 photos used) | Image list and labels from https://storage.googleapis.com/openimages/ ; photos from https://open-images-dataset.s3.amazonaws.com/validation/ (downloaded 2026-12-27) | Photos: CC BY 2.0 | The `License` column of validation-images-with-rotation.csv reads `https://creativecommons.org/licenses/by/2.0/` for every photo used. Author and source page of each photo are kept in results\outside\open_images_used.csv. The label files' own licence (I recall CC BY 4.0 from Google) was not re-read. |

Decisions (coordinator, 2026-12-27, round 5):
- **Oxford-IIIT Pet stays as evaluation only: never trained on, never shipped.** It is split once into a tuning half
  (choices) and a locked half (final picks), `results\outside\oxford_split.csv`.
- **The pet check stays, so Open Images is credited** here and in CREDITS.md.

How each outside dataset is used:
- **Oxford-IIIT Pet: evaluation only.** Stand-in "visitor" photos for the look-alike test and the held-out check of the pet
  test. Nothing trained on it, nothing from it is in `site\` or in any model. One photo of it appears in the local
  screenshots in results\screens (not in git). Share-alike (the "SA") would matter only if we published something built
  from these photos; we do not. Open point: the contest rule lists CC0, CC BY, MIT and Apache 2.0 as examples; CC BY-SA
  allows commercial use but is not on that list, and "copyright remains with the original owners" is a caveat. Rules
  Officer to confirm it is acceptable for evaluation, or we drop it and use the Open Images cats and dogs instead.
- **Open Images: training and evaluation of two tiny classifiers shipped in the site** (`gallery\petcheck.bin`, "is this a
  cat or dog?", and `gallery\species.bin`, "dog or cat?"): 1,500 non-pet photos and 843 cat and dog photos, split
  60/20/20 into train, validation and held-out. No photo is shipped. CC BY needs credit: if these classifiers stay in
  the final entry, credit "Open Images (photos CC BY 2.0)" in the write-up and repository and link the attribution file.

No other dataset is used.

## Software shipped in the site
| Name | Source URL | License | Stated where |
|---|---|---|---|
| onnxruntime-web 1.31.1 (Microsoft) | https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz | MIT | package.json in the tarball: `"license": "MIT"`. Tarball hash checked against the npm registry; see site\vendor\onnxruntime-web-1.31.1\SOURCE.txt |

The model file in the site (`site\model\dinov2_vits14_int8.onnx`) is the DINOv2 ViT-S/14 weights above, converted to ONNX and to 8-bit by us.

## Other software
Installed from PyPI into the project .venv: torchvision, onnx, onnxruntime, pillow, imagehash, timm (and their
dependencies), alongside torch, lightgbm, scikit-learn, pandas, numpy. Their licenses have not been checked in this
file yet; do that before the public repository is made.
