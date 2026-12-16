# MatGuide-SAM

**Automatic Segmentation of Material Microstructures via Complementary Prompts and Morphology-Aware Fusion**

MatGuide-SAM segments a micrograph without manual points or boxes. It uses 54 annotated nickel-based superalloy images as a shared reference set. A LoRA-adapted SAM ViT-B encoder supplies features to two prompt generators. One uses both foreground and background prototypes. The other uses foreground alone. The frozen SAM mask decoder produces two probability maps, which are stitched across tiles and combined with grayscale and local contrast by a morphology-aware decoder.

| Component | Implementation |
| --- | --- |
| SAM backbone and LoRA | [SAM](src/segment_anything/), [LoRA](src/lora.py) |
| Complementary prompts | [Multi-layer features](src/local_prompting/multiscale.py), [prototype tokens](src/local_prompting/token_branch.py) |
| Morphology-aware fusion | [General and interface branches, field-level weighting](src/local_prompting/hypothesis_decoder.py) |
| Training | [LoRA and prompts](train.py), [decoder](train_decoder.py), [synthetic fields](src/simulate.py) |
| Prediction and evaluation | [Inference](predict.py), [metrics](src/metrics.py) |

## Setup

Run the commands below from this directory. The reference environment used Python 3.9, PyTorch 2.7.1, torchvision 0.22.1 and CUDA 12.6. Install the PyTorch build for your hardware, then install the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

Download the [original SAM ViT-B checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) separately. The examples assume it is in the parent directory. Change `--sam` to use another location. `weights/` includes `lora_rank64.safetensors`, `prompt.pt`, `foreground.pt` and `morphology.pt`.

## Inference

```bash
python predict.py --sam ../sam_vit_b_01ec64.pth --image dataset/internal/images/177-03.jpg
python predict.py --sam ../sam_vit_b_01ec64.pth --set all
```

The first command writes `outputs/177-03_mask.png` with background 0 and foreground 255. Replace the example path with your own micrograph to run without a query mask. Use `--out` to change the output directory or `--device cpu` to run without CUDA.

## Reproduce the paper results

The second command evaluates all 271 test images using the same 54 supports. For one dataset, replace `all` with `internal`, `Grain` or `EMPS`. The model blends 512 x 512 tiles with Gaussian weights and 64 pixels of nominal overlap, then thresholds the fused probabilities at 0.5. Query masks are used only for scoring.

| Evaluation | Images | mIoU | Area fraction MAE (pp) |
| --- | ---: | ---: | ---: |
| internal | 12 | 0.9016 | 2.28 |
| Grain | 165 | 0.8692 | 4.22 |
| EMPS | 94 | 0.5631 | 13.55 |
| pooled | 271 | 0.7644 | 7.37 |
| dataset_mean | 271 | 0.7779 | 6.68 |

`outputs/all_54shot/` contains one mask directory per source, `metrics.csv` with per-image scores and a final mean row, and `summary.csv` with the table aggregates. `pooled` weights every image equally. `dataset_mean` gives each dataset one third of the weight. Both use unrounded values.

The `iou` column measures foreground IoU. `boundary_f1` uses a two-pixel tolerance. `area_bias_pp` is predicted minus annotated foreground area as a percentage of the field. `area_mae_pp` averages the absolute differences in percentage points. The optional `--shots N` selects 1 to 54 supports by image similarity when using a smaller bank. The table uses all 54.

## Training

```bash
python train.py lora --sam ../sam_vit_b_01ec64.pth --out runs
python train.py prompt --sam ../sam_vit_b_01ec64.pth --weights runs --out runs
python train.py foreground --sam ../sam_vit_b_01ec64.pth --weights runs --out runs
python train.py decoder --sam ../sam_vit_b_01ec64.pth --weights runs --out runs
python predict.py --sam ../sam_vit_b_01ec64.pth --weights runs --set internal
```

LoRA uses all 54 source images for 50 epochs. The two prompt generators train separately for 10 epochs each with cached encoder features and two supports per query. The prompt and decoder stages use the fixed 43/11 split in `dataset/split.json`. The 11 validation images were also seen during LoRA adaptation. The decoder stage excludes each training query from the 43-image support bank. Validation images and synthetic fields use the entire 43-image bank.

The decoder uses 320 procedural training fields and 80 procedural validation fields generated locally. It fits the general head, the selector and the interface head. Each convolutional head trains for 30 epochs by default. `--epochs N` changes the duration for the chosen stage. Selection maximizes mean validation IoU across the available groups while allowing a decrease of at most 0.005 on real validation images from the preceding stage. The supplied seed-42 weights use epochs 26 and 16. Training raises an error if no epoch qualifies.

To retrain just the decoder, run `python train.py decoder --sam ../sam_vit_b_01ec64.pth --out runs` with the supplied upstream weights. For inference with these new weights, also place the three upstream files in `runs/`. The original paper weights remain under `weights/`. The full external test sets were used to study transfer during model development. Their labels did not enter training or checkpoint selection.

## Data and attribution

Each source under `dataset/` contains `images/` and `masks/`. The [manifest](dataset/manifest.csv) records the source, paired filenames and image SHA-256. The [training split](dataset/split.json) refers only to `train`. The internal test set contains superalloy and Al-Zn micrographs and excludes an exact training duplicate. Grain covers grain interiors in 316L stainless steel. EMPS covers particles in electron micrographs. External masks encoded as 0 and 1 may appear black in a viewer.

Grain and EMPS are from WUT-AI-AI4Mat, [Microscopy image segmentation datasets with mask annotations](https://doi.org/10.5281/zenodo.24402746), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the complete test splits are included, organized by source.

The SAM implementation in `src/segment_anything/` is adapted from Meta's Segment Anything and carries its Apache 2.0 license. The original LoRA implementation is credited in `LICENSE`. The software licenses do not grant rights to the image data.
