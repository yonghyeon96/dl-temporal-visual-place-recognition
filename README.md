# When does temporal context help visual place recognition?

Can a longer sequence compensate for a weaker image descriptor? This project compares visual place recognition across viewpoints, day and night, and summer and winter. It also tests what happens when a camera samples a route at a different interval from the reference traversal.

On Nordland, **DINOv2-L reached 59.82% with 31 observations, while SALAD reached 62.29% with five**. Longer histories helped every encoder in the full-route comparison. The gain was largest for the smaller general-purpose models.

![Full-route recall by sequence length and within-block recall by visible motion and lighting](figures/results.png)

## Results

**Recall@1** counts a prediction as correct if its top-ranked reference is within two frame IDs of the aligned reference. A frame interval has no fixed distance in meters. The scores below average three simulated query strides equally.

| Encoder | Input | 5 frames | 21 frames | 31 frames |
|---|---|---:|---:|---:|
| DINOv2-S | 224² | 32.57% | 53.65% | 57.27% |
| DINOv2-B | 224² | 34.50% | 55.54% | 58.43% |
| DINOv2-B | 322² | 38.86% | 57.65% | 59.62% |
| DINOv2-L | 322² | 43.73% | 57.41% | 59.82% |
| DINOv2-SALAD | 322² | 62.29% | 66.00% | **68.41%** |

[Full-route results](results/phase5/summary.csv) use the same 1,660 winter queries and summer candidates, raw normalized features and multi-stride matching. Each candidate receives its best mean cosine score over reference strides 1, 2 and 3. Every length reserves 90 history frames. The 224 pipeline center-crops and the 322 pipeline resizes directly. SALAD changes both encoder tuning and aggregation.

### Where the system failed

With a **local gallery of 260 candidates per block**, SALAD at length 31 scored **71.15%** over 3,900 evaluations. In the [image-based audit](results/phase6/condition_primary.csv), recall was 99.76% for higher motion, 5.21% for low motion, 51.42% for low light and 56.25% for mixed conditions. The higher-motion figure describes a subset. Low-motion views accounted for 910 of 1,125 errors. Repeated observations of the same frame across strides are correlated.

Optical flow and pixel differences classified every frame pair in block 4 as low motion. Physical stops cannot be verified without speed or pose labels. After sustained darkness began, recall with 31 observations was [95.00% with at least one brighter query image and 13.53% with all-dark inputs](results/phase6/history.csv). These groups occur at different times along one route, so the contrast is descriptive.

### Did learning help?

In [five-fold blocked evaluation](results/phase4/summary.csv), DINOv2-S achieved 40.57% with multi-stride search, 37.74% with a stride-classification MLP and 36.16% with a retrieval-loss MLP. The learned rules did not consistently improve retrieval. This experiment used five observations and 338 candidates per block. Each fold assigned three disjoint blocks to training, one to validation and one to testing. Both objectives shared initial weights for each of three seeds. Matched-stride results use the true interval for diagnosis.

## Reproduce

To check the saved tables and compile the notebook cells locally, run the following from the repository root with Python 3.11 or later. The first command uses only the standard library. The optional second command requires Matplotlib.

```bash
python scripts/verify.py
python scripts/plot.py
```

For a full run, open the notebooks in Google Colab using one Drive account. Use a fresh runtime per notebook and choose **Runtime → Run all**. A Tesla T4 was used for the GPU experiments. The recorded environment included Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, NumPy 2.4.6, pandas 2.2.3 and OpenCV 4.14.0. The notebooks also use Pillow, Matplotlib and tqdm. Colab and Torch Hub versions may change.

1. Create `MyDrive/DL_Project3`. Place [Gardens Point Walking](https://drive.google.com/drive/folders/1xBtVGiKXKsTjBPk33y6W44GS3ygcxvN-) under `GardensPointWalking/` in that directory. The three subfolders `day_right`, `day_left` and `night_right` each contain Image000.jpg through Image199.jpg. A Drive shortcut also works if the account can read its target.
2. Save [Nordland-Part-2020](https://zenodo.org/records/4016653) as `MyDrive/DL_Project3/nordland-part-2020.zip`. Leave it zipped. Phase 2 checks the archive and pairs 1,750 matching IDs per season.
3. Run the notebooks below in order. They cache descriptors in `features/` and create timestamped outputs in `results/` under DL_Project3. Clear stale caches when changing preprocessing, data or weights. Check completed model lists before continuing.

| Run | Question | Saved evidence |
|---|---|---|
| [01 · Gardens Point](notebooks/01_gardens.ipynb) | Does aligned history help under viewpoint and lighting changes? | [Paired results](results/phase1/primary.csv) |
| [02 · Temporal controls](notebooks/02_temporal.ipynb) | How do order, length and sampling interval matter? Keep RUN_BASE enabled. | [Stride comparisons](results/phase2/stride_summary.csv) |
| [03 · Adaptive selection](notebooks/03_adaptive.ipynb) | Can penalties, confidence gates or learned weights select a stride? | [Transfer results](results/phase3/summary.csv) |
| [04 · Blocked validation](notebooks/04_blocked_cv.ipynb) | Does the training objective change retrieval? | [Paired folds](results/phase4/block_R1.csv) |
| [05 · Long histories](notebooks/05_long_history.ipynb) | How do larger encoders and place-specific descriptors compare? Run through the final Large cell on GPU. | [Length sweep](results/phase5/length_gain.csv) |
| [06 · Failure diagnosis](notebooks/06_diagnosis.ipynb) | When does visual ambiguity limit retrieval? CPU works. | [Darkness transition](results/phase6/onset.csv) |

Phase 6 uses the Phase 5 full-with-Large ZIP and SALAD features. If several runs exist, set P5 in its first cell to the desired archive. The notebooks here have cleared outputs. Selected original CSVs support inspection without Drive access. Rerunning generates detailed predictions, weights and figures. Images, checkpoints and caches stay outside Git.

## Sources and acknowledgment

- [Gardens Point and DeepSeqSLAM](https://github.com/mchancan/deepseqslam) and [Nordland subset and Delta Descriptors](https://github.com/oravus/DeltaDescriptors)
- [SeqSLAM](https://doi.org/10.1109/ICRA.2012.6224623) inspired the simplified temporal alignment baseline.
- [ResNet](https://arxiv.org/abs/1512.03385), [DINOv2](https://github.com/facebookresearch/dinov2) and [DINOv2-SALAD](https://github.com/serizba/salad) provided model designs and pretrained weights. The inference head in Phase 5 follows the [SALAD authors' implementation](https://github.com/serizba/salad/blob/main/models/aggregators/salad.py).
- OpenAI ChatGPT and Codex assisted with experimental design, implementation, synthetic checks, analysis and documentation. The later experiments were developed after inspecting earlier outcomes and should be interpreted as exploratory.
