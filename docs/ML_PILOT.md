# SignBridge ML pilot — 2026-12-25

The static pilot evaluated 12 model configurations on ASL Alphabet image rows. The dynamic pilot evaluated 24 configurations on clips from one signer and one session. These runs used the existing data and historical holdouts.

## Protocol

| Task | Classes | Training originals | Validation | Historical holdout |
| --- | ---: | ---: | ---: | ---: |
| Static | 24 | 3,910 | 838 | 838 |
| Dynamic | 9 | 138 | 47 | 47 |

- The static split uses the legacy stratified image-level algorithm and seed 42 on the existing prepared CSV. The legacy run has no image split manifest for independent ID comparison. The dynamic run uses the archived train, validation and test clip IDs, which also match reconstruction from the baseline algorithm. No exact duplicate static 3D rows, static 2D projections rounded to six decimal places, or dynamic 196-feature sequences were found in these inputs.
- The static 2D arm uses 21 XY landmarks with XY-only scale normalization. The 3D arm retains the original 63-feature representation. The dynamic 98-feature arm uses XY for the same 49 points as the 196-feature arm. Both use the same normalization and frame sampling. The smaller representation removes depth and the explicit presence bit together. Missing coordinates stay zero-filled, and runtime hand rejection still uses the original masks.
- Each condition uses the same split, class order and seed. The augmentation arm adds one bounded spatial perturbation per training original. Static augmentation jitters XY without flipping the hand. Dynamic augmentation also preserves every landmark mask. Augmented fits see twice as many training samples per epoch, so their scores reflect both the perturbations and the extra training exposure.
- All conditions are ranked by validation macro F1. Neural dynamic models use an upper limit of 60 epochs and 18-epoch validation patience. Static MLP uses up to 350 iterations and records its training loss. SVM and Random Forest have no epoch histories in these implementations. The test partition is scored only for the selected configuration in each task, using a historical holdout already used for the baseline.

## Static validation

Each cell shows **accuracy / macro F1**.

| Model | 63, originals | 63, augmented | 42, originals | 42, augmented |
| --- | ---: | ---: | ---: | ---: |
| SVM | 99.05% / 98.70% | 99.05% / 98.70% | 99.05% / 98.68% | 99.05% / 98.68% |
| Random Forest | 98.33% / 97.84% | 98.69% / 98.30% | 98.69% / 98.09% | 99.05% / 98.55% |
| MLP | 98.93% / 98.56% | **99.28% / 98.97%** | 99.05% / 98.76% | 98.93% / 98.63% |

The 63-feature augmented MLP led validation. It classified 819 of 838 images correctly on the historical holdout, one fewer than the archived baseline. The 42-feature models remained competitive on validation. The dataset supplies no signer IDs, and near-duplicate images were not independently reviewed.

## Dynamic validation

Each cell shows **accuracy / macro F1**.

| Model | 196, originals | 196, augmented | 98, originals | 98, augmented |
| --- | ---: | ---: | ---: | ---: |
| SVM | 93.62% / 93.18% | 93.62% / 93.21% | 93.62% / 93.42% | 93.62% / 93.18% |
| Random Forest | 93.62% / 93.42% | 95.74% / 95.67% | 91.49% / 91.04% | 91.49% / 91.04% |
| LSTM | 95.74% / 95.53% | 91.49% / 89.42% | 95.74% / 95.67% | 95.74% / 95.63% |
| GRU | 87.23% / 87.22% | 93.62% / 93.39% | 97.87% / 97.76% | 97.87% / 97.76% |
| 1D CNN | 91.49% / 91.13% | 97.87% / 97.76% | 97.87% / 97.91% | **100.00% / 100.00%** |
| BiGRU | 95.74% / 95.51% | 97.87% / 97.76% | **100.00% / 100.00%** | 97.87% / 97.76% |

The 98-feature BiGRU with originals and the 98-feature augmented 1D CNN both classified all 47 validation clips correctly. The predetermined run order selected BiGRU on the tie. It classified 45 of 47 historical holdout clips correctly, two more than the archived 196-feature CNN. The two errors were HELP → UNKNOWN and YES → NO. The augmentation effect varied by architecture and feature schema. Results come from one seed, one signer and one session.

## Historical holdouts

| Selected configuration | Correct / total | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static MLP, 63 features, one augmented copy | 819 / 838 | 97.73% | 97.54% | 97.33% | 97.40% |
| Dynamic BiGRU, 98 features, originals only | 45 / 47 | 95.74% | 96.30% | 95.56% | 95.51% |

## Pipeline verification

- All 19 automated tests passed, and the pinned Windows environment passed dependency checks. Reloading each of the 36 pilot checkpoints reproduced its saved validation metrics. Checksums matched for all 257 fingerprinted raw clips, prepared datasets, checkpoint and report files.
- The original V2 archive passed the raw audit with 240 valid clips. Six were outside the dynamic vocabulary. The 232 prepared dynamic clips replayed exactly through the current baseline inference feature pipeline. Both original checkpoints loaded with the expected feature counts and class order. Static preparation also extracted 16 usable hand vectors from a 16-image smoke sample in a temporary directory.
- Automatic segmentation passed synthetic cases for rest and rearm, brief hand loss, two-handed rest, interruption, frame-size change and timeout. Replaying all 234 archived dynamic-label windows armed the segmenter in 55 clips and reached recording in 22. It emitted two inference-ready segments. These timed windows contain no annotated boundaries and can cut off the rest intervals. Live segmentation accuracy, false accepts and latency are **Not measured yet**. Keep timed capture as the current fallback.
- The dynamic LOPO runner accepts the 98- and 196-feature schemas and the existing geometry and velocity extensions. It refuses the current one-signer archive. A synthetic rehearsal exercises participant-isolated folds, external signer reservation, training-only augmentation and weights-only checkpoint loading. Real unseen-signer performance is **Not measured yet**.

## Artifacts and reproduction

Local outputs are in `project/experiments/20261225_static_pilot_v1`, `project/experiments/20261225_dynamic_pilot_v1` and `project/experiments/20261225_segmentation_replay_v1`. Each pilot stores its config, dataset and source fingerprints, fixed split manifest, validation metrics, selected test summary, per-arm checkpoint, confusion matrices, per-class reports and neural training histories. The replay stores its settings and aggregate counts by label. Participant-level artifacts are kept in the ignored experiments directory.

Use the [Windows run commands](../project/README.md#fixed-split-pilots-on-the-existing-datasets) with fresh output names. The next measurement is a small, annotated continuous webcam pilot with rest intervals, transitions and idle periods. Then collect balanced clips from additional consented signers and use LOPO for development while reserving a signer for a separate external test where possible.
