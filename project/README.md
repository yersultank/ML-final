# SignBridge AI collection and research

Use 64-bit Python 3.11 on Windows. From the repository root, select the environment that contains the ML dependencies. In this workspace it is `project/.venv`. Run these commands from the repository root for a fresh setup.

~~~powershell
py -3.11 -m venv .venv
$python = (Resolve-Path .venv\Scripts\python.exe).Path
Set-Location project
& $python -m pip install -r requirements-ml.txt
& $python -m pip check
& $python -m unittest discover -s tests -v
~~~

`requirements.txt` is sufficient for webcam collection and dataset preparation. `requirements-ml.txt` adds training, checkpoint inference and test dependencies. The pinned CPU wheel supports the existing checkpoint environment. The experiment CLI also accepts `--device cuda` if you supply a compatible CUDA-enabled PyTorch environment.

## Team collection on Windows CMD

Run from a fresh checkout of `ml/teammate-integration` with 64-bit Python 3.11 installed. Each team member uses their assigned participant ID. Keep the same ID across sessions.

~~~cmd
cd project
py -3.11 -m venv .venv
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt
set "PERSON=p03"
"%PY%" collect_sequences.py --person "%PERSON%" --session s01 --classes GOODBYE HELLO HELP NO PLEASE SORRY THANK_YOU YES UNKNOWN --reps 15 --seconds 2.5 --camera 0 --output participant_data\final_v1\dynamic
"%PY%" audit_data.py participant_data\final_v1\dynamic
~~~

Use the agreed ASL references for each label. At the countdown, get into the starting position. After **REC** appears, perform one complete sign and then relax between takes. Use varied nuisance movements for `UNKNOWN`, such as touching your chin, adjusting your hair or making an incomplete sign. Use **S** to start a take, **U** to undo a take from this launch, **N** to advance, and **Q** to quit. Run the same recording command again to resume. If camera 0 is busy or unavailable, close other camera apps or try camera 1.

For an optional static webcam check, collect consented samples with the same participant ID and keep the CSV separate for evaluation.

~~~cmd
"%PY%" collect_static.py --person "%PERSON%" --session s01 --classes C O M N T G H P I A L Y --reps 5 --camera 0 --output participant_data\final_v1\static\%PERSON%_s01.csv
~~~

Share only the consented recording files directly with the team member merging the dataset. Keep participant data outside GitHub and use a new session ID for a separate recording session.

## Collect with a webcam

Use consented participants with pseudonymous IDs. These examples run from `project/`, using the PowerShell variable above. Verify each sign against a trusted ASL reference and vary lighting, distance and natural speed across sessions. Captures store landmarks or features. The webcam image is displayed locally and flipped for preview.

### Static letters

~~~powershell
& $python collect_static.py --person p02 --session s01 --classes A C M N T G H P --reps 10 --output participant_data/pilot_v3/static/p02_s01.csv
& $python audit_data.py participant_data/pilot_v3/static/p02_s01.csv
~~~

Press **S** for a two-second countdown and hold the sign with exactly one hand visible. Relax before the next repetition. **N** skips to the next class and **Q** or **Esc** exits. Each repetition writes a single observation to an exclusive new CSV using the Kaggle preparation header, including `f0` through `f62`, plus participant, session and observation ID. The `path` field is blank because webcam images are never stored. Choose a new CSV path for another launch. The current static vocabulary excludes J/Z and digits.

### Dynamic signs

~~~powershell
& $python collect_sequences.py --auto --person p02 --session s01 --classes GOODBYE HELLO HELP NO PLEASE SORRY THANK_YOU YES UNKNOWN --reps 25 --output participant_data/pilot_v3/dynamic
& $python collect_sequences.py --person p02 --session s02 --classes UNKNOWN --reps 25 --seconds 2.5 --output participant_data/pilot_v3/dynamic
& $python audit_data.py participant_data/pilot_v3/dynamic
~~~

**S** arms automatic capture. Keep shoulders and wrists visible from a relaxed hand position below the displayed line. Raise your signing hand or hands, perform one sign, and lower all signing hands. A short confirmed rest closes the clip and rearms the collector. The segmenter discards short or interrupted clips and waits for rest after a timeout. Use timed capture for signs that remain near or below the line, no-hand negatives, or takes whose boundaries the heuristic misses. In timed mode, **S** starts a single countdown and recording. Use `--camera 1` if the default camera is unavailable.

**N** advances and **Q** or **Esc** exits. **U** undoes the most recent take saved for the current class in this launch. For recovery, rename the corresponding `.undone` file back to `.npz` before restarting collection so it counts toward the target. When a class reaches its target, it stays on screen so you can undo the final take or press **N**. Keep one collector per participant and session. To resume, repeat the command with the same output directory, participant and session. `--reps` is the total per class across timed and automatic takes. To deliberately collect a different set of timed negatives, use a new session ID.

The recorder writes the same V2 schema of pose33, anatomical left21, right21, visibility, relative timestamps, and capture metadata. New files record the capture mode. Pilot a few takes first and audit them before collecting the full set. For a planned external test, use a dedicated participant ID such as `p04` and reserve it in the development protocol.

## Local inference

~~~powershell
& $python realtime_static.py --camera 0
& $python realtime_dynamic.py --camera 0 --duration 2.5
& $python realtime_dynamic.py --camera 0 --auto
~~~

Use **Space** to record a timed clip. In automatic mode, present an isolated sign between visible rest intervals. The Python collector and demo share the segmenter and use unmirrored MediaPipe Holistic landmarks. The baseline dynamic checkpoint learned timed clips, so automatic boundaries can change its input distribution. Live segmentation quality, validated acceptance thresholds and unseen-signer performance are **Not measured yet**. The current score and margin are heuristic model scores. The demo previews one result per completed segment. Use only trusted local model files.

## Fixed-split pilots on the existing datasets

Run from `project/` with the full ML environment. Choose fresh names for each run.

~~~powershell
& $python run_pilot.py static --data prepared/static_landmarks.csv --output experiments/static_pilot_new
& $python run_pilot.py dynamic --data prepared/dynamic_sequences.npz --split-manifest models/dynamic/splits.csv --output experiments/dynamic_pilot_new
& $python audit_segmentation.py --data data_v2 --output experiments/segmentation_new/replay.json
~~~

Each classifier is evaluated on both feature widths with zero and one augmented copy per training sample. All arms share their task's split. The static pilot reconstructs the legacy stratified image split using its seed and preprocessing rules. The dynamic pilot requires the original per-clip split manifest. Augmented fits see twice as many training examples per epoch. All arms are compared on validation macro F1, then the selected checkpoint alone is scored on the historical holdout. The [pilot report](../docs/ML_PILOT.md) gives the results and limits.

A static 2D checkpoint uses 42 wrist-centered XY coordinates with XY-only scaling. The existing static 3D schema keeps 63 features. The dynamic 98-feature schema is 49 XY landmarks per frame with missing coordinates still zero-filled. It removes depth and the explicit presence channel together. Runtime checks for missing hands still use the original landmark masks. To try either pilot checkpoint locally, pass its path explicitly to the corresponding webcam demo with `--model`.

### Live preview with speech on Windows

The experimental sliding-window demo supports `--live --speak`. The camera window displays the result and Windows speech reads one supported word after three consecutive windows agree. Keep your hands in view briefly after signing, then move both hands out of frame to rearm. `UNKNOWN` and rejected predictions are silent. Press **Q** or **Esc** to exit. Use the timed evaluator for measured accuracy.

From `project` in CMD, try the checkpoint for the eight new words if the local experiment is available:

```cmd
".venv\Scripts\python.exe" realtime_dynamic.py --model "experiments\teammates_new8_lopo_20261226_v1\refit\1d_cnn.pt" --research-vocabulary --live --speak --duration 2.5
```

## Controlled dynamic experiments

The [two-participant results](../docs/TEAM_EVAL.md) contain the shared-vocabulary protocol, the local demo checkpoints, and reproduction commands.

After collection, prepare the 30 × 196 baseline features in a new output file. This can combine the original clips and the new directory without modifying either source. Use the same prepared file for controlled comparisons.

~~~powershell
& $python prepare_dynamic_dataset.py --data data_v2 participant_data/pilot_v3/dynamic --output prepared/dynamic_pilot_v3.npz
& $python train_dynamic_experiments.py --data prepared/dynamic_pilot_v3.npz --reserve p04 --plan
~~~

`--reserve p04` requires `p04` in the prepared data. Omit it if you have no dedicated external signer. LOPO requires at least two other development signers and training coverage of every development class in each fold. Each fold trains on all other development participants and evaluates all clips of the held-out participant, with missing class support visible in the report. Epoch counts and model settings are fixed before LOPO. External participants are excluded from model fitting, augmentation and scoring.

When training begins, use a fresh directory for each run.

~~~powershell
& $python train_dynamic_experiments.py --data prepared/dynamic_pilot_v3.npz --reserve p04 --output experiments/pilot_v3_base
& $python train_dynamic_experiments.py --data prepared/dynamic_pilot_v3.npz --reserve p04 --features v2_geometry_velocity_v1 --output experiments/pilot_v3_extended
& $python train_dynamic_experiments.py --data prepared/dynamic_pilot_v3.npz --reserve p04 --features v2_geometry_velocity_v1 --augment 1 --output experiments/pilot_v3_extended_aug1
~~~

Choose a subset with `--models BiGRU SVM 'Random Forest'`. The full comparison also includes LSTM, GRU and 1D CNN. SVM and Random Forest flatten the full masked sequence through the same adapter used at inference. BiGRU pools the bidirectional hidden sequence. The runner saves the dataset hash, seed, protocol, schema and options alongside fold checkpoints, split manifest, per-person and per-class metrics, confusion matrices and out-of-fold predictions. Mean metrics weight each held-out signer equally. Keep participant-level outputs local.

| Feature schema | Columns per frame | Definition |
| --- | ---: | --- |
| `v2_body_mask_196` | 196 | Original coordinates and presence masks |
| `v2_body_xy_98_v1` | 98 | XY coordinates for the same 49 points with missing coordinates zero-filled |
| `v2_geometry_v1` | 224 | Base plus per-hand joint-angle cosines, wrist-to-tip distances and palm normal with a validity bit |
| `v2_wrist_velocity_v1` | 202 | Base plus per-hand XY wrist velocity per normalized clip phase and an adjacent-frame validity bit |
| `v2_geometry_velocity_v1` | 230 | Geometry and velocity extensions together |

Augmentation adds bounded per-hand XY offsets and small joint perturbations to training copies only. It retains the original masks, absent coordinates and wrist-relative depth origin. The geometry and velocity extensions are derived again after augmentation. For ablations, keep the input file, participant reservation, seed, model budgets and augmentation setting fixed while changing one factor. LOPO scores are development estimates, with particular uncertainty for a small number of signers. SVM probabilities are fit within the training fold and have no independent calibration claim.

To replay a trusted experiment fold checkpoint from this runner, pass its `.pt` or `.joblib` path explicitly to `realtime_dynamic.py --model`. The loader checks the declared schema, input size and class order before use. The default path still reads the original dynamic checkpoint.

The webcam collection flow, shoulder-relative rest segmentation, additional model families and joint/velocity experiment ideas were adapted from the teammate repository at revision `374dd286198b77ff98cfc79da34ccc4723b12729`. [Source repository](https://github.com/margulan-murataly/ml-project-sign-rec/tree/374dd286198b77ff98cfc79da34ccc4723b12729/project)
