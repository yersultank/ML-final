# SignBridge AI implementation plan

1. Protect local data and establish the Angular demonstration with responsive routes, browser-only controls, and a Research page derived from the saved baseline reports.
2. Reproduce checkpoint loading in the working Python environment. Add a small local Python HTTP adapter under `backend/` for health, capabilities and isolated inference. A stateless request per isolated sample keeps the initial API small. Add session-scoped streaming only when continuous segmentation has validation evidence. Reuse the existing feature functions and compare browser landmarks with equivalent Python samples before exposing predictions.
3. Approve and record provenance for editorial photography and ASL instruction. Enable Academy lessons only when both a verified reference and a loaded supported label exist. Record actual attempts locally with a versioned schema and a session fallback.
4. Prioritize the research roadmap. Review labels and add consented signers, lock the participant-held-out protocol before training, validate thresholds and report coverage and rejection, then measure independent webcam performance and latency. Use a unique output directory for every run. The training scripts currently default to the baseline directories.

## Repository and specification review

- Git was on an unborn `main` with no tracked files and a missing configured upstream. The original working tree included the entire Kaggle dataset, prepared data and both checkpoints as untracked files before the ignore update.
- `project/` contains collection and audit scripts, static and dynamic preparation and training, separate Python webcam demos and four tests for collection-time resampling and feature handling. The existing README refers to a separate starter directory and predates the current training scripts.
- Both virtual environments pass `pip check`. The root Python 3.11.9 environment has NumPy 1.26.4, MediaPipe 0.10.21 and OpenCV contrib 4.11.0.86. The full ML stack is in `project/.venv`, which also has pandas 2.2.3, scikit-learn 1.6.1, joblib 1.6.0 and PyTorch 2.16.0+cpu. The three-pin `project/requirements.txt` covers the collection dependencies and is insufficient to recreate the training and inference environment.
- Both named checkpoints exist. Each task has metadata, validation scores, a per-class classification report and a confusion matrix. Only the dynamic run has saved epoch histories and a split manifest. The dynamic manifest contains clip, participant and session identifiers and is local-only.
- Saved baseline scores agree with the spec at the stated precision. The static metadata further specifies that the image split follows exact feature deduplication. The static prepared sample count can differ from the post-deduplication total.
- Dynamic metadata confirms a single-signer stratified clip pilot. Its class order puts UNKNOWN before YES, the reverse of their order in the spec's vocabulary list. Future inference must take class order from the checkpoint. The training code requires either one signer or at least three signers and checks class coverage in each split.
- Saved reports support offline split results. The owner-reported webcam summaries and static detection yield lack a verified standalone results artifact for the site. Independent signer evaluation and end-to-end latency have no saved results.

## Run on Windows

Use Node 22.12+ in the 22.x line or Node 24.x. From the repository root in PowerShell:

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd start
npm.cmd run build
```

Open `http://127.0.0.1:4200`. Camera permission is requested from the Translator after Start camera. Research serves only explicitly listed aggregate reports from `project/models/`. Keep the PNG matrix and report files together in each original baseline folder.

Run existing feature tests from the repository root:

```powershell
Set-Location project
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Editorial photography and reference media are pending approval and provenance. The Angular scaffold uses local font stacks with system fallbacks.

## Verification in this workspace

- Angular production build passed with Node 24.24.0. The system Node 25.6.1 is outside the supported Angular 21 versions. The sandbox blocked the compiler subprocess on the first attempt. The Node 24 build ran with approval.
- Headless Chrome loaded all six routes at 1440 px and 390 px. The checks covered saved Research metrics and the dynamic confusion matrix, Academy mode selection, transcript insertion, copy, clear and undo, and preservation of the transcript when the camera stops. Chrome used a simulated camera for start, stop, preview mirroring and route cleanup. A simulated denial verified the permission error message.
- All four existing Python feature tests passed. Both virtual environments passed `pip check`. The static checkpoint loaded with 63 features and 24 matching classes. The dynamic checkpoint loaded into `build_model` as a 1D CNN with matching class order and a 30 by 196 feature contract.
- The build contains only the explicitly selected aggregate baseline files. Checkpoints, prepared data, participant clips and the participant-level split manifest remain local.
- Physical camera input, mobile camera behavior, audible text-to-speech, browser-to-Python feature parity and webcam inference remain unverified. There is no repository frontend lint target. The current Research page provides dynamic history CSV downloads. Training curve plots and selection among future experiment versions are planned.
