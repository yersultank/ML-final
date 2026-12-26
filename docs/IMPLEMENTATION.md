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

Open `http://127.0.0.1:4200`. Camera permission is requested from the Translator after Start camera. Research serves the selected baseline reports from `project/models/` and the derived JSON export. Keep the PNG matrix and report files together in each original baseline folder.

Run existing feature tests from the repository root:

```powershell
Set-Location project
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Editorial photography is pending. Academy serves reference photos and animations with documented provenance. The Angular site uses local font stacks with system fallbacks. [Academy assets](ACADEMY_ASSETS.md)

## Research result export

Research includes the archived baselines, three leave-one-signer-out development experiments, two clip holdouts, and two timed webcam runs. The eight-word external run has 38 completed windows. It includes 32 target signs, three other movements, and three no-hand prompts. The comparison run tested 25 signs with a signer seen during training. The webcam tables use the saved logs from the Python evaluator. The incomplete zero-window run and the static recording with mixed signing standards are excluded.

To regenerate the aggregate file from the local saved artifacts, run this command in CMD from the repository root.

```cmd
project\.venv\Scripts\python.exe project\export_research.py
```

The exporter checks signer separation in LOPO, clip uniqueness in clip holdouts, split sizes, model selection, saved webcam outcomes and confusion matrix totals. It writes `frontend/research-data/dynamic-experiments.json` with aggregate counts, scores, source paths, and the archived dynamic validation curves. Recording identifiers, participant metadata, checkpoints and datasets stay local. The site can build from the committed aggregate file without the local experiment directories.

## Verification in this workspace

- Angular production build passed with Node 24.24.0. The system Node 25.6.1 is outside the supported Angular 21 versions. The sandbox blocked the compiler subprocess on the first attempt. The Node 24 build ran with approval.
- Headless Chrome loaded all six routes at 1440 px and 390 px. The checks covered saved Research metrics and the dynamic confusion matrix, Academy mode selection, transcript insertion, copy, clear and undo, and preservation of the transcript when the camera stops. Chrome used a simulated camera for start, stop, preview mirroring and route cleanup. A simulated denial verified the permission error message.
- All four existing Python feature tests passed. Both virtual environments passed `pip check`. The static checkpoint loaded with 63 features and 24 matching classes. The dynamic checkpoint loaded into `build_model` as a 1D CNN with matching class order and a 30 by 196 feature contract.
- The build contains only the explicitly selected aggregate baseline files. Checkpoints, prepared data, participant clips and the participant-level split manifest remain local.
- Physical browser camera input, mobile camera behavior and audible text-to-speech remain unverified. There is no repository frontend lint target. Research provides training curves and the original archived history CSV downloads.

## Local inference API

`backend/server.py` uses Python's standard HTTP server on `127.0.0.1:8765` for the local demo. It loads the fixed, trusted `team_lopo_09_v1` refit checkpoint once and delegates preprocessing and scoring to the Python timed webcam pipeline. Each request is independent and landmarks are kept only during inference. Angular's development proxy exposes `/api/` at the site's origin.

- `GET /api/v1/capabilities` reports the loaded model version, feature and landmark schemas, supported labels and capture mode. `UNKNOWN` is reserved for rejection and omitted from the supported labels.
- `POST /api/v1/dynamic/clip` takes `application/json` with `schema` set to `mediapipe_holistic_unmirrored_v1`, integer `width` and `height` from the original frame, and `frames`. Each frame contains an increasing clip-relative `time_s` and 75 `landmarks` in pose, anatomical left hand, anatomical right hand order. Each point is `[x, y, z, visibility]` or `null`; hand visibility is `1` when present. The API accepts 4–240 frames spanning 0.4–10 seconds, with a 2 MiB request limit.
- The response includes `status`, `label`, `candidates` with model scores, `model_version` and `detail`. Only `recognized` has a transcript-eligible label. `unknown`, `no_hand`, `uncertain` and `bad_recording` return a null label. Scores and the current score and margin thresholds are inherited from the Python demo.

Timed capture loads the local MediaPipe WebAssembly assets on first use. It samples up to 15 frames per second from the unmirrored video and scales the longest edge to at most 640 pixels. It keeps those frames temporarily in memory and extracts landmarks after recording, so detector processing speed does not set the capture rate. Short word clips use 2.5 seconds and the longer phrase option uses 4 seconds. Timed capture uses the same opt-in first-suggestion setting as Live signs.

### Browser detector compatibility

Chrome with `@mediapipe/holistic` 0.5.1675471629 and Python with MediaPipe 0.10.21 processed the same decoded PNG frames in the same order. The check used the original and horizontally flipped variant of [Hello1.ogv by E5SUON](https://commons.wikimedia.org/wiki/File:Hello1.ogv), every third frame of [ASL AMERICAN SIGN LANGUAGE.gif by Fuzheado](https://commons.wikimedia.org/wiki/File:ASL_AMERICAN_SIGN_LANGUAGE.gif), and a black control clip. Both source files are under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Media and mirrored or extracted frames were used locally for engineering checks and are excluded from the site and Git.

Both detectors placed the detected hand on the same anatomical side in 19 of 20 frames in each one-hand variant, with the opposite side absent. On 16 two-hand frames, the left hand was detected in all frames by both and the right hand in 15 by Python and 16 by Chrome. Median absolute difference in shared, valid normalized XY input features was 0.0081, 0.0169 and 0.0093 for the three sign clips respectively. Both pipelines returned identical decisions on all four clips, including rejection of the black control. The two-hand clip depicts a sign outside the demo vocabulary and was accepted as HELP by both pipelines, so agreement on it is a false accept. This small compatibility check measures geometry and decision agreement. Live webcam accuracy, rejection rates and latency are **Not measured yet**.

For the browser flow, headless Chrome used `Hello1.ogv` as the simulated camera input. The Angular client sent 38 frames of landmarks to the running Python API, which returned HELLO. The transcript stayed empty until confirmation, and Undo removed the added word. A synthetic rejection response was used to check the rejection message. Stopping a capture prevented its request. The layout was checked at desktop width and 390 px.

## Experimental hands-down Translator

The Translator loads its live vocabulary from `/api/v1/translator/capabilities`. With all checkpoints present, this is 24 static letters and 38 isolated words and phrases. The lower–raise–lower workflow detects one signing event in the browser and submits a bounded landmark-only request to `/api/v1/translator/event`. Both shoulders need to remain in frame. At rest, hands can be lower in the picture or below the frame. If hand tracking disappears without evidence of lowering, the result is offered for review. A long capture gap resets the active clip. Raw frames are held briefly in the browser only when needed for the separate Hands detector. The transcript supports automatic insertion, review, typing and Undo. A new rest posture can rearm the same sign, and consecutive letters in the fingerspelling sequence form a word.

Academy practice quizzes at `/academy/practice` use the lesson library and loaded Academy model capabilities. Recognition questions use local reference photos and complete animations. Camera questions reuse the lesson capture and progress flow. Round results stay in the current quiz session. Actual camera attempts also update saved Academy progress.

The full-vocabulary head provides the 30 existing dynamic labels, and the separate eight-word refit provides the new labels. Focused contexts restrict the candidate vocabulary. In mixed mode, a stable letter ranks above word candidates that missed their automatic gate. Conflicting strong results require review. The eight-word head has low automatic coverage in mixed mode because its closed-set predictions often score outside words highly. Use its focused context for successive new words.

When MY_NAME_IS is added automatically or confirmed manually, the Translator temporarily requests the letters-only model. Accepted letters join into one name. Space closes the name, restores the previous context and invalidates any pending letter result. Undo can restore the name context. The default insertion setting uses review for timed clips outside the name entry flow.

The optional **Always add first suggestion** setting inserts the first candidate from a completed sign, including candidates returned for review. Events with no suggested label prompt a retry. The setting also preserves explicit confirmation for the J/Z pilot. The existing model thresholds and candidate order apply in all insertion modes.

The J/Z pilot uses five clips per letter from one signer and session. The split reserves one clip per letter for validation and one per letter for the clip holdout. It reuses locked development splits for negative motion examples and adds jitter and stationary examples to training only. The selected random forest recognized one of two validation letters and both held-out letters. It accepted none of the 183 other motion clips in either split. The results describe isolated clips. New-signer and continuous-camera results are **Not measured yet**. The Translator offers J and Z for confirmation in All signs and Fingerspelling, including name entry. Academy offers a local camera check.

To train the checkpoint from the repository root in PowerShell, run this command with the source archive and a fresh output directory. The API loads the reviewed local run at `project/experiments/motion_letters_jz_balanced_v1`.

```powershell
$archiveJZ = Join-Path $env:USERPROFILE 'Downloads/Telegram Desktop/Nurlybay_s01 j(3).zip'
project\.venv\Scripts\python.exe project\train_motion_letters.py $archiveJZ project\experiments\motion_letters_jz_balanced_v1
```

`project/calibrate_translator.py` writes `backend/translator_gates.json` using the historical static image validation split, the full-vocabulary validation clips, and development folds for the eight-word experiment. Mixed-mode selection caps observed acceptance of other examples at 18% for the full model and 10% for the eight-word model. The updated full-model mixed gate correctly accepts 117 of 172 known validation clips and accepts 22 of 131 other examples. Its previous gate correctly accepted 86 known clips and accepted 10 other examples on the same data. The file records each gate and its validation counts. Continuous webcam accuracy is **Not measured yet**. The external 38-window test is excluded from calibration. See `frontend/tests/gesture-rest.test.mjs` and `backend/tests/test_translator.py` for boundary and scoring checks.
