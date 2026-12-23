# SignBridge AI — Project Specification
**Version:** 2.0, website + ML research MVP  
**Repository:** ML-final (existing Windows workspace: `C:\Projects\ML-final`)  
**Course:** Machine Learning final project · Team of three  
**Document status:** agreed product direction; implementation and research results must be verified in the repository.

## 1. Purpose and scope

SignBridge AI is a research-driven web application for American Sign Language (ASL) recognition and interactive learning. It addresses communication and learning barriers through webcam-based recognition, practice and feedback. It is primarily a **Machine Learning research project**, not a commercial website project.

Recommended time allocation: 70% ML/data/experiments, 20% website and integration, 10% business demonstration. These are project priorities, not an instructor rubric.

The first release is an isolated-sign classifier with limited continuous recognition where validated. It must not imply full ASL grammar translation, interpreter replacement, or universal recognition. Use English throughout the website; prepare strings for future localization without implementing Russian/Kazakh now. Desktop-first; responsive layout for smaller screens, but mobile camera recognition is not guaranteed until tested.

### Target vocabulary vs present capability

- Target: all 26 ASL letters, digits 0–9, eventually 30–50 common words/short expressions.
- Present trained static checkpoint: 24 letters (A–I, K–Y, excluding J/Z).
- Present dynamic checkpoint: GOODBYE, HELLO, HELP, NO, PLEASE, SORRY, THANK_YOU, YES, UNKNOWN.
- J and Z, digits and additional signs are planned; activate them only when a validated model and accurate reference materials are available.
- Similar handshapes such as O/0 or F/9 may require contextual disambiguation. Do not assume orientation alone resolves every case.
- Academy has known lesson context. Translator may offer candidate alternatives or request clarification rather than silently guessing.
- Academy and verifiable ML results take priority if the deadline becomes tight.

## 2. Source-of-truth inventory and measured baseline

Existing code lives in `project/`. Inspect the actual local files; the following inventory and numbers were reported by the owner from prior terminal runs, not independently verified in the remote chat environment. Confirm against saved artifacts before publishing any metrics. If unavailable or contradictory, display **Not measured yet** or a truthful source-unavailable status.

| Path under project/ | Role |
|---|---|
| collect_sequences.py, sequence_features.py, audit_data.py | V2 raw clip collection and auditing |
| prepare_static_dataset.py | Hand landmark extraction from ASL Alphabet images; reusable hand_features |
| train_static.py | SVM, Random Forest and MLP comparison |
| realtime_static.py | Webcam demo and manual evaluation |
| prepare_dynamic_dataset.py | Fixed-length temporal features; reusable sequence_features |
| train_dynamic.py | LSTM, GRU and 1D CNN comparison; reusable build_model |
| realtime_dynamic.py | Webcam clip evaluation and experimental sliding-window preview |
| datasets/ | Local downloaded dataset; do not commit wholesale |
| data_v2/ | Raw participant clips; private/local |
| prepared/ | Derived data, including static_landmarks.csv and dynamic_sequences.npz |
| models/static/ | best_static.joblib, validation_metrics.csv, confusion_matrix.png, test_report.txt, metadata.json |
| models/dynamic/ | best_dynamic.pt, validation_metrics.csv, confusion_matrix.png, *_history.csv, splits.csv, test_report.txt, metadata.json |

### Static baseline — Kaggle image-level split, not signer-independent

7200 attempted photographs; 5586 usable (77.6% detection yield), 24 classes. 3910 train / 838 validation / 838 test. Detection yield is not classification accuracy.

| Model | Validation accuracy | Validation macro F1 |
|---|---:|---:|
| MLP | 99.16% | 98.87% |
| SVM | 99.05% | 98.70% |
| Random Forest | 98.33% | 97.84% |

Winner: MLP. Held-out image test: accuracy 97.85% (820/838), macro precision 97.67%, macro recall 97.44%, macro F1 97.52%. M, N, I and P had weaker class F1; C, M and N had lower detection yield. User suspected some T images were mislabeled and G/H/P varied in orientation; this is a hypothesis requiring manual review, not proof of dataset-wide errors.

Preliminary webcam check: 23/24 (95.83%), C was predicted as O. The signer deliberately matched the Kaggle examples, including suspected atypical signs; do not report this as an independent test of correct ASL. Repeat with verified references and a separate signer.

### Dynamic baseline — one signer (p01), one session

Raw audit: 240 valid clips, 6 static clips, 234 dynamic/UNKNOWN clips; 2 UNKNOWN clips rejected because shoulders were insufficiently visible. Prepared: 232 clips, 9 classes, shape (232, 30, 196). Split: 138 train / 47 validation / 47 test, stratified by clip from the same person/session.

| Model | Validation accuracy | Validation macro F1 | Selected epoch |
|---|---:|---:|---:|
| 1D CNN | 97.87% | 97.76% | 49 |
| LSTM | 89.36% | 89.05% | 33 |
| GRU | 87.23% | 87.22% | 10 |

Winner: 1D CNN. Held-out clip test: accuracy 91.49% (43/47), macro precision 92.75%, macro recall 91.85%, macro F1 91.46%. HELP and THANK_YOU F1 0.80, UNKNOWN F1 0.83.

Webcam pilot: 20/27 correct (74.07%), 5 explicit rejections (NO HAND or UNCERTAIN), 2 wrong concrete predictions (GOODBYE→YES, UNKNOWN→PLEASE). Coverage of concrete decisions 22/27 (81.48%); accuracy among those decisions 20/22 (90.91%). Report overall accuracy/rejections too; never use selective accuracy alone. Signer began some movements late. Informal live observations: little perceived lag or jumping; no hands generally rejected; fist near cheek sometimes classified as PLEASE. This is qualitative evidence, not measured latency or external accuracy.

No unseen-person performance has been measured. Do not compare static and dynamic accuracy as if they were equivalent tasks. The current web frontend/backend has not been verified as implemented.

## 3. ML research roadmap (preserve baseline)

Keep existing artifacts unchanged and label every new run with a unique experiment ID, dataset version, split manifest, seed, hyperparameters, class list, preprocessing version, metrics and hardware/software context. Save reports, confusion matrices, training history and model separately. Do not overwrite baseline with a newer run. Track limitations and provenance, consent and license information for datasets/assets.

| ID | Experiment | Current state / design |
|---|---|---|
| E01 | Baseline model comparison | Measured: static SVM/RF/MLP & temporal LSTM/GRU/1D CNN on their respective split |
| E02 | Original vs extended | Planned: Kaggle/static+own; dynamic p01 vs additional signers, using a shared locked evaluation protocol |
| E03 | Original vs cleaned | Planned: review suspect labels and naturally varied angles; document removals/replacements |
| E04 | Single vs multi-signer | Planned: participant-held-out evaluation |
| E05 | Basic vs extended features | Planned: hand angles/distances/orientation, temporal movement features and ablation |
| E06 | With vs without augmentation | Planned: train-only realistic transformations; preserve orientation-dependent classes |
| E07 | Hyperparameter tuning | Planned: validation only, track search and comparable budget |
| E08 | Confidence threshold analysis | Planned: acceptance coverage, rejection/false accept rates, calibration and accuracy tradeoffs |
| E09 | Offline vs webcam | Preliminary same-person checks above; independent evaluation still planned |

### Collection / evaluation rules

- Keep original raw data. Collect p01/p02/p03, separate sessions, consistent verified ASL technique, varied camera, lighting, distance and natural speed. Target fourth unseen participant for final test if feasible.
- Capture more UNKNOWN hard negatives (near-face fist, touching hair, transitions, incomplete signs, ordinary non-target gestures); separate NO HAND from unknown hand gestures at inference. Do not claim an open-set detector can know every unsupported gesture.
- Collect own static 24 letters, digits, dynamic J/Z; first prioritize existing supported classes and M/N/C/T/G/H/P review. Plan ~10 static and ~25–30 dynamic repetitions per signer/session as feasible, not a quality guarantee.
- Split by person/source/session/clip before augmenting. No frames of an original clip in different splits. Avoid near-duplicate leakage in public data and disclose absent signer IDs. For limited signers, report group holdout or leave-one-person-out (LOPO) with explicit small-N limitations; tuning must not use final test. Current script's >=3-person mode holds out one signer for validation and one for test, leaving only one training signer with three people; improve or document this before drawing conclusions. Ideally reserve p04 and use p01–p03 with group validation, never train on p04.
- Use fixed common external test protocol for original/extended/cleaned variants; keep development and final test sets separate. Report actual metrics per person/class and failure types.
- Model confidence is not sign-quality or calibrated correctness. Compare thresholds using validation, including rejected predictions, not test.
- Evaluate real capture conditions, transitions, repeat letters, camera permissions, missed landmarks, idle false accepts, latency and frame rate. Measure end-to-end latency separately from model inference time.
- No invented results, even for visual polish. Never quietly replace an uncertain result with a likely English word.

## 4. Product routes and MVP acceptance

Suggested routes (names may be adapted consistently): /, /translator, /academy, /academy/:lesson or /practice, /research, /pricing, /about. All links must work, with coherent navigation and mobile layout. No accounts, payments, leaderboard, complex gamification, enterprise dashboards, multilingual UI, or database of users in this release.

### 4.1 Home — balanced, five sections
1. Hero: product mission, one primary Start Learning action and secondary Try Translator. Authentic editorial photo of people communicating, not a floating mockup.
2. Social impact: explain educational/communication problem factually without invented statistics.
3. Translator and Academy: concise authentic product previews, direct actions.
4. Research: expose the actual research contribution and link to Model Performance.
5. Business: explain potential Freemium/organizational value, link Pricing/About. Shared footer.

Avoid text that merely repeats surrounding UI. Do not claim full A–Z, all numbers or broad vocabulary are already recognized. Use actual supported labels.

### 4.2 Translator — professional tool
- Webcam preview; start/stop; camera status, permission and connection states; optional landmark overlay and mirror preview toggle. Preview mirroring must not alter inference input.
- Detected sign, model score and alternatives when available. No false score presented as guaranteed correctness.
- Hybrid acceptance: automatically append stable/high-confidence, segmented recognized signs; ambiguous results require confirmation/retry. Manual confirm mode available. Do not append every frame; allow repeating same letter/sign after verified new event or explicit confirmation. Never append UNKNOWN, UNCERTAIN, NO HAND or other rejection.
- Editable transcript, space, punctuation/manual edits, undo, clear, copy, text-to-speech with capability fallback. Preserve text if camera/backend goes offline.
- No technical static/dynamic model switch required for user. Use context if needed to disambiguate letter/digit/word. If continuous segmentation is not validated, explicitly provide single-clip mode and distinguish experimental live preview from accepted continuous translation. Avoid hallucinated grammar.
- Camera can be stopped instantly and tracks cleaned up when leaving route. Permission only in response to a user action. No raw recording saved by default.

### 4.3 Academy — practical education
Two modes: Guided Learning (suggested order) and Free Practice (any verified available lesson), no artificial locks. Modules: letters, numbers, words, phrases; show planned/unavailable when model or reference is not available. Actual lesson: verified reference + instructions, optional webcam, repeat target, live status and meaningful feedback, retry/next/back, result, progress. Basic recognition exercises/test options when useful; no complex rewards or XP.

Static references: authentic photographs of correct ASL, text. Dynamic references: short real videos + text, accessible captions or equivalent instructional text, replay. Use only approved own/permissioned assets with provenance; no generated ASL hand reference images/video. Missing reference → lesson unavailable, not a fabricated example. Human photos for marketing must also have verified rights; do not imply photo subjects endorse the product.

AI Feedback:
- Static: known target class, stable prediction, confidence, and validated geometry-based finger/hand orientation checks where reference tolerances are supported. If no reliable correction is possible, give general retry/position advice, not invented anatomical critique.
- Dynamic: class prediction and confidence, clip completeness/visibility and basic feedback; trajectory comparison only as a separately validated extension. No fabricated quality percentages.
- Known lesson target can resolve category ambiguities; it does not replace the required correct output.
- Record locally lesson completion, prior attempts, correctness, and problem signs. Recommend weak-sign practice from actual stored attempts. No account needed; localStorage versioned schema, reset control, no storing frames or raw landmarks. If storage unavailable, keep session-only state and notify. No fake progress.

### 4.4 Model Performance (/research)
Tab between Static and Dynamic; select experiments or dataset versions. Read results from real artifact/registry files or a documented export derived from them, with labels/provenance. Show split protocol, class counts, train/val/test sizes, model ranking by validation macro-F1, held-out scores for winner, per-class report, confusion matrix, training curves if saved, latency/coverage only if measured, webcam limitations and conclusions. Display units and sample counts prominently; compare within same task/protocol. Clearly mark current single-signer pilot and lack of independent testing. Planned/missing experiments show “Not measured yet”; never fabricate placeholders, curves, participants or results. Do not train models from website.

### 4.5 Pricing and About
English, concise: Free baseline Translator and initial lessons; Premium concept for advanced learning, feedback and analytics; organizations/B2B contact or information. Hypothetical demo pricing explicitly labeled (e.g. $7.99/month only if designated proposed, not validated). No checkout, paid gates, real subscriptions, real leads sent without explicit configuration. About describes mission, team if names known, social impact and honest system limits; no invented endorsements. Entire implemented demo usable free.

## 5. Design system (approved)
Visual direction: **Research + Human-centered.** Home communicates social value with real people photography; Academy and Translator read as real professional working tools; Research is an editorial research report/lab. One coherent system.

- Canvas #FAF9F6, neutral surface #E5E9E3, primary text #192F2B, accent #167565. Define tokens for contrast-safe muted/disabled/error/warning/success roles and visible keyboard focus; assess contrast rather than relying on color alone.
- Newsreader for editorial headings (home), Source Sans 3 for body, navigation and professional UI, IBM Plex Mono for measurements. Obtain fonts from permitted sources or provide sensible fallbacks; don't block use when fonts fail.
- Grid and generous whitespace, restrained borders and small corner radii. Purposeful typography, editorial asymmetric layout, alignment and restrained motion. No floating cards, decorative circles, brain imagery, purple gradient/ornamental AI conventions, gratuitous badges, fake credibility. Functional grouped panels and tables are OK.
- Use real, source-approved human photography; don't use AI-generated ASL instruction material. Use meaningful alt text, captions, clear labels, headings, keyboard controls, reduced motion, accessible statuses and layouts. Main tools desktop-first, all pages responsive; mobile camera functionality must be honestly qualified if untested.

## 6. Architecture and integration boundaries

Existing Python ML is authoritative. Preferred initial structure, validate against repo:

```
ML-final/
  AGENTS.md
  PROJECT_SPEC.md
  .gitignore
  project/           # existing ML scripts, data, checkpoints; keep working
  frontend/          # Angular web app
  backend/           # Python API/inference adapter, tests
  docs/              # run guide, experiment manifests, asset/dataset provenance
```

Use Angular and Python (Django/REST/WebSocket is proposed; choose smallest reliable implementation with rationale, do not add a database just for MVP). Inspect installed node/npm/Python and existing packages first. Keep Python 3.11 virtual env at repository root if present and known compatible numpy 1.26.4 / MediaPipe 0.10.21 / opencv-contrib-python 4.11.0.86 / pandas 2.2.3 / scikit-learn 1.6.1. Confirm exact installed versions with pip check; lock tested environment, no arbitrary upgrades.

Design web frontend around a typed inference service, independent of presentation. Prefer browser camera + local landmark extraction; send only transient numeric landmarks and timestamps over local API/WS. Verify browser and Python landmark schema/handedness/coordinate conventions using comparable samples before enabling predictions. Do not silently pass mismatched landmarks into models. If browser detector incompatibility prevents reliable integration, keep Python webcam demo as an explicit local fallback (not a claim of completed browser integration). No cloud/API key requirement.

Existing feature contracts:
- Static `prepare_static_dataset.hand_features(points, width, height, is_left)`: 21x3 landmarks → 63 floats; wrist center, aspect ratio, scale, handedness canonicalization. Hands label semantics assume mirrored input; current raw unmirrored Python path inverts reported label. Use exact same preprocessing and verify browser conventions. Model `best_static.joblib` is fitted sklearn pipeline, labels via classes_, predict_proba; load only trusted local artifact.
- Dynamic `prepare_dynamic_dataset.sequence_features(points,times,width,height,visibility,frames=30)`: raw pose33 + left21 + right21, per-frame timestamps, shoulder-based normalization and masks; output (30,196) with 49 selected points ×4. Existing `train_dynamic.build_model` recreates architecture. Checkpoint `best_dynamic.pt` includes architecture, state_dict, classes, frames, input_size, feature_schema=v2_body_mask_196. Load trusted local checkpoint; eval mode and inference only. Avoid mixing anatomical left/right or z conventions. Do not alter preprocessing or feature count without versioning/retraining.
- One shared adapter returns explicit status, candidates/score, model version, timestamp/event ID, and optional validated feedback. Define versioned JSON contract; validate shapes, nonfinite/missing representation and increasing timestamps. JSON cannot represent NaN: transmit missing coordinates as null plus mask/visibility, reconstruct NaN at adapter boundary. Require explicit width/height, no JPEG/video upload in hybrid design. Backend state must be session-scoped and bounded, reset on stop, disconnect, or camera change; do not persist landmarks. Make no guessed inference when backend is absent. Use health/capabilities endpoint to expose only loaded supported labels and mode. Document API after choosing implementation.

Implement decision engine in a separately testable module. Calibrate confidence, movement boundaries, smoothing, neutral/rearm and event deduplication on validation. Static and dynamic scores not directly comparable until calibrated; use event and context-aware routing. Realtime sliding-window preview remains experimental until validated. Preserve manual clip/confirm fallback.

## 7. Delivery order and definition of done

**Tonight / website first phase:** inspect repo and dependency versions; protect Git; create frontend scaffold, tokens, navigation, responsive Home/Translator/Academy/Research/Pricing/About; implement real functioning non-ML actions and local progress; show honest disabled/unavailable states for unconnected model. Use existing measured reports only if verified. No random or timer-generated predictions. Add approved asset provenance and mark missing lessons. Build, lint/test, document start commands.

**Next:** collect and clean data, run E02–E09 in separate outputs; implement/test inference adapter and exact feature parity; integrate actual checkpoints (no separate replacement models). Implement hybrid acceptance and validated feedback; add available lessons only as supported labels expand.

**Final:** evaluate on held-out participants; test bugs/edge cases, document actual results, limits, reproduction and demonstration. Preserve checkpoints; include only appropriate small reports and authorized artifacts in Git, document data/model acquisition. Instructor rubric not yet available; reconcile if supplied.

Acceptance: all links/buttons meaningful; camera not auto-started; clear loading/error/recovery; copy/edit/undo/clear/speech supported or honestly disabled; no bogus predictions or metrics; research comparison trustworthy; actual lesson check uses real output; progress persists locally; UI readable/keyboard-accessible at desktop and small width; code builds and tests run with reported outcomes; Windows local run instructions documented. Final defense centers on data, metrics, experiments and limitations, website as demonstration.
