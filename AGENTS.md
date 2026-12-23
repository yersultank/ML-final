# AGENTS.md — SignBridge AI repository instructions

## Read first
- Read root `PROJECT_SPEC.md` before planning or editing. It records the owner's interview decisions, research roadmap, design system, existing baseline and MVP acceptance criteria.
- This is a university Machine Learning final project, not a website-first startup. Preserve current ML code/results; prioritize data, reproducibility, honest evaluation and usable demonstration over secondary features.
- Inspect the local repository before assuming its structure, installed dependencies, model artifacts or Git state. The project owner uses Windows and Python 3.11 in `.venv`. Existing ML is in `project/`. Report discrepancies instead of guessing.

## Work safely and incrementally
1. Check `git status --short`, current branch, project tree and relevant files. Never reset/clean/stash/discard the owner's changes or overwrite existing files/artifacts without authorization. Don't commit, push, delete data or change branches unless requested.
2. Inspect/create or merge `.gitignore` before scaffolding. Ignore .venv/, __pycache__/, *.pyc, node_modules/, dist/, .angular/cache/, OS/editor caches, .env files (allow .env.example), raw datasets/ and data_v2/, prepared data and large binary checkpoints (*.joblib, *.pt, *.pth, *.pkl, *.npz) by default; preserve source, lockfiles and small authorized reports/manifests. Do not automatically untrack previously tracked files or rewrite history. Avoid `git add -A` until reviewed. No secrets, private participant data or huge datasets in Git.
3. Plan focused milestones, implement and verify each. Ask only when a material ambiguity blocks progress; follow agreed scope. Add new dependencies only when justified, pin/lock compatible versions, avoid upgrading working ML environment gratuitously. No remote/public deployment, real payments, external lead submissions, or credential handling without separate approval.
4. Use small, readable, maintainable code and meaningful names; avoid unnecessary framework layers. Use Angular frontend and Python backend (follow spec; document any backend framework decision). Avoid creating a nested Git repository. Reuse existing scripts and functions, don't rewrite a working classifier just to build website.
5. Run available build/lint/tests after changes, test representative browser widths and interactions (if tooling available), and report exact checks, pass/fail and what could not be tested. Document reproducible Windows commands and dependency requirements. Don't claim success for work you haven't run.
6. At end of each task summarize changed files, tests, limitations and next logical step. Keep spec informed if an agreed decision changes, not for unapproved scope expansion.

## ML and data integrity (non-negotiable)
- Existing baseline paths: `project/models/static/best_static.joblib`, `project/models/dynamic/best_dynamic.pt`. Current numerical results in PROJECT_SPEC.md are owner-reported; verify saved files before showing results in-app.
- Never invent any metric, experiment, learning curve, demo prediction, participant count, latency, testimonial, progress, or confidence percentage. For unmeasured research use exactly "Not measured yet"; missing model shows "Model unavailable". Tests may use explicit synthetic fixtures, never silently expose synthetic predictions in production UI.
- Label splits correctly: static image-level Kaggle split not signer-independent; dynamic single-signer pilot not external test; preliminary webcam checks not objective population accuracy. Display sample counts and limitations; compare models within same task and protocol. Distinguish detection yield, accuracy, coverage/rejection and model score.
- Preserve original datasets, split manifests and baseline checkpoints; new outputs use unique run paths. Don't train with held-out participants/clips; no augment before splitting; no test tuning. Save seeds, preprocessing/feature and class versions, metadata, results, provenance and limitations.
- Reuse `prepare_static_dataset.hand_features` (63 features) and `prepare_dynamic_dataset.sequence_features` (30×196 features) unchanged for existing checkpoints. Dynamic loader uses `train_dynamic.build_model`. Read actual signatures and checkpoint metadata; test parity before browser inference. If any schema mismatch, fail clearly rather than guessing or coercing. Only load trusted local checkpoints.
- Runtime supported labels are detected from verified loaded models, not hardcoded promises. J/Z, digits and new gestures remain unavailable until validated. Never output UNKNOWN/NO HAND/UNCERTAIN as recognized text.
- Hybrid translator: score/temporal stability, segment/rearm and context; ambiguous results need confirmation/retry; never add per frame or silently hallucinate. Validate thresholds on validation, not final test. Experimental sliding-window preview and clip fallback must be labeled honestly.
- Academy: known lesson context, correct verified reference photo/video, truthful classification feedback. Do not equate classifier confidence with gesture quality. Give specific anatomical feedback only from validated geometric/trajectory checks, otherwise general retry. Never invent corrections.

## UI and product rules (approved decisions)
- English, responsive desktop-first, Research + Human-centered. Canvas #FAF9F6, surface #E5E9E3, text #192F2B, accent #167565. Newsreader editorial headings, Source Sans 3 UI, IBM Plex Mono metrics. Use accessible contrast and functional status colors.
- Home: authentic human-centered photos, balanced five sections (Hero, Social Impact, Translator & Academy, Research, Business). Professional tools for Translator/Academy; research report layout for Model Performance. Use restrained hierarchy, consistent spacing, functional panels/tables and clear controls.
- NO floating decorative cards, decorative circles, brain imagery, generic neon/purple AI gradients, unnecessary badges, filler feature cards, fabricated social proof. Do not copy a proprietary interface. Use approved/permissioned assets with provenance (no invented source or rights). No AI-generated reference ASL images/videos; mark missing assets honestly.
- Routes: Home, Translator, Academy (guided + free practice), Research/Model Performance, Pricing, About; lesson/practice route as needed. No registration, database of users, checkout, paywall, XP/levels, complex secondary features or multilingual implementation.
- Progress: localStorage, versioned, resettable, actual attempts only; session fallback if storage fails. Pricing is a hypothetical business showcase; all implemented functionality remains free for demo.
- Camera/start-stop/permission/connection states must be functional, with clear errors; clean up camera on leaving route. Prefer local video processing in browser and transient landmarks to Python; no saving/uploading raw video. Never request access before user action. Keep inference state bounded per session, reset on disconnect. No model fake when offline.
- All interactive controls must work or have clear disabled states. Preserve transcript when appropriate; keyboard focus, labels, captions, readable contrast, responsive layouts, reduced motion. Site is not a certified interpreter; no unsupported capability claims.

## Initial task and boundaries
First milestone is the UI scaffold, not retraining. Inspect repo, protect local files with .gitignore, propose minimal structure `frontend/` + `backend/` alongside existing `project/`, implement Angular pages and shared tokens/navigation, test build and document run commands. Implement camera and local UI controls where feasible; real inference adapter can follow. Never auto-retrain or change current model features during UI work. Research page should parse verified saved reports or a traceable derived manifest; absent artifacts must be visibly unavailable. Integrate checkpoints in next milestone, compare real webcam outcome to prior demos; then perform research runs in separate versioned folders.

## Done
- Explicitly state which features are working vs scaffolds/planned.
- Run relevant tests and analyze real output; do not fabricate verification.
- Preserve ML assets, original data and owner changes.
- Follow PROJECT_SPEC.md for detailed acceptance criteria, experiments and current vocabulary.
