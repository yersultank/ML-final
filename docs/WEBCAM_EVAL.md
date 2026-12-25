# Webcam evaluation with the pilot checkpoints

Run the following in Windows **Command Prompt**. Start a new CMD session or repeat the setup to create a fresh output folder for each evaluation session.

~~~cmd
cd /d C:\Projects\ML-final\project
set "PY=.venv\Scripts\python.exe"
set "STATIC=experiments\20261225_static_pilot_v1\static_wrist_xyz_63_v1\aug_1\mlp\model.joblib"
set "BIGRU=experiments\20261225_dynamic_pilot_v1\v2_body_xy_98_v1\aug_0\bigru\bigru.pt"
set "CNN=experiments\20261225_dynamic_pilot_v1\v2_body_xy_98_v1\aug_1\1d_cnn\1d_cnn.pt"
set "BASE=models\dynamic\best_dynamic.pt"
set "RUN=experiments\webcam_%RANDOM%_%RANDOM%"
mkdir "%RUN%"
~~~

## Static letters

~~~cmd
"%PY%" realtime_static.py --model "%STATIC%" --camera 0 --evaluate --output "%RUN%\static_mlp.csv"
~~~

Hold the prompted letter steadily with one hand, then press **Space** to record the displayed decision. Lower your hand between prompts. There is one check for each of the 24 model letters. Press **Q** or **Esc** to quit.

## Timed dynamic recognition

~~~cmd
"%PY%" evaluate_webcam_dynamic.py --mode timed --duration 2.5 --camera 0 ^
  --model BiGRU "%BIGRU%" --model CNN98 "%CNN%" --model ArchivedCNN196 "%BASE%" ^
  --reps 3 --unknown-reps 3 --idle-reps 3 --seed 42 --confidence 0.65 --margin 0.10 ^
  --output "%RUN%\dynamic_timed"
~~~

Press **Space** on each prompt. After the countdown, perform the requested sign or negative action once during the 2.5-second window. For `IDLE_NO_HAND`, keep your hands outside the frame. This plan has 24 known-word windows, three prompted nuisance movements, and three no-hand windows. All three models score each window from the same capture.

## Automatic segmentation

~~~cmd
"%PY%" evaluate_webcam_dynamic.py --mode auto --duration 7 --camera 0 ^
  --model BiGRU "%BIGRU%" --model CNN98 "%CNN%" --model ArchivedCNN196 "%BASE%" ^
  --reps 1 --unknown-reps 3 --idle-reps 3 --seed 42 --confidence 0.65 --margin 0.10 ^
  --output "%RUN%\dynamic_auto"
~~~

Press **Space** to open a seven-second observation window after the countdown. For sign and movement prompts, rest briefly with shoulders and wrists visible and hands below the displayed line, perform the prompt once, then lower all signing hands and leave them at rest. Automatic boundaries determine the clips within that window. The evaluator records windows where the segmenter emits zero or multiple events. Keep hands outside the frame for idle prompts, and keep the framing and lighting steady throughout each run. Close each camera window before starting the next command. Use the same camera index for both dynamic runs. If the default camera is unavailable, try `--camera 1`.

## Read the results

Each dynamic directory has `config.json`, `attempts.csv`, `events.csv`, and `summary.json`. The summary separates known-word correctness and coverage, false accepts on nuisance movements, and false accepts during idle. Each completed window contributes once per model. On negative prompts, any accepted vocabulary word is a false accept. The event log distinguishes an explicit `UNKNOWN` decision from `UNCERTAIN`, `NO HAND`, and `BAD RECORDING`. A window with no automatic segment has its own count.

The paired comparison uses the same score and margin thresholds for all models. The scores are uncalibrated, and timed and automatic results use different capture protocols. Treat the results as a local webcam check. The evaluator stores decisions and aggregate counts locally and does not save video or landmarks.
