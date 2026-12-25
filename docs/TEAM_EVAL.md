# SignBridge participant holdouts

## Dynamic protocol

The shared-vocabulary datasets contain two people. The preparation command merges two recording IDs belonging to the same person into `p01` and assigns the second person the pseudonym `signer_b`. The prepared files retain the original IDs and alias map locally. All records from one person stay on the same side of a split.

Both architectures use the same 30 × 98 XY representation, the same clip IDs within each experiment, 60 fixed epochs, no augmentation and identical seeds within each fold. The comparison measures clip classification using the highest-scoring class. It uses recorded windows and a forced decision per clip. The mean gives equal weight to each held-out person.

| Vocabulary | Usable clips | Model | Mean accuracy | Mean macro F1 | Macro F1 holding out p01 | Macro F1 holding out signer_b |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 8 signs + UNKNOWN | 502 | BiGRU | 67.12% | 65.89% | 49.04% | 82.74% |
| 8 signs + UNKNOWN | 502 | 1D CNN | 68.44% | 68.34% | 52.16% | 84.52% |
| 24 signs + UNKNOWN | 822 | BiGRU | 60.48% | 56.28% | 42.55% | 70.00% |
| 24 signs + UNKNOWN | 822 | 1D CNN | 64.48% | 61.74% | 40.62% | 82.85% |

The two original-vocabulary training folds contain 135 and 367 clips. The expanded training folds contain 215 and 607 clips. Each new class has 15 clips from p01 and five from signer_b. Differences between the two directions reflect both the change of person and the different amounts of training data. The historical single-signer scores use a different protocol.

On the **same 502 original-vocabulary holdout clips**, the nine-class CNN got 303 correct and the expanded CNN got 283 correct. On the additional signs the expanded CNN got `MORE` right on 6/20 clips and `WATER` on 9/20. The chosen configuration for the first webcam demonstration is the smaller vocabulary. The expanded version remains a research preview. The five longer phrases and `ME` lack a matching second participant and were left out of both comparisons.

Both runs selected 1D CNN by the mean held-out macro F1. Each refit checkpoint uses both development participants. The metrics above belong to the held-out fold checkpoints. Performance of the refit checkpoints on a separate third signer and live segmentation performance are **Not measured yet**. Acceptance thresholds still need calibration on development data.

## External static ASL evaluation

**Not measured yet.** The previously inspected webcam CSV used a different signing standard for some letters, so it is excluded from the ASL benchmark. A future webcam check requires samples recorded against verified ASL references for the same 24 classes.

## Local artifacts and Windows runs

The prepared datasets are `project/prepared/dynamic_team_09_v1.npz` and `project/prepared/dynamic_team_25_v1.npz`. The ignored `project/experiments` directories `team_lopo_09_v1` and `team_lopo_25_v1` contain manifests, metrics, histories, fold checkpoints, confusion matrices and refits.

Run from `project` in Windows CMD after installing `requirements-ml.txt`. Use fresh dataset and run names for another run. Set `RAW_TEAM_ID` to the other signer's recorded metadata ID.

~~~cmd
set "PY=.venv\Scripts\python.exe"
set "RAW_TEAM_ID=RECORDED_TEAM_ID"
set "EXPANDED=AGAIN BATHROOM CAT EAT FATHER FINE GO_TO GOODBYE HELLO HELP LEARN LIKE MILK MORE MOTHER NO PLEASE SIGN SORRY THANK_YOU UNKNOWN WANT WATER WHAT YES"
"%PY%" prepare_dynamic_dataset.py --data data_v2 participant_data/final_v1 --person-alias p02 p01 --person-alias "%RAW_TEAM_ID%" signer_b --output prepared/dynamic_team_09_new.npz
"%PY%" train_dynamic_experiments.py --data prepared/dynamic_team_09_new.npz --features v2_body_xy_98_v1 --models BiGRU "1D CNN" --epochs 60 --seed 42 --refit-winner --output experiments/team_lopo_09_new
"%PY%" prepare_dynamic_dataset.py --data data_v2 participant_data/final_v1 --person-alias p02 p01 --person-alias "%RAW_TEAM_ID%" signer_b --classes %EXPANDED% --output prepared/dynamic_team_25_new.npz
"%PY%" train_dynamic_experiments.py --data prepared/dynamic_team_25_new.npz --features v2_body_xy_98_v1 --models BiGRU "1D CNN" --epochs 60 --seed 42 --research-classes %EXPANDED% --refit-winner --output experiments/team_lopo_25_new
~~~

To try the two completed dynamic models locally, run one command at a time and use **Space** to capture each sign. The decision thresholds remain heuristic.

~~~cmd
"%PY%" realtime_dynamic.py --model experiments/team_lopo_09_v1/refit/1d_cnn.pt --camera 0 --duration 2.5
"%PY%" realtime_dynamic.py --model experiments/team_lopo_25_v1/refit/1d_cnn.pt --research-vocabulary --camera 0 --duration 2.5
~~~
