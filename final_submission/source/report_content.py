"""Editable text and tables for the SignBridge AI final report."""


REPO = 'https://github.com/yersultank/ML-final'
REFS = [
    ('1', 'Nagaraj, A. ASL Alphabet. Kaggle dataset.', 'https://www.kaggle.com/datasets/grassknoted/asl-alphabet'),
    ('2', 'Zhang, F. et al. (2020). MediaPipe Hands: On-device Real-time Hand Tracking.', 'https://arxiv.org/abs/2006.10214'),
    ('3', 'Li, D. et al. (2020). Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison. WACV.', 'https://arxiv.org/abs/1910.11006'),
    ('4', 'World Federation of the Deaf. Sign Language Rights.', 'https://wfdeaf.org/resources/sign-language-rights/'),
    ('5', 'SignBridge AI. Repository and experiment documentation.', REPO),
]


def report_pages(metrics):
    static, full, shared, new, webcam, jz = (metrics[key] for key in ('static','full','shared','new','webcam','jz'))
    return [
        ('Abstract and introduction', [
            ('link', 'GitHub repository', REPO),
            ('h', 'Abstract'),
            ('p', f'SignBridge AI is a university machine learning system for practicing and recognizing isolated American Sign Language (ASL) signs. The system combines static handshape classification with temporal classifiers, browser landmark extraction, a local Python inference API, and an editable transcript. The archived static MLP achieved {static["accuracy"]:.2%} accuracy (820/838) on a stratified image-level test. A 1D CNN achieved {full["accuracy"]:.2%} (172/183) on held-out clips from signers represented in training. For eight additional words, leave-one-signer-out development yielded {new["f1_macro"]:.2%} mean macro F1 for the CNN. A separate timed webcam session with one signer outside training yielded 27 correct predictions in 32 prompted sign windows, with three rejections and two wrong accepted predictions. These results measure different settings and are reported separately.'),
            ('h', 'Research questions'),
            ('p', 'How well can hand landmarks represent static signs and short movement sequences? How do results change when the evaluation unit is an unseen image, an unseen recording, or a signer outside model training? How can a learner use the model’s prediction while retaining control over the transcript?'),
            ('h', 'Scope'),
            ('p', 'The demonstration handles a finite vocabulary of isolated letters, words and phrases. It includes an experimental mode that segments successive signs from webcam input. Timed webcam results refer to manually prompted capture windows. Continuous segmentation accuracy and end-to-end latency are unmeasured.'),
            ('p', 'Keywords: American Sign Language, hand landmarks, temporal classification, signer holdout, webcam evaluation.'),
        ]),
        ('Problem, relevance and impact', [
            ('h', 'Problem statement'),
            ('p', 'Someone practicing ASL independently can study a reference and repeat the sign. A static resource alone gives no immediate indication of what the learner’s own attempt resembles. The concrete task is to capture one prompted or deliberately segmented sign, predict a label from a bounded vocabulary, and represent uncertainty explicitly.'),
            ('h', 'Social and educational relevance'),
            ('p', 'Sign languages are living languages of Deaf communities, with their own linguistic and cultural contexts. The World Federation of the Deaf emphasizes Deaf participation and leadership in the development of sign-language technologies [4]. A browser-based practice tool could make short, repeatable exercises easier to fit into everyday study. The project does not measure learning gains or community adoption.'),
            ('h', 'Technical and scientific relevance'),
            ('p', 'Webcam input varies with signer, hand orientation, lighting, visibility and timing. Testing a model on new images or new clips can answer a useful engineering question while leaving the question of generalization to a new signer open. SignBridge makes these differences visible through sample counts, split protocols, per-class results and rejection statistics.'),
            ('h', 'Practical use and stakeholders'),
            ('p', 'Learners can study visual references, attempt short exercises and request a camera check. Instructors could use the interface for practice while providing feedback on the language themselves. Researchers can inspect the saved comparisons and error cases. The demo runs locally, with optional camera use and an editable transcript.'),
        ]),
        ('Novelty and related work', [
            ('p', 'The original contribution is the end-to-end integration and evaluation design. The system combines static and temporal recognition, provides distinct vocabulary contexts, and turns predictions into reviewable user actions. It links an educational practice flow to explicit evidence about how the models were tested.'),
            ('table', 'Table 1. Related approaches and the role of SignBridge AI.', [
                ['Resource or method','Contribution','Role in this project'],
                ['ASL Alphabet [1]','Labeled alphabet images','Source of the static image benchmark. Restrict the baseline to 24 static letters.'],
                ['MediaPipe Hands [2]','Hand landmark detection from camera frames','Reuse landmark detection. Train and evaluate separate label classifiers on the extracted features.'],
                ['WLASL [3]','Large video corpus and appearance/pose-based recognition methods','Related isolated-word task. SignBridge studies a smaller, locally recorded vocabulary and builds a prototype around user review.'],
            ], [.23,.30,.47]),
            ('h', 'Where the design differs'),
            ('p', 'An image classifier can return a letter from one hand configuration. A motion sign needs a sequence and a decision about where it begins and ends. SignBridge combines distinct feature paths with context selection, timed capture and a lower–raise–lower experimental boundary detector. Results can be added, reviewed, retried, edited or undone.'),
            ('p', 'The baseline is internally comparable within each split and label set. Cross-paper score comparisons would require a shared dataset, labels and evaluation protocol. WLASL is used as related work; its video clips were not used to train the models reported here.'),
        ]),
        ('Datasets and preprocessing', [
            ('table', 'Table 2. Evaluation data and split units. Rows represent separate studies and may reuse recordings.', [
                ['Study','Scope and size','Split and interpretation'],
                ['Static image baseline','5,586 usable rows; 24 labels','3,910 train / 838 validation / 838 test. Image-level stratification after exact feature deduplication.'],
                ['Historical dynamic baseline','232 clips; 8 signs + UNKNOWN','138 / 47 / 47 clips. One signer and one session.'],
                ['Full dynamic vocabulary','912 clips; 30 signs + UNKNOWN','546 / 183 / 183 clips. Signers appear across splits; clips are held out.'],
                ['Eight additional words','120 clips; two development signers','Two leave-one-signer-out folds. Held-out folds have 40 and 80 clips.'],
                ['External timed webcam','38 windows; one signer outside training','32 sign prompts, three other motions and three no-hand prompts.'],
                ['J/Z motion-letter pilot','10 labeled clips; one signer/session','Five for each letter. Three train, one validation and one holdout per letter.'],
            ], [.25,.31,.44]),
            ('h', 'Preprocessing and data stewardship'),
            ('p', 'Static preprocessing extracts one hand and represents the 21 landmarks relative to the wrist. It accounts for image aspect ratio, scales the hand and canonicalizes handedness. Dynamic preprocessing records pose and hand landmarks with timestamps and visibility, anchors the sequence to the shoulders, normalizes by shoulder span and resamples to 30 frames. The feature schemas track missing landmarks.'),
            ('p', 'Data assignments are frozen before augmentation. The controlled pilot applies augmentation only to training samples. Local team recordings and raw or prepared participant data are separate from the public source code and its aggregate reports.'),
        ]),
        ('Features, algorithms and evaluation', [
            ('h', 'Static and temporal representations'),
            ('p', 'The archived static representation uses 63 values (21 landmarks × XYZ). The controlled static pilot also evaluates 42 XY values. SVM and Random Forest serve as tabular baselines, while the MLP learns nonlinear combinations of handshape features.'),
            ('p', 'The archived temporal representation uses 30 × 196 values with landmark coordinates and visibility masks. The compact temporal representation selects 98 XY values per frame. LSTM, GRU and BiGRU model temporal dependencies. A 1D CNN learns local motion patterns across neighboring frames. The controlled pilot also evaluates flattened SVM and Random Forest baselines.'),
            ('h', 'Model selection and thresholds'),
            ('p', 'Models are ranked by validation macro F1 within each fixed-split experiment. In signer-held-out development, the mean gives each signer equal weight. The full-vocabulary clip model is selected using validation clips. The eight-word model used in the application is refit on both development signers after the fold comparison. The separate 38-window webcam session evaluates that refit, and is excluded from threshold selection.'),
            ('h', 'Metrics and decision quality'),
            ('p', 'Accuracy measures overall correct classification. Macro F1 averages the class-level harmonic means of precision and recall, giving each class equal weight. For webcam use, coverage is the share of known-sign windows with an accepted label. Accuracy among accepted signs is reported alongside known-sign correctness and coverage. Other gestures and no-hand windows are evaluated for false acceptance.'),
            ('h', 'Reproducibility'),
            ('p', 'The repository records run configuration, seeds, feature schemas, split manifests and model reports. The local application uses checkpoints for inference. An accompanying notebook reproduces the reported aggregate summaries from the saved artifacts without retraining.'),
        ]),
        ('System design and architecture', [
            ('fig', 'architecture.png', 'Figure 1. End-to-end inference and learning feedback. Video frames stay in the browser.'),
            ('h', 'Input, processing, model and output'),
            ('p', 'The Angular client requests camera access after a user action. MediaPipe extracts hand or body-and-hand landmarks. Timed mode captures one window. Live signs tracks rest and signing phases, then submits an isolated event to the Python API. The API receives landmark coordinates, frame dimensions and timestamps.'),
            ('p', 'The API checks the input schema and evaluates the relevant static, word/phrase or motion-letter model. It returns a label, a ranked suggestion or a retry state. The client turns that response into an editable transcript or lesson feedback.'),
            ('h', 'Operation beyond the local demo'),
            ('p', 'The implemented system is local. A production deployment would package the browser assets and versioned model artifacts, secure transport, separate inference from training, and monitor latency and rejection rates using privacy-conscious aggregates. Validation across more signers and capture conditions is required before making reliability claims.'),
        ]),
        ('Experimental results', [
            ('table', 'Table 3. Core results. Compare rows only with their stated evaluation protocol.', [
                ['Model and protocol','Accuracy','Macro F1','Test or fold support'],
                ['Static MLP · image holdout',f'{static["accuracy"]:.2%}',f'{static["f1_macro"]:.2%}','820 / 838 images'],
                ['Archived 1D CNN · one-signer clip split','91.49%','91.46%','43 / 47 clips'],
                ['Shared vocabulary BiGRU · clip holdout',f'{shared["accuracy"]:.2%}',f'{shared["f1_macro"]:.2%}','156 / 165 clips'],
                ['Full vocabulary 1D CNN · clip holdout',f'{full["accuracy"]:.2%}',f'{full["f1_macro"]:.2%}','172 / 183 clips'],
                ['New eight-word 1D CNN · LOPO mean',f'{new["accuracy"]:.2%}',f'{new["f1_macro"]:.2%}','Two signer folds, 120 clips'],
            ], [.43,.17,.16,.24]),
            ('fig', 'lopo.png', 'Figure 2. Mean macro F1 on the two development folds of the same eight-word task.'),
            ('p', 'The eight-word CNN led the BiGRU on mean macro F1 (80.73% versus 70.88%). Its fold scores were 83.33% and 78.13%, with 40 and 80 held-out clips respectively. This is development evidence across two signers.'),
            ('p', 'In the historical feature experiment, the validation-selected static MLP with one augmentation copy achieved 819/838 on the reused image holdout, versus 820/838 for the archive. The selected 98-feature BiGRU achieved 45/47 versus 43/47 for the archived CNN on the reused one-signer holdout. These comparisons do not isolate an architecture or augmentation effect.'),
        ]),
        ('Webcam results, decisions and limitations', [
            ('fig', 'webcam.png', 'Figure 3. Outcomes in 32 sign windows from one external signer.'),
            ('table', 'Table 4. Separate counts for target and non-target webcam windows.', [
                ['Outcome','Count','Meaning'],
                ['Known signs correct','27 / 32 (84.38%)','All prompted sign windows are included.'],
                ['Coverage','29 / 32 (90.63%)','Two accepted predictions were wrong.'],
                ['Correct among accepted','27 / 29 (93.10%)','The three rejected signs are outside this denominator.'],
                ['False acceptance','1 / 3 other motions; 0 / 3 idle','The other-motion false accept was labeled BABY.'],
            ], [.31,.33,.36]),
            ('p', 'WORK was once accepted as HOUSE and twice rejected. LOVE was once accepted as FRIEND. SAD was once rejected. In the separate J/Z pilot, the model recognized both held-out clips and one of two validation clips. The Translator requests confirmation for those two motion letters.'),
            ('h', 'User decisions and limitations'),
            ('p', 'The default policy can add a clear live result automatically. Users can choose explicit confirmation or opt in to the first suggestion for a completed sign. Undo and manual editing preserve control. Academy supplies a recognition check against the lesson target. A matching label is evidence of model recognition, rather than an assessment of fluency or technique.'),
            ('p', 'The webcam evaluation has one outside signer and few negative prompts. Accuracy across a population, continuous recognition accuracy and browser latency remain unmeasured. The static evaluation has no signer IDs. The motion-letter sample has only one signer and session.'),
        ]),
        ('Conclusions and references', [
            ('h', 'Conclusions'),
            ('p', 'SignBridge AI demonstrates how static and temporal landmark classifiers can support isolated-sign practice in a local browser application. The study separates model selection from user-facing decisions and reports coverage and rejection explicitly. The held-out clip scores support this constrained task, and the timed camera pilot provides preliminary evidence for one signer outside training.'),
            ('h', 'Next evaluation'),
            ('p', 'Collect consented recordings with more signers and sessions, preserve locked signer-held-out tests, and record transitions, idle periods and unsupported gestures. Evaluate end-to-end delay and sequence-level errors for continuous mode. Work with Deaf signers and educators to assess whether the interface and feedback are useful for practice.'),
            ('h', 'References'),
            *[('link', f'[{n}] {title}', url) for n, title, url in REFS],
            ('h', 'Experiment artifacts'),
            ('p', 'Static and historical dynamic metadata are under project/models. Derived aggregate results are in frontend/research-data/dynamic-experiments.json. Detailed run documentation is in docs/ML_PILOT.md, docs/TEAM_EVAL.md and docs/FULL_DYNAMIC_VOCABULARY.md. The source repository link is on page 2.'),
        ]),
    ]
