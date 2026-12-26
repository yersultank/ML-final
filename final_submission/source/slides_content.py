"""Slide content and timed English speaker notes."""

SLIDES = [
    dict(title='SignBridge AI', tag='01 / A / 0:00–0:25', kind='cover',
         subtitle='Landmark-based ASL recognition for interactive learning',
         note='We built SignBridge AI, a machine learning system for recognizing isolated signs in American Sign Language. We will explain the problem, show what our evaluations measured, and demonstrate the working browser application.'),
    dict(title='A feedback loop for ASL practice', tag='02 / A / 0:25–1:15', kind='columns', columns=[
        ('The problem', 'A learner can replay an example, but a reference alone gives no immediate feedback on their own attempt.'),
        ('Our task', 'Recognize a supported letter, word or short phrase from one webcam signing event.'),
        ('Practical value', 'Learners can repeat a sign, see what the system recognized and correct the output.'),
    ], footer='Scope: isolated ASL signs · Educational prototype',
         note='An independent learner can watch a dictionary clip and repeat it, but the reference alone cannot respond to their attempt. Our research question was whether landmarks from an ordinary webcam could provide a useful recognition check. We limited the task to one supported sign at a time. This makes it possible to inspect the errors and decide what to show the learner. Sign languages are living languages, and the value here is creating another opportunity to practice them.'),
    dict(title='From landmarks to a usable system', tag='03 / A / 1:15–2:05', kind='columns', columns=[
        ('MediaPipe Hands [1]', 'Supplies the hand landmarks used by the recognition pipeline.'),
        ('WLASL [2]', 'Studies isolated-word recognition from video at a much larger vocabulary scale.'),
        ('Our contribution', 'Separate static and motion classifiers, signer-aware evaluation, and a user-controlled transcript with retry and review.'),
    ], footer='[1] Zhang et al., 2020 · [2] Li et al., WACV 2020',
         note='MediaPipe provides landmarks. Our job was to design the features, classifiers and decisions built on top of them. WLASL shows how large-scale video recognition can use appearance and pose. We worked with a smaller, locally recorded vocabulary. What distinguishes our project is the combination of static and motion recognition, explicit tests across signers, and decisions a user can correct in the interface. Now I will hand over to our second speaker for the data flow and evaluation.'),
    dict(title='One webcam event, two feature paths', tag='04 / B / 2:05–2:55', kind='figure',
         picture='architecture.png', footer='Angular + MediaPipe → landmark event → local Python API → transcript or practice feedback',
         note='The browser extracts landmarks, and the camera video stays in the browser. For static letters, we normalize the hand around the wrist and use 63 values. For movement, we normalize the sequence around the shoulders and resample it to 30 frames. The full-vocabulary model uses 98 XY features per frame. The Python API returns a label, alternatives, or a retry. The client can insert a result, request a confirmation, or keep the transcript editable.'),
    dict(title='Different splits answer different questions', tag='05 / B / 2:55–3:35', kind='columns', columns=[
        ('Images', '5,586 usable rows. 838 held-out images. SVM, Random Forest and MLP were compared.'),
        ('Isolated recordings', '912 full-vocabulary clips. 183 clips held out, with signers represented in training.'),
        ('Outside training', 'Two development folds for eight words. A separate signer completed 38 timed webcam windows.'),
    ], footer='Selection: validation macro F1 · Webcam reporting: correctness, coverage, and false acceptance',
         note='The static split was by image, so 838 test images do not establish signer independence. The full dynamic test holds out recordings from people seen in training. For the additional eight words we also keep one signer out per development fold. Finally, one person outside training completed the timed webcam session. We use macro F1 for model selection and separate correct predictions, rejection and coverage on camera.'),
    dict(title='The external webcam pilot', tag='06 / B / 3:35–4:20', kind='results',
         picture='webcam.png', footer='38 timed windows · 32 signs · 3 other motions · 3 no-hand windows',
         note='The image MLP got 820 out of 838 on the held-out photos. The full-vocabulary CNN got 172 out of 183 held-out clips from familiar signers. The webcam chart is a separate test of the eight-word model. There were 27 correct target signs out of 32, two wrong accepted signs and three rejections. One of three other motions was accepted and all three no-hand windows were rejected. These are results for one person in prompted windows. Our third speaker will now show what those decisions look like in the app.'),
    dict(title='Live demo', tag='07 / C / 4:20–6:20', kind='columns', columns=[
        ('4:20–5:25 · Translator', 'Show HELLO and YES as separate events. Point to the transcript and Undo.'),
        ('5:25–6:05 · Academy', 'Open an already loaded word lesson. Show the reference and one camera check.'),
        ('6:05–6:20 · Research', 'Open Webcam tests. Point to 27/32 correct and 29/32 coverage.'),
    ], footer='Pre-open Translator, Academy, Research and the executed notebook.',
         note='I will start in Translator. I show one sign, lower my hands, and let the system close the event. The transcript can be edited or undone. Next, this Academy lesson gives a reference and lets me check my attempt. Finally, the Research page makes the counted outcomes visible. [Allow the capture to finish. If the sign is rejected, show the retry state once, then switch to the pre-opened Academy tab. Keep the Research stop short.]'),
    dict(title='What the project establishes', tag='08 / C / 6:20–6:45', kind='columns', columns=[
        ('Built', 'A working local pipeline from webcam landmarks to editable recognition and guided practice.'),
        ('Measured', 'Separate image, clip and timed webcam results with explicit coverage and rejection.'),
        ('Next', 'More signers and sessions, annotated continuous signing, and end-to-end latency.'),
    ], footer='6:45–7:00 · Buffer     |     7:00–10:00 · Questions and answers',
         note='SignBridge shows that landmark classifiers can support a limited, editable ASL practice tool. Our results are strongest when read within their evaluation protocol. We would expand signer diversity, annotate longer sign sequences, and measure end-to-end latency before making broader claims. Thank you.'),
    dict(title='Backup · eight-word model comparison', tag='Q&A / 09', kind='figure', picture='lopo.png',
         footer='40 and 80 held-out clips · Equal weight per signer fold · Development CV',
         note='Use only in Q&A. Explain that the two folds are averages over people rather than over clips and that the final demo model is a refit on both development signers.'),
    dict(title='Backup · references and reproducibility', tag='Q&A / 10', kind='columns', columns=[
        ('[1] MediaPipe Hands', 'Zhang et al. 2020\narxiv.org/abs/2006.10214'),
        ('[2] WLASL', 'Li et al. WACV 2020\narxiv.org/abs/1910.11006'),
        ('Source repository', 'github.com/yersultank/ML-final\nSaved splits, reports and run commands'),
    ], footer='Static benchmark source: Kaggle ASL Alphabet (Akash Nagaraj).',
         note='Use only in Q&A. The notebook executes the aggregate audit. The repository contains preparation, training and evaluation commands.'),
]
