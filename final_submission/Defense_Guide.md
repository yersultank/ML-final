# SignBridge AI · Seven-minute defense

| Clock | Presenter | Slides | Job |
| --- | --- | --- | --- |
| 0:00–2:05 | Kuralbay Yersultan | 1–3 | Problem, relevance, related work and contribution |
| 2:05–4:20 | Murataly Margulan | 4–6 | Architecture, evaluation splits and results |
| 4:20–6:45 | Mubarak Nurlybay | 7–8 | Live demo and conclusion |
| 6:45–7:00 | Team | 8 | Buffer |
| 7:00–10:00 | Team | 8–10 | Q&A. Slides 9–10 are backup |

## English speaking script

### Kuralbay Yersultan · Slides 1–3

**0:00–0:25 · Slide 1.** We built SignBridge AI, a machine learning system for recognizing isolated signs in American Sign Language. We will explain the problem, show what our evaluations measured, and demonstrate the working browser application.

**0:25–1:15 · Slide 2.** An independent learner can watch a dictionary clip and repeat it, but the reference alone cannot respond to their attempt. Our question was whether landmarks from a webcam could provide a useful recognition check. We limited the task to one supported sign at a time. This makes it possible to inspect errors and decide what to show the learner. Sign languages are living languages, and a practice tool can create another opportunity to learn and use them.

**1:15–2:05 · Slide 3.** MediaPipe provides landmarks. We designed the features, classifiers and decisions that use those landmarks. The WLASL study shows how video recognition can use both appearance and pose at a much larger vocabulary scale. Our contribution is the combination of static and motion recognition, explicit tests across signers, and recognition decisions that a user can correct. Margulan will show how that works.

### Murataly Margulan · Slides 4–6

**2:05–2:55 · Slide 4.** The browser extracts landmarks, and camera video stays in that tab. For static letters, we normalize the hand around the wrist and use 63 values. For motion signs, we normalize around the shoulders and resample to 30 frames. The full-vocabulary model uses 98 XY features per frame. The local Python API accepts a landmark event and returns a label, alternatives, or a retry. The interface can insert a result, ask for confirmation, or allow editing and Undo.

**2:55–3:35 · Slide 5.** Our image split tests held-out photos. Our full-vocabulary clip split tests new recordings from familiar signers. For a separate set of eight words, two development folds hold out one signer at a time. We then evaluated the refit model in a timed webcam session with one person outside training. We select models using macro F1 and report rejection and coverage separately.

**3:35–4:20 · Slide 6.** The image MLP got 820 out of 838 on held-out photos. The full-word-and-phrase CNN got 172 out of 183 held-out clips from familiar signers. For the eight-word external webcam pilot, 27 out of 32 known-sign windows were correct, two accepted predictions were wrong, and three were rejected. One of three other motions was falsely accepted. All three no-hand windows were rejected. Those are results for one signer using prompted capture windows. Nurlybay will now show the interface.

### Mubarak Nurlybay · Slides 7–8

**4:20–5:25 · Translator.** I’ll show one sign, lower my hands, and wait until the system is ready for the next sign. Then I show a second sign. Here is the editable transcript. I can undo a mistaken insertion.

*Use the pre-opened Translator tab. Rehearse HELLO and YES. If a sign is rejected, give it one repeat, then move on at 5:25.*

**5:25–6:05 · Academy.** Here is the reference for the lesson. I can compare my attempt with the example and ask the system to check what it recognizes.

*Stop the Translator camera, then use the pre-opened lesson. If capture is delayed, show the reference and Check yourself control, then move on.*

**6:05–6:20 · Research.** This is the webcam evaluation. Here are 27 correct prompts out of 32, alongside coverage of 29 out of 32. Each number has its denominator.

**6:20–6:45 · Slide 8.** SignBridge shows that landmark classifiers can support a limited, editable ASL practice tool. Our results are strongest when read within their evaluation protocol. We would expand signer diversity, annotate longer sign sequences, and measure end-to-end latency. Thank you.

## Before your turn

1. Charge the laptop. Check the display, close other camera apps, and allow camera access during rehearsal.
2. Start the models and site. Pre-open Translator, an Academy lesson with a local reference, and Research → Webcam tests.
3. Open the slides and the executed SignBridge_Demo.ipynb notebook. Choose one operator to control tabs and slides.
4. Rehearse Translator with **Words and phrases** and **Add clear results**. Keep **Timed clip** available. If the camera fails during the defense, switch to the saved results and explain the fallback.
5. Test the GitHub link with the account used for submission and verify that it opens the source and submission files. Use the local checkpoints for the live demonstration and keep participant recordings and weights outside Git.

From the repository root, run the Python API in the first terminal, Angular in the second, and JupyterLab in the third.

```powershell
& .\project\.venv\Scripts\python.exe backend\server.py
```

```powershell
Set-Location frontend
npm.cmd start
```

Angular uses Node 22.12+ or 24.x in this repository. If your shell opens a different Node version, the workspace has a tested Node 24 executable. From frontend, run:

```powershell
& ..\.npm-cache\tooling\node_modules\node\node_modules\node-win-x64\bin\node.exe .\node_modules\@angular\cli\bin\ng.js serve --host 127.0.0.1
```

```powershell
jupyter lab final_submission\SignBridge_Demo.ipynb
```

## Three-minute Q&A

Aim for 20–35 seconds per answer. Yersultan handles scope and prior work, Margulan handles evaluation, and Nurlybay handles demo and system decisions.

| Likely question | Short answer |
| --- | --- |
| Is this a full ASL translator? | It recognizes isolated signs from a limited vocabulary. Continuous segmentation is experimental. Sentence-level interpretation and ASL grammar translation are outside the evaluated scope. |
| What is original? | We integrated static and temporal classifiers into a practice tool with controllable recognition decisions. We evaluated images, clips, signer folds and the timed external pilot as distinct protocols. |
| Why use landmarks? | Landmarks provide compact shape and motion features and let camera frames stay local. They depend on tracker visibility and omit visual information relevant to sign language. |
| Why are the results 97.85%, 93.99% and 84.38%? | The first is held-out photos, the second is held-out clips with familiar signers, and the third is a separate model and one external signer on prompted webcam windows. Compare models within a protocol. |
| How did you limit leakage? | Split before augmentation, hold out one signer per development fold, and exclude the outside timed signer from fitting and threshold selection. Signer IDs are unavailable for the static image split. |
| Why macro F1? | It gives each class equal weight. Webcam coverage and false acceptance add information about decisions when a model can reject input. |
| What happened on the webcam? | There were 38 windows, 32 target signs, 27 correct and 29 accepted. Three signs were rejected. One of the six negative windows was falsely accepted. |
| Give an example of an error. | WORK was once accepted as HOUSE, and LOVE was once accepted as FRIEND. One other motion was labeled BABY. |
| What about J and Z? | Both need motion. The pilot used five clips per letter from one signer, and it still asks for confirmation in the Translator. |
| What would production require? | Larger signer-disjoint tests, measured latency, annotated continuous signing, versioned deployment and privacy-conscious monitoring. We would involve Deaf signers and educators. |
| What business value did you prove? | The demo is free and demonstrates a practice workflow. Learning gains, adoption and willingness to pay remain unmeasured. |
| Can we reproduce the results? | The notebook audits saved aggregates. The repository gives preparation, training and evaluation commands. Full reruns require the authorized datasets and local dependencies. |

## Requirements traceability

| Instructor requirement | Evidence |
| --- | --- |
| Problem, relevance and potential impact | Report pp. 2–3, slides 1–2 |
| Novelty and related work | Report p. 4, slide 3, references p. 10 |
| Datasets, preprocessing, models and metrics | Report pp. 5–6, slides 4–5 |
| Architecture diagram, data flow and production description | Report p. 7, slide 4 |
| User actions, decisions and practical value | Report pp. 3, 7, 9, slides 2, 4, 7 |
| Results, interpretation and visualizations | Report pp. 8–9, slides 6–7 and backup 9 |
| Limitations and conclusions | Report pp. 9–10, slide 8 |
| 8–10 page PDF with GitHub link on page 2 | SignBridge_Report.pdf |
| Presentation PDF/PPTX and seven-minute timing | Both slide files and the timing table above |
| Executed notebook and technical preparation | SignBridge_Demo.ipynb and the preflight above |
| Q&A and personal Teams submission | Q&A above. Each student submits the presentation, report and final GitHub link in Teams |
