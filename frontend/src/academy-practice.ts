import { Component, computed, ElementRef, inject, input, OnDestroy, output, signal, viewChild } from '@angular/core';
import type { Lesson } from './academy-lessons';
import { AcademyModel, AcademyProgress, checkLesson, HAND_SCHEMA, PracticeResult } from './academy-state';
import { HandsDetector, VisibleHand } from './hands';
import { HolisticDetector, Landmark } from './holistic';
import { captureClip, ClipCaptureError, FrameDetector } from './timed-capture';

type PracticeDetector = FrameDetector<VisibleHand[] | Landmark[]>;

@Component({
  selector: 'app-academy-practice',
  template: `
    <section class="panel lesson-practice" aria-labelledby="practice-title">
      <h2 id="practice-title">Check yourself</h2>
      <p>{{ instructions() }}</p>
      <div class="preview lesson-preview">
        <video #camera muted playsinline autoplay class="mirrored" aria-label="Local practice camera"
          [class.inactive]="cameraState() !== 'live'"></video>
        @if (cameraState() !== 'live') { <p>Camera off</p> }
      </div>
      <div class="actions">
        @if (cameraState() !== 'live') {
          <button type="button" class="primary" (click)="startCamera()"
            [disabled]="!canCapture || cameraState() !== 'off'">Start camera</button>
        } @else {
          <button type="button" class="primary" (click)="check()" [disabled]="checking()">
            {{ result() ? 'Try again' : 'Check sign' }}
          </button>
        }
        <button type="button" (click)="stopCamera()" [disabled]="cameraState() === 'off'">Stop camera</button>
      </div>
      <p role="status">{{ message() }}</p>
      @if (feedback(); as response) {
        <div class="notice practice-feedback" [class.matched]="result()?.status === 'match'" role="status">
          <strong>{{ response.title }}</strong>
          <p>{{ response.detail }}</p>
        </div>
      }
      <p class="muted">Camera images stay on this device. Feedback is based on the model’s recognition.</p>
    </section>
  `,
})
export class AcademyPractice implements OnDestroy {
  readonly lesson = input.required<Lesson>();
  readonly model = input.required<AcademyModel>();
  readonly checked = output<PracticeResult>();
  private readonly progress = inject(AcademyProgress);
  private readonly camera = viewChild<ElementRef<HTMLVideoElement>>('camera');
  private stream?: MediaStream;
  private cameraSession?: AbortController;
  private detector?: Promise<PracticeDetector>;

  readonly cameraState = signal<'off' | 'requesting' | 'live'>('off');
  readonly checking = signal(false);
  readonly result = signal<PracticeResult | null>(null);
  readonly canCapture = 'requestVideoFrameCallback' in HTMLVideoElement.prototype &&
    typeof createImageBitmap === 'function' && !!navigator.mediaDevices?.getUserMedia;
  readonly message = signal(this.canCapture ? '' : 'Timed camera capture requires a compatible browser on localhost or HTTPS.');
  readonly instructions = computed(() => this.model().landmark_schema === HAND_SCHEMA
    ? 'Show one hand and hold the letter steady until the capture ends.'
    : 'Keep your hands and shoulders visible. After the cue, perform the complete sign or phrase once.');
  readonly feedback = computed(() => {
    const result = this.result();
    if (!result) return undefined;
    const lesson = this.lesson();
    switch (result.status) {
      case 'match':
        return { title: 'Correct match', detail: `The model recognized ${lesson.title}.` };
      case 'different':
        return { title: 'Different sign detected', detail: `The model read ${result.label?.replaceAll('_', ' ')}. Compare your attempt with the example and try again. ${lesson.cue}` };
      case 'no_hand':
        return { title: 'No hand detected', detail: 'Bring your signing hand fully into frame and face a light source.' };
      case 'one_hand':
        return { title: 'Show one hand', detail: 'Move your other hand out of frame while holding this letter.' };
      case 'shoulders_missing':
        return { title: 'Shoulders were hard to see', detail: 'Move back or lower the camera until both shoulders and your hands are visible.' };
      case 'bad_recording':
        return { title: 'Try a fresh recording', detail: 'Keep the camera still and stay in frame for the whole capture.' };
      default:
        return { title: 'No clear match', detail: this.model().landmark_schema === HAND_SCHEMA
          ? 'Recheck the reference photo and keep your handshape steady until the capture ends.'
          : 'Rewatch the example at slow speed. Start after the cue and finish the whole movement in frame.' };
    }
  });

  async startCamera() {
    if (!this.canCapture || this.cameraState() !== 'off') return;
    const session = new AbortController();
    this.cameraSession = session;
    this.cameraState.set('requesting');
    this.message.set('Waiting for camera permission.');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (session.signal.aborted) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      this.stream = stream;
      stream.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
        if (!session.signal.aborted) this.stopCamera('Camera disconnected. Start the camera to reconnect.');
      }, { once: true }));
      const video = this.camera()?.nativeElement;
      if (!video) throw new Error('Camera preview unavailable.');
      video.srcObject = stream;
      await video.play();
      if (session.signal.aborted) return;
      this.cameraState.set('live');
      this.message.set('Camera ready.');
    } catch (error) {
      if (session.signal.aborted) return;
      const name = error instanceof DOMException ? error.name : '';
      this.stopCamera(name === 'NotAllowedError' ? 'Camera permission was denied. Check browser permissions and try again.' :
        name === 'NotFoundError' ? 'No camera found. Connect a camera and try again.' :
          'The camera could not start. Check whether another application is using it.');
    }
  }

  async check() {
    const session = this.cameraSession;
    if (!session || this.cameraState() !== 'live' || this.checking()) return;
    const model = this.model();
    const lesson = this.lesson();
    const letters = model.landmark_schema === HAND_SCHEMA;
    this.checking.set(true);
    this.result.set(null);
    let scoring = false;
    try {
      if (!this.detector) {
        this.message.set('Loading the camera detector…');
        this.detector = letters ? HandsDetector.create() : HolisticDetector.create();
      }
      const detector = await this.detector;
      session.signal.throwIfAborted();
      this.message.set('Get ready…');
      await new Promise(resolve => setTimeout(resolve, 1000));
      session.signal.throwIfAborted();
      this.message.set(letters ? 'Hold the letter now.' : 'Sign now.');
      const duration = letters ? 1.5 : lesson.group === 'Phrases' && lesson.label !== 'THANK_YOU' ? 4 : 2.5;
      const video = this.camera()?.nativeElement;
      if (!video) throw new Error('Camera preview unavailable.');
      const clip = await captureClip(video, detector, session.signal,
        () => this.message.set('Reading landmarks on this device…'), duration);
      session.signal.throwIfAborted();
      scoring = true;
      this.message.set('Checking the sign…');
      const result = await checkLesson(model, lesson.label, clip,
        AbortSignal.any([session.signal, AbortSignal.timeout(8000)]));
      session.signal.throwIfAborted();
      this.progress.record(lesson, result);
      this.result.set(result);
      this.message.set('');
      this.checked.emit(result);
    } catch (error) {
      if (session.signal.aborted) return;
      if (!scoring) this.releaseDetector();
      this.message.set(scoring ? 'Model unavailable. Check that the local service is running and try again.' :
        error instanceof ClipCaptureError ? error.message : 'Could not process the clip. Check camera and WebGL support.');
    } finally {
      if (this.cameraSession === session) this.checking.set(false);
    }
  }

  stopCamera(message = 'Camera off.') {
    this.releaseCamera();
    this.cameraState.set('off');
    this.message.set(message);
  }

  private releaseDetector() {
    const detector = this.detector;
    this.detector = undefined;
    void detector?.then(instance => instance.close()).catch(() => undefined);
  }

  private releaseCamera() {
    this.cameraSession?.abort();
    this.cameraSession = undefined;
    this.checking.set(false);
    this.stream?.getTracks().forEach(track => track.stop());
    this.stream = undefined;
    const video = this.camera()?.nativeElement;
    if (video) video.srcObject = null;
    this.releaseDetector();
  }

  ngOnDestroy() {
    this.releaseCamera();
  }
}
