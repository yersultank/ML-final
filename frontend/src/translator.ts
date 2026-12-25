import { Component, ElementRef, OnDestroy, OnInit, signal, viewChild } from '@angular/core';
import { HolisticDetector } from './holistic';
import { ClipResult, loadCapabilities, ModelCapabilities, recognizeClip } from './inference';
import { captureClip, ClipCaptureError } from './timed-capture';

@Component({
  template: `
    <div class="frame page">
      <p class="eyebrow">Browser workspace</p>
      <h1>Translator</h1>
      <p class="intro">Record one supported ASL sign at a time and review it before adding it to your transcript.</p>
      <div class="workspace">
        <section class="panel" aria-labelledby="camera-title">
          <h2 id="camera-title">Camera preview</h2>
          <div class="preview">
            <video #preview muted playsinline autoplay [class.mirrored]="mirrored()"
              [class.inactive]="cameraState() !== 'live'" aria-label="Local camera preview"></video>
            @if (cameraState() !== 'live') { <p>Camera preview off</p> }
          </div>
          <p role="status">{{ cameraMessage() }}</p>
          <div class="actions">
            <button class="primary" (click)="startCamera()" [disabled]="cameraState() !== 'idle'">Start camera</button>
            <button (click)="stopCamera()" [disabled]="cameraState() === 'idle'">Stop camera</button>
            <label class="check"><input type="checkbox" [checked]="mirrored()"
              (change)="mirrored.set($any($event.target).checked)"> Mirror preview</label>
          </div>
          <p class="muted">Video stays in this browser tab.</p>
          @if (modelState() === 'connected' && canCapture) {
            <p>Keep your shoulders and hands in view. When recording starts, sign once in 2.5 seconds.</p>
            <button class="primary" (click)="recordSign()"
              [disabled]="cameraState() !== 'live' || capturing()">Record a sign</button>
          } @else if (modelState() === 'connected') {
            <p class="muted">Timed capture is unavailable in this browser.</p>
          }
          <p role="status">{{ captureMessage() }}</p>
        </section>
        <section class="panel" aria-labelledby="transcript-title">
          <h2 id="transcript-title">Transcript</h2>
          <div class="notice" role="status">
            @if (modelState() === 'checking') {
              Checking the local model…
            } @else if (modelState() === 'connected') {
              <strong>Local model connected</strong><br>
              {{ supportedSigns().join(', ') }}
            } @else {
              <strong>Model unavailable</strong><br>
              Start the local inference service and retry. You can edit the transcript directly.
            }
          </div>
          @if (modelState() === 'unavailable') {
            <div class="actions"><button (click)="checkModel()">Retry connection</button></div>
          }
          @if (proposal(); as sign) {
            <div class="notice" role="status">
              <strong>{{ displayLabel(sign.label) }}</strong><br>
              Model score {{ sign.score.toFixed(2) }}
            </div>
            <div class="actions">
              <button class="primary" (click)="addSign(sign.label)">Add to transcript</button>
              <button (click)="dismissSign()">Dismiss</button>
            </div>
          }
          <label for="transcript">Transcript text</label>
          <textarea #transcriptInput id="transcript" rows="6" [value]="transcript()"
            (input)="edit($any($event.target).value)"></textarea>
          <div class="actions">
            <button (click)="insert(' ')">Space</button>
            <button (click)="insert('.')" aria-label="Insert period">.</button>
            <button (click)="undo()" [disabled]="!history().length">Undo</button>
            <button (click)="edit('')" [disabled]="!transcript()">Clear</button>
            <button (click)="copy()" [disabled]="!transcript() || !canCopy">Copy</button>
            <button (click)="speak()" [disabled]="!transcript().trim() || !canSpeak">Read aloud</button>
          </div>
          @if (!canCopy || !canSpeak) {
            <p class="muted">
              @if (!canCopy) { Use your browser’s copy command. }
              @if (!canSpeak) { Speech is unavailable in this browser. }
            </p>
          }
          <p role="status">{{ transcriptMessage() }}</p>
        </section>
      </div>
    </div>
  `,
})
export class Translator implements OnInit, OnDestroy {
  private readonly preview = viewChild.required<ElementRef<HTMLVideoElement>>('preview');
  private readonly transcriptInput = viewChild.required<ElementRef<HTMLTextAreaElement>>('transcriptInput');
  private stream?: MediaStream;
  private cameraRequest = 0;
  private utterance?: SpeechSynthesisUtterance;
  private modelRequest?: AbortController;
  private model?: ModelCapabilities;
  private detector?: Promise<HolisticDetector>;
  private captureRequest?: AbortController;

  readonly cameraState = signal<'idle' | 'requesting' | 'live'>('idle');
  readonly cameraMessage = signal('Camera is off.');
  readonly mirrored = signal(true);
  readonly modelState = signal<'checking' | 'connected' | 'unavailable'>('checking');
  readonly supportedSigns = signal<string[]>([]);
  readonly capturing = signal(false);
  readonly captureMessage = signal('');
  readonly proposal = signal<Extract<ClipResult, { status: 'recognized' }> | null>(null);
  readonly transcript = signal('');
  readonly history = signal<string[]>([]);
  readonly transcriptMessage = signal('');
  readonly canCopy = !!navigator.clipboard?.writeText;
  readonly canSpeak = 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window;
  readonly canCapture = 'requestVideoFrameCallback' in HTMLVideoElement.prototype && typeof createImageBitmap === 'function';

  ngOnInit() {
    void this.checkModel();
  }

  async checkModel() {
    this.modelRequest?.abort();
    const request = new AbortController();
    this.modelRequest = request;
    this.modelState.set('checking');
    try {
      const model = await loadCapabilities(AbortSignal.any([request.signal, AbortSignal.timeout(4000)]));
      if (request.signal.aborted) return;
      this.model = model;
      this.supportedSigns.set(model.labels.map(label => this.displayLabel(label)));
      this.modelState.set('connected');
    } catch {
      if (!request.signal.aborted) this.modelState.set('unavailable');
    }
  }

  displayLabel(label: string) {
    return label.replaceAll('_', ' ');
  }

  async recordSign() {
    if (!this.model || !this.canCapture || this.modelState() !== 'connected' ||
        this.cameraState() !== 'live' || this.capturing()) return;
    const model = this.model;
    const request = new AbortController();
    this.captureRequest = request;
    this.capturing.set(true);
    this.proposal.set(null);
    let scoring = false;
    try {
      if (!this.detector) {
        this.captureMessage.set('Loading the local landmark detector…');
        this.detector = HolisticDetector.create();
      }
      const detector = await this.detector;
      request.signal.throwIfAborted();
      this.captureMessage.set('Get ready…');
      await new Promise(resolve => setTimeout(resolve, 1000));
      request.signal.throwIfAborted();
      this.captureMessage.set('Recording. Sign now.');
      const clip = await captureClip(this.preview().nativeElement, detector, request.signal,
        () => this.captureMessage.set('Processing frames on this device…'));
      request.signal.throwIfAborted();
      scoring = true;
      this.captureMessage.set('Checking the sign…');
      const result = await recognizeClip(clip, model, AbortSignal.any([request.signal, AbortSignal.timeout(6000)]));
      request.signal.throwIfAborted();
      this.applyResult(result);
    } catch (error) {
      if (request.signal.aborted) return;
      if (scoring) {
        this.modelState.set('unavailable');
        this.captureMessage.set('Could not reach the local model. Retry the connection.');
      } else {
        this.releaseDetector();
        this.captureMessage.set(error instanceof ClipCaptureError ? error.message :
          'Could not process the clip. Check the camera and WebGL support, then try again.');
      }
    } finally {
      if (this.captureRequest === request) {
        this.captureRequest = undefined;
        this.capturing.set(false);
      }
    }
  }

  private applyResult(result: ClipResult) {
    switch (result.status) {
      case 'recognized':
        this.proposal.set(result);
        this.captureMessage.set('Review the result before adding it.');
        break;
      case 'no_hand':
        this.captureMessage.set('No hands detected. Keep your hands and shoulders in view.');
        break;
      case 'bad_recording':
        this.captureMessage.set('Could not read the clip. Keep your shoulders and hands in view and try again.');
        break;
      default:
        this.captureMessage.set('The model could not identify a supported sign. Try again.');
    }
  }

  addSign(label: string) {
    if (this.proposal()?.label !== label) return;
    const input = this.transcriptInput().nativeElement;
    const prefix = /\S$/.test(input.value.slice(0, input.selectionStart)) ? ' ' : '';
    const suffix = /^[\p{L}\p{N}]/u.test(input.value.slice(input.selectionEnd)) ? ' ' : '';
    this.insert(`${prefix}${this.displayLabel(label)}${suffix}`);
    this.proposal.set(null);
    this.captureMessage.set('Sign added to transcript.');
  }

  dismissSign() {
    this.proposal.set(null);
    this.captureMessage.set('Sign dismissed.');
  }

  async startCamera() {
    if (this.cameraState() !== 'idle') return;
    if (!navigator.mediaDevices?.getUserMedia) {
      this.cameraMessage.set('Camera access is unavailable. Open the demo on localhost or HTTPS.');
      return;
    }
    const request = ++this.cameraRequest;
    this.cameraState.set('requesting');
    this.cameraMessage.set('Waiting for camera permission.');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (request !== this.cameraRequest) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      this.stream = stream;
      stream.getVideoTracks().forEach(track => track.addEventListener('ended', () => {
        if (request === this.cameraRequest) this.stopCamera('Camera disconnected. Start the camera to reconnect.');
      }, { once: true }));
      const video = this.preview().nativeElement;
      video.srcObject = stream;
      await video.play();
      if (request !== this.cameraRequest) return;
      this.cameraState.set('live');
      this.cameraMessage.set('Camera is on.');
    } catch (error) {
      if (request !== this.cameraRequest) return;
      const name = error instanceof DOMException ? error.name : '';
      if (name === 'NotAllowedError') {
        this.stopCamera('Camera permission was denied. Check browser permissions and try again.');
      } else if (name === 'NotFoundError') {
        this.stopCamera('No camera was found. Connect a camera and try again.');
      } else {
        this.stopCamera('The camera could not start. Check whether another application is using it.');
      }
    }
  }

  stopCamera(message = 'Camera is off.') {
    this.releaseCamera();
    this.preview().nativeElement.srcObject = null;
    this.cameraState.set('idle');
    this.cameraMessage.set(message);
  }

  private releaseCamera() {
    this.cameraRequest++;
    this.captureRequest?.abort();
    this.captureRequest = undefined;
    this.capturing.set(false);
    this.proposal.set(null);
    this.captureMessage.set('');
    this.releaseDetector();
    this.stream?.getTracks().forEach(track => track.stop());
    this.stream = undefined;
  }

  private releaseDetector() {
    const detector = this.detector;
    this.detector = undefined;
    void detector?.then(instance => instance.close()).catch(() => undefined);
  }

  edit(value: string) {
    if (value === this.transcript()) return;
    this.history.update(history => [...history.slice(-49), this.transcript()]);
    this.transcript.set(value);
    this.transcriptMessage.set('');
  }

  insert(text: string) {
    const input = this.transcriptInput().nativeElement;
    const start = input.selectionStart;
    input.setRangeText(text, start, input.selectionEnd, 'end');
    this.edit(input.value);
    input.focus();
  }

  undo() {
    const previous = this.history().at(-1);
    if (previous === undefined) return;
    this.transcript.set(previous);
    this.history.update(history => history.slice(0, -1));
    this.transcriptMessage.set('Edit undone.');
  }

  async copy() {
    try {
      await navigator.clipboard.writeText(this.transcript());
      this.transcriptMessage.set('Transcript copied.');
    } catch {
      this.transcriptMessage.set('Copy was blocked. Select the transcript and use your browser’s copy command.');
    }
  }

  speak() {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(this.transcript());
    utterance.lang = 'en';
    utterance.onerror = event => {
      if (event.error !== 'canceled' && event.error !== 'interrupted') {
        this.transcriptMessage.set('Speech could not play. Check for an installed browser voice.');
      }
    };
    this.utterance = utterance;
    this.transcriptMessage.set('');
    window.speechSynthesis.speak(utterance);
  }

  ngOnDestroy() {
    this.modelRequest?.abort();
    this.releaseCamera();
    if (this.utterance) window.speechSynthesis.cancel();
  }
}
