import { Component, ElementRef, OnDestroy, signal, viewChild } from '@angular/core';

@Component({
  template: `
    <div class="frame page">
      <p class="eyebrow">Browser workspace</p>
      <h1>Translator</h1>
      <p class="intro">Preview your camera and compose a transcript.</p>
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
        </section>
        <section class="panel" aria-labelledby="transcript-title">
          <h2 id="transcript-title">Transcript</h2>
          <div class="notice"><strong>Model unavailable</strong><br>Browser inference is pending. Edit the transcript directly.</div>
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
export class Translator implements OnDestroy {
  private readonly preview = viewChild.required<ElementRef<HTMLVideoElement>>('preview');
  private readonly transcriptInput = viewChild.required<ElementRef<HTMLTextAreaElement>>('transcriptInput');
  private stream?: MediaStream;
  private cameraRequest = 0;
  private utterance?: SpeechSynthesisUtterance;

  readonly cameraState = signal<'idle' | 'requesting' | 'live'>('idle');
  readonly cameraMessage = signal('Camera is off.');
  readonly mirrored = signal(true);
  readonly transcript = signal('');
  readonly history = signal<string[]>([]);
  readonly transcriptMessage = signal('');
  readonly canCopy = !!navigator.clipboard?.writeText;
  readonly canSpeak = 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window;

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
    this.stream?.getTracks().forEach(track => track.stop());
    this.stream = undefined;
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
    this.releaseCamera();
    if (this.utterance) window.speechSynthesis.cancel();
  }
}
