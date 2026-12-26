import { Component, computed, ElementRef, OnDestroy, OnInit, signal, viewChild } from '@angular/core';
import { recordTranslation, trackTranslation, TranslationDetectors } from './translation-capture';
import { ClipCaptureError } from './timed-capture';
import { EventInput, loadTranslationCapabilities, TRANSLATION_SCOPES, TranslationCapabilities, TranslationScope,
  translateEvent, TranslationResult } from './translation-inference';

const INSERTION_MODES = ['clear', 'first', 'confirm'] as const;
type InsertionMode = typeof INSERTION_MODES[number];

@Component({
  template: `
    <div class="frame page" (document:keydown.space)="handleNameSpace($event)">
      <p class="eyebrow">Browser workspace</p>
      <h1>Translator</h1>
      <p class="intro">Sign one item at a time. In live mode, lower your hands between signs to build an editable transcript.</p>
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
            <div class="actions" role="group" aria-label="Recognition mode">
              <button type="button" [attr.aria-pressed]="captureMode() === 'live'" (click)="changeMode('live')">Live signs</button>
              <button type="button" [attr.aria-pressed]="captureMode() === 'timed'" (click)="changeMode('timed')">Timed clip</button>
            </div>
            <label for="translation-scope">Signing context</label>
            <select id="translation-scope" [value]="effectiveScope()" (change)="changeScope($any($event.target).value)">
              @for (option of scopes; track option.id) {
                <option [value]="option.id" [disabled]="!capabilities()?.[option.id]?.labels?.length">{{ option.title }}</option>
              }
            </select>
            <label for="translation-insertion">Transcript insertion</label>
            <select id="translation-insertion" [value]="insertionMode()"
              (change)="changeInsertionMode($any($event.target).value)">
              <option value="clear">Add clear results</option>
              <option value="first">Always add first suggestion</option>
              <option value="confirm">Confirm each result</option>
            </select>
            @if (insertionMode() === 'first') {
              <p class="muted">Adds the first suggestion after each completed sign. Use Undo or edit the transcript to correct it. J and Z use confirmation.</p>
            }
            @if (captureMode() === 'live') {
              <p>Experimental live mode. Keep both shoulders in view. Lower your hands, sign when the status says Ready, then lower your hands again.</p>
              @if (effectiveScope() === 'all') { <p class="muted">Use a focused context to reduce ambiguity, especially when fingerspelling or signing the eight new words.</p> }
              <div class="actions">
                @if (capturing()) { <button type="button" (click)="pauseLive()">Pause recognition</button> }
                @else { <button type="button" (click)="startLive()" [disabled]="cameraState() !== 'live'">Resume recognition</button> }
              </div>
            } @else {
              <p>{{ insertionMode() === 'first' ? 'Record one sign after the countdown.'
                : spellingName() && insertionMode() === 'clear' && current()?.auto
                  ? 'Record one letter after the countdown. Clear letters are added to the name.'
                  : 'Record once after the countdown, then review the result.' }}</p>
              @if (current()?.dynamic) {
                <label class="check"><input type="checkbox" [checked]="longPhrase()" [disabled]="capturing()"
                  (change)="longPhrase.set($any($event.target).checked)"> Longer phrase window</label>
              }
              <button type="button" class="primary" (click)="recordSign()"
                [disabled]="cameraState() !== 'live' || capturing()">Record a sign</button>
            }
          } @else if (modelState() === 'connected') {
            <p class="muted">Camera recognition is unavailable in this browser.</p>
          }
          <p role="status">{{ captureMessage() }}</p>
        </section>
        <section class="panel" aria-labelledby="transcript-title">
          <h2 id="transcript-title">Transcript</h2>
          <div class="notice" role="status">
            @if (modelState() === 'checking') {
              Checking the local model…
            } @else if (modelState() === 'connected') {
              <strong>Local models connected</strong><br>
              {{ current()?.labels?.length }} supported labels in this context
            } @else {
              <strong>Model unavailable</strong><br>
              Start the local inference service and retry. You can edit the transcript directly.
            }
          </div>
          @if (current()) {
            @if (modelState() === 'connected') {
              <details><summary>Supported signs</summary><p>{{ vocabulary() }}</p></details>
            }
          }
          @if (modelState() === 'unavailable') {
            <div class="actions"><button (click)="checkModel()">Retry connection</button></div>
          }
          @if (proposal().length) {
            <p class="notice" role="status">{{ proposal()[0] === 'J' || proposal()[0] === 'Z'
              ? 'Confirm the motion letter or try again.' : 'Select a suggestion or continue signing.' }}</p>
            <div class="actions">
              @for (label of proposal(); track label) {
                <button (click)="addSign(label)">Add {{ displayLabel(label) }}</button>
              }
              <button (click)="dismissSign()">Dismiss</button>
            </div>
          }
          <p role="status">{{ resultMessage() }}</p>
          @if (spellingName()) {
            <p class="notice" role="status"><strong>Fingerspelling name.</strong> Sign one letter at a time. Press Space to finish.</p>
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
  private readonly preview = viewChild<ElementRef<HTMLVideoElement>>('preview');
  private readonly transcriptInput = viewChild.required<ElementRef<HTMLTextAreaElement>>('transcriptInput');
  private stream?: MediaStream;
  private cameraRequest = 0;
  private utterance?: SpeechSynthesisUtterance;
  private modelRequest?: AbortController;
  private detectors?: TranslationDetectors;
  private captureRequest?: AbortController;
  private captureJob?: Promise<void>;
  private captureSequence = 0;
  private lastLetter = false;

  readonly cameraState = signal<'idle' | 'requesting' | 'live'>('idle');
  readonly cameraMessage = signal('Camera is off.');
  readonly mirrored = signal(true);
  readonly modelState = signal<'checking' | 'connected' | 'unavailable'>('checking');
  readonly capabilities = signal<TranslationCapabilities | null>(null);
  readonly scope = signal<TranslationScope>('all');
  readonly spellingName = signal(false);
  readonly scopes: { id: TranslationScope; title: string }[] = [
    { id: 'all', title: 'All signs' }, { id: 'words', title: 'Words and phrases' },
    { id: 'new-words', title: 'Eight new words' }, { id: 'letters', title: 'Fingerspelling' },
  ];
  readonly captureMode = signal<'live' | 'timed'>('live');
  readonly insertionMode = signal<InsertionMode>('clear');
  readonly longPhrase = signal(false);
  readonly effectiveScope = computed<TranslationScope>(() => this.spellingName() ? 'letters' : this.scope());
  readonly current = computed(() => this.capabilities()?.[this.effectiveScope()]);
  readonly vocabulary = computed(() => this.current()?.labels.map(label => this.displayLabel(label)).join(', ') ?? '');
  readonly capturing = signal(false);
  readonly captureMessage = signal('');
  readonly proposal = signal<string[]>([]);
  readonly resultMessage = signal('');
  readonly transcript = signal('');
  readonly history = signal<{ text: string; lastLetter: boolean; spellingName: boolean }[]>([]);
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
      const models = await loadTranslationCapabilities(AbortSignal.any([request.signal, AbortSignal.timeout(4000)]));
      if (request.signal.aborted) return;
      if (!models.all.labels.length) throw new Error('Model unavailable');
      this.capabilities.set(models);
      if (!models[this.scope()].labels.length) this.scope.set('all');
      if (!models.letters.labels.length) this.spellingName.set(false);
      this.modelState.set('connected');
      if (this.captureMode() === 'live' && this.cameraState() === 'live') void this.startLive();
    } catch {
      if (!request.signal.aborted) this.modelState.set('unavailable');
    }
  }

  displayLabel(label: string) {
    return label.replaceAll('_', ' ');
  }

  changeMode(mode: 'live' | 'timed') {
    if (mode === this.captureMode()) return;
    this.pauseLive();
    this.captureMode.set(mode);
    this.captureMessage.set('');
    if (mode === 'live') void this.startLive();
  }

  changeInsertionMode(value: string) {
    const mode = INSERTION_MODES.find(option => option === value);
    if (mode) this.insertionMode.set(mode);
  }

  changeScope(value: string) {
    const scope = TRANSLATION_SCOPES.find(item => item === value);
    if (!scope || scope === this.effectiveScope() || !this.capabilities()?.[scope].labels.length) return;
    const resume = this.captureMode() === 'live' && this.capturing();
    this.pauseLive();
    this.spellingName.set(false);
    this.scope.set(scope);
    this.proposal.set([]);
    this.resultMessage.set('');
    this.lastLetter = false;
    if (resume) void this.startLive();
  }

  pauseLive() {
    this.cancelCapture();
    this.captureMessage.set('Recognition paused.');
  }

  startLive() {
    return this.scheduleCapture(true);
  }

  recordSign() {
    return this.scheduleCapture(false);
  }

  private scheduleCapture(live: boolean) {
    if (this.capturing()) return;
    const pending = this.captureJob;
    const sequence = ++this.captureSequence;
    const job = (async () => {
      await pending;
      if (sequence === this.captureSequence) await this.runCapture(live);
    })();
    this.captureJob = job;
    return job;
  }

  private async runCapture(live: boolean) {
    const abilities = this.current();
    const video = this.preview()?.nativeElement;
    const scope = this.effectiveScope();
    if (!video || !abilities?.labels.length || !this.canCapture || this.modelState() !== 'connected' ||
        this.cameraState() !== 'live' || this.capturing()) return;
    const request = new AbortController();
    this.captureRequest = request;
    this.capturing.set(true);
    this.proposal.set([]);
    const detectors = this.detectors ??= new TranslationDetectors();
    let scoring = false;
    const setMessage = (message: string) => { if (!request.signal.aborted) this.captureMessage.set(message); };
    const score = async (clip: EventInput, allowAuto = true) => {
      request.signal.throwIfAborted();
      scoring = true;
      this.captureMessage.set('Checking the completed sign…');
      const result = await translateEvent(scope, clip, abilities,
        AbortSignal.any([request.signal, AbortSignal.timeout(8000)]));
      request.signal.throwIfAborted();
      scoring = false;
      this.applyResult(result, (live || this.spellingName()) && allowAuto && abilities.auto);
    };
    try {
      if (live) await trackTranslation(video, detectors, abilities, request.signal, setMessage, score);
      else {
        await score(await recordTranslation(video, detectors, abilities, request.signal, setMessage, this.longPhrase()));
        this.captureMessage.set('Camera is ready for another recording.');
      }
    } catch (error) {
      if (request.signal.aborted) return;
      if (scoring) {
        this.modelState.set('unavailable');
        this.captureMessage.set('Could not reach the local model. Retry the connection.');
      } else {
        detectors.close();
        this.detectors = undefined;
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

  private applyResult(result: TranslationResult, canAddClear: boolean) {
    const mode = this.insertionMode();
    const first = result.status === 'review' ? result.choices[0] : result.label;
    const label = mode === 'first' && first !== 'J' && first !== 'Z' ? first
      : mode === 'clear' && canAddClear && result.status === 'recognized' ? result.label : null;
    if (label) {
      this.appendSign(label);
      this.proposal.set([]);
      this.resultMessage.set(mode === 'first' && result.status === 'review'
        ? `Added first suggestion: ${this.displayLabel(label)}.`
        : `Added ${this.displayLabel(label)}.`);
    } else {
      this.proposal.set(result.choices);
      this.resultMessage.set(result.choices.length ? '' : 'No clear result. Try the sign again.');
    }
  }

  addSign(label: string) {
    if (!this.proposal().includes(label)) return;
    this.appendSign(label);
    this.proposal.set([]);
    this.resultMessage.set(`Added ${this.displayLabel(label)}.`);
  }

  dismissSign() {
    this.proposal.set([]);
    this.resultMessage.set('Suggestion dismissed.');
  }

  private appendSign(label: string) {
    const text = this.transcript();
    const letter = /^[A-Z]$/.test(label);
    const spacer = /\S$/.test(text) && !(letter && this.lastLetter) ? ' ' : '';
    const input = this.transcriptInput().nativeElement;
    const selection = [input.selectionStart, input.selectionEnd] as const;
    const editing = document.activeElement === input;
    const next = text + spacer + this.displayLabel(label);
    const spellName = this.spellingName() || (label === 'MY_NAME_IS' && !!this.capabilities()?.letters.labels.length);
    this.updateTranscript(next, letter, spellName);
    input.value = next;
    if (editing) input.setSelectionRange(...selection);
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
      const video = this.preview()?.nativeElement;
      if (!video) throw new Error('Camera preview unavailable.');
      video.srcObject = stream;
      await video.play();
      if (request !== this.cameraRequest) return;
      this.cameraState.set('live');
      this.cameraMessage.set('Camera is on.');
      if (this.captureMode() === 'live') void this.startLive();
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
    const video = this.preview()?.nativeElement;
    if (video) video.srcObject = null;
    this.cameraState.set('idle');
    this.cameraMessage.set(message);
  }

  private releaseCamera() {
    this.cameraRequest++;
    this.cancelCapture();
    this.proposal.set([]);
    this.captureMessage.set('');
    this.detectors?.close();
    this.detectors = undefined;
    this.stream?.getTracks().forEach(track => track.stop());
    this.stream = undefined;
  }

  private cancelCapture() {
    this.captureSequence++;
    this.captureRequest?.abort();
    this.captureRequest = undefined;
    this.capturing.set(false);
  }

  edit(value: string) {
    const spellingName = this.spellingName() && /\bMY NAME IS(?: [A-Z]+)?$/i.test(value);
    this.updateTranscript(value, spellingName && /\bMY NAME IS [A-Z]+$/i.test(value), spellingName);
  }

  private updateTranscript(value: string, lastLetter: boolean, spellingName: boolean) {
    if (value === this.transcript()) return;
    this.history.update(history => [...history.slice(-49), {
      text: this.transcript(), lastLetter: this.lastLetter, spellingName: this.spellingName(),
    }]);
    this.transcript.set(value);
    this.lastLetter = lastLetter;
    this.changeNameSpelling(spellingName);
    this.transcriptMessage.set('');
  }

  insert(text: string) {
    if (text === ' ' && this.spellingName()) {
      this.finishName();
      return;
    }
    const input = this.transcriptInput().nativeElement;
    const start = input.selectionStart;
    input.setRangeText(text, start, input.selectionEnd, 'end');
    this.edit(input.value);
    input.focus();
  }

  handleNameSpace(event: Event) {
    if (!this.spellingName() || !(event instanceof KeyboardEvent) || event.repeat || event.altKey || event.ctrlKey || event.metaKey ||
        (event.target instanceof HTMLElement && event.target.closest('button, input, select, summary, a, [contenteditable]'))) {
      return;
    }
    event.preventDefault();
    this.finishName();
  }

  private finishName() {
    const input = this.transcriptInput().nativeElement;
    const text = this.transcript() + ' ';
    this.updateTranscript(text, false, false);
    input.value = text;
    input.focus();
    input.setSelectionRange(text.length, text.length);
  }

  private changeNameSpelling(active: boolean) {
    if (active === this.spellingName()) return;
    const wasCapturing = this.capturing();
    this.spellingName.set(active);
    this.proposal.set([]);
    if (wasCapturing) {
      this.cancelCapture();
      this.captureMessage.set('');
      if (this.captureMode() === 'live') void this.startLive();
    }
  }

  undo() {
    const previous = this.history().at(-1);
    if (previous === undefined) return;
    this.transcript.set(previous.text);
    this.lastLetter = previous.lastLetter;
    this.changeNameSpelling(previous.spellingName);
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
