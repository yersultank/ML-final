import { GestureRest } from './gesture-rest';
import { HandsDetector, VisibleHand } from './hands';
import { HolisticDetector, Landmark } from './holistic';
import { captureClip, ClipCaptureError, nextFrame } from './timed-capture';
import type { EventInput, ScopeCapabilities } from './translation-inference';

const MAX_PHOTOS = 24;

export class TranslationDetectors {
  private pose?: Promise<HolisticDetector>;
  private hands?: Promise<HandsDetector>;

  holistic() {
    return this.pose ??= HolisticDetector.create();
  }

  letterDetector() {
    return this.hands ??= HandsDetector.create();
  }

  close() {
    void this.pose?.then(detector => detector.close()).catch(() => undefined);
    void this.hands?.then(detector => detector.close()).catch(() => undefined);
    this.pose = undefined;
    this.hands = undefined;
  }
}

export async function recordTranslation(video: HTMLVideoElement, detectors: TranslationDetectors,
                                        abilities: ScopeCapabilities, signal: AbortSignal,
                                        message: (value: string) => void, longPhrase: boolean): Promise<EventInput> {
  message('Loading the local detectors…');
  const pose = abilities.dynamic ? await detectors.holistic() : undefined;
  signal.throwIfAborted();
  const hands = abilities.letters ? await detectors.letterDetector() : undefined;
  signal.throwIfAborted();
  message('Get ready…');
  await new Promise(resolve => setTimeout(resolve, 1000));
  signal.throwIfAborted();
  message(abilities.dynamic ? 'Sign once now.' : 'Hold the letter now.');
  let handSample = 0;
  const clip = await captureClip(video, {
    reset() { pose?.reset(); hands?.reset(); handSample = 0; },
    async detect(canvas: HTMLCanvasElement) {
      const landmarks = pose ? await pose.detect(canvas) : undefined;
      signal.throwIfAborted();
      const visible = hands && (!pose || handSample++ % 3 === 0) ? await hands.detect(canvas) : undefined;
      return { landmarks, visible };
    },
  }, signal, () => message('Reading landmarks on this device…'), abilities.dynamic ? (longPhrase ? 4 : 2.5) : 1.5);
  const event: EventInput = {};
  if (pose) event.dynamic = { width: clip.width, height: clip.height,
    frames: clip.frames.map(frame => ({ time_s: frame.time_s, landmarks: frame.landmarks.landmarks ?? [] })) };
  if (hands) event.letters = { width: clip.width, height: clip.height,
    frames: clip.frames.flatMap(frame => frame.landmarks.visible === undefined ? [] : [frame.landmarks.visible]) };
  if (event.letters && event.letters.frames.length < 5) delete event.letters;
  if (!event.dynamic && !event.letters) throw new ClipCaptureError('Too few hand frames. Hold the letter steady and retry.');
  return event;
}

function captureCanvas(video: HTMLVideoElement) {
  const canvas = document.createElement('canvas');
  const scale = Math.min(1, 480 / Math.max(video.videoWidth, video.videoHeight));
  canvas.width = Math.round(video.videoWidth * scale);
  canvas.height = Math.round(video.videoHeight * scale);
  const context = canvas.getContext('2d');
  if (!context || !canvas.width || !canvas.height) throw new ClipCaptureError('Camera frames are unavailable.');
  return { canvas, context };
}

export async function trackTranslation(video: HTMLVideoElement, detectors: TranslationDetectors,
                                       abilities: ScopeCapabilities, signal: AbortSignal,
                                       message: (value: string) => void,
                                       finish: (clip: EventInput, allowAuto: boolean) => Promise<void>) {
  message('Loading the local detectors…');
  const pose = await detectors.holistic();
  signal.throwIfAborted();
  const { canvas, context } = captureCanvas(video);
  const { width, height } = canvas;
  const sourceSize = [video.videoWidth, video.videoHeight];
  const segmenter = new GestureRest();
  const snapshots: ImageBitmap[] = [];
  const releasePhotos = () => { snapshots.splice(0).forEach(photo => photo.close()); };
  let last = -1;
  let photoStamp = -1;
  let previousMessage: string | undefined;
  message('Camera processing started. Lower your hands to get ready.');
  pose.reset();
  try {
    while (!signal.aborted) {
      const stamp = await nextFrame(video, last < 0 ? AbortSignal.any([signal, AbortSignal.timeout(6500)]) : signal);
      signal.throwIfAborted();
      if (stamp - last < 1 / 16) continue;
      last = stamp;
      if (video.videoWidth !== sourceSize[0] || video.videoHeight !== sourceSize[1]) {
        throw new ClipCaptureError('Camera resolution changed. Restart recognition.');
      }
      context.drawImage(video, 0, 0, width, height);
      const landmarks = await pose.detect(canvas);
      signal.throwIfAborted();
      const step = segmenter.update({ time_s: stamp, landmarks }, width, height);
      if (step.discarded) releasePhotos();
      if (abilities.letters && step.sample && stamp - photoStamp >= .075 && !!landmarks[33] !== !!landmarks[54]) {
        if (snapshots.length === MAX_PHOTOS) snapshots.shift()?.close();
        snapshots.push(await createImageBitmap(canvas));
        photoStamp = stamp;
      }
      if (step.clip) {
        message('Checking the completed sign…');
        const event: EventInput = {};
        if (abilities.dynamic) {
          const start = step.clip[0].time_s;
          event.dynamic = { width, height, frames: step.clip.map(frame => ({
            ...frame, time_s: frame.time_s - start,
          })) };
        }
        if (abilities.letters && snapshots.length >= 5) {
          try {
            const hands = await detectors.letterDetector();
            signal.throwIfAborted();
            hands.reset();
            const frames: VisibleHand[][] = [];
            const take = Math.min(snapshots.length, 9);
            const offset = Math.floor((snapshots.length - take) / 2);
            for (const photo of snapshots.slice(offset, offset + take)) {
              signal.throwIfAborted();
              context.drawImage(photo, 0, 0);
              frames.push(await hands.detect(canvas));
            }
            event.letters = { width, height, frames };
          } catch (error) {
            if (signal.aborted || !event.dynamic) throw error;
          }
        }
        releasePhotos();
        if (event.dynamic || event.letters) await finish(event, !step.reviewOnly);
        else message('Hold the letter a little longer, then lower your hand.');
        previousMessage = undefined;
      } else {
        const next = step.notice || (!step.hasPose ? 'Show both shoulders in the camera.' :
          segmenter.state === 'signing' ? 'Signing… Lower your hands to finish.' :
            segmenter.state === 'ready' ? 'Ready for the next sign.' : 'Lower your hands to get ready.');
        if (next !== previousMessage) {
          previousMessage = next;
          message(next);
        }
      }
    }
  } finally {
    releasePhotos();
  }
}
