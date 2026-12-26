const CLIP_SECONDS = 2.5;
const SAMPLE_RATE = 15;
const MAX_IMAGE_EDGE = 640;

export class ClipCaptureError extends Error {}

export interface FrameDetector<T> {
  reset(): void;
  detect(image: HTMLCanvasElement): Promise<T>;
  close(): Promise<void>;
}

export interface CapturedClip<T> {
  width: number;
  height: number;
  frames: { time_s: number; landmarks: T }[];
}

export function nextFrame(video: HTMLVideoElement, signal: AbortSignal) {
  signal.throwIfAborted();
  return new Promise<number>((resolve, reject) => {
    const handle = video.requestVideoFrameCallback((_, frame) => {
      signal.removeEventListener('abort', abort);
      resolve(frame.mediaTime);
    });
    const abort = () => {
      video.cancelVideoFrameCallback(handle);
      reject(signal.reason);
    };
    signal.addEventListener('abort', abort, { once: true });
  });
}

export async function captureClip<T>(video: HTMLVideoElement, detector: Pick<FrameDetector<T>, 'reset' | 'detect'>, signal: AbortSignal,
                                     onCaptured: () => void, duration = CLIP_SECONDS): Promise<CapturedClip<T>> {
  const sourceWidth = video.videoWidth;
  const sourceHeight = video.videoHeight;
  if (!sourceWidth || !sourceHeight) throw new ClipCaptureError('Camera frames are unavailable.');
  const scale = Math.min(1, MAX_IMAGE_EDGE / Math.max(sourceWidth, sourceHeight));
  const width = Math.max(1, Math.round(sourceWidth * scale));
  const height = Math.max(1, Math.round(sourceHeight * scale));
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  if (!context) throw new ClipCaptureError('Camera frames are unavailable.');
  const snapshots: { time: number; image: ImageBitmap }[] = [];
  const frames: CapturedClip<T>['frames'] = [];
  let start: number | undefined;
  let last = -1;
  const recording = AbortSignal.any([signal, AbortSignal.timeout(9000)]);
  try {
    while (true) {
      const time = await nextFrame(video, recording);
      recording.throwIfAborted();
      if (video.videoWidth !== sourceWidth || video.videoHeight !== sourceHeight) {
        throw new ClipCaptureError('Camera resolution changed. Record the sign again.');
      }
      start ??= time;
      const relative = time - start;
      if (relative > duration) break;
      // Sample at fixed media-time intervals so detector speed cannot drop camera frames.
      if (relative + .001 < snapshots.length / SAMPLE_RATE || relative <= last) continue;
      context.drawImage(video, 0, 0, width, height);
      snapshots.push({ time: relative, image: await createImageBitmap(canvas) });
      last = relative;
    }
    if (snapshots.length < 4 || last < .4) throw new ClipCaptureError('Too few camera frames. Record the sign again.');
    signal.throwIfAborted();
    onCaptured();
    detector.reset();
    for (const { time, image } of snapshots) {
      signal.throwIfAborted();
      context.drawImage(image, 0, 0);
      image.close();
      frames.push({ time_s: time, landmarks: await detector.detect(canvas) });
    }
    return { width, height, frames };
  } finally {
    for (const { image } of snapshots) image.close();
  }
}
