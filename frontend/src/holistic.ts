import type { Holistic, InputMap, NormalizedLandmark, Results } from '@mediapipe/holistic';

export type Landmark = [x: number, y: number, z: number, visibility: number] | null;
type HolisticConstructor = typeof Holistic;

let constructorRequest: Promise<HolisticConstructor> | undefined;

function loadHolistic(): Promise<HolisticConstructor> {
  if (!constructorRequest) {
    constructorRequest = new Promise<HolisticConstructor>((resolve, reject) => {
      const script = document.createElement('script');
      script.src = new URL('detector/holistic/holistic.js', document.baseURI).href;
      script.onload = () => {
        const browser = window as Window & { Holistic?: HolisticConstructor };
        if (browser.Holistic) resolve(browser.Holistic);
        else reject(new Error('The landmark detector could not load.'));
      };
      script.onerror = () => reject(new Error('The landmark detector could not load.'));
      document.head.append(script);
    }).catch(error => {
      constructorRequest = undefined;
      throw error;
    });
  }
  return constructorRequest;
}

function readGroup(points: NormalizedLandmark[] | undefined, size: number, hand: boolean): Landmark[] {
  if (points?.length !== size) return Array<Landmark>(size).fill(null);
  return points.map(({ x, y, z, visibility }) => {
    const score = hand ? 1 : visibility;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) ||
        score === undefined || !Number.isFinite(score) || score < 0 || score > 1) return null;
    return [x, y, z, score];
  });
}

export class HolisticDetector {
  private result?: Landmark[];
  private pending?: Promise<Landmark[]>;

  private constructor(private readonly holistic: Holistic) {
    this.holistic.onResults((result: Results) => {
      this.result = [
        ...readGroup(result.poseLandmarks, 33, false),
        ...readGroup(result.leftHandLandmarks, 21, true),
        ...readGroup(result.rightHandLandmarks, 21, true),
      ];
    });
  }

  static async create(): Promise<HolisticDetector> {
    const Holistic = await loadHolistic();
    const holistic = new Holistic({
      locateFile: file => new URL(`detector/holistic/${file}`, document.baseURI).href,
    });
    holistic.setOptions({
      selfieMode: false, modelComplexity: 1, smoothLandmarks: true,
      enableSegmentation: false, refineFaceLandmarks: false,
      minDetectionConfidence: .5, minTrackingConfidence: .5,
    });
    try {
      await holistic.initialize();
      return new HolisticDetector(holistic);
    } catch (error) {
      await holistic.close().catch(() => undefined);
      throw error;
    }
  }

  reset() {
    this.holistic.reset();
  }

  detect(image: InputMap['image']): Promise<Landmark[]> {
    this.result = undefined;
    const pending = this.holistic.send({ image }).then(() => {
      if (!this.result) throw new Error('No landmark result received.');
      return this.result;
    });
    this.pending = pending;
    return pending;
  }

  async close() {
    await this.pending?.catch(() => undefined);
    await this.holistic.close();
  }
}
