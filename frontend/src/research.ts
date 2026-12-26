import { PercentPipe } from '@angular/common';
import { Component, OnDestroy, signal } from '@angular/core';
import { DYNAMIC_EXPERIMENTS, DynamicExperimentId, DynamicResearch } from './dynamic-research';
import { ResearchHistory, ResearchRanking } from './research-charts';
import { RESEARCH_REPORT, type ModelScores, type ResearchManifest, type Scores, type Task } from './research-data';
import { ResearchPilot } from './research-pilot';
import { ResearchWebcam } from './research-webcam';

type ResearchTab = Task | 'webcam';
interface Baseline {
  model: string;
  split: string;
  classes: string[];
  test_metrics: Scores;
  train_size?: number;
  validation_size?: number;
  test_size?: number;
  sizes?: { train: number; val: number; test: number };
}
interface Report {
  baseline: Baseline;
  ranking: ModelScores[];
  classes: { label: string; precision: number; recall: number; f1: number; support: number }[];
  correct: number;
  testSize: number;
}

@Component({
  imports: [PercentPipe, DynamicResearch, ResearchHistory, ResearchRanking, ResearchPilot, ResearchWebcam],
  template: `
    <div class="frame page research-page">
      <p class="eyebrow">Machine learning research</p>
      <h1>Model Performance</h1>
      <p class="intro">ASL recognition on held-out images, isolated clips and prompted webcam signs.</p>
      <details class="research-guide">
        <summary>How to read the results</summary>
        <dl>
          <div><dt>Accuracy</dt><dd>Correct predictions divided by all samples in the split.</dd></div>
          <div><dt>Macro F1</dt><dd>F1 averaged equally across classes, including classes with fewer samples.</dd></div>
          <div><dt>Webcam coverage</dt><dd>The share of known-sign attempts where the system accepted a label. Incorrect accepted labels count toward coverage.</dd></div>
          <div><dt>Evaluation splits</dt><dd>Image holdouts split image rows. Clip holdouts split recordings. Leave-one-signer-out keeps one person's clips out of training in each fold.</dd></div>
        </dl>
      </details>
      <div class="actions" role="group" aria-label="Research task">
        <button type="button" [attr.aria-pressed]="tab() === 'static'" (click)="select('static')">Static images</button>
        <button type="button" [attr.aria-pressed]="tab() === 'dynamic'" (click)="select('dynamic')">Dynamic clips</button>
        <button type="button" [attr.aria-pressed]="tab() === 'webcam'" (click)="select('webcam')">Webcam tests</button>
      </div>
      @if (tab() === 'dynamic') {
        <label class="research-experiment" for="dynamic-experiment">Dynamic experiment</label>
        <select id="dynamic-experiment" [value]="experiment()" #dynamicSelection (change)="selectExperiment(dynamicSelection.value)">
          @for (option of experimentOptions; track option.id) {
            <option [value]="option.id" [selected]="experiment() === option.id">{{ option.title }}</option>
          }
        </select>
      }
      @if (tab() === 'webcam') {
        <app-research-webcam [runs]="manifest()?.webcam" [status]="manifestStatus()" />
      } @else if (tab() === 'dynamic' && experiment() !== 'baseline') {
        <app-dynamic-research [experiment]="experiment()" [report]="manifest()?.experiments?.[experiment()]"
          [status]="manifestStatus()" />
      } @else if (report(); as result) {
        <section class="section">
          <h2>{{ tab() === 'static' ? 'Static image baseline' : 'Dynamic clip baseline' }}</h2>
          @if (tab() === 'static') {
            <p>Kaggle ASL Alphabet images with usable hand landmarks, covering 24 letters.
              After exact feature deduplication, the split was stratified by letter at image level. Signer IDs were unavailable.</p>
          } @else {
            <p>The archived pilot used one signer in one session. The stratified clip split covers eight signs and UNKNOWN.</p>
          }
          <dl class="metrics">
            <div><dt>Classes</dt><dd>{{ result.baseline.classes.length }}</dd></div>
            <div><dt>Train</dt><dd>{{ result.baseline.sizes?.train ?? result.baseline.train_size }}</dd></div>
            <div><dt>Validation</dt><dd>{{ result.baseline.sizes?.val ?? result.baseline.validation_size }}</dd></div>
            <div><dt>Test</dt><dd>{{ result.baseline.sizes?.test ?? result.baseline.test_size }}</dd></div>
          </dl>
          <app-research-ranking title="Validation macro F1 by model" [rows]="result.ranking" />
          <h3>Held-out test · {{ result.baseline.model }}</h3>
          <dl class="metrics">
            <div><dt>Correct</dt><dd>{{ result.correct }} / {{ result.testSize }}</dd></div>
            <div><dt>Accuracy</dt><dd>{{ result.baseline.test_metrics.accuracy | percent:'1.2-2' }}</dd></div>
            <div><dt>Macro F1</dt><dd>{{ result.baseline.test_metrics.f1_macro | percent:'1.2-2' }}</dd></div>
            <div><dt>Macro precision</dt><dd>{{ result.baseline.test_metrics.precision_macro | percent:'1.2-2' }}</dd></div>
            <div><dt>Macro recall</dt><dd>{{ result.baseline.test_metrics.recall_macro | percent:'1.2-2' }}</dd></div>
          </dl>
          <details>
            <summary>Per-class test results</summary>
            <p>Class scores use the precision saved in the original report.</p>
            <div class="research-table-scroll" tabindex="0" role="region" aria-label="Per-class test results">
              <table>
                <thead><tr><th scope="col">Class</th><th scope="col">Support</th><th scope="col">Precision</th>
                  <th scope="col">Recall</th><th scope="col">F1</th></tr></thead>
                <tbody>
                  @for (row of result.classes; track row.label) {
                    <tr><th scope="row">{{ row.label }}</th><td>{{ row.support }}</td>
                      <td>{{ row.precision | percent:'1.0-0' }}</td><td>{{ row.recall | percent:'1.0-0' }}</td>
                      <td>{{ row.f1 | percent:'1.0-0' }}</td></tr>
                  }
                </tbody>
              </table>
            </div>
          </details>
          <details>
            <summary>Confusion matrix</summary>
            @if (matrixUnavailable()) {
              <p>Confusion matrix source unavailable.</p>
            } @else {
              <img class="matrix" [src]="source('confusion_matrix.png')" alt="Saved test confusion matrix by actual and predicted class" (error)="matrixUnavailable.set(true)">
            }
          </details>
          @if (tab() === 'dynamic') {
            <app-research-history [histories]="manifest()?.histories ?? []" />
            <details><summary>Saved training histories</summary><ul>
              <li><a [href]="source('1d_cnn_history.csv')" download>1D CNN epoch history (CSV)</a></li>
              <li><a [href]="source('lstm_history.csv')" download>LSTM epoch history (CSV)</a></li>
              <li><a [href]="source('gru_history.csv')" download>GRU epoch history (CSV)</a></li>
            </ul></details>
          }
          <p class="provenance">Source <code>project/models/{{ tab() }}/</code>
            · <a [href]="source('metadata.json')">Metadata</a>
            · <a [href]="source('validation_metrics.csv')" download>Validation CSV</a>
            · <a [href]="source('test_report.txt')" download>Test report</a>
          </p>
          <app-research-pilot [task]="tab() === 'static' ? 'static' : 'dynamic'"
            [pilot]="manifest()?.pilots?.[tab() === 'static' ? 'static' : 'dynamic']" [status]="manifestStatus()" />
        </section>
      } @else {
        <p role="status" class="notice">{{ message() }}</p>
      }
    </div>
  `,
})
export class Research implements OnDestroy {
  readonly tab = signal<ResearchTab>('static');
  readonly experiment = signal<DynamicExperimentId>('lopo-new8');
  readonly experimentOptions = (Object.keys(DYNAMIC_EXPERIMENTS) as DynamicExperimentId[])
    .map(id => ({ id, title: DYNAMIC_EXPERIMENTS[id] }));
  readonly report = signal<Report | null>(null);
  readonly message = signal('');
  readonly matrixUnavailable = signal(false);
  readonly manifest = signal<ResearchManifest | null>(null);
  readonly manifestStatus = signal('Loading saved research results.');
  private readonly manifestRequest = new AbortController();
  private request?: AbortController;

  constructor() {
    void this.loadManifest();
    void this.select('static');
  }

  source(file: string) {
    return `research-data/${this.tab()}/${file}`;
  }

  private async loadManifest() {
    try {
      const response = await fetch(RESEARCH_REPORT, { signal: this.manifestRequest.signal });
      if (!response.ok) throw new Error('Manifest unavailable');
      const manifest: ResearchManifest = await response.json();
      if (manifest.version !== 2 || !manifest.experiments || !manifest.pilots || !manifest.webcam || !Array.isArray(manifest.histories)) {
        throw new Error('Unexpected manifest format');
      }
      if (!this.manifestRequest.signal.aborted) this.manifest.set(manifest);
    } catch {
      if (this.manifestRequest.signal.aborted) return;
    }
    if (!this.manifestRequest.signal.aborted) this.manifestStatus.set('Saved research results unavailable.');
  }

  selectExperiment(value: string) {
    const option = this.experimentOptions.find(item => item.id === value);
    if (!option) return;
    this.experiment.set(option.id);
    void this.select('dynamic');
  }

  async select(tab: ResearchTab) {
    this.request?.abort();
    this.tab.set(tab);
    if (tab === 'webcam' || (tab === 'dynamic' && this.experiment() !== 'baseline')) return;
    const request = new AbortController();
    this.request = request;
    this.report.set(null);
    this.matrixUnavailable.set(false);
    this.message.set('Loading saved baseline reports.');
    try {
      const filenames = ['metadata.json', 'validation_metrics.csv', 'test_report.txt'];
      const [metadata, validation, testReport] = await Promise.all(filenames.map(async file => {
        const response = await fetch(this.source(file), { signal: request.signal });
        if (!response.ok) throw new Error(`Source unavailable: ${file}`);
        return response.text();
      }));
      const baseline: Baseline = JSON.parse(metadata);
      const [header, ...rows] = validation.trim().split(/\r?\n/);
      const columns = header.split(',');
      const score = (fields: string[], key: string) => {
        const value = fields[columns.indexOf(key)];
        const parsed = Number(value);
        if (!value?.trim() || !Number.isFinite(parsed) || parsed < 0 || parsed > 1) throw new Error('Invalid score');
        return parsed;
      };
      const ranking = rows.map(row => {
        const fields = row.split(',');
        const epoch = fields[columns.indexOf('best_epoch')];
        return { model: fields[0], accuracy: score(fields, 'accuracy'), f1_macro: score(fields, 'f1_macro'),
          recall_macro: score(fields, 'recall_macro'), precision_macro: score(fields, 'precision_macro'),
          epoch: epoch ? Number(epoch) : undefined };
      }).sort((a, b) => b.f1_macro - a.f1_macro);
      const classes = testReport.trim().split(/\r?\n/).flatMap(line => {
        const [label, precision, recall, f1, support] = line.trim().split(/\s+/);
        return baseline.classes.includes(label)
          ? [{ label, precision: Number(precision), recall: Number(recall), f1: Number(f1), support: Number(support) }] : [];
      });
      const testSize = baseline.sizes?.test ?? baseline.test_size ?? 0;
      const correct = Math.round(testSize * baseline.test_metrics.accuracy);
      if (!ranking.length || ranking[0].model !== baseline.model || !baseline.split || !testSize ||
          classes.length !== baseline.classes.length || classes.some((row, index) =>
            row.label !== baseline.classes[index] || ![row.precision, row.recall, row.f1].every(value => value >= 0 && value <= 1) ||
            !Number.isInteger(row.support) || row.support < 0) ||
          classes.reduce((sum, row) => sum + row.support, 0) !== testSize ||
          Math.abs(correct / testSize - baseline.test_metrics.accuracy) > 1e-9) {
        throw new Error('Unexpected baseline report format');
      }
      if (!request.signal.aborted) this.report.set({ baseline, ranking, classes, testSize, correct });
    } catch {
      if (!request.signal.aborted) this.message.set('Baseline report source unavailable.');
    }
  }

  ngOnDestroy() {
    this.request?.abort();
    this.manifestRequest.abort();
  }
}
