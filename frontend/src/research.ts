import { PercentPipe } from '@angular/common';
import { Component, OnDestroy, signal } from '@angular/core';
import { DYNAMIC_EXPERIMENTS, DynamicExperimentId, DynamicResearch } from './dynamic-research';

type Task = 'static' | 'dynamic';
interface Scores {
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
}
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
  ranking: { model: string; accuracy: number; f1: number }[];
  testReport: string;
}

@Component({
  imports: [PercentPipe, DynamicResearch],
  template: `
    <div class="frame page">
      <p class="eyebrow">Machine learning research</p>
      <h1>Model Performance</h1>
      <p class="intro">Image and clip classification experiments. Compare models within the same evaluation protocol.</p>
      <div class="actions" role="group" aria-label="Research task">
        <button [attr.aria-pressed]="task() === 'static'" (click)="select('static')">Static images</button>
        <button [attr.aria-pressed]="task() === 'dynamic'" (click)="select('dynamic')">Dynamic clips</button>
      </div>
      @if (task() === 'dynamic') {
        <label class="research-experiment" for="dynamic-experiment">Dynamic experiment</label>
        <select id="dynamic-experiment" [value]="experiment()" #dynamicSelection (change)="selectExperiment(dynamicSelection.value)">
          @for (option of experimentOptions; track option.id) {
            <option [value]="option.id" [selected]="experiment() === option.id">{{ option.title }}</option>
          }
        </select>
      }
      @if (task() === 'dynamic' && experiment() !== 'baseline') {
        <app-dynamic-research [experiment]="experiment()" />
      } @else if (report(); as result) {
        <section class="section">
          <h2>{{ task() === 'static' ? 'Static image baseline' : 'Dynamic clip baseline' }}</h2>
          <p>{{ result.baseline.split }}.</p>
          <dl class="metrics">
            <div><dt>Classes</dt><dd>{{ result.baseline.classes.length }}</dd></div>
            <div><dt>Train</dt><dd>{{ result.baseline.sizes?.train ?? result.baseline.train_size }}</dd></div>
            <div><dt>Validation</dt><dd>{{ result.baseline.sizes?.val ?? result.baseline.validation_size }}</dd></div>
            <div><dt>Test</dt><dd>{{ result.baseline.sizes?.test ?? result.baseline.test_size }}</dd></div>
          </dl>
          <h3>Validation ranking</h3>
          <table>
            <thead><tr><th scope="col">Model</th><th scope="col">Accuracy</th><th scope="col">Macro F1</th></tr></thead>
            <tbody>
              @for (row of result.ranking; track row.model) {
                <tr><th scope="row">{{ row.model }}</th><td>{{ row.accuracy | percent:'1.2-2' }}</td><td>{{ row.f1 | percent:'1.2-2' }}</td></tr>
              }
            </tbody>
          </table>
          <h3>Held-out test · {{ result.baseline.model }}</h3>
          <dl class="metrics">
            <div><dt>Accuracy</dt><dd>{{ result.baseline.test_metrics.accuracy | percent:'1.2-2' }}</dd></div>
            <div><dt>Macro F1</dt><dd>{{ result.baseline.test_metrics.f1_macro | percent:'1.2-2' }}</dd></div>
            <div><dt>Macro precision</dt><dd>{{ result.baseline.test_metrics.precision_macro | percent:'1.2-2' }}</dd></div>
            <div><dt>Macro recall</dt><dd>{{ result.baseline.test_metrics.recall_macro | percent:'1.2-2' }}</dd></div>
          </dl>
          @if (task() === 'dynamic') {
            <p>UNKNOWN is included as an evaluation class. The held-out clips come from the same signer as the training set.</p>
          }
          <details><summary>Per-class test report</summary><pre tabindex="0" aria-label="Per-class test report">{{ result.testReport }}</pre></details>
          <details>
            <summary>Confusion matrix</summary>
            @if (matrixUnavailable()) {
              <p>Confusion matrix source unavailable.</p>
            } @else {
              <img class="matrix" [src]="source('confusion_matrix.png')" alt="Saved test confusion matrix by actual and predicted class" (error)="matrixUnavailable.set(true)">
            }
          </details>
          @if (task() === 'dynamic') {
            <details><summary>Saved training histories</summary><ul>
              <li><a [href]="source('1d_cnn_history.csv')" download>1D CNN epoch history (CSV)</a></li>
              <li><a [href]="source('lstm_history.csv')" download>LSTM epoch history (CSV)</a></li>
              <li><a [href]="source('gru_history.csv')" download>GRU epoch history (CSV)</a></li>
            </ul></details>
          }
          <p class="provenance">Sources: <code>project/models/{{ task() }}/</code>
            · <a [href]="source('metadata.json')">Metadata</a>
            · <a [href]="source('validation_metrics.csv')" download>Validation CSV</a>
          </p>
        </section>
      } @else {
        <p role="status" class="notice">{{ message() }}</p>
      }
      <section class="section research-limits">
        <h2>Evaluation still to come</h2>
        <dl>
          <div><dt>External signer evaluation of the refit and full-vocabulary models</dt><dd>Not measured yet</dd></div>
          <div><dt>External static ASL webcam accuracy</dt><dd>Not measured yet</dd></div>
          <div><dt>End-to-end browser latency</dt><dd>Not measured yet</dd></div>
        </dl>
        <p>The next experiments cover dataset cleaning and extension, feature and augmentation comparisons, and threshold selection on validation data.</p>
      </section>
    </div>
  `,
})
export class Research implements OnDestroy {
  readonly task = signal<Task>('static');
  readonly experiment = signal<DynamicExperimentId>('lopo-9');
  readonly experimentOptions = (Object.keys(DYNAMIC_EXPERIMENTS) as DynamicExperimentId[])
    .map(id => ({ id, title: DYNAMIC_EXPERIMENTS[id] }));
  readonly report = signal<Report | null>(null);
  readonly message = signal('');
  readonly matrixUnavailable = signal(false);
  private request?: AbortController;

  constructor() {
    void this.select('static');
  }

  source(file: string) {
    return `research-data/${this.task()}/${file}`;
  }

  selectExperiment(value: string) {
    const option = this.experimentOptions.find(item => item.id === value);
    if (!option) return;
    this.experiment.set(option.id);
    if (option.id === 'baseline') void this.select('dynamic');
  }

  async select(task: Task) {
    this.request?.abort();
    this.task.set(task);
    if (task === 'dynamic' && this.experiment() !== 'baseline') return;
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
      const accuracyColumn = columns.indexOf('accuracy');
      const f1Column = columns.indexOf('f1_macro');
      const ranking = rows.map(row => {
        const fields = row.split(',');
        return { model: fields[0], accuracy: Number(fields[accuracyColumn]), f1: Number(fields[f1Column]) };
      }).sort((a, b) => b.f1 - a.f1);
      if (!baseline.model || !baseline.classes?.length || !baseline.split || !testReport.includes('support') ||
          !ranking.length || ranking.some(row => !row.model || !Number.isFinite(row.accuracy) || !Number.isFinite(row.f1))) {
        throw new Error('Unexpected baseline report format');
      }
      if (!request.signal.aborted) this.report.set({ baseline, ranking, testReport });
    } catch {
      if (!request.signal.aborted) this.message.set('Baseline report source unavailable.');
    }
  }

  ngOnDestroy() {
    this.request?.abort();
  }
}
