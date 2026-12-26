import { PercentPipe } from '@angular/common';
import { Component, computed, input, signal } from '@angular/core';
import { RESEARCH_REPORT, type WebcamRun } from './research-data';

const RUNS = [
  { id: 'external-new8', title: 'Eight words · signer outside training' },
  { id: 'familiar-words', title: 'Full-vocabulary model · training signer' },
];

@Component({
  selector: 'app-research-webcam',
  imports: [PercentPipe],
  template: `
    <section class="section" aria-labelledby="webcam-research-title">
      <h2 id="webcam-research-title">Timed webcam evaluation</h2>
      <label class="research-experiment" for="webcam-experiment">Webcam run</label>
      <select id="webcam-experiment" [value]="runId()" #runSelect (change)="runId.set(runSelect.value)">
        @for (option of options; track option.id) { <option [value]="option.id">{{ option.title }}</option> }
      </select>
      @if (run(); as result) {
        @if (result.signerScope === 'outside-training') {
          <p>One signer outside training tested the refit 1D CNN on eight words, four attempts per word.
            The model has eight trained labels. The extra prompts measure rejection of other motions and idle input.</p>
        } @else {
          <p>One signer whose clips were used for training tested 25 signs once each.
            Five additional phrase labels in this model are outside this webcam run.</p>
        }
        <p>One sign per {{ result.duration }}-second window using the Python webcam evaluator.
          Acceptance used a minimum model score of {{ result.confidence }} and a top-two score gap of {{ result.margin }}.
          The browser’s Live signs mode uses different capture boundaries and acceptance logic.</p>
        <dl class="metrics">
          <div><dt>Completed windows</dt><dd>{{ result.completed }}</dd></div>
          <div><dt>Known signs correct</dt><dd>{{ result.known.outcomes.correct ?? 0 }} / {{ result.known.attempts }}</dd>
            <small>{{ (result.known.outcomes.correct ?? 0) / result.known.attempts | percent:'1.2-2' }}</small></div>
          <div><dt>Known-sign coverage</dt><dd>{{ result.known.accepted }} / {{ result.known.attempts }}</dd>
            <small>{{ result.known.accepted / result.known.attempts | percent:'1.2-2' }}</small></div>
          <div><dt>Correct among accepted</dt>
            <dd>{{ result.known.outcomes.correct ?? 0 }} / {{ result.known.accepted }}</dd>
            @if (result.known.accepted) {
              <small>{{ (result.known.outcomes.correct ?? 0) / result.known.accepted | percent:'1.2-2' }}</small>
            }
          </div>
        </dl>
        <h3>Rejection and false acceptance</h3>
        <div class="research-table-scroll" tabindex="0" role="region" aria-label="Webcam rejection and false acceptance">
          <table>
            <thead><tr><th scope="col">Prompt category</th><th scope="col">Windows</th><th scope="col">Outcome</th><th scope="col">Count</th></tr></thead>
            <tbody>
              <tr><th scope="row">Known signs</th><td>{{ result.known.attempts }}</td><td>Rejected</td><td>{{ result.known.outcomes.rejected_known ?? 0 }}</td></tr>
              <tr><th scope="row">Known signs</th><td>{{ result.known.attempts }}</td><td>Wrong accepted sign</td><td>{{ result.known.outcomes.wrong_or_extra_word ?? 0 }}</td></tr>
              <tr><th scope="row">Other movements</th><td>{{ result.motion.attempts }}</td><td>False accept</td><td>{{ result.motion.outcomes.false_accept ?? 0 }}</td></tr>
              <tr><th scope="row">No hands</th><td>{{ result.idle.attempts }}</td><td>False accept</td><td>{{ result.idle.outcomes.false_accept ?? 0 }}</td></tr>
            </tbody>
          </table>
        </div>
        @if (result.misses.length) {
          <h3>Incorrect accepted outputs</h3>
          <div class="research-table-scroll" tabindex="0" role="region" aria-label="Incorrect accepted webcam outputs">
            <table>
              <thead><tr><th scope="col">Prompt</th><th scope="col">Model output</th><th scope="col">Windows</th></tr></thead>
              <tbody>
                @for (miss of result.misses; track miss.prompt + miss.decision) {
                  <tr><th scope="row">{{ miss.prompt }}</th><td>{{ miss.decision }}</td><td>{{ miss.count }}</td></tr>
                }
              </tbody>
            </table>
          </div>
        }
        <h3>Outcomes by sign</h3>
        @if (result.signerScope === 'outside-training') {
          <p>The bars show the share of correct, wrong and rejected attempts per sign. Each row has four attempts.</p>
        } @else {
          <p>Each row represents one prompted attempt.</p>
        }
        <div class="research-table-scroll" tabindex="0" role="region" aria-label="Webcam outcomes by sign">
          <table class="research-webcam-classes">
            <thead><tr><th scope="col">Sign</th><th scope="col">Correct</th><th scope="col">Wrong</th><th scope="col">Rejected</th>
              <th scope="col" class="research-distribution" aria-hidden="true">Distribution</th></tr></thead>
            <tbody>
              @for (row of result.labels; track row.label) {
                <tr><th scope="row">{{ row.label }}</th><td>{{ row.correct }}</td><td>{{ row.wrong }}</td><td>{{ row.rejected }}</td>
                  <td class="research-distribution" aria-hidden="true"><div class="research-stacked-bar">
                    <span class="correct" [style.width.%]="100 * row.correct / row.attempts"></span>
                    <span class="wrong" [style.width.%]="100 * row.wrong / row.attempts"></span>
                    <span class="rejected" [style.width.%]="100 * row.rejected / row.attempts"></span>
                  </div></td>
                </tr>
              }
            </tbody>
          </table>
        </div>
        <p class="research-legend"><span class="correct">Correct</span><span class="wrong">Wrong</span><span class="rejected">Rejected</span></p>
        <details>
          <summary>Result sources</summary>
          <p class="provenance">Checkpoint <code>{{ result.checkpoint }}</code></p>
          <ul class="provenance">@for (path of result.sources; track path) { <li><code>{{ path }}</code></li> }</ul>
          <a [href]="manifestUrl" download>Download aggregate results (JSON)</a>
        </details>
      } @else {
        <p class="notice" role="status">{{ status() }}</p>
      }
    </section>
  `,
})
export class ResearchWebcam {
  readonly runs = input.required<Record<string, WebcamRun> | undefined>();
  readonly status = input.required<string>();
  readonly options = RUNS;
  readonly runId = signal(RUNS[0].id);
  readonly run = computed(() => this.runs()?.[this.runId()]);
  readonly manifestUrl = RESEARCH_REPORT;
}
