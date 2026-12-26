import { Component, computed, inject, input, signal } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { DomSanitizer } from '@angular/platform-browser';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { AcademyPractice } from './academy-practice';
import { ALPHABET_SOURCE, Lesson, LessonGroup, LESSON_GROUPS, LESSONS } from './academy-lessons';
import { LOCAL_REFERENCES, PHRASE_PARTS } from './academy-local-references';
import { AcademyModels, AcademyProgress } from './academy-state';
import { ListenButton } from './listen-button';

@Component({
  imports: [RouterLink, ListenButton],
  template: `
    <div class="frame page academy-page">
      <p class="eyebrow">American Sign Language practice</p>
      <h1>Academy</h1>
      <p class="intro">Study a reference, then show the sign to your camera when you’re ready.</p>
      <div class="actions" role="group" aria-label="Learning mode">
        <button type="button" [attr.aria-pressed]="progress.guide()" (click)="progress.guide.set(true)">Guided learning</button>
        <button type="button" [attr.aria-pressed]="!progress.guide()" (click)="progress.guide.set(false)">Free practice</button>
        <a class="button primary" routerLink="/academy/practice">Practice quiz</a>
      </div>

      @if (progress.guide()) {
        @if (next(); as lesson) {
          <section class="academy-guide">
            <div>
              <p class="eyebrow">Suggested next lesson</p>
              <h2>{{ lesson.group }} · {{ lesson.title }}</h2>
              <p>Start with fingerspelling, then practice common words and short phrases. You can open any lesson below.</p>
            </div>
            <a class="button primary" [routerLink]="['/academy', lesson.id]">{{ attempts() ? 'Continue learning' : 'Start guided learning' }}</a>
          </section>
        } @else {
          <p class="notice">You’ve matched every lesson with a connected camera model. Pick any lesson to practice it again.</p>
        }
      }

      <section class="academy-library" aria-labelledby="library-title">
        <h2 id="library-title">Lesson library</h2>
        <div class="actions" role="group" aria-label="Lesson section">
          @for (group of groups; track group) {
            <button type="button" [attr.aria-pressed]="selected() === group" (click)="selected.set(group)">{{ group }}</button>
          }
        </div>
        <ul class="lesson-list" [class.letter-list]="selected() === 'Letters'" [attr.aria-label]="selected() + ' lessons'">
          @for (lesson of visible(); track lesson.id) {
            <li>
              <a [routerLink]="['/academy', lesson.id]" class="lesson-link">
                @if (lesson.photo) { <img [src]="lesson.photo" alt="" loading="lazy" width="54" height="54"> }
                <span><strong>{{ lesson.title }}</strong>
                  @if (progress.records()[lesson.id]?.matches) { <small>Practiced</small> }
                </span>
              </a>
              <app-listen [text]="lesson.title" [letter]="lesson.group === 'Letters'" />
            </li>
          }
        </ul>
      </section>

      <section class="academy-progress" aria-labelledby="progress-title">
        <h2 id="progress-title">Practice progress</h2>
        @if (attempts()) {
          <p>{{ completed() }} {{ completed() === 1 ? 'lesson' : 'lessons' }} matched ·
            {{ attempts() }} camera {{ attempts() === 1 ? 'check' : 'checks' }}</p>
          @if (retryLessons().length) {
            <h3>Try again</h3>
            <ul class="actions academy-retries">
              @for (lesson of retryLessons(); track lesson.id) {
                <li><a [routerLink]="['/academy', lesson.id]">{{ lesson.title }}</a></li>
              }
            </ul>
          }
          @if (confirmReset()) {
            <p>Clear your saved camera attempts?</p>
            <div class="actions"><button type="button" (click)="reset()">Clear progress</button>
              <button type="button" (click)="confirmReset.set(false)">Cancel</button></div>
          } @else {
            <button type="button" (click)="confirmReset.set(true)">Reset progress</button>
          }
        } @else {
          <p>Complete a camera check to start tracking your practice.</p>
        }
        <p class="muted">{{ progress.sessionOnly() ? 'Progress is available for this session only.' : 'Progress is saved in this browser.' }}</p>
      </section>
    </div>
  `,
})
export class Academy {
  readonly progress = inject(AcademyProgress);
  private readonly models = inject(AcademyModels);
  readonly groups = LESSON_GROUPS;
  readonly selected = signal<LessonGroup>('Letters');
  readonly confirmReset = signal(false);
  readonly visible = computed(() => LESSONS.filter(lesson => lesson.group === this.selected()));
  readonly completed = computed(() => LESSONS.filter(lesson => this.progress.records()[lesson.id]?.matches).length);
  readonly attempts = computed(() => Object.values(this.progress.records()).reduce((sum, row) => sum + row.attempts, 0));
  readonly retryLessons = computed(() => LESSONS.filter(lesson => {
    const record = this.progress.records()[lesson.id];
    return record?.attempts && !record.matches;
  }).slice(0, 6));
  readonly next = computed(() => {
    const registry = this.models.models();
    return LESSONS.find(lesson => !this.progress.records()[lesson.id]?.matches &&
      (!registry.length || this.models.forLesson(lesson)));
  });

  reset() {
    this.progress.reset();
    this.confirmReset.set(false);
  }
}

@Component({
  selector: 'app-academy-lesson-content',
  imports: [RouterLink, ListenButton, AcademyPractice],
  template: `
    <div class="frame page academy-lesson">
      <a routerLink="/academy">← Lesson library</a>
      <p class="eyebrow">{{ lesson().group }}</p>
      <div class="lesson-heading">
        <h1>{{ lesson().title }}</h1><app-listen [text]="lesson().title" [letter]="lesson().group === 'Letters'" />
      </div>
      <div class="workspace lesson-workspace">
        <section class="panel lesson-reference" aria-labelledby="reference-title">
          <h2 id="reference-title">{{ lesson().photo ? 'Reference photo' : 'Sign example' }}</h2>
          @if (lesson().photo; as photo) {
            <figure>
              <img class="lesson-photo" [src]="photo" [alt]="'ASL fingerspelling reference for ' + lesson().title">
              <figcaption><a [href]="alphabetSource" target="_blank" rel="noopener noreferrer">Photo by Cwterp, Wikimedia Commons</a> · Public domain</figcaption>
            </figure>
          } @else if (lesson().video; as video) {
            @if (playing()) {
              @if (localReference(); as local) {
                <img class="lesson-animation" [src]="'academy-media/motion/' + lesson().id + '.webp'"
                  [alt]="'An animated example of the ASL sign for ' + lesson().title">
                <p class="provenance"><a [href]="local.source" target="_blank" rel="noopener noreferrer">{{ local.attribution }}</a> ·
                  <a [href]="local.licenseUrl" target="_blank" rel="noopener noreferrer">{{ local.license }}</a></p>
              } @else {
                <iframe class="lesson-player" sandbox="allow-scripts allow-popups allow-popups-to-escape-sandbox"
                  [src]="playerUrl()" [title]="'ASL video example for ' + lesson().title"></iframe>
              }
              <button type="button" (click)="playing.set(false)">Hide example</button>
            } @else {
              <button type="button" class="primary" (click)="playing.set(true)">
                {{ parts().length ? 'Watch full example' : 'Watch example' }}
              </button>
            }
            <p class="provenance">Additional example from {{ video.credit }} via
              <a [href]="dictionaryUrl()" target="_blank" rel="noopener noreferrer">Sign ASL</a></p>
            @if (parts().length) {
              <h3>Practice the parts</h3>
              <p>These short examples show individual signs used in the phrase.</p>
              <ul class="phrase-parts">
                @for (part of parts(); track part.id) {
                  <li>
                    <button type="button" [attr.aria-expanded]="shownPart() === part.id" (click)="togglePart(part.id)">{{ part.title }}</button>
                    @if (shownPart() === part.id && part.reference; as media) {
                      <img class="lesson-animation" [src]="'academy-media/motion/' + part.id + '.webp'"
                        [alt]="'ASL practice example for ' + part.title">
                      <p class="provenance"><a [href]="media.source" target="_blank" rel="noopener noreferrer">{{ media.attribution }}</a> ·
                        <a [href]="media.licenseUrl" target="_blank" rel="noopener noreferrer">{{ media.license }}</a></p>
                    }
                  </li>
                }
              </ul>
            }
          }
          <h3>How to sign it</h3>
          <p>{{ lesson().cue }}</p>
        </section>

        @if (model(); as activeModel) {
          <app-academy-practice [lesson]="lesson()" [model]="activeModel" />
        } @else {
          <section class="panel lesson-practice">
            <h2>Check yourself</h2>
            @if (lesson().label === 'J' || lesson().label === 'Z') {
              <p>This motion letter is available to study. Camera checks for it are unavailable.</p>
            } @else if (models.state() === 'loading') {
              <p role="status">Checking for the local practice model…</p>
            } @else {
              <p role="status"><strong>Model unavailable.</strong> You can still study the reference and listen to the label.</p>
              <button type="button" (click)="models.refresh()">Retry connection</button>
            }
          </section>
        }
      </div>
      @if (progress.records()[lesson().id]; as record) {
        <p class="muted">{{ record.matches }} {{ record.matches === 1 ? 'match' : 'matches' }} in
          {{ record.attempts }} camera {{ record.attempts === 1 ? 'check' : 'checks' }}.</p>
      }
      <nav class="lesson-navigation" aria-label="Lesson navigation">
        @if (previous(); as item) { <a class="button" [routerLink]="['/academy', item.id]">← {{ item.title }}</a> }
        @if (next(); as item) { <a class="button primary lesson-next" [routerLink]="['/academy', item.id]">Next · {{ item.title }} →</a> }
      </nav>
    </div>
  `,
})
export class AcademyLessonContent {
  readonly lesson = input.required<Lesson>();
  readonly models = inject(AcademyModels);
  readonly progress = inject(AcademyProgress);
  private readonly sanitizer = inject(DomSanitizer);
  readonly alphabetSource = ALPHABET_SOURCE;
  readonly playing = signal(false);
  readonly shownPart = signal<string | null>(null);
  readonly model = computed(() => this.models.forLesson(this.lesson()));
  readonly localReference = computed(() => LOCAL_REFERENCES[this.lesson().id]);
  readonly parts = computed(() => (PHRASE_PARTS[this.lesson().id] ?? []).map(part => ({
    ...part, reference: LOCAL_REFERENCES[part.id],
  })).filter(part => part.reference));
  readonly next = computed(() => LESSONS[LESSONS.indexOf(this.lesson()) + 1]);
  readonly previous = computed(() => LESSONS[LESSONS.indexOf(this.lesson()) - 1]);
  readonly dictionaryUrl = computed(() => {
    const video = this.lesson().video;
    return video ? `https://www.signasl.org/sign/${video.word}#${video.ref}` : '';
  });
  readonly playerUrl = computed(() => {
    const video = this.lesson().video;
    if (!video) return undefined;
    const url = new URL('academy-media/reference-player.html', document.baseURI);
    url.search = new URLSearchParams({ word: video.word, ref: video.ref }).toString();
    return this.sanitizer.bypassSecurityTrustResourceUrl(url.href);
  });

  togglePart(id: string) {
    this.shownPart.update(shown => shown === id ? null : id);
  }
}

@Component({
  imports: [RouterLink, AcademyLessonContent],
  template: `
    @for (lesson of lessons(); track lesson.id) {
      <app-academy-lesson-content [lesson]="lesson" />
    } @empty {
      <div class="frame page"><h1>Lesson unavailable</h1><a routerLink="/academy">Return to Academy</a></div>
    }
  `,
})
export class AcademyLesson {
  private readonly parameters = toSignal(inject(ActivatedRoute).paramMap, { requireSync: true });
  readonly lessons = computed(() => LESSONS.filter(lesson => lesson.id === this.parameters().get('lesson')));
}
