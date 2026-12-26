import { afterNextRender, Component, computed, ElementRef, inject, Injector, signal, viewChild } from '@angular/core';
import { RouterLink } from '@angular/router';
import { ALPHABET_SOURCE, Lesson, LessonGroup, LESSON_GROUPS, LESSONS } from './academy-lessons';
import { LOCAL_REFERENCES } from './academy-local-references';
import { AcademyPractice } from './academy-practice';
import { AcademyModels, PracticeResult } from './academy-state';
import { ListenButton } from './listen-button';

type QuizSection = LessonGroup | 'Mixed';
type Question = { kind: 'identify' | 'find' | 'camera'; lesson: Lesson; choices: Lesson[] };
type Outcome = 'correct' | 'different' | 'skipped';

function shuffled<T>(items: readonly T[]): T[] {
  const result = [...items];
  for (let i = result.length - 1; i > 0; i--) {
    const pick = Math.floor(Math.random() * (i + 1));
    [result[i], result[pick]] = [result[pick], result[i]];
  }
  return result;
}

function hasVisual(lesson: Lesson) {
  return !!(lesson.photo || LOCAL_REFERENCES[lesson.id]);
}

function makeRound(section: QuizSection, models: AcademyModels): Question[] {
  const pool = shuffled(LESSONS.filter(lesson => section === 'Mixed' || lesson.group === section));
  const camera = pool.filter(lesson => models.forLesson(lesson))
    .sort((a, b) => Number(hasVisual(a)) - Number(hasVisual(b))).slice(0, 2);
  const visuals = pool.filter(hasVisual);
  const questions: Question[] = visuals.filter(lesson => !camera.includes(lesson))
    .slice(0, 6 - camera.length).map((lesson, index) => {
      const distractors = shuffled(visuals.filter(candidate => candidate.group === lesson.group &&
        candidate.id !== lesson.id)).slice(0, 3);
      return { kind: index % 2 === 0 ? 'identify' : 'find', lesson, choices: shuffled([lesson, ...distractors]) };
    });
  camera.forEach((lesson, index) => questions.splice(index * 3 + 2, 0, { kind: 'camera', lesson, choices: [] }));
  return questions;
}

@Component({
  imports: [RouterLink, AcademyPractice, ListenButton],
  template: `
    <div class="frame page academy-quiz">
      <a routerLink="/academy">Back to Academy</a>
      <h1>Practice quiz</h1>

      @if (!questions().length) {
        <section aria-labelledby="quiz-start-title">
          <h2 id="quiz-start-title" #quizHeading tabindex="-1">Choose what to practice</h2>
          <p>Identify signs, match pictures to their meanings, and show signs on camera.</p>
          <div class="actions" role="group" aria-label="Quiz vocabulary">
            @for (group of sections; track group) {
              <button type="button" [attr.aria-pressed]="section() === group" (click)="section.set(group)">{{ group }}</button>
            }
          </div>
          @if (models.state() === 'loading') {
            <p role="status">Checking which camera exercises are available…</p>
          } @else if (!models.models().length) {
            <p role="status">Camera model unavailable. You can start a round with visual questions.</p>
          }
          <button type="button" class="primary quiz-start" (click)="start()" [disabled]="models.state() === 'loading'">Start round</button>
        </section>
      } @else if (current(); as active) {
        @for (question of [active]; track question) {
          <section class="panel quiz-question" aria-labelledby="quiz-question-title">
            <p class="quiz-count">{{ results().length + 1 }} of {{ questions().length }} · {{ question.lesson.group }}</p>
            <h2 id="quiz-question-title" #quizHeading tabindex="-1">{{ prompts[question.kind] }}</h2>

            @if (question.kind !== 'identify') {
              <div class="quiz-target">
                <strong>{{ question.lesson.title }}</strong>
                <app-listen [text]="question.lesson.title" [letter]="question.lesson.group === 'Letters'" />
              </div>
            }

            @if (question.kind !== 'camera' && question.lesson.group !== 'Letters') {
              <button type="button" class="quiz-motion" (click)="motion.set(!motion())">
                {{ motion() ? 'Hide animations' : 'Show animations' }}
              </button>
            }

            @switch (question.kind) {
              @case ('identify') {
                @if (motion() || question.lesson.photo) {
                  <img class="quiz-example" [src]="visual(question.lesson)" alt="ASL sign to identify">
                }
                <ul class="quiz-text-choices" aria-label="Meaning options">
                  @for (choice of question.choices; track choice.id) {
                    <li>
                      <button type="button" (click)="answer(question, choice)"
                        [disabled]="!!selected() || (!motion() && !question.lesson.photo)"
                        [attr.data-feedback]="choiceFeedback(choice, question.lesson)">{{ choice.title }}</button>
                      <app-listen [text]="choice.title" [letter]="choice.group === 'Letters'" />
                    </li>
                  }
                </ul>
              }
              @case ('find') {
                @if (motion() || question.lesson.photo) {
                  <ul class="quiz-visual-choices" aria-label="Sign options">
                    @for (choice of question.choices; track choice.id; let index = $index) {
                      <li>
                        <button type="button" (click)="answer(question, choice)" [disabled]="!!selected()"
                          [attr.data-feedback]="choiceFeedback(choice, question.lesson)">
                          <img [src]="visual(choice)" alt="">
                          <span>Option {{ index + 1 }}
                            @if (selected()) {
                              @if (choice === question.lesson) { <strong>· Correct sign</strong> }
                              @else if (choice === selected()) { <strong>· Your choice</strong> }
                            }
                          </span>
                        </button>
                      </li>
                    }
                  </ul>
                }
              }
              @case ('camera') {
                @if (outcome() !== 'correct') {
                  @if (models.forLesson(question.lesson); as model) {
                    <app-academy-practice [lesson]="question.lesson" [model]="model" (checked)="cameraChecked($event)" />
                  } @else {
                    <p role="status">Camera model unavailable. You can skip this question.</p>
                  }
                }
              }
            }

            @if (outcome() && (question.kind !== 'camera' || outcome() === 'correct')) {
              <div class="notice quiz-feedback" [class.matched]="outcome() === 'correct'" #quizFeedback tabindex="-1" role="status">
                <strong>{{ question.kind === 'camera' ? 'Correct match' : outcome() === 'correct' ? 'Correct' : 'Try this sign again' }}</strong>
                <p>{{ question.kind === 'camera' ? 'The model recognized ' : 'Answer: ' }}{{ question.lesson.title }}.</p>
                @if (question.kind !== 'camera') { <p>{{ question.lesson.cue }}</p> }
              </div>
            }

            @if (outcome()) {
              <a [routerLink]="['/academy', question.lesson.id]">Review lesson</a>
              @if (question.kind !== 'camera') {
                <p class="muted quiz-credits">
                  @if (question.lesson.photo) {
                    Photos by <a [href]="alphabetSource" target="_blank" rel="noopener">Cwterp · Wikimedia Commons</a> (public domain).
                  } @else {
                    @for (lesson of (question.kind === 'find' ? question.choices : [question.lesson]); track lesson.id) {
                      @if (references[lesson.id]; as ref) {
                        <span><a [href]="ref.source" target="_blank" rel="noopener">{{ lesson.title }} · {{ ref.attribution }}</a>
                          (<a [href]="ref.licenseUrl" target="_blank" rel="noopener">{{ ref.license }}</a>, converted to WebP).</span>
                      }
                    }
                  }
                </p>
              }
            }
            <div class="actions quiz-navigation">
              @if (outcome(); as mark) {
                <button type="button" class="primary" (click)="advance(mark)">
                  {{ results().length + 1 === questions().length ? 'See results' : 'Next question' }}
                </button>
              } @else {
                <button type="button" (click)="advance('skipped')">Skip question</button>
              }
            </div>
          </section>
        }
      } @else {
        <section class="panel quiz-results" aria-labelledby="quiz-results-title">
          <h2 id="quiz-results-title" #quizHeading tabindex="-1">Round complete</h2>
          <p>{{ correct() }} of {{ questions().length }} correct</p>
          <p>{{ missed().length }} to review · {{ skipped() }} skipped</p>
          @if (missed().length) {
            <ul class="quiz-review">
              @for (entry of missed(); track entry.lesson.id) {
                <li>
                  <a [routerLink]="['/academy', entry.lesson.id]">{{ entry.lesson.title }}</a>
                  <app-listen [text]="entry.lesson.title" [letter]="entry.lesson.group === 'Letters'" />
                </li>
              }
            </ul>
          }
          <div class="actions">
            <button type="button" class="primary" (click)="start()">New round</button>
            <button type="button" (click)="chooseSection()">Change vocabulary</button>
          </div>
        </section>
      }
    </div>
  `,
})
export class AcademyQuiz {
  readonly models = inject(AcademyModels);
  private readonly injector = inject(Injector);
  private readonly heading = viewChild<ElementRef<HTMLElement>>('quizHeading');
  private readonly feedback = viewChild<ElementRef<HTMLElement>>('quizFeedback');
  readonly sections: QuizSection[] = ['Words', 'Letters', 'Phrases', 'Mixed'];
  readonly prompts = { identify: 'What does this sign mean?', find: 'Which sign matches?', camera: 'Show this sign' };
  readonly references = LOCAL_REFERENCES;
  readonly alphabetSource = ALPHABET_SOURCE;
  readonly section = signal<QuizSection>('Words');
  readonly questions = signal<Question[]>([]);
  readonly results = signal<{ lesson: Lesson; outcome: Outcome }[]>([]);
  readonly current = computed(() => this.questions()[this.results().length]);
  readonly selected = signal<Lesson | null>(null);
  readonly outcome = signal<Outcome | null>(null);
  readonly motion = signal(true);
  readonly correct = computed(() => this.results().filter(entry => entry.outcome === 'correct').length);
  readonly skipped = computed(() => this.results().filter(entry => entry.outcome === 'skipped').length);
  readonly missed = computed(() => this.results().filter(entry => entry.outcome === 'different'));

  start() {
    this.questions.set(makeRound(this.section(), this.models));
    this.results.set([]);
    this.newQuestion();
  }

  chooseSection() {
    this.questions.set([]);
    this.results.set([]);
    this.newQuestion();
  }

  visual(lesson: Lesson) {
    return lesson.photo ?? `academy-media/motion/${lesson.id}.webp`;
  }

  answer(question: Question, choice: Lesson) {
    if (this.current() !== question || this.selected()) return;
    this.selected.set(choice);
    this.outcome.set(choice === question.lesson ? 'correct' : 'different');
    this.focusFeedback();
  }

  choiceFeedback(choice: Lesson, target: Lesson) {
    if (!this.selected()) return null;
    return choice === target ? 'correct' : choice === this.selected() ? 'different' : null;
  }

  cameraChecked(result: PracticeResult) {
    this.outcome.set(result.status === 'match' ? 'correct' : result.status === 'different' ? 'different' : null);
    if (result.status === 'match') this.focusFeedback();
  }

  advance(outcome: Outcome) {
    const question = this.current();
    if (!question) return;
    this.results.update(results => [...results, { lesson: question.lesson, outcome }]);
    this.newQuestion();
  }

  private newQuestion() {
    this.selected.set(null);
    this.outcome.set(null);
    this.motion.set(!window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    afterNextRender(() => this.heading()?.nativeElement.focus(), { injector: this.injector });
  }

  private focusFeedback() {
    afterNextRender(() => this.feedback()?.nativeElement.focus(), { injector: this.injector });
  }
}
