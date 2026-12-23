import { Component, signal } from '@angular/core';
import { RouterLink } from '@angular/router';

@Component({
  imports: [RouterLink],
  template: `
    <section class="hero">
      <div class="frame">
        <p class="eyebrow">American Sign Language · Machine learning research</p>
        <h1>Making space<br>for sign.</h1>
        <p class="intro">SignBridge AI brings ASL practice and sign recognition research into one browser-based demonstration.</p>
        <div class="actions">
          <a class="button primary" routerLink="/academy">Start learning</a>
          <a class="button" routerLink="/translator">Try the translator</a>
        </div>
      </div>
    </section>
    <section class="frame section split">
      <p class="eyebrow">Social impact</p>
      <div><h2>More ways to practice ASL</h2>
      <p>Learners need clear references and opportunities to repeat signs. The Academy design pairs examples with practice, while the research investigates when webcam recognition can provide reliable feedback.</p></div>
    </section>
    <section class="surface">
      <div class="frame section two-col">
        <div><h2>Translator</h2><p>Preview your camera and edit a transcript while browser recognition is being integrated.</p><a routerLink="/translator">Open translator →</a></div>
        <div><h2>Academy</h2><p>Explore the planned guided and free-practice paths for letters, numbers, words and phrases.</p><a routerLink="/academy">Explore Academy →</a></div>
      </div>
    </section>
    <section class="frame section split">
      <p class="eyebrow">Research</p>
      <div><h2>How the models were evaluated</h2><p>Review the saved image and clip experiments, their test splits, and the limits of each baseline.</p><a routerLink="/research">View model performance →</a></div>
    </section>
    <section class="surface">
      <div class="frame section split">
        <p class="eyebrow">Business concept</p>
        <div><h2>Free to explore</h2><p>The university demo is free. The business concept considers additional learning tools and support for organizations.</p><a routerLink="/pricing">See the concept →</a></div>
      </div>
    </section>
  `,
})
export class Home {}

@Component({
  template: `
    <div class="frame page">
      <p class="eyebrow">ASL practice</p>
      <h1>Academy</h1>
      <p class="intro">Lessons open once an approved ASL reference and a compatible browser model are available.</p>
      <div class="actions" role="group" aria-label="Practice mode">
        <button [attr.aria-pressed]="guided()" (click)="guided.set(true)">Guided learning</button>
        <button [attr.aria-pressed]="!guided()" (click)="guided.set(false)">Free practice</button>
      </div>
      <p>{{ guided() ? 'Suggested order for future lessons.' : 'Choose any module once its lessons become available.' }}</p>
      <ul class="module-list">
        @for (module of modules; track module.name) {
          <li><div><h2>{{ module.name }}</h2><p>{{ module.note }}</p></div><span class="status">Unavailable</span></li>
        }
      </ul>
      <section><h2>Practice progress</h2><p>Progress will appear after your first verified lesson attempt.</p></section>
    </div>
  `,
})
export class Academy {
  readonly guided = signal(true);
  readonly modules = [
    { name: 'Letters', note: 'Approved references and browser model integration pending.' },
    { name: 'Numbers', note: 'Digit collection and evaluation planned.' },
    { name: 'Words', note: 'Approved clips and browser model integration pending.' },
    { name: 'Phrases', note: 'Vocabulary and evaluation planned.' },
  ];
}

@Component({
  imports: [RouterLink],
  template: `
    <div class="frame page">
      <p class="eyebrow">Hypothetical business concept</p><h1>Pricing</h1>
      <p class="intro">All implemented demonstration features are free.</p>
      <div class="two-col section">
        <section><h2>Free demo</h2><p>Explore the research results and try the Translator workspace.</p><a routerLink="/translator">Open translator →</a></section>
        <section><h2>Premium concept</h2><p>Advanced lessons, feedback and practice history are possible future offerings.</p></section>
      </div>
      <section><h2>Organizations</h2><p>Classroom practice materials and program support are concepts for future evaluation.</p></section>
    </div>
  `,
})
export class Pricing {}

@Component({
  imports: [RouterLink],
  template: `
    <div class="frame page">
      <p class="eyebrow">University Machine Learning project</p><h1>About SignBridge AI</h1>
      <p class="intro">We study how webcam landmark features can support recognition of isolated ASL signs and how those results can inform learning tools.</p>
      <section class="section"><h2>What the research covers</h2><p>The static baseline uses held-out images. The dynamic baseline uses clips from one signer. Evaluation with independent signers remains planned.</p><a routerLink="/research">Read the results →</a></section>
      <section><h2>Scope of the demonstration</h2><p>Use SignBridge for research and educational exploration. For interpretation or high-stakes communication, use a qualified interpreter.</p></section>
    </div>
  `,
})
export class About {}

@Component({
  imports: [RouterLink],
  template: `<div class="frame page"><h1>Page unavailable</h1><a routerLink="/">Return home</a></div>`,
})
export class MissingPage {}
