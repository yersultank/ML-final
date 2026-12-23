import { Component } from '@angular/core';
import { bootstrapApplication } from '@angular/platform-browser';
import { provideRouter, RouterLink, RouterLinkActive, RouterOutlet, withInMemoryScrolling } from '@angular/router';
import { About, Academy, Home, MissingPage, Pricing } from './pages';
import { Research } from './research';
import { Translator } from './translator';

@Component({
  selector: 'signbridge-app',
  imports: [RouterLink, RouterLinkActive, RouterOutlet],
  template: `
    <a class="skip-link" href="#main-content">Skip to content</a>
    <header class="site-header">
      <div class="frame header-inner">
        <a class="wordmark" routerLink="/">SignBridge <span>AI</span></a>
        <nav aria-label="Main navigation">
          @for (link of links; track link.path) {
            <a [routerLink]="link.path" routerLinkActive="active" ariaCurrentWhenActive="page">{{ link.name }}</a>
          }
        </nav>
      </div>
    </header>
    <main id="main-content" tabindex="-1"><router-outlet /></main>
    <footer class="site-footer">
      <div class="frame footer-inner">
        <span>SignBridge AI · University Machine Learning project</span>
        <a routerLink="/about">About and limitations</a>
      </div>
    </footer>
  `,
})
class App {
  readonly links = [
    { name: 'Translator', path: '/translator' },
    { name: 'Academy', path: '/academy' },
    { name: 'Research', path: '/research' },
    { name: 'Pricing', path: '/pricing' },
    { name: 'About', path: '/about' },
  ];
}

bootstrapApplication(App, {
  providers: [
    provideRouter([
      { path: '', component: Home, title: 'SignBridge AI' },
      { path: 'translator', component: Translator, title: 'Translator | SignBridge AI' },
      { path: 'academy', component: Academy, title: 'Academy | SignBridge AI' },
      { path: 'research', component: Research, title: 'Model Performance | SignBridge AI' },
      { path: 'pricing', component: Pricing, title: 'Pricing | SignBridge AI' },
      { path: 'about', component: About, title: 'About | SignBridge AI' },
      { path: '**', component: MissingPage, title: 'Page unavailable | SignBridge AI' },
    ], withInMemoryScrolling({ scrollPositionRestoration: 'top' })),
  ],
}).catch(console.error);
