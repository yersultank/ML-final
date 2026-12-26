"""Recognize an isolated signing event using independently gated model outputs."""

import json
from pathlib import Path

from realtime_dynamic import predict_auto

if __package__:
    from .academy import STATIC_SCHEMA, score_letter, score_motion_letter
else:
    from academy import STATIC_SCHEMA, score_letter, score_motion_letter


GATE_FILE = Path(__file__).with_name('translator_gates.json')
SCOPES = ('all', 'words', 'new-words', 'letters')


def read_gates():
    try:
        report = json.loads(GATE_FILE.read_text(encoding='utf-8'))
        return report['models'] if report['version'] == 1 else {}
    except (OSError, ValueError, KeyError):
        return {}


def scope_models(registry, scope):
    shared = 'full-vocabulary' if 'full-vocabulary' in registry else 'core'
    keys = {'all': (shared, 'new-words', 'letters', 'motion-letters'), 'words': (shared,),
            'new-words': ('new-words',), 'letters': ('motion-letters', 'letters')}[scope]
    return [registry[key] for key in keys if key in registry]


def translator_capabilities(registry, gates):
    return {'scopes': {scope: {
        'labels': sorted({label for model in scope_models(registry, scope) for label in model.labels}),
        'letters': any(model.key == 'letters' for model in scope_models(registry, scope)),
        'dynamic': any(model.key != 'letters' for model in scope_models(registry, scope)),
        'auto': any(gates.get(model.version, {}).get('mixed' if scope == 'all' else 'focused')
                    for model in scope_models(registry, scope) if scope != 'all' or model.key != 'letters'),
    } for scope in SCOPES}}


def check_event(registry, gates, payload, decode_clip):
    if not isinstance(payload, dict) or payload.get('scope') not in SCOPES:
        raise ValueError('Unknown translation scope.')
    scope = payload['scope']
    models = scope_models(registry, scope)
    if not models:
        return {'status': 'model_unavailable', 'label': None, 'choices': []}
    dynamic = payload.get('dynamic')
    letters = payload.get('letters')
    if dynamic is not None:
        frames, width, height = decode_clip(dynamic)
    if letters is not None and (not isinstance(letters, dict) or letters.get('schema') != STATIC_SCHEMA):
        raise ValueError('Unexpected static landmark schema.')
    if dynamic is None and letters is None:
        raise ValueError('Expected landmarks for this event.')

    accepted = []
    choices = []
    letter_match = None
    motion_match = None
    for model in models:
        gate = gates.get(model.version, {}).get('mixed' if scope == 'all' else 'focused')
        if model.key == 'motion-letters':
            if dynamic is not None:
                motion_match = score_motion_letter(model, frames, width, height)
        elif model.landmark_schema == STATIC_SCHEMA:
            if letters is None:
                continue
            limits = {key: gate[key] for key in ('confidence', 'margin')} if gate else {}
            status, label = score_letter(model, letters, **limits)
            if status == 'recognized' and label in model.labels:
                letter_match = label
                if gate and scope == 'letters':
                    accepted.append(label)
        elif dynamic is not None:
            label, candidates, _ = predict_auto(frames, model.model, width, height, threshold=.50, margin=.05)
            if label not in model.labels:
                continue
            choices.append(label)
            runner_up = candidates[1][1] if len(candidates) > 1 else 0.0
            if gate and candidates[0][1] >= gate['confidence'] and candidates[0][1] - runner_up >= gate['margin']:
                accepted.append(label)

    if len(accepted) == 1 and not motion_match and not (scope == 'all' and letter_match):
        return {'status': 'recognized', 'label': accepted[0], 'choices': [accepted[0]]}
    # Prefer candidates that passed their own gates. A stable letter ranks before weak word guesses.
    unique = list(dict.fromkeys(label for label in [motion_match, *accepted, letter_match, *choices] if label))
    if unique:
        return {'status': 'review', 'label': None, 'choices': unique}
    return {'status': 'retry', 'label': None, 'choices': []}
