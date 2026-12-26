"""Derive optional automatic transcript gates from development folds and validation clips."""

import csv
import json
from pathlib import Path

import numpy as np

from dynamic_features import extend_features
from dynamic_model import load_dynamic_model
from run_pilot import read_static
from static_features import load_static_model


PROJECT = Path(__file__).resolve().parent
EXPERIMENTS = PROJECT / 'experiments'
PREPARED = PROJECT / 'prepared'
OUTPUT = PROJECT.parent / 'backend' / 'translator_gates.json'
FULL = 'team_vocab_clip_v1/full/1d_cnn/1d_cnn'
NEW = 'teammates_new8_lopo_20261226_v1/refit/1d_cnn'


def rows(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def clips(path):
    with np.load(PREPARED / path, allow_pickle=False) as data:
        return data['X'], data['y'], data['clips']


def dynamic_scores(version, features):
    model = load_dynamic_model(EXPERIMENTS / f'{version}.pt', allow_research=True)
    batch = np.stack([extend_features(clip, model.schema) for clip in features])
    return model.probabilities(batch), np.asarray(model.classes)


def select_gate(probabilities, classes, targets, *, minimum_confidence, minimum_margin,
                minimum_known_precision=.90, maximum_other_acceptance=None):
    order = np.argsort(probabilities, axis=1)
    top = order[:, -1]
    scores = probabilities[np.arange(len(top)), top]
    gains = scores - probabilities[np.arange(len(top)), order[:, -2]]
    labels = classes[top]
    known = np.isin(targets, classes) & (targets != 'UNKNOWN')
    correct = labels == targets
    eligible = labels != 'UNKNOWN'
    best = None
    for confidence in (minimum_confidence, .55, .60, .65, .70, .75, .80, .85, .90, .92, .94, .95, .97, .98,
                       .99, .995, .999, .9999, .99995, .99999, .999999, .9999999, 1.):
        for margin in (minimum_margin, .10, .15, .20, .25, .35, .50):
            if confidence < minimum_confidence or margin < minimum_margin:
                continue
            accepted = eligible & (scores >= confidence) & (gains >= margin)
            tp = int((accepted & known & correct).sum())
            fp = int((accepted & ~known).sum())
            wrong = int((accepted & known & ~correct).sum())
            if not tp or tp / (tp + wrong) < minimum_known_precision:
                continue
            if maximum_other_acceptance is not None and fp > int((~known).sum()) * maximum_other_acceptance:
                continue
            rank = (tp, -fp, -wrong, confidence, margin)
            if best is None or rank > best[0]:
                best = rank, {'confidence': confidence, 'margin': margin, 'correct': tp,
                              'wrong': wrong, 'known': int(known.sum()), 'other_accepted': fp,
                              'other': int((~known).sum())}
    return best[1] if best else None


def main():
    full_x, full_y, full_ids = clips('dynamic_team_all_31_v1.npz')
    split = rows(EXPERIMENTS / 'team_vocab_clip_v1/splits.csv')
    val = np.asarray([int(row['index']) for row in split if row['split'] == 'val'])
    if any(full_ids[int(row['index'])] != row['clip'] for row in split):
        raise ValueError('The full vocabulary split does not match the prepared clip order.')
    new_x, new_y, new_ids = clips('dynamic_new8_teammates_20261226_v1.npz')
    fold_rows = rows(EXPERIMENTS / 'teammates_new8_lopo_20261226_v1/splits.csv')
    development = []
    development_labels = []
    for fold in (1, 2):
        ids = {row['clip'] for row in fold_rows if int(row['fold']) == fold and row['split'] == 'held_out'}
        chosen = np.isin(new_ids, list(ids))
        result, new_classes = dynamic_scores(f'teammates_new8_lopo_20261226_v1/fold_{fold:02d}/1d_cnn', new_x[chosen])
        development.append(result)
        development_labels.extend(new_y[chosen])
    if len(development_labels) != len(new_ids) or set(full_ids) & set(new_ids):
        raise ValueError('Expected disjoint vocabularies with complete new-word development folds.')

    all_targets = np.concatenate([full_y[val], new_y])
    full_probs, full_classes = dynamic_scores(FULL, np.concatenate([full_x[val], new_x]))
    mismatched, _ = dynamic_scores(NEW, full_x[val])
    new_probs = np.concatenate([mismatched, *development])
    new_targets = np.concatenate([full_y[val], development_labels])
    models = {}
    for version, probs, classes, labels, own in (
        (FULL, full_probs, full_classes, all_targets, slice(len(val))),
        (NEW, new_probs, new_classes, new_targets, slice(len(val), None)),
    ):
        models[version] = {
            'mixed': select_gate(probs, classes, labels, minimum_confidence=.65, minimum_margin=.10,
                                 maximum_other_acceptance=.18 if version == FULL else .10),
            'focused': select_gate(probs[own], classes, labels[own], minimum_confidence=.50, minimum_margin=.05,
                                   minimum_known_precision=.90 if version == FULL else .88),
        }

    static, labels, (_, validation, _), _ = read_static(PREPARED / 'static_landmarks.csv')
    model, _ = load_static_model(PROJECT / 'models/static/best_static.joblib')
    probabilities = model.predict_proba(static[validation])
    models['static/best_static'] = {
        'focused': select_gate(probabilities, model.classes_, labels[validation],
                               minimum_confidence=.55, minimum_margin=.08, minimum_known_precision=.98),
        'mixed': select_gate(probabilities, model.classes_, labels[validation],
                             minimum_confidence=.75, minimum_margin=.15, minimum_known_precision=.99),
    }
    OUTPUT.write_text(json.dumps({'version': 1, 'models': models}, indent=2) + '\n', encoding='utf-8')
    for version, gates in models.items():
        print(version, gates)


if __name__ == '__main__':
    main()
