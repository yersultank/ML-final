"""Fit a J/Z pilot from one recording archive and the locked clip splits."""
import argparse
import csv
import io
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from dynamic_features import XY_SCHEMA, augment_base, base_landmarks, extend_features, FIRST_HAND
from prepare_dynamic_dataset import sequence_features
from run_pilot import sha256
from train_dynamic import write_csv
from train_dynamic_experiments import fit_model


CLASSES = ['J', 'UNKNOWN', 'Z']
PROJECT = Path(__file__).resolve().parent
SEED = 42


def train(archive, output):
    examples = {}
    identities = set()
    splits = {key: [] for key in ('train', 'val', 'test')}
    rng = np.random.default_rng(SEED)
    with ZipFile(archive) as source:
        for member in source.infolist():
            if not member.filename.endswith('.npz'):
                continue
            with np.load(io.BytesIO(source.read(member)), allow_pickle=False) as clip:
                meta = json.loads(clip['metadata'].item())
                label = meta['label']
                if label not in ('J', 'Z'):
                    continue
                identities.add((meta['person'], meta['session']))
                key = meta['clip_id']
                if key in examples:
                    raise ValueError('Duplicate motion-letter clip ID')
                base = sequence_features(clip['points'], clip['times'], meta['width'], meta['height'], clip['visibility'])
                if not np.any(base_landmarks(base)[:, FIRST_HAND:, 3]):
                    raise ValueError('Motion letter has no visible hand')
                examples[key] = (label, base)
    for label in ('J', 'Z'):
        keys = rng.permutation(sorted(key for key, item in examples.items() if item[0] == label))
        if len(keys) < 5:
            raise ValueError('Need at least five clips per motion letter')
        for split, selection in zip(('test', 'val', 'train'), (keys[:1], keys[1:2], keys[2:])):
            splits[split].extend((key, *examples[key]) for key in selection)

    prepared = PROJECT / 'prepared/dynamic_team_all_31_v1.npz'
    manifest = PROJECT / 'experiments/team_vocab_clip_v1/splits.csv'
    with np.load(prepared, allow_pickle=False) as data, manifest.open(newline='', encoding='utf-8') as handle:
        ids, base_clips = data['clips'], data['X']
        for row in csv.DictReader(handle):
            index = int(row['index'])
            if row['clip'] != ids[index]:
                raise ValueError('Locked split order does not match prepared data')
            splits[row['split']].append((row['clip'], 'UNKNOWN', base_clips[index]))
    output.mkdir(parents=True)
    write_csv(output / 'splits.csv', [
        {'split': split, 'clip': key, 'label': label}
        for split, items in splits.items() for key, label, _ in items
    ])

    def arrays(items, stationary=False):
        features = [extend_features(base, XY_SCHEMA) for _, _, base in items]
        targets = [CLASSES.index(label) for _, label, _ in items]
        if stationary:
            # Static shape negatives, derived exclusively from training clips.
            positive = [item for item in items if item[1] in ('J', 'Z')]
            for _, label, base in positive:
                for _ in range(24):
                    features.append(extend_features(augment_base(base, rng), XY_SCHEMA))
                    targets.append(CLASSES.index(label))
            for (_, _, base), clip in zip(items, features[:len(items)]):
                hands = base_landmarks(base)[:, FIRST_HAND:, 3].any(axis=1)
                if hands.any():
                    visible = np.flatnonzero(hands)
                    pivot = visible[len(visible) // 2]
                    features.append(np.repeat(clip[pivot:pivot + 1], len(clip), axis=0))
                    targets.append(CLASSES.index('UNKNOWN'))
        return np.stack(features), np.array(targets)

    training_negatives = [item for item in splits['train'] if item[1] == 'UNKNOWN']
    training_positives = [item for item in splits['train'] if item[1] != 'UNKNOWN']
    sampled_negatives = rng.choice(len(training_negatives), size=min(160, len(training_negatives)), replace=False)
    training = training_positives + [training_negatives[index] for index in sampled_negatives]
    train_x, train_y = arrays(training, stationary=True)
    val_x, val_y = arrays(splits['val'])
    val_known = val_y != CLASSES.index('UNKNOWN')
    choices = []
    for name in ('Random Forest', 'SVM'):
        model, _ = fit_model(name, train_x, train_y, CLASSES, SimpleNamespace(features=XY_SCHEMA),
                             'cpu', SEED, output)
        probabilities = model.probabilities(val_x)
        for floor in (.50, .55, .60, .65, .70, .75, .80, .85, .90, .95):
            top = probabilities.argmax(axis=1)
            gap = np.diff(np.sort(probabilities, axis=1)[:, -2:], axis=1)[:, 0]
            accepted = (top != 1) & (probabilities.max(axis=1) >= floor) & (gap >= .10)
            correct = int((accepted & val_known & (top == val_y)).sum())
            wrong = int((accepted & val_known & (top != val_y)).sum())
            false = int((accepted & ~val_known).sum())
            choices.append(((correct, -wrong, -false, -floor), model, floor, correct, wrong, false))
    _, model, floor, correct, wrong, false = max(choices, key=lambda choice: choice[0])
    test_x, test_y = arrays(splits['test'])
    results = model.probabilities(test_x)
    tops = results.argmax(axis=1)
    accepted = (tops != 1) & (results.max(axis=1) >= floor) & (np.diff(np.sort(results, axis=1)[:, -2:], axis=1)[:, 0] >= .10)
    test_known = test_y != 1
    report = dict(model=model.architecture, checkpoint=model.architecture.lower().replace(' ', '_') + '.joblib',
                  schema=XY_SCHEMA, seed=SEED, archive_sha256=sha256(archive), negative_split_sha256=sha256(manifest),
                  training_moving_negatives=len(sampled_negatives), training_augmentation_copies=24,
                  signer_sessions=len(identities), protocol='Isolated within-session clip holdout for two motion letters',
                  validation=dict(known=int(val_known.sum()), correct=correct, wrong=wrong,
                                  other=int((~val_known).sum()), other_accepted=false),
                  test=dict(known=int(test_known.sum()), correct=int((accepted & test_known & (tops == test_y)).sum()),
                            other=int((~test_known).sum()), other_accepted=int((accepted & ~test_known).sum())),
                  gate=dict(confidence=floor, margin=.10))
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    train(args.archive, args.output)
