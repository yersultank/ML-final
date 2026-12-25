"""Export aggregate evaluation results for the Angular Research page."""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean


PROJECT = Path(__file__).resolve().parent
RUNS = PROJECT / 'experiments'
OUTPUT = PROJECT.parent / 'frontend' / 'research-data' / 'dynamic-experiments.json'
METRICS = ('accuracy', 'precision_macro', 'recall_macro', 'f1_macro')


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scores(row):
    values = {key: float(row[key]) for key in METRICS}
    require(all(0 <= value <= 1 for value in values.values()), 'Invalid saved metrics')
    return values


def source(path):
    return path.relative_to(PROJECT.parent).as_posix()


def confusion(path, labels, sample_count, accuracy):
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.reader(handle)
        columns = next(reader)[1:]
        rows = list(reader)
    require(columns == labels and [row[0] for row in rows] == labels,
            f'Class order does not match {source(path)}')
    counts = [[int(value) for value in row[1:]] for row in rows]
    require(all(len(row) == len(labels) and min(row) >= 0 for row in counts),
            f'Invalid confusion matrix in {source(path)}')
    correct = sum(row[index] for index, row in enumerate(counts))
    require(sum(map(sum, counts)) == sample_count and math.isclose(correct / sample_count, accuracy),
            f'Counts do not match the saved scores in {source(path)}')
    return counts, correct


def rank(rows):
    return sorted(({'model': row['model'], **scores(row)} for row in rows),
                  key=lambda row: row['f1_macro'], reverse=True)


def lopo(run):
    directory = RUNS / run
    metadata = read_json(directory / 'metadata.json')
    labels = metadata['classes']
    ranking = rank(read_csv(directory / 'mean_metrics.csv'))
    folds = read_csv(directory / 'fold_metrics.csv')
    split = read_csv(directory / 'splits.csv')
    winner = ranking[0]['model']
    require(winner == read_json(directory / 'refit' / 'refit.json')['model'], f'{run} winner mismatch')
    evaluations = []
    for fold, row in enumerate((row for row in folds if row['model'] == winner), start=1):
        require(int(row['fold']) == fold, f'{run} fold ordering mismatch')
        records = [record for record in split if int(record['fold']) == fold]
        train_size, held_size = int(row['n_train']), int(row['n_held_out'])
        training = [record for record in records if record['split'] == 'train']
        holdout = [record for record in records if record['split'] == 'held_out']
        require(len(training) == train_size and len(holdout) == held_size and
                len({record['clip'] for record in records}) == train_size + held_size and
                {record['person'] for record in holdout} == {row['held_out_person']} and
                all(record['person'] != row['held_out_person'] for record in training),
                f'{run} has inconsistent fold splits')
        expected = scores(row)
        path = directory / f'fold_{fold:02}' / f"{winner.lower().replace(' ', '_')}_confusion.csv"
        matrix, correct = confusion(path, labels, held_size, expected['accuracy'])
        fold_scores = [{'model': item['model'], **scores(item)} for item in folds if int(item['fold']) == fold]
        evaluations.append(dict(title=f'Fold {fold}', train=train_size, samples=held_size, correct=correct,
                                matrix=matrix, foldScores=fold_scores, source=source(path), **expected))
    for row in ranking:
        model_folds = [scores(item) for item in folds if item['model'] == row['model']]
        require(len(model_folds) == len(evaluations) and all(
            math.isclose(mean(item[key] for item in model_folds), row[key]) for key in METRICS),
            f'{run} fold means do not match')
    return dict(protocol='lopo', classes=labels, ranking=ranking, winner=winner, evaluations=evaluations,
                participants=len({record['person'] for record in split}),
                clips=len({record['clip'] for record in split}),
                sources=[source(directory / file) for file in ('metadata.json', 'mean_metrics.csv', 'fold_metrics.csv')])


def clip_holdouts():
    directory = RUNS / 'team_vocab_clip_v1'
    summary = read_json(directory / 'summary.json')
    split = read_csv(directory / 'splits.csv')
    require(len({row['clip'] for row in split}) == len(split), 'Clip split contains duplicate clips')
    experiments = {}
    for arm, result in summary.items():
        labels, winner = result['classes'], result['winner']
        records = [row for row in split if row['label'] in labels]
        counts = Counter(row['split'] for row in records)
        split_people = [{row['person'] for row in records if row['split'] == key} for key in ('train', 'val', 'test')]
        require(all(group == split_people[0] for group in split_people) and
                [counts['train'], counts['val'], counts['test']] == [result['train'], result['validation'], result['test']],
                f'{arm} has inconsistent clip splits')
        arm_dir = directory / arm
        validation = arm_dir / 'validation_metrics.csv'
        ranking = rank(read_csv(validation))
        require(ranking[0]['model'] == winner, f'{arm} winner mismatch')
        model_dir = arm_dir / winner.lower().replace(' ', '_')
        path = model_dir / 'test_confusion.csv'
        accuracy = scores(result)
        require(accuracy == scores(read_csv(model_dir / 'test_metrics.csv')[0]), f'{arm} test scores mismatch')
        matrix, correct = confusion(path, labels, counts['test'], accuracy['accuracy'])
        evaluation = dict(title='Held-out clip test', samples=counts['test'], correct=correct,
                          matrix=matrix, source=source(path), **accuracy)
        experiments[arm] = dict(protocol='clip_holdout', classes=labels, winner=winner, ranking=ranking,
                                participants=len(split_people[0]), clips=len(records),
                                train=counts['train'], validation=counts['val'], test=counts['test'],
                                evaluations=[evaluation], sources=[source(directory / 'config.json'),
                                                                   source(directory / 'summary.json'), source(validation)])
    return experiments


def main():
    experiments = {
        'lopo-9': lopo('team_lopo_09_v1'),
        'lopo-25': lopo('team_lopo_25_v1'),
        **clip_holdouts(),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = {'version': 1, 'experiments': experiments}
    OUTPUT.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Exported {len(experiments)} reports to {OUTPUT.relative_to(PROJECT.parent)}')


if __name__ == '__main__':
    main()
