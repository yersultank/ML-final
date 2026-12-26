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
HISTORIES = {'1D CNN': '1d_cnn_history.csv', 'LSTM': 'lstm_history.csv', 'GRU': 'gru_history.csv'}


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


def history(path, model, selected_epoch):
    points = [{'epoch': int(row['epoch']), 'f1': float(row['val_f1'])} for row in read_csv(path)]
    require([point['epoch'] for point in points] == list(range(1, len(points) + 1)) and
            all(0 <= point['f1'] <= 1 for point in points) and 1 <= selected_epoch <= len(points),
            f'Invalid history in {source(path)}')
    return dict(model=model, points=points, selectedEpoch=selected_epoch, source=source(path))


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
                featureSchema=metadata['feature_schema'], epochs=metadata['epochs'], seed=metadata['seed'],
                participants=len({record['person'] for record in split}),
                clips=len({record['clip'] for record in split}),
                sources=[source(directory / file) for file in ('metadata.json', 'mean_metrics.csv', 'fold_metrics.csv')])


def clip_holdouts():
    directory = RUNS / 'team_vocab_clip_v1'
    config = read_json(directory / 'config.json')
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
        validation_rows = read_csv(validation)
        ranking = rank(validation_rows)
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
                                featureSchema=config['schema'], epochs=config['epochs'], seed=config['seed'],
                                train=counts['train'], validation=counts['val'], test=counts['test'],
                                evaluations=[evaluation], sources=[source(directory / 'config.json'),
                                                                   source(directory / 'summary.json'), source(validation)])
    return experiments


def pilot(task):
    directory = RUNS / f'20261225_{task}_pilot_v1'
    config = read_json(directory / 'config.json')
    selection = read_json(directory / 'selected_test.json')
    validation = directory / 'validation_metrics.csv'
    selected = selection['selected']
    sizes = config['split_sizes']
    rows = read_csv(validation)
    require(len(rows) == len({row['arm'] for row in rows}) and
            set(row['schema'] for row in rows) == set(config['feature_schemas']) and
            all(int(row['validation_samples']) == sizes['val'] and int(row['train_samples']) == sizes['train'] and
                int(row['augmented_samples']) == sizes['train'] * int(row['aug_copies']) for row in rows) and
            selected['arm'] == max(rows, key=lambda row: scores(row)['f1_macro'])['arm'] and
            selection['samples'] == sizes['test'], f'{task} pilot split or selection mismatch')
    tuning = [{'model': row['model'], 'schema': row['schema'], 'copies': int(row['aug_copies']),
               **scores(row)} for row in rows]
    metrics = scores(selection['historical_holdout'])
    matrix_path = directory / selected['arm'] / 'test_confusion.csv'
    _, correct = confusion(matrix_path, config['classes'], sizes['test'], metrics['accuracy'])
    return dict(protocol=config['protocol'], sizes=sizes, rows=tuning, seed=config['seed'],
                selected=dict(model=selected['model'], schema=selected['schema'], copies=selected['aug_copies'],
                              correct=correct, **metrics),
                sources=[source(directory / 'config.json'), source(validation),
                         source(directory / 'selected_test.json'), source(matrix_path)])


def webcam(run, model, checkpoint, signer_scope):
    directory = RUNS / run
    config = read_json(directory / 'config.json')
    summary = read_json(directory / 'summary.json')
    model_config = config['models'][model]
    records = read_csv(directory / 'attempts.csv')
    require(config['mode'] == 'timed' and model_config['path'].replace('\\', '/').endswith(f'/experiments/{checkpoint}') and
            len(records) == summary['completed_windows'] == summary['planned_windows'] == len(config['prompts']),
            f'{run} is not the expected completed timed run')
    groups = {name: [] for name in ('known', 'unknown_motion', 'idle_no_hand')}
    classes = set(model_config['classes']) - {'UNKNOWN'}
    for number, (row, prompt) in enumerate(zip(records, config['prompts']), start=1):
        target = row['target']
        accepted = json.loads(row['accepted_words'])
        require(int(row['attempt']) == number and row['model'] == model and [target, row['instruction']] == prompt and
                int(row['segments']) == 1 and len(accepted) <= 1 and set(accepted) <= classes,
                f'{run} has inconsistent timed attempt {number}')
        if target in ('UNKNOWN', 'IDLE_NO_HAND'):
            group = 'unknown_motion' if target == 'UNKNOWN' else 'idle_no_hand'
            outcome = 'false_accept' if accepted else 'rejected_negative'
        else:
            require(target in classes, f'{run} prompted a label outside its model vocabulary')
            group = 'known'
            outcome = ('rejected_known' if not accepted else
                       'correct' if accepted == [target] else 'wrong_or_extra_word')
        require(row['outcome'] == outcome, f'{run} has inconsistent outcome for attempt {number}')
        groups[group].append((target, row['instruction'], outcome, accepted[0] if accepted else None))
    tallies = {}
    for name, group in groups.items():
        saved = summary['models'][model][name]
        outcomes = Counter(row[2] for row in group)
        accepted = sum(row[3] is not None for row in group)
        require(dict(outcomes) == saved['outcomes'] and len(group) == saved['attempts'] and
                accepted == saved['accepted_word_count'], f'{run} summary does not match the attempts')
        rates = ({'word_coverage': accepted, 'correct_word_rate': outcomes['correct']} if name == 'known'
                 else {'false_accept_rate': outcomes['false_accept']})
        require(all(math.isclose(saved[key], count / len(group)) for key, count in rates.items()),
                f'{run} saved rates do not match the attempts')
        tallies[name] = dict(attempts=len(group), accepted=accepted, outcomes=dict(outcomes))
    labels = {}
    misses = Counter()
    for target, instruction, outcome, decision in groups['known'] + groups['unknown_motion'] + groups['idle_no_hand']:
        if target in classes:
            labels.setdefault(target, Counter())[outcome] += 1
        if outcome in ('wrong_or_extra_word', 'false_accept'):
            misses[(target if target in classes else instruction, decision)] += 1
    return dict(signerScope=signer_scope, duration=config['duration'], confidence=config['confidence'],
                margin=config['margin'], completed=len(records), model=model_config['architecture'],
                labels=[dict(label=label, attempts=sum(counts.values()), correct=counts['correct'],
                             rejected=counts['rejected_known'], wrong=counts['wrong_or_extra_word'])
                        for label, counts in sorted(labels.items())],
                misses=[dict(prompt=prompt, decision=decision, count=count)
                        for (prompt, decision), count in misses.items()],
                known=tallies['known'], motion=tallies['unknown_motion'], idle=tallies['idle_no_hand'],
                checkpoint=f'project/experiments/{checkpoint}',
                sources=[source(directory / name) for name in ('summary.json', 'attempts.csv', 'config.json')])


def main():
    experiments = {
        'lopo-9': lopo('team_lopo_09_v1'),
        'lopo-25': lopo('team_lopo_25_v1'),
        'lopo-new8': lopo('teammates_new8_lopo_20261226_v1'),
        **clip_holdouts(),
    }
    historical_models = PROJECT / 'models' / 'dynamic'
    histories = [history(historical_models / HISTORIES[row['model']], row['model'], int(row['best_epoch']))
                 for row in read_csv(historical_models / 'validation_metrics.csv')]
    webcam_runs = {
        'external-new8': webcam('webcam_external_new8_4721_13004', 'New8',
                                'teammates_new8_lopo_20261226_v1/refit/1d_cnn.pt', 'outside-training'),
        'familiar-words': webcam('webcam_full_words_23646_4456', 'Full',
                                 'team_vocab_clip_v1/full/1d_cnn/1d_cnn.pt', 'seen-in-training'),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    manifest = {'version': 2, 'experiments': experiments, 'webcam': webcam_runs,
                'pilots': {task: pilot(task) for task in ('static', 'dynamic')}, 'histories': histories}
    OUTPUT.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Exported {len(experiments)} reports to {OUTPUT.relative_to(PROJECT.parent)}')


if __name__ == '__main__':
    main()
