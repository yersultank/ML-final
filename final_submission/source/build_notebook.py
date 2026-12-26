"""Build and execute the defense notebook with the installed Python kernel."""

from pathlib import Path
import nbformat
from nbclient import NotebookClient

OUT = Path(__file__).resolve().parents[1]
nb = nbformat.v4.new_notebook(metadata={
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'},
})
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
nb.cells = [
    md('# SignBridge AI · Defense notebook\n'
       'Kuralbay Yersultan · Murataly Margulan · Mubarak Nurlybay\n\n'
       '[Source repository](https://github.com/yersultank/ML-final)\n\n'
       'This notebook audits saved evaluation artifacts and recomputes headline results. '
       'Keep it inside the repository. It does not train models or require private participant data.'),
    code(r'''from pathlib import Path
import json
from statistics import mean
from urllib.request import urlopen
from urllib.error import URLError
from IPython.display import Markdown, display

cwd = Path.cwd()
root = next((path for path in (cwd, *cwd.parents)
             if (path / 'frontend/research-data/dynamic-experiments.json').is_file()), None)
if root is None:
    raise FileNotFoundError('Run this notebook from inside your SignBridge repository.')

def load(relative_path):
    return json.loads((root / relative_path).read_text(encoding='utf-8'))

def table(headings, rows):
    fmt = lambda row: '| ' + ' | '.join(str(value) for value in row) + ' |'
    display(Markdown('\n'.join([fmt(headings), fmt(['---'] * len(headings)), *map(fmt, rows)])))

manifest = load('frontend/research-data/dynamic-experiments.json')
assert manifest['version'] == 2
print('Loaded the saved aggregate manifest.')
'''),
    md('## Image and clip tests\nThe unit of the split changes what the test measures. Both clip holdouts below reuse signers across splits.'),
    code('''models = load('project/models/static/metadata.json')
static = models['test_metrics']
image_n = models['test_size']
rows = [('Static MLP', 'Image-level holdout', f'{round(static["accuracy"]*image_n)} / {image_n}',
         f'{static["accuracy"]:.2%}', f'{static["f1_macro"]:.2%}')]
for key in ('shared', 'full'):
    report = manifest['experiments'][key]
    result = report['evaluations'][0]
    matrix_total = sum(map(sum, result['matrix']))
    correct = sum(matrix_row[i] for i, matrix_row in enumerate(result['matrix']))
    assert correct == result['correct'] and matrix_total == result['samples']
    assert abs(correct / matrix_total - result['accuracy']) < 1e-12
    rows.append((f'{report["winner"]}, {key}', 'Clip holdout, familiar signers',
                 f'{correct} / {matrix_total}', f'{result["accuracy"]:.2%}', f'{result["f1_macro"]:.2%}'))
table(['Model','Protocol','Correct','Accuracy','Macro F1'], rows)
'''),
    md('## Leave-one-signer-out development\nThe mean macro F1 gives each held-out signer equal weight. The demo checkpoint is a separate refit.'),
    code('''development = manifest['experiments']['lopo-new8']
folds = development['evaluations']
fold_rows = []
for model in development['ranking']:
    f1 = [next(item['f1_macro'] for item in fold['foldScores'] if item['model'] == model['model'])
          for fold in folds]
    assert abs(mean(f1) - model['f1_macro']) < 1e-12
    fold_rows.append([model['model'], *[f'{value:.2%}' for value in f1], f'{mean(f1):.2%}'])
table(['Model', *[f'Fold {i} ({f["samples"]} clips)' for i,f in enumerate(folds,1)], 'Equal-weight mean'],fold_rows)
'''),
    md('## External timed webcam pilot\nOne signer outside training, eight prompted words and two negative categories.'),
    code('''pilot = manifest['webcam']['external-new8']
known = pilot['known']
correct, accepted, attempts = known['outcomes']['correct'], known['accepted'], known['attempts']
assert sum(known['outcomes'].values()) == attempts
assert sum(pilot[key]['attempts'] for key in ('known','motion','idle')) == pilot['completed']
table(['Outcome','Count','Rate'], [
    ('Known signs correct', f'{correct}/{attempts}', f'{correct/attempts:.2%}'),
    ('Known-sign coverage', f'{accepted}/{attempts}', f'{accepted/attempts:.2%}'),
    ('Correct among accepted', f'{correct}/{accepted}', f'{correct/accepted:.2%}'),
    *[(f'{key} false acceptance', f'{pilot[key]["accepted"]}/{pilot[key]["attempts"]}',
       f'{pilot[key]["accepted"]/pilot[key]["attempts"]:.2%}') for key in ('motion','idle')],
])
print('Total windows:', pilot['completed'])
'''),
    md('## Local demo check\nOptional read-only request to the running local service. The audit above works with the server off.'),
    code('''try:
    with urlopen('http://127.0.0.1:4200/api/v1/translator/capabilities', timeout=2) as response:
        scopes = json.load(response)['scopes']
    table(['Runtime context','Loaded labels'], [(name, len(options['labels'])) for name,options in scopes.items()])
except (URLError, TimeoutError):
    print('Local service unavailable. Saved evaluation results were audited above.')
'''),
]

if __name__ == '__main__':
    NotebookClient(nb, timeout=45, kernel_name='python3', resources={'metadata':{'path': str(OUT)}}).execute()
    nbformat.write(nb, OUT / 'SignBridge_Demo.ipynb')
