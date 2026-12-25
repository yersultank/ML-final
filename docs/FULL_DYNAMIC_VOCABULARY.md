# Расширенный словарь динамических жестов

В эксперимент вошли 30 слов и фраз плюс `UNKNOWN`. `DOG` и `SEE_YOU_LATER` исключены из сбора, подготовки, обучения и проверки. Исходные архивы и старые чекпойнты сохранены.

## Сравнение

Подготовлено 912 пригодных клипов. Оба варианта использовали 30 × 98 признаков, одну карту разбиения, seed 42, до 60 эпох и выбор эпохи по validation macro F1. Разбиение сохраняет баланс по участнику и классу. Участники встречаются во всех частях, а клипы между частями не повторяются. Результат относится к новым клипам знакомых участников.

| Словарь | Train / validation / test | BiGRU, validation macro F1 | 1D CNN, validation macro F1 | Выбранная модель | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| 24 знака + UNKNOWN | 492 / 165 / 165 | **97,34%** | 95,15% | BiGRU | 94,55% (156/165) | 94,15% |
| 30 слов и фраз + UNKNOWN | 546 / 183 / 183 | 91,23% | **93,25%** | 1D CNN | 93,99% (172/183) | 93,20% |

На одних и тех же 165 клипах общего словаря обе выбранные модели верно распознали 156. У них разные архитектуры, поэтому это сравнение двух выбранных конфигураций. Тест использовался после выбора моделей по validation.

| Дополнительные метки | Верно на тесте |
| --- | ---: |
| ALL_DONE, HOW_ARE_YOU, MY_NAME_IS, NICE_TO_MEET_YOU | 3/3 каждый |
| IM_FINE, ME | 2/3 каждый |
| MORE, WATER | 4/4 каждый |

`IM_FINE` и `ME` перепутались в обе стороны. У новых фраз всего три тестовых клипа на класс от одного участника. Качество полного словаря на новом участнике и его работа в кадре в реальном времени — **Not measured yet**. Результаты этого теста и результаты LOPO на другом человеке относятся к разным протоколам.

## Артефакты и воспроизведение

Датасет находится в `project/prepared/dynamic_team_all_31_v1.npz`, результаты, разбиение, матрицы ошибок и веса — в `project/experiments/team_vocab_clip_v1`. Проверка всех локальных чекпойнтов сохранена в `project/experiments/checkpoint_audit_vocab_v1`. Контрольные суммы 942 исходных файлов и архивных артефактов совпали.

Команды в Windows CMD ниже используют проверенное окружение. Перед повторным обучением выберите новые имена файлов и папок. `RAW_TEAM_ID` — исходный ID второго участника в метаданных.

~~~cmd
cd /d C:\Projects\ML-final\project
set "PY=.venv\Scripts\python.exe"
set "RAW_TEAM_ID=RECORDED_TEAM_ID"
set "CLASSES=AGAIN ALL_DONE BATHROOM CAT EAT FATHER FINE GO_TO GOODBYE HELLO HELP HOW_ARE_YOU IM_FINE LEARN LIKE ME MILK MORE MOTHER MY_NAME_IS NICE_TO_MEET_YOU NO PLEASE SIGN SORRY THANK_YOU UNKNOWN WANT WATER WHAT YES"
"%PY%" prepare_dynamic_dataset.py --data data_v2 participant_data/final_v1 --person-alias p02 p01 --person-alias "%RAW_TEAM_ID%" signer_b --classes %CLASSES% --output prepared/dynamic_team_all_31_new.npz
"%PY%" train_dynamic_vocabulary.py --data prepared/dynamic_team_all_31_new.npz --output experiments/team_vocab_clip_new --epochs 60 --seed 42
~~~

## Тест на веб-камере

Для слов используется окно 2,5 секунды, для фраз — 4 секунды. В обоих запусках используется один новый чекпойнт, а подсказки выбираются из его словаря. Первый запуск дополнительно проверяет нецелевые движения и простой. Пороги модели остаются эвристическими.

~~~cmd
cd /d C:\Projects\ML-final\project
set "PY=.venv\Scripts\python.exe"
set "MODEL=experiments\team_vocab_clip_v1\full\1d_cnn\1d_cnn.pt"
"%PY%" evaluate_webcam_dynamic.py --research-vocabulary --model Full "%MODEL%" --mode timed --camera 0 --duration 2.5 ^
  --labels AGAIN BATHROOM CAT EAT FATHER FINE GO_TO GOODBYE HELLO HELP LEARN LIKE ME MILK MORE MOTHER NO PLEASE SIGN SORRY THANK_YOU WANT WATER WHAT YES ^
  --reps 1 --unknown-reps 3 --idle-reps 3 --output "experiments\webcam_full_words_%RANDOM%_%RANDOM%"
~~~

Закройте окно камеры и запустите фразы в том же терминале:

~~~cmd
"%PY%" evaluate_webcam_dynamic.py --research-vocabulary --model Full "%MODEL%" --mode timed --camera 0 --duration 4 ^
  --labels ALL_DONE HOW_ARE_YOU IM_FINE MY_NAME_IS NICE_TO_MEET_YOU ^
  --reps 2 --unknown-reps 0 --idle-reps 0 --output "experiments\webcam_full_phrases_%RANDOM%_%RANDOM%"
~~~

**Space** запускает очередную запись. После отсчёта выполните один знак или одну фразу полностью. **Q** завершает проверку. Итоги сохраняются в `summary.json`, а отдельные попытки — в `attempts.csv`.
