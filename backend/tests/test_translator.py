"""Routing and acceptance contracts for the Translator, with synthetic scores."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.server import STATIC_SCHEMA, check_event, read_gates


class TranslatorTest(unittest.TestCase):
    def setUp(self):
        self.gates = read_gates()
        self.registry = {
            'full-vocabulary': SimpleNamespace(key='full-vocabulary', version='team_vocab_clip_v1/full/1d_cnn/1d_cnn',
                                              labels=('MY_NAME_IS', 'HELLO'), landmark_schema='dynamic', model='full'),
            'new-words': SimpleNamespace(key='new-words', version='teammates_new8_lopo_20261226_v1/refit/1d_cnn',
                                         labels=('BABY', 'CAR'), landmark_schema='dynamic', model='new'),
            'letters': SimpleNamespace(key='letters', version='static/best_static',
                                       labels=('A', 'L'), landmark_schema=STATIC_SCHEMA, model='static'),
        }
        self.decode = Mock(return_value=([], 640, 480))
        self.letters = {'schema': STATIC_SCHEMA}

    def test_focused_words_accept_below_the_previous_review_floor(self):
        with patch('backend.translator.predict_auto',
                   return_value=('MY_NAME_IS', [('MY_NAME_IS', .59), ('HELLO', .33)], '')) as predict:
            result = check_event(self.registry, self.gates, {'scope': 'words', 'dynamic': {}}, self.decode)
        self.assertEqual(result, {'status': 'recognized', 'label': 'MY_NAME_IS', 'choices': ['MY_NAME_IS']})
        self.assertEqual(predict.call_args.kwargs, {'threshold': .50, 'margin': .05})

    def test_mixed_prioritizes_a_stable_letter_over_weak_word_proposals(self):
        with patch('backend.translator.score_letter', return_value=('recognized', 'A')), patch(
                'backend.translator.predict_auto', side_effect=[
                    ('MY_NAME_IS', [('MY_NAME_IS', .82), ('HELLO', .12)], ''),
                    ('BABY', [('BABY', .81), ('CAR', .13)], ''),
                ]):
            result = check_event(self.registry, self.gates,
                                 {'scope': 'all', 'dynamic': {}, 'letters': self.letters}, self.decode)
        self.assertEqual(result, {'status': 'review', 'label': None, 'choices': ['A', 'MY_NAME_IS', 'BABY']})

    def test_fingerspelling_scores_only_letters_using_the_focused_gate(self):
        with patch('backend.translator.score_letter', return_value=('recognized', 'L')) as letters, patch(
                'backend.translator.predict_auto') as dynamic:
            result = check_event(self.registry, self.gates, {'scope': 'letters', 'letters': self.letters}, self.decode)
        dynamic.assert_not_called()
        self.assertEqual(letters.call_args.kwargs, {'confidence': .60, 'margin': .25})
        self.assertEqual(result, {'status': 'recognized', 'label': 'L', 'choices': ['L']})

    def test_missing_letter_during_name_capture_retries(self):
        with patch('backend.translator.score_letter', return_value=('uncertain', None)):
            result = check_event(self.registry, self.gates, {'scope': 'letters', 'letters': self.letters}, self.decode)
        self.assertEqual(result, {'status': 'retry', 'label': None, 'choices': []})
