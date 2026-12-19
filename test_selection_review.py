import unittest

from selection_review import suggest_box


class SelectionReviewTests(unittest.TestCase):
    def test_only_low_scores_trigger_the_hint(self):
        self.assertTrue(suggest_box(0.79))
        self.assertFalse(suggest_box(0.80))
        self.assertFalse(suggest_box(1.02))

    def test_invalid_score_triggers_review(self):
        self.assertTrue(suggest_box(float('nan')))
