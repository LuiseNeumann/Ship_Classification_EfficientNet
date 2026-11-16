import tempfile
import unittest
from pathlib import Path
from auswertung.evaluate import report_metrics

class MetricTests(unittest.TestCase):
    def test_perfect_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = report_metrics([0,1,2,3,4], [0,1,2,3,4], Path(tmp))
            self.assertEqual(result['accuracy'], 1.0)
            self.assertEqual(result['specificity_macro_ovr'], 1.0)

if __name__ == '__main__':
    unittest.main()
