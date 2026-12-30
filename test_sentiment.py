import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

import sentiment as s


class ReviewTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(s.normalize("I paid $19.99. It's QUICK, quick!"), 'paid it quick quick')
        self.assertEqual(s.normalize(None), '')

    def test_no_duplicate_or_conflicting_labels(self):
        data = [('1', 'Poor!'), ('1', 'poor'), ('3', 'Fair'), ('2', 'Poor quality'),
                ('5', 'POOR QUALITY'), ('4', 'Easy'), ('', 'Bad'), ('9', 'Bad'), ('5', '123')]
        docs, y, audit = s.prepare(data)
        self.assertEqual(docs.tolist(), ['poor', 'easy'])
        self.assertEqual(y.tolist(), [0, 1])
        self.assertEqual(audit['duplicate_rows'], 1)
        self.assertEqual(audit['conflicting_rows'], 2)
        self.assertEqual(sum(v for k, v in audit.items() if k != 'rows'), audit['rows'])

    def test_csv_and_zip_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '7817_1.csv'
            with path.open('w', newline='', encoding='utf-8-sig') as handle:
                writer = csv.writer(handle)
                writer.writerow(['reviews.text', 'unused', 'reviews.rating'])
                writer.writerow(['Good, solid', 'ignored', 4])
            bundle = path.with_suffix('.zip')
            with zipfile.ZipFile(bundle, 'w') as z:
                z.write(path, path.name)
            self.assertEqual(list(s.read_rows(path)), [('4', 'Good, solid')])
            self.assertEqual(list(s.read_rows(path)), list(s.read_rows(bundle)))

    @staticmethod
    def sample():
        docs = [f'{word} item type{chr(97 + n)}' for n in range(20)
                for word in ['broken', 'helpful']]
        return np.array(docs, dtype=object), np.array([0, 1] * 20)

    def test_evaluation_coverage(self):
        docs, y = self.sample()
        metrics = s.evaluate(docs, y)
        self.assertEqual(sum(row['validation'] for row in metrics['folds']), len(y))
        self.assertEqual(int(np.sum(metrics['model']['confusion'])), len(y))
        self.assertEqual(metrics['model']['macro_f1'], 1.0)
        with self.assertRaises(ValueError):
            s.evaluate(docs[:6], y[:6])

    def test_json_reproduces_pipeline(self):
        docs, y = self.sample()
        model = s.make_model().fit(docs, y)
        exported = json.loads(json.dumps(s.export(model)))
        self.assertNotIn('typea', exported['vocab'])
        text = s.normalize('Helpful item. Helpful!')
        vector = np.array([text.split().count(w) * idf
                           for w, idf in zip(exported['vocab'], exported['idf'])])
        logit = exported['intercept'] + vector @ exported['weights'] / np.linalg.norm(vector)
        self.assertAlmostEqual(1 / (1 + math.exp(-logit)), model.predict_proba([text])[0, 1])


if __name__ == '__main__':
    unittest.main()
