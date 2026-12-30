"""Evaluate and export a binary rating-polarity model for 7817_1.csv."""

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path
import re
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline


TOKEN = re.compile(r'[A-Za-z]{2,}')
CLASSES = ['negative', 'positive']
SEED = 42
FOLDS = 5
MIN_DF = 8


def normalize(text):
    """Shared representation for deduplication, training and exported inference."""
    return ' '.join(word.lower() for word in TOKEN.findall(text or ''))


def read_rows(path):
    def parse(handle):
        rows = csv.DictReader(handle)
        if not {'reviews.rating', 'reviews.text'} <= set(rows.fieldnames or ()):
            raise ValueError('Expected the reviews.rating and reviews.text columns.')
        for row in rows:
            yield row['reviews.rating'], row['reviews.text']

    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as archive:
            with archive.open('7817_1.csv') as raw, io.TextIOWrapper(raw, encoding='utf-8-sig', newline='') as handle:
                yield from parse(handle)
    else:
        with path.open(encoding='utf-8-sig', newline='') as handle:
            yield from parse(handle)


def prepare(rows):
    counts = Counter({name: 0 for name in ['rows', 'missing_or_invalid_rating', 'empty_text',
                      'conflicting_rows', 'duplicate_rows', 'neutral_documents', 'retained']})
    grouped = defaultdict(list)
    for rating, text in rows:
        counts['rows'] += 1
        try:
            rating = float(rating)
        except (TypeError, ValueError):
            rating = None
        if rating not in (1, 2, 3, 4, 5):
            counts['missing_or_invalid_rating'] += 1
            continue
        doc = normalize(text)
        if not doc:
            counts['empty_text'] += 1
            continue
        grouped[doc].append(int(rating))

    documents, labels = [], []
    for doc, ratings in grouped.items():
        if len(set(ratings)) != 1:
            counts['conflicting_rows'] += len(ratings)
            continue
        counts['duplicate_rows'] += len(ratings) - 1
        if ratings[0] == 3:
            counts['neutral_documents'] += 1
            continue
        documents.append(doc)
        labels.append(int(ratings[0] >= 4))
    counts['retained'] = len(labels)
    return np.array(documents, dtype=object), np.array(labels, dtype=int), dict(counts)


def make_model():
    return Pipeline([
        ('tfidf', TfidfVectorizer(token_pattern=r'[a-z]{2,}', lowercase=False,
                                 min_df=MIN_DF, norm='l2', smooth_idf=True)),
        ('classifier', LogisticRegression(class_weight='balanced', solver='liblinear',
                                          random_state=SEED, max_iter=1000)),
    ])


def summarize(y, predictions):
    return {
        'accuracy': accuracy_score(y, predictions),
        'balanced_accuracy': balanced_accuracy_score(y, predictions),
        'macro_f1': f1_score(y, predictions, average='macro'),
        'confusion': confusion_matrix(y, predictions, labels=[0, 1]).tolist(),
        'report': classification_report(y, predictions, labels=[0, 1], target_names=CLASSES,
                                        zero_division=0, output_dict=True),
    }


def evaluate(documents, y):
    if min(np.bincount(y, minlength=2)) < FOLDS:
        raise ValueError(f'Need at least {FOLDS} distinct documents per class.')
    folds = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    scores = np.zeros(len(y))
    baseline = np.zeros(len(y), dtype=int)
    records = []
    for fold, (train, valid) in enumerate(folds.split(documents, y), 1):
        pipeline = make_model().fit(documents[train], y[train])
        scores[valid] = pipeline.predict_proba(documents[valid])[:, 1]
        baseline[valid] = np.bincount(y[train]).argmax()
        records.append({'fold': fold, 'train': len(train), 'validation': len(valid),
                        'negative': int((y[valid] == 0).sum()),
                        'macro_f1': f1_score(y[valid], scores[valid] > 0.5, average='macro')})
    return {'seed': SEED, 'classes': CLASSES, 'folds': records,
            'majority': summarize(y, baseline), 'model': summarize(y, (scores > 0.5).astype(int)),
            'negative_average_precision': average_precision_score(y == 0, 1 - scores)}


def export(pipeline):
    vectorizer, classifier = pipeline.steps[0][1], pipeline.steps[1][1]
    return {'classes': CLASSES, 'vocab': vectorizer.get_feature_names_out().tolist(),
            'idf': vectorizer.idf_.tolist(), 'weights': classifier.coef_[0].tolist(),
            'intercept': float(classifier.intercept_[0]), 'min_df': MIN_DF}


def save_json(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='7817_1.csv or a ZIP containing that file')
    parser.add_argument('--report', type=Path, default=Path('reports/metrics.json'))
    parser.add_argument('--export', type=Path, help='Optional model JSON with vocabulary and weights')
    args = parser.parse_args()
    documents, y, audit = prepare(read_rows(args.data))
    report = {'audit': audit, **evaluate(documents, y)}
    save_json(args.report, report)
    print(f"{len(y)} reviews | negative {(y == 0).sum()} | positive {y.sum()}")
    for name in ('majority', 'model'):
        row = report[name]
        print(f"{name} | accuracy {row['accuracy']:.2%} | macro F1 {row['macro_f1']:.3f}")
    if args.export:
        save_json(args.export, export(make_model().fit(documents, y)))


if __name__ == '__main__':
    main()
