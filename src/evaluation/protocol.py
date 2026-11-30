import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold


def _splits(labels, groups, count, seed):
    for label in np.unique(labels):
        if len(np.unique(groups[labels == label])) < count:
            raise ValueError(f'Class {label} has fewer than {count} independent groups')

    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    result = []
    classes = set(labels)

    for train, test in splitter.split(np.zeros(len(labels)), labels, groups):
        if set(groups[train]) & set(groups[test]):
            raise ValueError('Group overlap across split')

        if set(labels[train]) != classes or set(labels[test]) != classes:
            raise ValueError(
                'A fold is missing a class; revise the split configuration'
            )

        result.append((train, test))

    return result


def oof_metrics(truth, predicted, labels):
    truth, predicted = np.asarray(truth), np.asarray(predicted)

    if len(truth) != len(predicted) or not len(truth):
        raise ValueError('Expected nonempty aligned predictions')

    return {
        'accuracy': float(accuracy_score(truth, predicted)),
        'macro_f1': float(
            f1_score(truth, predicted, labels=labels, average='macro', zero_division=0)
        ),
        'confusion_matrix': confusion_matrix(truth, predicted, labels=labels).tolist(),
        'per_class': classification_report(
            truth,
            predicted,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
    }
