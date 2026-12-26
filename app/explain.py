"""Explain one forest prediction by averaging node changes along its tree paths."""

import math

import numpy as np
import pandas as pd

from app.inference import validated_frame


def breakdown(model, record, estimate):
    frame = validated_frame(model, record)
    encoder, forest = model[0], model[-1]
    # sklearn converts tree inputs to float32 before applying a threshold.
    x = encoder.transform(frame)[0].astype(np.float32)
    owners = []
    for name, transformer, columns in encoder.transformers_:
        if name == "category":
            for col, levels in zip(columns, transformer.categories_, strict=True):
                owners.extend([col] * len(levels))
        else:
            owners.extend(columns)
    if len(owners) != len(x) or set(owners) != set(frame):
        raise ValueError("Unexpected encoding for this forest.")
    changes = dict.fromkeys(frame.columns, 0.0)
    roots = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        values = tree.value[:, 0, 0]
        node = 0
        roots.append(values[node])
        while tree.children_left[node] != -1:
            feature = tree.feature[node]
            child = (
                tree.children_left[node]
                if x[feature] <= tree.threshold[node]
                else tree.children_right[node]
            )
            changes[owners[feature]] += values[child] - values[node]
            node = child
    baseline = math.fsum(roots) / len(roots)
    effects = pd.Series(changes) / len(roots)
    if not math.isclose(
        baseline + math.fsum(effects), estimate, rel_tol=0, abs_tol=1e-7
    ):
        raise ValueError("Tree contributions do not match this estimate.")
    return baseline, effects.sort_values(key=abs, ascending=False)
