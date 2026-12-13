from dataclasses import dataclass
import numpy as np
from src import config


@dataclass
class OpenSetSplit:
    x_train: np.ndarray
    y_train: np.ndarray
    x_val_known: np.ndarray
    y_val_known: np.ndarray
    x_val_unknown: np.ndarray
    x_test_known: np.ndarray
    y_test_known: np.ndarray
    x_test_unknown: np.ndarray
    y_test_unknown: np.ndarray      # true ids of the unknown people (for display only)
    unknown_ids: list
    known_ids: list


def make_open_set_split(x, y, seed=config.SEED,
                        n_unknown=config.N_UNKNOWN_PERSONS,
                        train_per=config.TRAIN_PER_PERSON,
                        val_per=config.VAL_PER_PERSON):
    """Person-disjoint unknowns + image-disjoint train/val/test for known people."""
    rng = np.random.RandomState(seed)
    ids = rng.permutation(np.unique(y))
    unknown_ids, known_ids = ids[:n_unknown], ids[n_unknown:]
    val_unk_ids, test_unk_ids = unknown_ids[: n_unknown // 2], unknown_ids[n_unknown // 2:]

    tr, va, te = [], [], []
    for pid in known_ids:
        idx = rng.permutation(np.where(y == pid)[0])
        tr += list(idx[:train_per])
        va += list(idx[train_per:train_per + val_per])
        te += list(idx[train_per + val_per:])
    tr, va, te = map(np.array, (tr, va, te))
    vu = np.where(np.isin(y, val_unk_ids))[0]
    tu = np.where(np.isin(y, test_unk_ids))[0]

    return OpenSetSplit(
        x[tr], y[tr], x[va], y[va], x[vu], x[te], y[te], x[tu], y[tu],
        sorted(int(i) for i in unknown_ids), sorted(int(i) for i in known_ids),
    )
