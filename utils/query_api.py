"""
Query API for NAS-Bench-Tabular.

Reads the training results and the proxy scores of the MLP space (Frappe and UCI Diabetes: 160,000
architectures, Criteo: 10,000) from datasets/nas_bench_tabular/.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np

# ============================================================
# Data files
# ============================================================

_PTNAS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BENCH = os.path.join(_PTNAS_ROOT, "datasets", "nas_bench_tabular")
_DATASETS = ("frappe", "uci_diabetes", "criteo")

# Training results: AUC, loss and time of each epoch
_TRAIN_PATHS = {d: os.path.join(_BENCH, "trained", f"mlp_sp_{d}.npz") for d in _DATASETS}

# Scores of the baseline proxies
_SCORE_PATHS = {d: os.path.join(_BENCH, "scores", f"mlp_sp_{d}.npz") for d in _DATASETS}

# Scores of pTProxy
_PTPROXY_PATHS = {d: os.path.join(_BENCH, "scores", f"mlp_sp_{d}_ptproxy.npz") for d in _DATASETS}

# Last training epoch of each dataset, counted from 0
_MAX_EPOCHS = {
    "frappe": 19,
    "uci_diabetes": 39,
    "criteo": 9,
}

# Epoch whose validation AUC is used as the ground truth, counted from 0
_BEST_EPOCH = {
    "frappe": 13,
    "uci_diabetes": 0,
    "criteo": 9,
}

# Measured time in seconds
SCORE_TIME_PER_MODEL = {
    "cpu": {"frappe": 0.0212, "uci_diabetes": 0.0150, "criteo": 0.6824},
    "gpu": {"frappe": 0.0137, "uci_diabetes": 0.0082, "criteo": 0.6095},
}

TRAIN_TIME_PER_EPOCH = {
    "cpu": {"frappe": 5.12, "uci_diabetes": 4.16, "criteo": 422.0},
    "gpu": {"frappe": 2.8, "uci_diabetes": 1.4, "criteo": 125.0},
}


# ============================================================
# File loaders
# ============================================================

def _read_training_file(path: str, dataset: str) -> dict:
    """Load the training results as {dataset: {arch_id: {epoch (0-indexed): {train_auc, valid_auc, ...}}}}."""
    if not os.path.exists(path):
        print(f"[WARN] File not found: {path}")
        return {dataset: {}}
    print(f"Loading {path}...")
    names = ["train_auc", "valid_auc", "train_loss", "valid_loss", "train_val_total_time"]
    with np.load(path, allow_pickle=False) as f:
        arch_ids = f["model_id"].tolist()
        epochs = [str(e - 1) for e in f["epoch"].tolist()]  # the file counts epochs from 1
        tables = [f["time" if n == "train_val_total_time" else n].tolist() for n in names]
    return {dataset: {
        arch_id: {epoch: dict(zip(names, values)) for epoch, values in zip(epochs, zip(*rows))}
        for arch_id, rows in zip(arch_ids, zip(*tables))
    }}


def _read_score_file(path: str) -> dict:
    """Load proxy scores as {arch_id: {proxy_name: score}}."""
    if not os.path.exists(path):
        print(f"[WARN] File not found: {path}")
        return {}
    print(f"Loading {path}...")
    with np.load(path, allow_pickle=False) as f:
        names = f["metric"].tolist()
        return {
            arch_id: {name: score for name, score, stored in zip(names, row, has) if stored}
            for arch_id, row, has in zip(f["model_id"].tolist(), f["score"].tolist(), f["stored"].tolist())
        }


def load_search_arrays(dataset: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load what a search needs as arrays, one row per architecture; much faster than GTMLP.

    Returns:
        hidden layer sizes (n, 4), validation AUC after each epoch (n, epochs), pTProxy scores (n,)
    """
    with np.load(_TRAIN_PATHS[dataset], allow_pickle=False) as f:
        arch_ids, valid_auc = f["model_id"], f["valid_auc"]
    with np.load(_PTPROXY_PATHS[dataset], allow_pickle=False) as f:
        order = np.argsort(f["model_id"])
        rows = order[np.searchsorted(f["model_id"], arch_ids, sorter=order)]
        assert (f["model_id"][rows] == arch_ids).all()
        scores = f["score"][rows, 0]
    layers = np.array([arch_id.split("-") for arch_id in arch_ids.tolist()], dtype=int)
    return layers, valid_auc, scores


# ============================================================
# Query API
# ============================================================

class GTMLP:
    """
    Training results and proxy scores of one dataset. The files are loaded once per dataset.

    Usage:
        gt = GTMLP("frappe")
        valid_auc, time = gt.get_valid_auc("8-16-32-64", epoch_num=13)
        scores = gt.api_get_score("8-16-32-64")
    """

    _instances: Dict[str, "GTMLP"] = {}

    def __new__(cls, dataset: str):
        if dataset not in cls._instances:
            instance = super().__new__(cls)
            instance._initialized = False
            cls._instances[dataset] = instance
        return cls._instances[dataset]

    def __init__(self, dataset: str):
        if self._initialized:
            return
        self._initialized = True

        if dataset not in _TRAIN_PATHS:
            raise ValueError(f"Unknown dataset: {dataset}. "
                             f"Choose from {list(_TRAIN_PATHS.keys())}")

        self.dataset = dataset

        self.mlp_train = _read_training_file(_TRAIN_PATHS[dataset], dataset)

        self.mlp_score = _read_score_file(_SCORE_PATHS[dataset])

        # add the pTProxy scores to the baseline scores
        ptproxy_data = _read_score_file(_PTPROXY_PATHS[dataset])
        for arch_id, scores in ptproxy_data.items():
            if arch_id in self.mlp_score:
                self.mlp_score[arch_id].update(scores)
            else:
                self.mlp_score[arch_id] = scores

        print(f"[GTMLP] {dataset}: "
              f"{len(self.mlp_train.get(dataset, {}))} trained models, "
              f"{len(self.mlp_score)} scored models")

    # ----------------------------------------------------------
    # Training ground truth queries
    # ----------------------------------------------------------

    def get_valid_auc(self, arch_id: str, epoch_num: Optional[int] = None) -> Tuple[float, float]:
        """
        Get validation AUC and training time for an architecture.

        Args:
            arch_id: e.g. "8-16-32-64"
            epoch_num: epoch counted from 0. If None or too large, uses the ground-truth epoch.

        Returns:
            (valid_auc, train_val_total_time)
        """
        best_epoch = _BEST_EPOCH[self.dataset]
        max_epoch = _MAX_EPOCHS[self.dataset]

        if epoch_num is None or epoch_num > max_epoch:
            epoch_num = best_epoch

        data = self.mlp_train[self.dataset][arch_id]
        epoch_data = data[str(epoch_num)]

        valid_auc = epoch_data["valid_auc"]
        time_usage = epoch_data["train_val_total_time"]
        return valid_auc, time_usage

    def get_all_trained_model_ids(self) -> List[str]:
        """Get all architecture IDs with training data."""
        return list(self.mlp_train[self.dataset].keys())

    # ----------------------------------------------------------
    # Proxy score queries
    # ----------------------------------------------------------

    def api_get_score(self, arch_id: str) -> Dict[str, float]:
        """Get all proxy scores for an architecture."""
        return self.mlp_score.get(arch_id, {})

    def get_proxy_score(self, arch_id: str, proxy_name: str) -> Optional[float]:
        """Get a specific proxy score for an architecture."""
        return self.mlp_score.get(arch_id, {}).get(proxy_name)

    def get_all_scored_model_ids(self) -> List[str]:
        """Get all architecture IDs with proxy scores."""
        return list(self.mlp_score.keys())

    # ----------------------------------------------------------
    # Timing queries
    # ----------------------------------------------------------

    def get_score_one_model_time(self, device: str = "cpu") -> float:
        return SCORE_TIME_PER_MODEL[device][self.dataset]

    def get_train_one_epoch_time(self, device: str = "gpu") -> float:
        return TRAIN_TIME_PER_EPOCH[device][self.dataset]

    # ----------------------------------------------------------
    # Ground truth of all architectures
    # ----------------------------------------------------------

    def get_all_ground_truth_aucs(self, epoch_num: Optional[int] = None) -> Dict[str, float]:
        """
        Get {arch_id: valid_auc} for all trained architectures.
        """
        result = {}
        for arch_id in self.mlp_train[self.dataset]:
            try:
                auc, _ = self.get_valid_auc(arch_id, epoch_num)
                result[arch_id] = auc
            except (KeyError, TypeError):
                continue
        return result
