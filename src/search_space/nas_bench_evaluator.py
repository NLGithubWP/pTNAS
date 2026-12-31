"""
Computes zero-cost proxy scores for the architectures of NAS-Bench-Tabular.

Usage:
    evaluator = NASBenchEvaluator("frappe", device="cpu")
    score = evaluator.evaluate_proxy("synflow", "8-16-32-64")
    score, seconds = evaluator.evaluate_ptproxy("8-16-32-64")
"""

import math
from typing import Tuple

import torch

from common.constant import Config
from search_space.nas_bench_mlp import NASBenchTabularSpace, DNNModel, DATASET_CONFIGS
from proxies import get_evaluator
from proxies.ptproxy import ptproxy_score


class NASBenchEvaluator:
    """Creates a model from its architecture ID, prepares the input and runs a proxy on it."""

    def __init__(self, dataset: str, device: str = "cpu",
                 batch_size: int = 32, use_bn: bool = False):
        """
        Args:
            dataset: "frappe", "uci_diabetes", or "criteo"
            device: "cpu" or "cuda:X"
            batch_size: batch size for proxy evaluation
            use_bn: whether to use BatchNorm in DNNModel
        """
        self.dataset = dataset
        self.device = device
        self.batch_size = batch_size
        self.use_bn = use_bn
        self.space = NASBenchTabularSpace(dataset)

        self._cached_embedding = None

    def _create_model(self, arch_id: str) -> DNNModel:
        """Create a DNNModel from architecture ID string."""
        return self.space.new_architecture(arch_id, use_bn=self.use_bn)

    def prepare_batch_with_labels(self) -> Tuple[dict, torch.Tensor]:
        """
        Random synthetic mini-batch with binary labels, in the input format of DNNModel.

        Returns:
            (batch_data_dict, batch_labels)
            batch_data_dict: {'id': LongTensor [B, F], 'value': FloatTensor [B, F]}
            batch_labels: LongTensor [B]
        """
        bs = self.batch_size
        cfg = DATASET_CONFIGS[self.dataset]
        nfield = cfg["nfield"]
        nfeat = cfg["nfeat"]
        num_labels = cfg["num_labels"]

        batch_data = {
            'id': torch.randint(0, nfeat, (bs, nfield)),
            'value': torch.ones(bs, nfield, dtype=torch.float32),
        }
        batch_labels = torch.randint(0, max(2, num_labels), (bs,))

        return batch_data, batch_labels

    # These proxies use no data: they get an all-ones input that bypasses the embedding layer.
    # All other proxies get a mini-batch of ids, values and labels.
    _DATA_AGNOSTIC_PROXIES = {Config.SYNFLOW, Config.WEIGHT_NORM}

    def evaluate_proxy(self, proxy_name: str, arch_id: str) -> float:
        """
        Evaluate a baseline proxy on an architecture.

        Args:
            proxy_name: one of Config.GRAD_NORM, Config.SYNFLOW, etc.
            arch_id: e.g. "8-16-32-64"

        Returns:
            Proxy score (float)
        """
        evaluator = get_evaluator(proxy_name)
        model = self._create_model(arch_id)

        # The embedding is created once and shared by all models.
        if proxy_name not in self._DATA_AGNOSTIC_PROXIES:
            if self._cached_embedding is None:
                model.init_embedding(requires_grad=False)
                self._cached_embedding = model.embedding
            else:
                model.init_embedding(cached_embedding=self._cached_embedding, requires_grad=False)

        model = model.to(self.device)
        model.train()
        model.zero_grad()

        if proxy_name in self._DATA_AGNOSTIC_PROXIES:
            batch_data = model.generate_all_ones_embedding(self.batch_size).float().to(self.device)
            batch_labels = torch.zeros(self.batch_size, dtype=torch.long).to(self.device)
        else:
            batch_data, batch_labels = self.prepare_batch_with_labels()
            batch_data = {k: v.to(self.device) for k, v in batch_data.items()}
            batch_labels = batch_labels.to(self.device)
        score = evaluator.evaluate(model, self.device, batch_data, batch_labels, Config.MLPSP)

        del model
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()

        return float(score) if math.isfinite(float(score)) else 0.0

    def evaluate_ptproxy(self, arch_id: str, weight_mode: str = "traj_width",
                         epsilon: float = 1e-5) -> Tuple[float, float]:
        """
        Evaluate pTProxy on an architecture.

        Args:
            arch_id: e.g. "8-16-32-64"
            weight_mode: "traj_width", "traj", or "width"
            epsilon: perturbation magnitude

        Returns:
            (score, elapsed_time)
        """
        model = self._create_model(arch_id)
        batch_data = model.generate_all_ones_embedding(self.batch_size).float().to(self.device)
        model = model.to(self.device)

        score, elapsed = ptproxy_score(
            arch=model.mlp,  # evaluate the MLP head only
            batch_data=batch_data,
            device=self.device,
            use_wo_embedding=False,
            linearize_target=None,
            epsilon=epsilon,
            weight_mode=weight_mode,
            use_fp64=False,
        )

        del model
        if self.device.startswith('cuda'):
            torch.cuda.empty_cache()

        return score, elapsed
