#!/usr/bin/env python3
"""
Experiments on NAS-Bench-Tabular (Frappe, UCI Diabetes, Criteo).

The experiment is chosen with --exp:
  srcc          Table 1: Spearman correlation (SRCC) between the stored proxy scores
                and the validation AUC.
  ptproxy_srcc  compute pTProxy from scratch for some architectures and report its SRCC.
  live_srcc     the same for all proxies.
  progressive   run the two phases of pTNAS within one time budget.
  anytime       repeat it for all time budgets of Figure 3 and save the pTNAS curve.

The data are read from datasets/nas_bench_tabular/ through utils/query_api.py.
"""

import argparse
import json
import math
import os
import random
import sys
from typing import Dict, List, Tuple, Optional

import numpy as np
from scipy.stats import spearmanr
import torch

# Make local repository modules importable when this file is executed directly.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, 'src'))

from common.constant import Config
from utils.query_api import GTMLP, SCORE_TIME_PER_MODEL, TRAIN_TIME_PER_EPOCH, load_search_arrays
from search_space.nas_bench_evaluator import NASBenchEvaluator
from proxies import PROXY_EVALUATORS

PTPROXY_KEY = Config.PTPROXY

# (name in the score files, name in the paper), in the order of Table 1
TABLE1_PROXIES = [
    ("grad_norm", "GradNorm"),
    ("nas_wot", "NASWOT"),
    ("ntk_cond_num", "NTKCond"),
    ("ntk_trace", "NTKTrace"),
    ("ntk_trace_approx", "NTKTrAppx"),
    ("fisher", "Fisher"),
    ("grasp", "GraSP"),
    ("snip", "SNIP"),
    ("synflow", "SynFlow"),
    (PTPROXY_KEY, "pTProxy"),
]

PROXY_DISPLAY_NAMES = dict(TABLE1_PROXIES)


def proxy_display_name(proxy_name: str) -> str:
    """Name used in the paper, or the name in the score files for a proxy outside Table 1."""
    return PROXY_DISPLAY_NAMES.get(proxy_name, proxy_name)


# ============================================================
# --exp srcc (Table 1)
# ============================================================

def compute_srcc_all_proxies(dataset: str, max_archs: int = -1) -> Dict[str, float]:
    """
    SRCC between each stored proxy score and the validation AUC, on one dataset.

    Args:
        dataset: "frappe", "uci_diabetes", or "criteo"
        max_archs: limit number of architectures (-1 = all)

    Returns:
        Dict mapping proxy_name -> SRCC value
    """
    print(f"\n{'='*60}")
    print(f"SRCC Evaluation: {dataset}")
    print(f"{'='*60}")

    gt = GTMLP(dataset)

    # validation AUC at the epoch set in query_api.py, the same for all proxies
    gt_aucs = gt.get_all_ground_truth_aucs()

    print(f"Ground truth models: {len(gt_aucs)}")

    scored_ids = gt.get_all_scored_model_ids()
    if not scored_ids:
        print("No scored models found!")
        return {}

    sample_scores = gt.api_get_score(scored_ids[0])
    proxy_names = list(sample_scores.keys())
    print(f"Available proxies: {[proxy_display_name(name) for name in proxy_names]}")

    # architectures with both a validation AUC and proxy scores
    common_ids = sorted(set(gt_aucs.keys()) & set(scored_ids))
    if max_archs > 0:
        common_ids = common_ids[:max_archs]
    print(f"Common architectures: {len(common_ids)}")

    results = {}
    for proxy_name in proxy_names:
        proxy_values = []
        valid_ids = []
        for aid in common_ids:
            score = gt.get_proxy_score(aid, proxy_name)
            if score is not None and aid in gt_aucs:
                proxy_values.append(score)
                valid_ids.append(aid)

        if len(proxy_values) < 100:
            print(f"  {proxy_display_name(proxy_name)}: too few values ({len(proxy_values)}), skipping")
            continue

        proxy_arr = np.array(proxy_values)
        gt_arr = np.array([gt_aucs[aid] for aid in valid_ids])

        mask = np.isfinite(proxy_arr) & np.isfinite(gt_arr)
        if mask.sum() < 100:
            print(f"  {proxy_display_name(proxy_name)}: too few finite values, skipping")
            continue

        srcc, pval = spearmanr(gt_arr[mask], proxy_arr[mask])
        results[proxy_name] = srcc
        display_name = proxy_display_name(proxy_name)
        print(f"  {display_name:25s}: SRCC = {srcc:+.4f}  (p={pval:.2e}, n={mask.sum()})")

    return results


def print_table1_aggregate(all_results: Dict[str, Dict[str, float]]) -> None:
    """Print Table 1: mean and standard deviation of the SRCC and average rank over the datasets."""
    datasets = list(all_results.keys())
    if not datasets:
        return

    rank_history = {proxy_key: [] for proxy_key, _ in TABLE1_PROXIES}
    for ds in datasets:
        ranked = sorted(
            [(proxy_key, all_results[ds][proxy_key])
             for proxy_key, _ in TABLE1_PROXIES if proxy_key in all_results[ds]],
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        for rank, (proxy_key, _) in enumerate(ranked, start=1):
            rank_history[proxy_key].append(rank)

    print(f"\n{'='*60}")
    print("Table 1 Aggregate Summary (exact values from current run)")
    print(f"{'='*60}")
    header = f"{'Proxy':15s} {'Mean SRCC':>10s} {'Std. SRCC':>10s} {'Avg. Rank':>10s}"
    print(header)
    print("-" * len(header))

    for proxy_key, display_name in TABLE1_PROXIES:
        values = [all_results[ds][proxy_key] for ds in datasets if proxy_key in all_results[ds]]
        if len(values) != len(datasets):
            continue
        mean_srcc = float(np.mean(values))
        std_srcc = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        avg_rank = float(np.mean(rank_history[proxy_key])) if rank_history[proxy_key] else float("nan")
        print(f"{display_name:15s} {mean_srcc:10.4f} {std_srcc:10.4f} {avg_rank:10.1f}")


def compute_ptproxy_srcc(dataset: str, batch_size: int = 32,
                         max_archs: int = 5000, device: str = "cpu",
                         use_bn: bool = False) -> float:
    """
    Compute pTProxy for randomly chosen architectures and return its SRCC with the validation AUC.

    Args:
        dataset: "frappe", "uci_diabetes", or "criteo"
        batch_size: batch size for proxy evaluation
        max_archs: number of architectures to evaluate (-1 = all)
        device: "cpu" or "cuda:0"
        use_bn: whether to use batch normalization

    Returns:
        SRCC value
    """
    print(f"\n{'='*60}")
    print(f"pTProxy SRCC Evaluation: {dataset}")
    print(f"{'='*60}")

    gt = GTMLP(dataset)
    evaluator = NASBenchEvaluator(dataset, device=device, batch_size=batch_size, use_bn=use_bn)

    gt_aucs = gt.get_all_ground_truth_aucs()
    all_ids = list(gt_aucs.keys())
    random.shuffle(all_ids)
    if max_archs > 0:
        all_ids = all_ids[:max_archs]

    print(f"Evaluating {len(all_ids)} architectures with pTProxy...")

    proxy_scores = []
    gt_values = []
    scored = 0

    for i, arch_id in enumerate(all_ids):
        try:
            score, _ = evaluator.evaluate_ptproxy(arch_id)
            if math.isfinite(score):
                proxy_scores.append(score)
                gt_values.append(gt_aucs[arch_id])
                scored += 1

        except Exception as e:
            if i < 5:
                print(f"  Error on {arch_id}: {e}")
            continue

        if (i + 1) % 500 == 0:
            print(f"  Evaluated {i+1}/{len(all_ids)} ({scored} valid)...")

    if scored < 100:
        print(f"Too few valid scores ({scored}), cannot compute SRCC")
        return 0.0

    srcc, pval = spearmanr(gt_values, proxy_scores)
    print(f"\npTProxy SRCC = {srcc:+.4f}  (p={pval:.2e}, n={scored})")
    return srcc


# ============================================================
# --exp progressive
# ============================================================

M_K_RATIO = 30  # M / K, from the coordinator analysis (Figure 13)
U = 2           # epochs in the first round of successive halving
ETA = 3         # each round keeps 1/ETA of the candidates and trains them ETA times longer

# Epochs of a full training; the AUC after the last one is the result of the search.
FULL_EPOCHS = {"frappe": 14, "uci_diabetes": 1, "criteo": 10}


class ProgressiveSearch:
    """
    The search of pTNAS on NAS-Bench-Tabular. Proxy scores and training results are read from the
    benchmark, and their cost is the measured time per score and per training epoch.

    Coordinator: choose M (architectures scored) and K (candidates kept) for the time budget.
    Phase 1 (filtering): evolutionary search with pTProxy, keep the top K of M architectures.
    Phase 2 (refinement): successive halving up to a full training. With one epoch (UCI Diabetes)
    there is nothing to halve: all K candidates are trained and the best one is returned.

    An architecture is stored as one integer, whose digits are the choices of its layers.
    """

    def __init__(self, dataset: str, device: str = "cpu"):
        layers, valid_auc, scores = load_search_arrays(dataset)
        self.choices, digits = np.unique(layers, return_inverse=True)
        digits = digits.reshape(layers.shape)
        self.n_layers = layers.shape[1]
        self.place = len(self.choices) ** np.arange(self.n_layers)[::-1]  # place value of each digit
        order = np.argsort(digits @ self.place)
        self.size = len(order)
        assert self.size == len(self.choices) ** self.n_layers
        self.full_epochs = FULL_EPOCHS[dataset]
        self.valid_auc = valid_auc[order]
        self.scores = np.where(np.isfinite(scores), scores, -1e10)[order]
        self.score_time = SCORE_TIME_PER_MODEL["cpu" if device == "cpu" else "gpu"][dataset]
        self.epoch_time = TRAIN_TIME_PER_EPOCH["gpu"][dataset]

    def arch_id(self, code: int) -> str:
        return "-".join(str(self.choices[code // p % len(self.choices)]) for p in self.place)

    def rounds(self, K: int) -> List[Tuple[int, int]]:
        """(candidates, epochs trained so far) of each round of successive halving."""
        result, epochs = [], min(U, self.full_epochs)
        while True:
            result.append((K, epochs))
            if epochs == self.full_epochs:
                return result
            K, epochs = max(1, K // ETA), min(self.full_epochs, epochs * ETA)

    def cost(self, K: int) -> float:
        """Seconds for both phases; a kept candidate continues its training in the next round."""
        seconds, trained = M_K_RATIO * K * self.score_time, 0
        for candidates, epochs in self.rounds(K):
            seconds += candidates * (epochs - trained) * self.epoch_time
            trained = epochs
        return seconds

    def coordinate(self, time_budget: float) -> Tuple[int, int]:
        """
        The largest K whose cost fits the budget, and M.

        A budget too short for two candidates is spent on scoring only (K = 1): the architecture
        with the best score is returned, and training it is not part of the budget.
        """
        K = 1
        while M_K_RATIO * (K + 1) <= self.size and self.cost(K + 1) <= time_budget:
            K += 1
        if K > 1:
            return M_K_RATIO * K, K
        return max(1, min(M_K_RATIO, int(time_budget / self.score_time))), 1

    def filtering(self, M: int, rng: np.random.Generator) -> np.ndarray:
        """Evolutionary search that scores M different architectures; returns them, best score first."""
        population_size = min(50, max(2, M // 5))
        seen = np.zeros(self.size, dtype=bool)
        elite = population = np.empty(0, dtype=int)
        evaluated, count = [], 0

        def take_unseen(codes: np.ndarray, n: int) -> np.ndarray:
            codes = codes[~seen[codes]]
            codes = codes[np.sort(np.unique(codes, return_index=True)[1])][:n]
            seen[codes] = True
            return codes

        while count < M:
            n = min(population_size, M - count)
            new = np.empty(0, dtype=int)
            if count:
                # children: an elite architecture with another size in one layer
                known = np.concatenate([elite, population])
                elite = known[np.argsort(-self.scores[known], kind="stable")][:max(2, population_size // 5)]
                parent = elite[rng.integers(len(elite), size=50 * n)]
                place = self.place[rng.integers(self.n_layers, size=50 * n)]
                choice = rng.integers(len(self.choices), size=50 * n)
                new = take_unseen(parent + (choice - parent // place % len(self.choices)) * place, n)
            while len(new) < n:  # first generation, or too few unseen children
                new = np.concatenate([new, take_unseen(rng.integers(self.size, size=4 * n), n - len(new))])
            population = new
            evaluated.append(population)
            count += n

        evaluated = np.concatenate(evaluated)
        return evaluated[np.argsort(-self.scores[evaluated], kind="stable")]

    def refinement(self, candidates: np.ndarray) -> int:
        """Successive halving on the validation AUC; returns the winner."""
        for n, epochs in self.rounds(len(candidates)):
            candidates = candidates[:n]
            candidates = candidates[np.argsort(-self.valid_auc[candidates, epochs - 1], kind="stable")]
        return candidates[0]

    def run(self, time_budget: float, rng: np.random.Generator) -> Tuple[str, float]:
        """Search within `time_budget` seconds; returns (architecture, validation AUC)."""
        M, K = self.coordinate(time_budget)
        best = self.refinement(self.filtering(M, rng)[:K])
        return self.arch_id(best), float(self.valid_auc[best, self.full_epochs - 1])


def progressive_nas(dataset: str, time_budget: float, device: str = "cpu", seed: int = 42):
    """Run one search and print its plan and its result."""
    search = ProgressiveSearch(dataset, device)
    M, K = search.coordinate(time_budget)
    print(f"\nProgressive NAS on {dataset}, time budget {time_budget:.1f}s")
    print(f"  Filtering:  {M} architectures scored, {K} kept")
    print("  Refinement: " + ", ".join(f"{n} candidates up to epoch {e}" for n, e in search.rounds(K)))
    arch_id, auc = search.run(time_budget, np.random.default_rng(seed))
    print(f"  Best architecture: {arch_id}, validation AUC {auc:.4f}")


# ============================================================
# --exp live_srcc
# ============================================================

def compute_live_proxy_srcc(dataset: str, max_archs: int = 500,
                            device: str = "cpu",
                            proxy_names: Optional[List[str]] = None) -> Dict[str, float]:
    """
    Compute all proxies for randomly chosen architectures and return their SRCC with the validation AUC.

    Args:
        dataset: "frappe", "uci_diabetes", or "criteo"
        max_archs: number of architectures to evaluate
        device: "cpu" or "cuda:X"
        proxy_names: list of proxy names to evaluate (None = all)

    Returns:
        Dict mapping proxy_name -> SRCC value
    """
    print(f"\n{'='*60}")
    print(f"Live Proxy SRCC Evaluation: {dataset}")
    print(f"{'='*60}")

    gt = GTMLP(dataset)
    evaluator = NASBenchEvaluator(dataset, device=device)

    gt_aucs = gt.get_all_ground_truth_aucs()
    all_ids = list(gt_aucs.keys())
    random.shuffle(all_ids)
    if max_archs > 0:
        all_ids = all_ids[:max_archs]

    print(f"Evaluating {len(all_ids)} architectures...")

    if proxy_names is None:
        proxy_names = list(PROXY_EVALUATORS.keys())
    proxy_names_with_ptproxy = proxy_names + [PTPROXY_KEY]

    scores = {name: [] for name in proxy_names_with_ptproxy}
    gt_values = {name: [] for name in proxy_names_with_ptproxy}

    for i, arch_id in enumerate(all_ids):
        for proxy_name in proxy_names:
            try:
                score = evaluator.evaluate_proxy(proxy_name, arch_id)
                if math.isfinite(score):
                    scores[proxy_name].append(score)
                    gt_values[proxy_name].append(gt_aucs[arch_id])
            except Exception:
                pass

        try:
            pt_score, _ = evaluator.evaluate_ptproxy(arch_id)
            if math.isfinite(pt_score):
                scores[PTPROXY_KEY].append(pt_score)
                gt_values[PTPROXY_KEY].append(gt_aucs[arch_id])
        except Exception:
            pass

        if (i + 1) % 100 == 0:
            print(f"  Evaluated {i+1}/{len(all_ids)}...")

    results = {}
    for proxy_name in proxy_names_with_ptproxy:
        if len(scores[proxy_name]) < 50:
            print(f"  {proxy_display_name(proxy_name)}: too few valid scores ({len(scores[proxy_name])}), skipping")
            continue

        proxy_arr = np.array(scores[proxy_name])
        gt_arr = np.array(gt_values[proxy_name])
        mask = np.isfinite(proxy_arr) & np.isfinite(gt_arr)

        if mask.sum() < 50:
            continue

        srcc, pval = spearmanr(gt_arr[mask], proxy_arr[mask])
        results[proxy_name] = srcc
        display_name = proxy_display_name(proxy_name)
        print(f"  {display_name:25s}: SRCC = {srcc:+.4f}  (n={mask.sum()})")

    return results


# ============================================================
# --exp anytime
# ============================================================

# (shortest budget, longest budget, number of budgets) of Figure 3, in seconds, evenly spaced in log scale
FIGURE3_BUDGETS = {"frappe": (1, 9000, 7), "uci_diabetes": (1, 7200, 10), "criteo": (1, 90000, 6)}
FIGURE3_DIR = os.path.join(_PROJECT_ROOT, "run_outputs", "data", "nas_bench_tabular", "nas_ptnas")


def anytime_curve(dataset: str, device: str = "cpu", n_runs: int = 50):
    """Repeat the search for every budget of Figure 3 and save the pTNAS curve; run i uses seed i."""
    search = ProgressiveSearch(dataset, device)
    budgets = np.geomspace(*FIGURE3_BUDGETS[dataset])
    runs = []
    for seed in range(n_runs):
        rng = np.random.default_rng(seed)
        runs.append([search.run(budget, rng)[1] for budget in budgets])

    print(f"\n{dataset}: median validation AUC of {n_runs} runs")
    for budget, auc in zip(budgets, np.median(runs, axis=0)):
        M, K = search.coordinate(budget)
        print(f"  {budget / 60:8.2f} min  M={M:<6d} K={K:<5d} AUC={auc:.4f}")

    os.makedirs(FIGURE3_DIR, exist_ok=True)
    path = os.path.join(FIGURE3_DIR, f"ptnas_{dataset}.json")
    with open(path, "w") as f:
        json.dump({"sys_time_budget": (budgets / 60).tolist(), "sys_acc": runs}, f)
    print(f"  Saved: {path}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='NAS-Bench-Tabular Experiments')
    parser.add_argument('--exp', type=str, required=True,
                        choices=['srcc', 'ptproxy_srcc', 'live_srcc', 'progressive', 'anytime'],
                        help='Experiment to run')
    parser.add_argument('--dataset', type=str, default='frappe',
                        choices=['frappe', 'uci_diabetes', 'criteo', 'all'],
                        help='Dataset')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--max_archs', type=int, default=-1,
                        help='Max architectures to evaluate (-1=all)')
    parser.add_argument('--time_budget', type=float, default=100.0,
                        help='Time budget for progressive NAS (seconds)')
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    datasets = ['frappe', 'uci_diabetes', 'criteo'] if args.dataset == 'all' else [args.dataset]

    if args.exp == 'srcc':
        all_results = {}
        for ds in datasets:
            results = compute_srcc_all_proxies(ds, max_archs=args.max_archs)
            all_results[ds] = results
            if results:
                print(f"\n--- {ds} SRCC Summary ---")
                ranked = sorted(results.items(), key=lambda x: abs(x[1]), reverse=True)
                for name, srcc in ranked:
                    print(f"  {proxy_display_name(name):25s}: {srcc:+.4f}")
        if args.dataset == 'all':
            print_table1_aggregate(all_results)

    elif args.exp == 'ptproxy_srcc':
        for ds in datasets:
            compute_ptproxy_srcc(ds, max_archs=args.max_archs, device=args.device)

    elif args.exp == 'live_srcc':
        for ds in datasets:
            results = compute_live_proxy_srcc(
                ds, max_archs=args.max_archs if args.max_archs > 0 else 500,
                device=args.device)
            if results:
                print(f"\n--- {ds} Live SRCC Summary ---")
                ranked = sorted(results.items(), key=lambda x: abs(x[1]), reverse=True)
                for name, srcc in ranked:
                    print(f"  {proxy_display_name(name):25s}: {srcc:+.4f}")

    elif args.exp == 'progressive':
        for ds in datasets:
            progressive_nas(ds, time_budget=args.time_budget, device=args.device, seed=args.seed)

    elif args.exp == 'anytime':
        for ds in datasets:
            anytime_curve(ds, device=args.device)


if __name__ == "__main__":
    main()
