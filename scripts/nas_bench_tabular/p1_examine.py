"""
Generate the data of Figure 11: the filtering phase alone, without refinement.

Evolutionary search (EA) guided by pTProxy on NAS-Bench-Tabular. After each explored architecture it
records the highest pTProxy score so far and the validation AUC of the architecture with that score.
Scores and AUCs are read from the benchmark. The AUC is the one after the full training of each
dataset: 14 epochs (Frappe), 1 epoch (UCI Diabetes), 10 epochs (Criteo).

Output:
    run_outputs/data/nas_bench_tabular/nas_p1_examine/re_{dataset}_-1_12_auc.json
    run_outputs/data/nas_bench_tabular/nas_p1_examine/re_{dataset}_-1_12_score.json

Usage:
    cd pTNAS
    PYTHONPATH=src python scripts/nas_bench_tabular/p1_examine.py --dataset frappe
    PYTHONPATH=src python scripts/nas_bench_tabular/p1_examine.py --dataset all
"""

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from search_space.nas_bench_mlp import NASBenchTabularSpace
from utils.query_api import load_search_arrays

FULL_EPOCHS = {"frappe": 14, "uci_diabetes": 1, "criteo": 10}

TOTAL_RUNS = 50
TOTAL_EXPLORE = {"frappe": 5000, "uci_diabetes": 5000, "criteo": 2000}
POPULATION_SIZE = 10
SAMPLE_SIZE = 3


def run_one_ea(space, score_of, auc_of, total_explore):
    """Return the AUC of the highest-scoring architecture and its score, after each explored architecture."""
    population = collections.deque(maxlen=POPULATION_SIZE)
    best = None
    auc_values, score_values = [], []

    for _ in range(total_explore):
        if len(population) < POPULATION_SIZE:
            arch_id = space.random_architecture_id()
        else:
            parent = max(random.sample(list(population), SAMPLE_SIZE), key=score_of.get)
            arch_id = space.mutate_architecture(parent)
        population.append(arch_id)

        if best is None or score_of[arch_id] > score_of[best]:
            best = arch_id
        auc_values.append(auc_of[best])
        score_values.append(score_of[best])

    return auc_values, score_values


def run_p1_examine(dataset, seed=42):
    layers, valid_auc, scores = load_search_arrays(dataset)
    arch_ids = ["-".join(map(str, row)) for row in layers.tolist()]
    score_of = dict(zip(arch_ids, scores.tolist()))
    auc_of = dict(zip(arch_ids, valid_auc[:, FULL_EPOCHS[dataset] - 1].tolist()))
    space = NASBenchTabularSpace(dataset)

    explored = list(range(1, TOTAL_EXPLORE[dataset] + 1))
    result_auc = {"explored_arch": [explored] * TOTAL_RUNS, "achieved_value": []}
    result_score = {"explored_arch": [explored] * TOTAL_RUNS, "achieved_value": []}

    for run_id in range(TOTAL_RUNS):
        random.seed(seed + run_id)
        aucs, best_scores = run_one_ea(space, score_of, auc_of, len(explored))
        result_auc["achieved_value"].append(aucs)
        result_score["achieved_value"].append(best_scores)

    return result_auc, result_score


def main():
    parser = argparse.ArgumentParser(description='Generate the data of Figure 11')
    parser.add_argument('--dataset', type=str, default='all',
                        choices=['frappe', 'uci_diabetes', 'criteo', 'all'])
    parser.add_argument('--output_dir', type=str,
                        default=os.path.join('run_outputs', 'data', 'nas_bench_tabular', 'nas_p1_examine'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    datasets = ['frappe', 'uci_diabetes', 'criteo'] if args.dataset == 'all' else [args.dataset]

    for ds in datasets:
        result_auc, result_score = run_p1_examine(ds, seed=args.seed)
        for name, result in [("auc", result_auc), ("score", result_score)]:
            path = os.path.join(args.output_dir, f"re_{ds}_-1_12_{name}.json")
            with open(path, 'w') as f:
                json.dump(result, f)
            print(f"Saved: {path}")


if __name__ == "__main__":
    main()
