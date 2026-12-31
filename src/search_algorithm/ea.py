"""
Evolutionary search over a pTNAS search space, scored by a zero-cost proxy.
"""

import random
from typing import List, Tuple, Type

from search_space import BaseSearchSpace


def evolutionary_algorithm(
        model_class: Type[BaseSearchSpace],
        evaluate_func,
        population_size: int = 50,
        generations: int = 20,
        elite_size: int = 10,
        mutation_rate: float = 0.3,
) -> List[Tuple[List[int], float]]:
    """
    Run the evolutionary search and return the best architectures of all generations

    Args:
        model_class: Model class that inherits from BaseSearchSpace (e.g., PTNASMLP or PTNASResNet)
        evaluate_func: Callable function to evaluate architecture (arch: List[int]) -> float
        population_size: Size of population
        generations: Number of generations
        elite_size: Number of elite individuals to keep
        mutation_rate: Probability of mutation

    Returns:
        List of (architecture, score) tuples sorted by score
    """
    print("\n🧬 Running Evolutionary Algorithm")
    print(f"   Population size: {population_size}")
    print(f"   Generations: {generations}")
    print(f"   Elite size: {elite_size}")
    print(f"   Mutation rate: {mutation_rate}")

    assert generations > 0, "EA requires at least 1 generation"

    blocks_choices = model_class.blocks_choices_large
    channel_choices = model_class.channel_choices_large

    # Random initial population
    population = []
    for _ in range(population_size):
        num_blocks = random.choice(blocks_choices)
        arch = [random.choice(channel_choices) for _ in range(num_blocks)]
        population.append(arch)

    print(f"   Initialized population of {len(population)} architectures")

    best_individuals = []  # best (architecture, score) pairs of all generations

    for generation in range(generations):
        print(f"   Generation {generation + 1}/{generations}...")

        # Evaluate population
        current_scores = []
        for i, arch in enumerate(population):
            if (i + 1) % 10 == 0:
                print(f"     Evaluating {i + 1}/{len(population)}...")

            score = evaluate_func(arch)
            current_scores.append((arch, score))

        # Update the best individuals: remove duplicates, keep the top population_size.
        # Tuples are used because lists cannot be put in a set.
        best_individuals.extend(current_scores)
        best_individuals_tuples = [(tuple(arch), score) for arch, score in best_individuals]
        best_individuals_tuples = list(set(best_individuals_tuples))
        best_individuals_tuples.sort(key=lambda x: x[1], reverse=True)
        best_individuals_tuples = best_individuals_tuples[:population_size]
        best_individuals = [(list(arch), score) for arch, score in best_individuals_tuples]

        # The elite of this generation goes unchanged into the next one.
        current_scores.sort(key=lambda x: x[1], reverse=True)
        elite = [arch for arch, _ in current_scores[:elite_size]]
        new_population = elite.copy()

        # Fill up with children of two random elite parents: crossover, then mutation
        while len(new_population) < population_size:
            parent1 = random.choice(elite)
            parent2 = random.choice(elite)

            child1, child2 = model_class.crossover_architectures(parent1, parent2)

            child1 = model_class.mutate_architecture(child1, mutation_rate)
            child2 = model_class.mutate_architecture(child2, mutation_rate)

            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)

        population = new_population[:population_size]

        best_score = current_scores[0][1]
        print(f"     Best score: {best_score:.4f}")

    if best_individuals:
        print(f"   EA complete! Best score: {best_individuals[0][1]:.4f}")
        print(f"   Total individuals evaluated: {len(best_individuals)}")
    else:
        print("   EA complete! No evaluations performed.")

    return best_individuals
