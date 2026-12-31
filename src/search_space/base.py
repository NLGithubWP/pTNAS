"""Base class of the pTNAS search spaces, with the mutation and crossover used by the evolutionary search."""

import random
from abc import ABC
from typing import List, Tuple


class BaseSearchSpace(ABC):
    """An architecture is a list of layer (or block) widths. Subclasses define the two lists of choices."""

    blocks_choices_large: List[int] = []   # number of layers / blocks
    channel_choices_large: List[int] = []  # width of each layer / block

    @classmethod
    def mutate_architecture(cls, architecture: List[int], mutation_rate: float = 0.3) -> List[int]:
        """
        With probability `mutation_rate`, change the width of one layer, insert a layer, or delete a layer.

        Args:
            architecture: layer widths
            mutation_rate: probability of applying a mutation

        Returns:
            Mutated copy of the architecture
        """
        mutated = architecture.copy()
        if not mutated or random.random() >= mutation_rate:
            return mutated

        operations = ["change_width"]
        if len(mutated) < max(cls.blocks_choices_large):
            operations.append("insert_layer")
        if len(mutated) > min(cls.blocks_choices_large):
            operations.append("delete_layer")

        operation = random.choice(operations)

        if operation == "change_width":
            idx = random.randrange(len(mutated))
            choices = [c for c in cls.channel_choices_large if c != mutated[idx]]
            mutated[idx] = random.choice(choices or cls.channel_choices_large)
        elif operation == "insert_layer":
            insert_idx = random.randint(0, len(mutated))
            mutated.insert(insert_idx, random.choice(cls.channel_choices_large))
        else:  # delete_layer
            delete_idx = random.randrange(len(mutated))
            del mutated[delete_idx]

        return mutated

    @classmethod
    def crossover_architectures(cls, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """
        Create two children from two parents.

        Parents of the same depth: single-point crossover. Parents of different depths: one child per
        depth, and each width is taken at random from the parents that have this layer.
        """
        def build_mixed_child(target_len: int) -> List[int]:
            child = []
            for i in range(target_len):
                candidates = []
                if i < len(parent1):
                    candidates.append(parent1[i])
                if i < len(parent2):
                    candidates.append(parent2[i])
                child.append(random.choice(candidates))
            return child

        if len(parent1) != len(parent2):
            target_lengths = [len(parent1), len(parent2)]
            random.shuffle(target_lengths)
            return build_mixed_child(target_lengths[0]), build_mixed_child(target_lengths[1])

        if len(parent1) <= 1:
            return parent1.copy(), parent2.copy()
        crossover_point = random.randint(1, len(parent1) - 1)

        child1 = parent1[:crossover_point] + parent2[crossover_point:]
        child2 = parent2[:crossover_point] + parent1[crossover_point:]

        return child1, child2
