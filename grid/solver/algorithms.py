"""
This module defines the `Algorithms` enumeration, which represents various algorithms used in
different contexts. Each algorithm is associated with a unique code and a descriptive string.
The module also provides utility methods for interacting with the enumeration.

Classes:
    - Algorithms: An enumeration representing different algorithms with associated codes and descriptions.

Methods:
    - Algorithms.get_by_code(code: int): Retrieves an enumeration member by its code.

Example Usage:
    >>> algorithm = Algorithms.get_by_code(1)
    >>> print(algorithm)
    Algorithms.IA_DDPG
    >>> print(algorithm.description)
    deep deterministic policy gradient agent
"""

from enum import Enum


class Algorithms(Enum):
    """
    An enumeration that represents different algorithms, each associated with a unique code and description.

    Attributes:
        AI_DATASET: Represents a deep deterministic policy gradient agent.
        AI_DATASET_GEN: Represents the training phase of a deep deterministic policy gradient agent.
        LIN_PROG: Represents a linear programming algorithm.
    """

    AI_DATASET = (1, "dataset constitution", "dataset")
    LIN_PROG = (2, "linear programing", "lp")
    RB = (3, "rule based control", "rb")
    MPC = (4, "model predictive control", "mpc")
    AI_DATASET_GEN = (5, "linear programming to generate optimal solutions", "ia_gen")
    AI_DDPG = (6, "deep deterministic policy gradient agent", "ddpg")
    AI_DDPG_EVAL = (7, "deep deterministic policy gradient agent", "ddpg")
    AI_SAC = (8, "soft actor critic agent", "sac")
    AI_SAC_EVAL = (9, "soft actor critic agent", "sac")
    AI_TD3 = (10, "twin delayed deep deterministic agent", "td3")
    AI_TD3_EVAL = (11, "twin delayed deep deterministic agent", "td3")

    def __init__(self, code: int, description: str, alias: str):
        """
        Initializes an Algorithms enum member.

        Args:
            code (int): A unique integer code identifying the algorithm.
            description (str): A brief description of the algorithm.
            alias (str): A human-readable name of the algorithm.
        """
        self.code = code
        self.description = description
        self.alias = alias

    @classmethod
    def get_by_code(cls, code: int):
        """
        Retrieves an algorithm enum member by its unique code.

        Args:
            code (int): The code of the algorithm to retrieve.

        Returns:
            Algorithms: The corresponding algorithm enumeration member, or None if no match is found.
        """
        for algorithm in cls:
            if algorithm.code == code:
                return algorithm
        return None
