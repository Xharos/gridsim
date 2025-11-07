"""
This module provides a simulation framework for testing microgrid operations over a given time period.
It uses specified algorithms and configurations to process traffic data and simulate scenarios.

Functions:
    - simulate(start: datetime, stop: datetime, debug: bool, nb_chargers: int, algo: Algorithms) -> list:
      Simulates the microgrid behavior using the specified algorithm, debug mode, and configuration.

Dependencies:
    - `read_traffic_vector` from `grid.csv`: Reads the traffic dataset for the specified time range.
    - `Algorithms` from `grid.solver`: Enumeration representing the supported algorithms.
    - `lin_prog_solver`: Linear programming solver for the microgrid simulation.

Example Usage:
    >>> from datetime import datetime
    >>> from grid.solver import Algorithms
    >>> result = simulate(
    ...     start=datetime(2019, 1, 1),
    ...     stop=datetime(2024, 2, 8),
    ...     debug=True,
    ...     nb_chargers=4,
    ...     algo=Algorithms.LIN_PROG
    ... )
    >>> print(result)
"""

from datetime import datetime

from grid.csv import CSVFile, read_linprog_vector, read_traffic_vector
from grid.solver import ai_dataset, ai_eval, Algorithms, ddpg_solver, lin_prog_solver, mpc_solver, rb_solver, sac_solver, td3_solver
from grid.utils import *


def simulate(start: datetime, stop: datetime, debug: bool, nb_chargers: int, algo: "Algorithms", save: bool = False, seed: datetime = datetime(2019, 1, 1), save_name: str = None) -> list:
    """
    Simulates the microgrid operations for a given time range using the specified algorithm.

    Args:
        start (datetime): The start time of the simulation.
        stop (datetime): The stop time of the simulation.
        debug (bool): Whether to enable debug mode for additional output.
        nb_chargers (int): The number of 150 kW chargers in the simulation.
        algo (Algorithms): The algorithm to use for the simulation.
        save (bool): Whether to save the simulation results or not.
        seed (datetime): The seed for the simulation.
        save_name (str): The name of the agent zip file.

    Returns:
        list: The simulation results, as computed by the specified algorithm.

    Raises:
        SystemExit: If the dataset is insufficient (less than one full day) or if the solver is unsupported.
    """
    print("|-------------------------------------------------------------------------------")
    print(f"| Starting to simulate the problem with {algo.description}")
    print(f"| ↪ From {start}")
    print(f"| ↪ To   {stop}")
    print(f"| ↪ With a time step of 1 minute")
    print(f"| ↪ With {nb_chargers} {POWER_CHARGING_THRESHOLD} kW chargers")
    if save:
        print(f"| ↪ Saving the simulation results")
    print("|")

    if algo == Algorithms.AI_DATASET or algo == Algorithms.MPC or algo == Algorithms.RB or algo == Algorithms.AI_DDPG or algo == Algorithms.AI_DDPG_EVAL or algo == Algorithms.AI_SAC or algo == Algorithms.AI_SAC_EVAL or algo == Algorithms.AI_TD3 or algo == Algorithms.AI_TD3_EVAL:
        print(f"| Reading RL_DATASET.csv....")
        data = read_linprog_vector(CSVFile.LIN_PROG_SOL)
        print(f"| ↪ Done")
        if algo != Algorithms.MPC:
            print(f"| Slice dictionary....")
            data = {k: v for k, v in data.items() if start <= k <= stop}
            print(f"| ↪ Done")
    else:
        print(f"| Reading DATASET.csv....")
        data = read_traffic_vector(start, stop)
        print(f"| ↪ Done")
        print(f"| Slice dictionary....")
        data = {k: v for k, v in data.items() if start <= k <= stop}
        print(f"| ↪ Done")

    if len(data) <= 60 * 24:
        print(f"| ⚠ Data length is less than one full day!")
        exit(1)

    if algo == Algorithms.AI_DATASET:
        print(f"| Training microgrid with {Algorithms.AI_DATASET.description}....")
        ai_dataset.generate(data, start, stop, debug, nb_chargers, save)
        result = None
        print(f"| ↪ Done")
    elif algo == Algorithms.LIN_PROG:
        print(f"| Solving microgrid with {Algorithms.LIN_PROG.description}....")
        result = lin_prog_solver.solve(data, start, stop, debug, nb_chargers)
        print(f"| ↪ Done")
    elif algo == Algorithms.RB:
        print(f"| Solving microgrid with {Algorithms.RB.description}....")
        result = rb_solver.solve_rule_based(data, start, stop, debug)
        print(f"| ↪ Done")
    elif algo == Algorithms.MPC:
        print(f"| Solving microgrid with {Algorithms.MPC.description}....")
        result = mpc_solver.solve(data, start, stop, debug, nb_chargers)
        print(f"| ↪ Done")
    elif algo == Algorithms.AI_DATASET_GEN:
        print(f"| Generating microgrid solutions with {Algorithms.AI_DATASET_GEN.description}....")
        ai_dataset.generate(data, start, stop, debug, nb_chargers, save)
        result = None
        print(f"| ↪ Done")
    elif algo == Algorithms.AI_DDPG:
        print(f"| Simulating microgrid with {Algorithms.AI_DDPG_EVAL.description}....")
        result = ddpg_solver.train_sb3_ddpg(data)
        print(f"| ↪ Done")
    elif algo == Algorithms.AI_DDPG_EVAL:
        print(f"| Simulating microgrid with {Algorithms.AI_DDPG_EVAL.description}....")
        result = ai_eval.eval_sb3(data, seed, algo, save_name)
        print(f"| ↪ Done")
    elif algo == Algorithms.AI_SAC:
        print(f"| Training microgrid with {Algorithms.AI_SAC.description}....")
        sac_solver.train_sb3_sac(data)
        result = None
        print(f"| ↪ Done")
    elif algo == Algorithms.AI_SAC_EVAL:
        print(f"| Simulating microgrid with {Algorithms.AI_SAC_EVAL.description}....")
        result = ai_eval.eval_sb3(data, seed, algo, save_name)
        print(f"| ↪ Done")
    elif algo == Algorithms.AI_TD3:
        print(f"| Training microgrid with {Algorithms.AI_TD3.description}....")
        td3_solver.train_sb3_td3(data)
        result = None
        print(f"| ↪ Done")
    elif algo == Algorithms.AI_TD3_EVAL:
        print(f"| Simulating microgrid with {Algorithms.AI_TD3_EVAL.description}....")
        result = ai_eval.eval_sb3(data, seed, algo, save_name)
        print(f"| ↪ Done")
    else:
        print(f"| ⚠ Solver {algo} not supported...")
        exit(1)

    return result
