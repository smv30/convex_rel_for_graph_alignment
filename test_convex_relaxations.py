import os
import argparse
import numpy as np
import pandas as pd
from graph_simulation import generating_goe_matrices
from convex_relaxation_CVXPY import convex_relaxation_CVXPY
from time import time

parser = argparse.ArgumentParser()
parser.add_argument('-a', '--algorithm', type=int, default=1)
parser.add_argument('-s', '--sigma', type=float, default=0.1)
parser.add_argument('-n', '--n_nodes', type=int, default=500)
parser.add_argument('-r', '--repeat', type=int, default=0)
args = parser.parse_args()
alg = args.algorithm
sigma = args.sigma
n_nodes = args.n_nodes
repeat = args.repeat

A, B, pistar = generating_goe_matrices(n = n_nodes,
                                           sigma=sigma,
                                           seed_multiplier=repeat
                                           )

start = time()
Pi_tilde, Pi_tilde_DS = convex_relaxation_CVXPY(
    A, B, n=n_nodes, relaxation_type=alg, regularizer=0.2)
end = time()
frac_matched_vertices = np.sum(Pi_tilde * pistar) / n_nodes
error = np.linalg.norm(Pi_tilde_DS - pistar)
results_folder = os.path.join(os.getcwd(), "sim_results")
if not os.path.exists(results_folder):
    os.makedirs(results_folder)
pd.DataFrame({
    "Algorithm": [alg],
    "n_nodes": [n_nodes],
    "sigma": [sigma],
    "repeat": [repeat],
    "time_to_solve_min": [int((end - start) / 60)],
    "frac_of_matched_vertices": [frac_matched_vertices],
    "error": [error],
}).to_csv(f"{results_folder}/{alg}_{n_nodes}_{sigma}_{repeat}.csv")

combined_array = np.hstack((Pi_tilde, Pi_tilde_DS))

print(f"frac of matched vertices for algorithm {alg} is {frac_matched_vertices}")
print(f"\nelapsed time: {end - start}\n")
