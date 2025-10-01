import numpy as np
import cvxpy as cp
from projections import hungarian_projection
from sim_metadata import ConvexRelaxationType

def apply_M_to_X(A, B, X):
    """
    A and B are the original matrices.
    X_vec is a vector of length n**2.
    """

    sum_A = A @ X 
    sum_B = X @ B  

    result = sum_A - sum_B

    return result      

def convex_relaxation_CVXPY(A, B, n, relaxation_type, regularizer=None):
    
    X = cp.Variable((n, n))
    M_X = apply_M_to_X(A, B, X)  # M @ X is computed directly from matrices

    fun = cp.norm(M_X, "fro") ** 2  # Frobenius norm squared

    if relaxation_type == ConvexRelaxationType.GRAMPA.value:
        fun += regularizer * cp.norm(X, "fro") ** 2  # Frobenius norm of X squared

    objective = cp.Minimize(fun)
    if relaxation_type == ConvexRelaxationType.BIRKHOFF.value:
        constraints = [
            X >= 0,                   
            cp.sum(X, axis=1) == 1,              # Sum of each row = 1
            cp.sum(X, axis=0) == 1               # Sum of each column = 1
        ]
    elif relaxation_type == ConvexRelaxationType.SIMPLEX.value:
        constraints = [
            X >= 0,            
            cp.sum(X) == n,                      # Sum of all entries = n
        ]
    elif relaxation_type == ConvexRelaxationType.ROW_AND_COLUMN_SUMS.value:
        constraints = [
            cp.sum(X, axis=1) == 1,              # Sum of each row = 1
            cp.sum(X, axis=0) == 1               # Sum of each column = 1
        ]
    elif relaxation_type == ConvexRelaxationType.GRAMPA.value:
        constraints = [
            cp.sum(X) == n,                      # Sum of all entries = n
        ]
    else:
        raise ValueError("No such convex relaxation exists")
    prob = cp.Problem(objective, constraints)
    result = prob.solve(solver='SCS', use_indirect=True)
    Pi_tilde_DS = X.value
    Pi_tilde = hungarian_projection(n, Pi_tilde_DS)

    return Pi_tilde, Pi_tilde_DS
