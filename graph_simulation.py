import numpy as np

def generating_goe_matrices(n, sigma, seed_multiplier=None):
    if seed_multiplier is not None:
        seed = int(n * sigma * seed_multiplier)
    else:
        seed = int(n * sigma)
    # seed = np.random.randint(0, 1000)  # Utilisez une plage appropriée pour vos besoins
    np.random.seed(seed)  # Set a fixed seed for reproducibility

    # Generate the base matrix A
    A = np.random.normal(0, 1/np.sqrt(n), size=(n, n))  # Off-diagonal
    A += np.diag(np.random.normal(0, 1/np.sqrt(n), size=n))  # Diagonal
    A = (A + A.T) / 2  # Make A symmetric

    # Generate a second matrix Z with the same distribution as A
    Z = np.random.normal(0, 1/np.sqrt(n), size=(n, n))
    Z += np.diag(np.random.normal(0, 1/np.sqrt(n), size=n))
    Z = (Z + Z.T) / 2  # Make Z symmetric

    # Construct B as specified
    B = A + sigma * Z

    pi_star = np.random.permutation(np.eye(n))  # Random permutation matrix
    # pi_star = np.identity(n)

    # # Apply permutation to matrix B
    B = pi_star.T @ B @ pi_star

    return A, B, pi_star
 
def initial_objective_function(D, A, B):
    return np.linalg.norm(A - D.T @ B @ D)**2