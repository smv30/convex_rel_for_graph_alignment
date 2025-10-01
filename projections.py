import cvxpy as cp


def hungarian_projection(n, P_f):
    X = cp.Variable((n, n), boolean=True)
    objective = cp.Minimize(-cp.trace(P_f @ X.T))
    constraints = [
        cp.sum(X, axis=1) == 1,
        cp.sum(X, axis=0) == 1
    ]
    prob = cp.Problem(objective, constraints)
    result = prob.solve()
    return X.value