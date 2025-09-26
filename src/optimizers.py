import numpy as np

def _clip(x, lb, ub):
    return np.minimum(np.maximum(x, lb), ub)

class GreyWolfOptimizer:
    def __init__(self, obj_fn, lb, ub, dim, pop=20, iters=50):
        self.obj_fn, self.lb, self.ub, self.dim, self.pop, self.iters = obj_fn, np.array(lb), np.array(ub), dim, pop, iters

    def _init_pop(self):
        return self.lb + (self.ub - self.lb) * np.random.rand(self.pop, self.dim)

    def run(self):
        pop = self._init_pop()
        scores = np.array([self.obj_fn(ind) for ind in pop])
        idx = np.argsort(scores)
        alpha = pop[idx[0]]
        alpha_score = scores[idx[0]]
        for t in range(self.iters):
            a = 2*(1-t/self.iters)
            for i in range(self.pop):
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A, C = 2*a*r1 - a, 2*r2
                D = np.abs(C*alpha - pop[i])
                X = alpha - A*D
                pop[i] = _clip(X, self.lb, self.ub)
            scores = np.array([self.obj_fn(ind) for ind in pop])
            idx = np.argsort(scores)
            alpha, alpha_score = pop[idx[0]], scores[idx[0]]
        return alpha, alpha_score
