import numpy as np
from sklearn.metrics import accuracy_score
from src.data_utils import load_builtin
from src.models import build_model, MODEL_DEFS
from src.optimizers import GreyWolfOptimizer


def run_experiment(dataset='iris', classifier='svm', iters=10):
    X_train, X_test, y_train, y_test = load_builtin(dataset)
    param_space = MODEL_DEFS[classifier]['space']
    lb, ub, names = [], [], []
    for k,v in param_space.items():
        lb.append(v[0])
        ub.append(v[1])
        names.append(k)

    def obj_fn(vec):
        params = {names[i]: vec[i] for i in range(len(names))}
        clf = build_model(classifier, params)
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        return 1 - accuracy_score(y_test, pred)

    opt = GreyWolfOptimizer(obj_fn, lb, ub, len(names), iters=iters)
    best_vec, best_score = opt.run()
    best_params = {names[i]: best_vec[i] for i in range(len(names))}
    print('Best Params:', best_params, 'Error:', best_score)
    return best_params, best_score

if __name__ == '__main__':
    run_experiment()
