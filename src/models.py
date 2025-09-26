from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

MODEL_DEFS = {
    'svm': {'constructor': SVC, 'space': {'C': (1e-3, 1e3), 'gamma': (1e-4, 1e1)}},
    'knn': {'constructor': KNeighborsClassifier, 'space': {'n_neighbors': (1, 30)}},
    'dt': {'constructor': DecisionTreeClassifier, 'space': {'max_depth': (1, 30)}},
    'rf': {'constructor': RandomForestClassifier, 'space': {'n_estimators': (10, 200)}},
    'lr': {'constructor': LogisticRegression, 'space': {'C': (1e-3, 1e3)}},
    'mlp': {'constructor': MLPClassifier, 'space': {'hidden_layer_sizes': (10, 200)}}
}

def build_model(name, params):
    Model = MODEL_DEFS[name]['constructor']
    return Model(**params)
