from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import datasets


def load_builtin(name="iris", test_size=0.3, random_state=42):
    if name=="iris":
        data = datasets.load_iris()
    elif name=="wine":
        data = datasets.load_wine()
    elif name=="breast_cancer":
        data = datasets.load_breast_cancer()
    else:
        raise ValueError("unknown dataset")
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test
