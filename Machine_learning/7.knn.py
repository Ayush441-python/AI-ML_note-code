from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

data = load_breast_cancer()

X = data.data
y = data.target

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=0, stratify=y
)

ss = StandardScaler()

X_train_scaler = ss.fit_transform(X_train)
X_test_scaler = ss.transform(X_test)

print(X_train_scaler.shape)
print(X_test_scaler.shape)

print("Everything is fine")

knn = KNeighborsClassifier()

params = {
    "n_neighbors": [3, 5, 7, 9, 11, 13, 15],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan", "minkowski"],
    "p": [1, 2]
}

rs = RandomizedSearchCV(
    estimator=knn,
    param_distributions=params,
    n_iter=20,
    cv=4,
    scoring="accuracy",
    random_state=0,
    n_jobs=-1
)

rs.fit(X_train_scaler, y_train)

print("Best Parameters:", rs.best_params_)
print("Best CV Accuracy:", rs.best_score_)

best_model = rs.best_estimator_

y_pred = best_model.predict(X_test_scaler)
y_prob = best_model.predict_proba(X_test_scaler)[:, 1]

print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Test Precision:", precision_score(y_test, y_pred))
print("Test Recall:", recall_score(y_test, y_pred))
print("Test ROC AUC:", roc_auc_score(y_test, y_prob))