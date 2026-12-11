from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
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

nb = GaussianNB()

params = {
    "var_smoothing": [1e-12, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6]
}

rs = RandomizedSearchCV(
    estimator=nb,
    param_distributions=params,
    n_iter=7,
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