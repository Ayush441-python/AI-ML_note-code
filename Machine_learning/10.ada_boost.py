from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

data = load_breast_cancer()


X = data.data
y = data.target

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=0, stratify=y
)

print(X_train.shape)
print(X_test.shape)

print("Everything is fine")

ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1, random_state=0),
    random_state=0
)


params = {
    "n_estimators": [50, 100, 150, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0, 1.5],
    "estimator__max_depth": [1, 2, 3],
    "estimator__min_samples_split": [2, 5, 10],
    "estimator__min_samples_leaf": [1, 2, 4]
    }

rs = RandomizedSearchCV(
    estimator=ada,
    param_distributions=params,
    n_iter=20,
    cv=4,
    scoring="accuracy",
    random_state=0,
    n_jobs=-1
)

rs.fit(X_train, y_train)

print("Best Parameters:", rs.best_params_)
print("Best CV Accuracy:", rs.best_score_)

best_model = rs.best_estimator_

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Test Precision:", precision_score(y_test, y_pred))
print("Test Recall:", recall_score(y_test, y_pred))
print("Test ROC AUC:", roc_auc_score(y_test, y_prob))

