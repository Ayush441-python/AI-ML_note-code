from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

data = load_diabetes()

X = data.data
y = data.target

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=0
)

ss = StandardScaler()

X_train_scaler = ss.fit_transform(X_train)
X_test_scaler = ss.transform(X_test)

print(X_train_scaler.shape)
print(X_test_scaler.shape)

print("Everything is fine")

ridge = Ridge()

params = {
    "alpha": [0.01, 0.1, 1, 10, 100],
    "fit_intercept": [True, False],
    "solver": ["auto", "svd", "cholesky", "lsqr", "sag"]
}

rs = RandomizedSearchCV(
    estimator=ridge,
    param_distributions=params,
    n_iter=10,
    cv=4,
    scoring="r2",
    random_state=0,
    n_jobs=-1
)

rs.fit(X_train_scaler, y_train)

print("Best Parameters:", rs.best_params_)
print("Best CV R2 Score:", rs.best_score_)

best_model = rs.best_estimator_

y_pred = best_model.predict(X_test_scaler)

print("Test MAE:", mean_absolute_error(y_test, y_pred))
print("Test MSE:", mean_squared_error(y_test, y_pred))
print("Test RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("Test R2 Score:", r2_score(y_test, y_pred))

####################################################################################################

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

data = load_diabetes()

X = data.data
y = data.target

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=0
)

ss = StandardScaler()

X_train_scaler = ss.fit_transform(X_train)
X_test_scaler = ss.transform(X_test)

print(X_train_scaler.shape)
print(X_test_scaler.shape)

print("Everything is fine")

lasso = Lasso(max_iter=10000)

params = {
    "alpha": [0.001, 0.01, 0.1, 1, 10, 100],
    "fit_intercept": [True, False],
    "selection": ["cyclic", "random"]
}

rs = RandomizedSearchCV(
    estimator=lasso,
    param_distributions=params,
    n_iter=10,
    cv=4,
    scoring="r2",
    random_state=0,
    n_jobs=-1
)

rs.fit(X_train_scaler, y_train)

print("Best Parameters:", rs.best_params_)
print("Best CV R2 Score:", rs.best_score_)

best_model = rs.best_estimator_

y_pred = best_model.predict(X_test_scaler)

print("Test MAE:", mean_absolute_error(y_test, y_pred))
print("Test MSE:", mean_squared_error(y_test, y_pred))
print("Test RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("Test R2 Score:", r2_score(y_test, y_pred))