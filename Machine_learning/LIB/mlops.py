import joblib
import os

import mlflow
import mlflow.sklearn

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

data = load_diabetes()

X = data.data
y= data.target


X_train, X_test, y_train , y_test = train_test_split(X, y, test_size=0.25, random_state=47)


models = {

    "Linear_Regression": LinearRegression(),

    "Random_Forest": RandomForestRegressor(
        n_estimators=500,
        max_depth=8,
        random_state=42
    ),
    "Gradient_Boosting": GradientBoostingRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=8,
        random_state=42
    )}
mlflow.set_experiment("Diabetes_Model_Comparsion")

print("MLflow Tracking URI:", mlflow.get_tracking_uri())


for name, model in models.items():

    with mlflow.start_run(run_name=name):

        model.fit(X_train,y_train)

        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)


        os.makedirs("models", exist_ok=True)

        if name == "Gradient_Boosting":
            joblib.dump(model, "models/model.pkl")

        model_info = mlflow.sklearn.log_model(
                    model,
                    name="diabetes_model",
                     skops_trusted_types=["sklearn.tree._tree.Tree"]
                )
        registered_name = f"Diabetes_{name}"

        mlflow.register_model(
            model_uri=model_info.model_uri,
            name=registered_name
        )

        mlflow.log_params(model.get_params())

        mlflow.log_metric("MSE", mse)
        mlflow.log_metric("MAE", mae)
        mlflow.log_metric("R2", r2)



        print("Model Training Completed!")

        print(f"\nModel: {name}")

        print("MSE:", mse)
        print("MAE:", mae)
        print("R2:", r2)