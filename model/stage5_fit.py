"""Fit four newly initialised regressors using only the original training period."""
import json
import joblib
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from forecast import DATA, OUT, GROUPS, calendar, observations, matrix, model_path, digest
from weather_inputs import RAW_WEATHER, observed_weather

def main():
    # Read training counts and join calendar flags and measured site-hour weather.
    # Validation and test target counts are never loaded by this fitting stage.
    train = observed_weather(calendar(observations('train')))
    names = sorted(train.local_observance_name.dropna().unique())
    groups = (*GROUPS, 'weather')
    x = matrix(train, groups, names)

    # Specify one configuration per candidate before fitting. See the Stage 5 notes.
    # Scaling is fitted inside each pipeline using only these training rows.
    estimators = {
        'decision_tree': DecisionTreeRegressor(max_depth=14, min_samples_leaf=20, random_state=42),
        'knn': make_pipeline(StandardScaler(), KNeighborsRegressor(
            n_neighbors=20, weights='distance', algorithm='kd_tree', n_jobs=2)),
        'mlp': TransformedTargetRegressor(regressor=make_pipeline(
            StandardScaler(), MLPRegressor(hidden_layer_sizes=(64,32), activation='relu',
                solver='adam', max_iter=250, batch_size=256, random_state=42,
                early_stopping=True, validation_fraction=.1, n_iter_no_change=15)),
            transformer=StandardScaler()),
        # Standard gradient boosting uses shallow trees to fit successive corrections.
        # These are scikit-learn defaults plus a fixed seed, set before evaluation.
        # Each successive tree fits the loss gradient of the current ensemble.
        # warm_start=False starts a new ensemble on every fit.
        'gradient_boosting': GradientBoostingRegressor(
            loss='squared_error', n_estimators=100, learning_rate=0.1,
            max_depth=3, min_samples_leaf=1, random_state=42,
            warm_start=False, n_iter_no_change=None),
    }

    # Record inputs and settings before fitting so the run can be traced.
    folder = OUT/'05_fit'
    (folder/'models').mkdir(parents=True, exist_ok=True)
    paths = [DATA/RAW_WEATHER, DATA/'train.csv.gz', *sorted(DATA.glob('zurich_*.csv'))]
    record = dict(training_rows=len(x), columns=list(x),
                  inputs={str(p.relative_to(DATA)):digest(p) for p in paths},
                  models={}, parameters={},
                  selection='Lowest validation MAE, then RMSE, then model name')
    for name, model in estimators.items():
        # fit learns only from training features and their corresponding counts.
        print('Fitting', name, flush=True)
        model.fit(x, train.target_count)
        # Save the estimator with the exact feature order needed for prediction.
        bundle = dict(model=model, groups=groups, names=names, columns=list(x))
        joblib.dump(bundle, model_path(name), compress=3)
        record['models'][name] = digest(model_path(name))
        record['parameters'][name] = {k:v for k,v in model.get_params().items()
            if isinstance(v,(float,int,str,tuple,bool)) or v is None}
        print('Fitted', name, flush=True)
    # Stage 6 compares validation errors. Stage 8 freezes the choice before testing.
    (folder/'training_record.json').write_text(json.dumps(record, indent=2))

if __name__ == '__main__':
    main()
