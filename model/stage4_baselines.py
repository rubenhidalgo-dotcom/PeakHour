"""Fit two training-period references and define the operational last-week comparator."""
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from forecast import OUT, calendar, observations

FOLDER = OUT / '04_baselines'
FEATURES = ['location_id','hour','weekday','month']

def main():
    train = calendar(observations('train'))
    FOLDER.mkdir(parents=True,exist_ok=True)
    averages = train.groupby(['location_id','weekday','hour']).target_count.mean()
    averages.rename('historical_average').to_csv(FOLDER/'historical_means.csv')
    model = make_pipeline(OneHotEncoder(handle_unknown='ignore'), LinearRegression())
    model.fit(train[FEATURES], train.target_count)
    joblib.dump(model,FOLDER/'linear.joblib')
    print(f'{len(averages)} historical averages and one linear regression fitted on {len(train):,} site-hours.')

def linear_predictions(rows):
    model = joblib.load(FOLDER/'linear.joblib')
    return np.maximum(0, model.predict(rows[FEATURES]))

if __name__ == '__main__':
    main()
