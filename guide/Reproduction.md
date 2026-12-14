# From the README to the website

[README](../README.md)  
[Run All notebook](../PeakHour.ipynb)  
[Streamlit application](../app/app.py)  
[Live website](https://peakhour-8xygsmzn52kcwurpq7p2ck.streamlit.app/)

This guide follows Mac run `a366510c3fef` from 27 November 2026. The notebook recreates the experiment in a new directory. The Streamlit launchers open the saved network so you can check the presentation without fitting any models.

## Follow a prediction

### Where did the counts come from?

[Stage 2](../model/stage2_audit.py) reads the City snapshot and checked workbook. [Stage 3](../model/stage3_protocol.py) rebuilds each dated split.

### Which variables reach the estimator?

[forecast.py](../model/forecast.py), functions `calendar`, `matrix` and `predict`. The model bundle contains the learned preprocessing, names and column order.

### How does the network learn?

[Stage 5](../model/stage5_fit.py) supplies the architecture, input and target scalers. [Parameter notes](Parameters.md) explain the settings and stopping signal.

### Why can scoring read observed counts?

[Stage 6 comparison](../model/stage6_validate.py) uses actual validation counts for error measurement. Stage 8 follows the same procedure for the test period. The weekly reference can look back only at completed intervals. The candidates receive the feature matrix alone.

### When is the model locked?

[Stage 8](../model/stage8_final.py) runs `freeze`, `evaluate`, then `export`. It checks file hashes before scoring and exporting.

### How do the shop recommendations arise?

[Stage 7](../model/stage7_scenarios.py) constructs a reference profile, applies opening times and evaluates complete windows. [The report builder](../tools/evaluate.py) joins the exported scores to street and weather rows. The [Streamlit interface](../app/app.py) uses the [prediction and ranking functions](../app/engine.py) to present the three best eligible windows.

## Which date should I choose?

1. Select the forecast issued on 23 November 2026. The input was available at 04:03:53 Zürich time, before the simulated 05:00 issue. It covers 24 to 30 November.
2. The Mac run took place on 27 November 2026. This demonstrates what the system can calculate using inputs available on the 23rd. It does not show that a live forecast was published that Monday.
3. In Stores, choose Sprüngli and Action planner. Choose Saturday 28 November, set the duration to three hours and compare a tasting with flyers. The app labels historical forecasts as expired. This is expected.

### What the shop manager sees

    Open window      Average store index   Predicted street total
    13:00 to 16:00                 76.10                    9,018
    14:00 to 17:00                 75.10                    9,883
    15:00 to 18:00                 69.52                   10,084

These are the three windows compared in the pitch. The action planner displays up to three eligible windows. They can overlap. Tasting ranks by mean index. Flyers rank by summed pedestrians. In the first window, the full precision Süd forecasts are approximately 2,578.41, 3,010.73 and 3,429.09. The display rounds after aggregation. Closing times are exclusive.

[Street forecasts](../saved/a366510c3fef/08_final/website_2026-11-23/street.csv)  
[Sprüngli hourly index](../saved/a366510c3fef/08_final/website_2026-11-23/spruengli_scenarios.csv)  
[All windows](../saved/a366510c3fef/08_final/website_2026-11-23/three_hour_windows.csv)

## How Streamlit gets a weekly forecast

The [scheduled workflow](../.github/workflows/forecast.yml) runs on Mondays at 05:12, 06:12 and 07:12 Zürich time. GitHub may delay a scheduled start. The [refresh script](../app/refresh.py) checks for the dated issue first. If it exists, the job validates it and stops. Otherwise the job fetches temperature and weather symbols from MeteoSwiss and checks that the complete input was available by 05:00.

The job checks predictions for seven local days at all three sites and verifies that the Sprüngli profile is usable. A normal week contains 504 hourly predictions. A clock change can produce 501 or 507. Only a successful check can publish a new [weather file](../weather/). The job leaves the network unchanged.

Streamlit reads the chosen weather issue, calendar and [saved network](../runtime/street_model.joblib). The app computes the forecasts locally. The newest available week opens first. Select the issue from 23 November to reproduce the presentation. Sprüngli offers indoor and outdoor activities. Coop City and Swatch use outdoor rankings.

The [local launcher](../website.py) requires Python 3.12. It prepares its own environment from [requirements.txt](../requirements.txt). On Streamlit Community Cloud the entry point is [app.py](../app/app.py). A hosted app follows the repository selected when it is deployed. Running the notebook or opening the local website publishes nothing.

### How to check a forecast

The [release checks](../app/check_release.py) compare saved predictions, test the planner and calendar export, and exercise the clock changes. The [Developer view](../app/app.py) reports historical errors. Its rain group excludes holidays and observances. The [evaluation guide](Evaluation.md) explains why this matters.

## Reproduction and integrity

1. [peakhour.py](../peakhour.py) checks [package hashes](../checksums.json) and prepares a local Python 3.12 environment. [training.txt](../training.txt) lists the six recorded direct packages and the supporting dependencies. The model and website environments are separate because they require different versions of dateutil. To avoid inherited notebook state, stages execute in separate processes. Two OpenMP threads and one OpenBLAS thread limit compute. The kNN query itself requests two workers.
2. A new directory under `results` receives source, configuration and input data only. The runner omits existing split CSVs and the entire saved output tree from the training copy. A second Run All starts a separate directory. Keep the original folder intact when transferring the project.
3. The fitted model is chosen on validation and used for testing and export. The [report builder](../tools/evaluate.py) independently recomputes every MAE and RMSE from the case logs, verifies the winner and checks all street rows and base shop windows. At each stage there are 7 methods × (1 overall + 3 sites + 7 lead days + 21 site by lead groups) = 224 score rows. There are 448 across validation and test.
4. Review the current run in the Results.md tab in VS Code or below the final notebook cell in Jupyter. In GitHub Codespaces, open `Results.md` in the output folder listed in `results/launch.log`. This report uses the new predictions. The website and the saved files on GitHub continue to show the November model.

   For detailed checks, open `comparison.csv` for scores and differences, `case_breakdown.csv` for groups and `review.json` for numerical checks and shop windows. The report distinguishes exact score matches from differences at two decimal places. Platform or library differences can shift the last digits. A changed winner requires investigation.

5. The supplied [freeze extract](../saved/a366510c3fef/08_final/freeze_extract.json) preserves the original 35 input digests, model digest and feature order. Two Stage 5 comments and the Stage 8 status description were reworded for this teaching copy. The extract identifies the two corresponding copy hashes. No training, selection or scoring operation changed. Each new execution creates its own complete freeze. Stage 2 regenerates large intermediate audit tables, while the saved folder retains key reconciliation evidence.

The interpreter path in the [Mac record](../saved/a366510c3fef/01_environment/environment.json) describes the machine on 27 November. The runner resolves files relative to this folder. The raw workbook is checked by Stage 2. Stage 3 inventories the raw inputs. The freeze covers 35 inputs. The package checksum list covers 60 files. The launcher also compares the network used by Streamlit with the model digest in the freeze. Model files use joblib. Open only trusted model bundles.

### Why the weather labels differ across stages

The source audit describes the preparation of sensor targets. It does not build forecast features. Stages 5 and 6, and the retrospective test in Stage 8, explicitly join measured weather. The 3 April illustration in Stage 7 also uses measured weather. Only the website export uses [the archived forecast](../model/data/meteoswiss/2026-11-23.csv). A helper for a lag of 14 days exists in the source. None of the 21 model inputs uses that lag.

## Sources

[City of Zürich pedestrian counts](https://data.stadt-zuerich.ch/dataset/hystreet_fussgaengerfrequenzen). Stadtentwicklung, Präsidialdepartement, Stadt Zürich. Supplier hystreet.com GmbH. City snapshot dated 3 October 2026, Creative Commons Attribution. Includes observed sensor hour weather. The reviewed workbook records project decisions.

[City of Zürich school calendar](https://data.stadt-zuerich.ch/dataset/ssd_schulferien), [Canton of Zürich holidays](https://www.zh.ch/de/wirtschaft-arbeit/arbeitsbedingungen/arbeitssicherheit-gesundheitsschutz/arbeits-ruhezeiten/feiertage.html) and the included project calendar tables. Missing calendar coverage stops processing.

[MeteoSwiss local forecast data](https://opendatadocs.meteoswiss.ch/e-forecast-data/e4-local-forecast-data). The export uses one archived Zürich issue across the three sites.

Steiner and Hidalgo (2026) supplied synthetic shop profiles, opening hours and dated exceptions. The synthetic files contribute typical shop profiles only. No actual shop transaction or door count target is available.

[The sklearn library](https://scikit-learn.org/1.8/supervised_learning.html) supplies the estimators and preprocessing. pandas, NumPy, openpyxl, joblib and dateutil support data handling, persistence and calendar work. Course connections include chronological splitting (Lecture 2), model complexity (3), error measures (4), backpropagation (6) and regularisation (7).
