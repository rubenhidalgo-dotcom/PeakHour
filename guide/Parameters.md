# When did we make each decision?

[README](../README.md)  
[Eight stages](../PeakHour.ipynb)  
[Evaluation](Evaluation.md)

27 November 2026, run ‘a366510c3fef’. A fixed setting tells the algorithm how to learn. A learned quantity comes from fitting. The distinction matters when interpreting the validation win.

## Decision sequence

### Stages 1 to 2

Record software versions, apply the sensor rules and reconcile the reviewed workbook. [Environment](../saved/a366510c3fef/01_environment/environment.json) and [audit rules](../model/audit_rules.py)

### Stage 3

Assign the chronological periods, issue time, horizon, evaluation hours and fallback rules. [Protocol](../saved/a366510c3fef/03_protocol/protocol.json)

### Stage 4

Define three benchmarks. Estimate the historical averages and fit the linear regression on the training period. [Baselines](../model/stage4_baselines.py)

### Stage 5

Supply one configuration per family before calling `fit`. Fit on historical training counts. [Constructors, lines 17 to 54](../model/stage5_fit.py) and [full settings](../saved/a366510c3fef/05_fit/training_record.json)

### Stage 6

Compare the four fitted candidates by overall validation MAE. Break ties by RMSE, then model name. [Selection](../model/stage6_validate.py) and [decision](../saved/a366510c3fef/06_validation/selection.json)

### Stage 7

Apply fixed scenario assumptions to the selected street predictions. [Settings](../model/config.json) and [scenario code](../model/stage7_scenarios.py)

### Stage 8

Freeze, test, then export with archived forecast inputs. No change of winner after test scoring. [Final stage](../model/stage8_final.py)

## How to read the settings

The sequence shows where each setting enters the pipeline. “Manual” below means the value was specified explicitly. Each explanation gives a practical benefit and a limitation. No search established an optimal depth, neighbourhood size, architecture or batch size.

## Stages 2 to 3: What counts as an example?

One observation is a UTC timestamp and location. Calendar features use `Europe/Zurich`. From 3 March 2022 we use IDs 329 (Mitte), 330 (Süd) and 331 (Nord). The City identifies unreliable earlier readings. The two inclusive Nord exclusions are 14 September to 23 December 2022 and 3 March to 21 September 2023. Six consecutive measured zeros trigger review. This threshold flags a suspicious run without automatically treating zero as an outage. The reviewed workbook determines which eligible rows remain. See [the reconciliation](../model/stage2_audit.py).

### Train

3 Mar 2022 to 31 Dec 2024 inclusive, with 66,873 observations. Fit baseline statistics, preprocessing and four candidates.

### Validate

1 Jan to 30 Sep 2025 inclusive, with 19,653 observations. Choose among the four fitted candidates.

### Test

1 Oct 2025 to 2 Oct 2026 inclusive, with 26,354 observations. Score the frozen comparison.

These are fixed project periods. Daily issues occur at 05:00 Zürich time for the next seven complete local days. Only starts from 05:00 through 22:00 inclusive enter the error measures. All training hours are available for fitting. Issue grids respect clock changes. See [forecast.py, lines 14 to 20 and 68 to 97](../model/forecast.py).

## Stage 4: Three benchmarks

### Historical mean

Mean training count by `location_id, weekday, hour`. The 504 cells allow a different Saturday rush at each site. If a cell is missing, use its site’s training mean. This smooths exceptional days and overlooks weather.

See `stage4_baselines.py` 15 to 16 and `forecast.py` 88 to 90.

### Last week

Same site and local hour seven days earlier. A one hour interval must have ended at or before issue time. Publication delay is assumed to be zero. Otherwise use the historical mean. Atypical weeks propagate and a real publication delay would reduce availability.

See `forecast.py` 19 and 91 to 97.

### Additive linear

Create indicator columns for `location_id, hour, weekday, month`. `handle_unknown='ignore'` avoids a failure on an unseen category by zeroing the affected block. `LinearRegression()` has no supplied estimator arguments. Floor predictions at zero. The 46 indicator columns capture separate effects, without interactions between site and hour or weather.

See `stage4_baselines.py` 10, 17 to 18 and 24.

## Stage 5: Common inputs

The line numbers for the four candidates refer to [stage5_fit.py](../model/stage5_fit.py). The [training record](../saved/a366510c3fef/05_fit/training_record.json) includes inherited defaults and fitted properties.

The [matrix builder](../model/forecast.py) supplies 21 columns to every candidate. Five calendar terms are hour, weekday, month, day of year and weekend (weekday ≥ 5). Three flags identify the sensor. Temperature in °C and seven flags encode clear, partly cloudy, cloudy, rain, snow, fog and wind. School vacation and public holiday add two flags. Three named observances come from training dates only. They are Berchtoldstag, Knabenschiessen and Sechseläuten.

[Weather processing](../model/weather_inputs.py) strips day and night suffixes and rejects missing or unmapped weather. No pedestrian lag or synthetic shop field enters the four models. Calendar numbers place December far from January in Euclidean distance. The 66,873 training counts span 0 to 16,481 with a median of 896. Squared loss gives rare large misses more influence than the MAE used for selection. All four predictions are returned to pedestrian units and clipped at zero.

### Decision tree: line 25

A split can identify an interaction such as a busy Saturday afternoon at Mitte. Each leaf predicts the training mean for its group.

`max_depth=14`  
Manual. Allows chained splits across site, calendar and weather. A deeper tree can memorise atypical hours. The fitted tree reached 14.

`min_samples_leaf=20`  
Manual. Every leaf averages at least 20 examples. This limits sensitivity to one exceptional target and can smooth rare events. Of 1,574 leaves, 253 reached this minimum.

`random_state=42`  
Fixed for repeatability of split ordering and ties. The seed controls randomness during fitting.

The split criterion inherits squared error. The depth and minimum leaf size both limit the fitted tree.

### Nearest neighbours: lines 26 to 27

The model keeps the training examples and looks for similar hours. It inherits Euclidean distance through Minkowski `p=2`.

`StandardScaler()`  
Explicit preprocessing with default centring and scaling. Training statistics stop day of year from dominating temperature. Standardisation can give rare binary flags disproportionate influence.

`n_neighbors=20`  
Manual. More smoothing than the default five, at the cost of using some less similar hours in a space with 21 dimensions.

`weights='distance'`  
Manual. Closer observations count more. Exact matches take priority. A close but unusual case can dominate. The weighting rule is fixed.

`algorithm='kd_tree'`  
Manual computational setting. The tree indexes examples for lookup. With 21 inputs, it can still need to examine many observations.

`n_jobs=2`  
Two workers for neighbour queries. A computational limit with no intended effect on the prediction rule.

### Feedforward neural network: lines 28 to 32

The network maps 21 inputs through 64 and 32 hidden units to one output. Training learns 3,521 weights and biases. Forward prediction produces a scaled count, backpropagation computes gradients and Adam updates the weights.

`regressor=make_pipeline(StandardScaler(), MLPRegressor(...))`  
The fitted input scaler centres and scales the 21 columns. This eases optimisation when variables use different units.

`transformer=StandardScaler()`  
`TransformedTargetRegressor` standardises the target before fitting and inverts the transformation for prediction. Improves numerical conditioning. Exceptional counts still affect the squared loss.

`hidden_layer_sizes=(64,32)`  
Manual. The first layer combines time, weather and place. The narrower second layer limits capacity. Stage 5 sets both widths before fitting. Stage 6 compares the four fitted models.

`activation='relu'`  
Explicit default match. Negative hidden inputs become zero, allowing nonlinear interactions. Some units may remain inactive.

`solver='adam'`  
Explicit default match. Adapts gradient updates parameter by parameter, with extra optimiser state.

`max_iter=250`  
Manual ceiling in epochs. Allows time to converge but limits compute. This run stopped at 153.

`batch_size=256`  
Manual. Up to 256 examples per update balances gradient variation and throughput. With 60,185 update rows that gives 236 batches per epoch.

`random_state=42`  
Fixes initialisation, shuffling and the internal split. One seed cannot measure seed sensitivity.

`early_stopping=True`  
Explicit regularisation. Retain weights with the best internal validation R² to limit overfitting. The internal sample reduces the rows available for weight updates.

`validation_fraction=0.1`  
Explicit default match. A random holdout of 6,688 training examples monitors progress. Nearby hours can be correlated.

`n_iter_no_change=15`  
Manual patience. Allows temporary stalls and costs additional epochs. The best internal score was at epoch 137. Training stopped at 153 after exceeding the patience count.

The input and target scalers see all 66,873 training rows before the network forms its internal holdout. The 6,688 rows monitor training only. This random check is a weaker simulation of future months than Stage 6. Stage 6 uses a separate chronological set and MAE to select the candidate.

Inherited settings include squared error, `alpha=0.0001` for the L2 penalty, `learning_rate_init=0.001`, `shuffle=True`, `tol=0.0001`, `beta_1=0.9`, `beta_2=0.999` and `epsilon=0.00000001`. The L2 term penalises squared weights during fitting. Its strength came from the library.

### Gradient boosting: lines 33 to 40

Each new tree corrects part of the accumulated prediction error. The code specifies values matching the library defaults plus a seed.

`loss='squared_error'`  
Gives large errors considerable influence. MAE evaluates the result on a different scale of penalties.

`n_estimators=100`  
Caps successive corrections. All 100 trees were fitted. More trees cost time and may fit noise.

`learning_rate=0.1`  
Adds one tenth of each correction. Smaller steps generally need more stages.

`max_depth=3`  
Each tree can form up to eight leaves. All reached depth three. Detailed interactions may need many corrections.

`min_samples_leaf=1`  
Permits isolated residuals in leaves. Shallow depth and shrinkage limit their influence but do not eliminate it.

`random_state=42`  
The only constructor value that differs from its default, fixed for repeatability.

`warm_start=False`  
Fit a new ensemble on each invocation. No prior fitted trees are carried into training.

`n_iter_no_change=None`  
Disables internal early stopping and uses the full fixed budget.

## Stages 6 to 8: Model choice and the shop rule

The network achieved 254.63 validation MAE. The tree achieved 258.87. The decision followed the rule in Stage 6. The 4.24 difference is modest. Four fixed configurations support a comparison of those implementations only. They have different capacity controls and only the network uses internal early stopping.

[Stage 7](../model/stage7_scenarios.py) maps Sprüngli to 330, Coop City to 329 and Swatch to 331. Medians by weekday and hour in the training period define the synthetic profile and typical local street count. For an open hour, the index is

    100 × profile × √clip(street forecast ÷ typical count, 0.4, 2.0) ÷ scale

The scale is the 99.9th percentile of the adjusted training profile. Cap the resulting index to 0 to 100. The bounds limit extreme ratios and the square root dampens the response to street traffic. These are uncalibrated business assumptions. The Sunday proxy uses Saturday’s profile. Public holidays and Berchtoldstag close shops unless the dated exceptions override normal hours. Complete three hour slots use the mean index. Ties remain eligible.

[Configuration](../model/config.json) fixes 3 April 2025 for a historical illustration and 23 November 2026 for the website issue. The base uplift is zero. Only Sprüngli gets hypothetical 15% and 35% increases on days 1 to 14 before Easter. These assumptions never enter street training or validation.
