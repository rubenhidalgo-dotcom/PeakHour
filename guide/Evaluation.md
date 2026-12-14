# Where the forecast helps and where it fails

[README](../README.md)  
[Check the test scores](../saved/a366510c3fef/08_final/scores.csv)  
[Parameter decisions](Parameters.md)

## The decision and the test

A shop manager needs three consecutive opening hours. A street sensor counts passings. It cannot tell us how many people entered the shop, who returned, or what they bought. We therefore evaluate the street regression directly and check the planner against its rules. The business benefit still needs a field trial.

The forecast unit is issue date × target hour × site. All methods face the same eligible cases. We take the mean absolute difference between prediction and count (MAE). For RMSE we square each difference, average the squares and take the square root. Both measures are pedestrians per hour at one sensor. An extreme miss affects RMSE more.

    Method                    Validation MAE   Validation RMSE   Test MAE   Test RMSE
    Historical mean                   279.33            529.43     345.96      687.09
    Last week with fallback           323.14            694.36     353.45      772.09
    Additive linear                   432.63            689.38     488.35      820.99
    Decision tree                     258.87            475.05     302.34      589.06
    Nearest neighbours                395.10            646.86     429.43      703.50
    Feedforward network               254.63            423.30     291.23      505.46
    Gradient boosting                 300.10            530.10     343.08      647.70

[Validation table](../saved/a366510c3fef/06_validation/scores.csv)  
[Test table](../saved/a366510c3fef/08_final/scores.csv)  
[Independent calculation from the prediction rows](../tools/evaluate.py)

Validation scores 100,548 cases from 14,688 distinct sensor hours. The test scores 136,125 of 136,458 cases (99.76%) over 19,761 distinct sensor hours. Missing counts stay in the denominator for coverage. Repeated forecasts of one target are correlated. We make no claim of a statistically significant win.

### What could each stage use?

The fitting code takes counts only from the training period. The later validation period chooses among fixed candidates. Stage 8 records the choice before scoring the test cases. The recorded order establishes how this run used the data. It cannot establish blindness to the historical period. A prospective evaluation would keep predictions on file before the counts arrive.

The historical comparison joins measured weather at the hour being predicted. The four models have no lead time feature and predict a given sensor hour once. That prediction repeats across issue dates. Lead day comparisons therefore cannot estimate how weather forecast error grows over a week. An operational check would pair each archived forecast with subsequently quality checked street counts and report errors by lead day.

## Seven application challenges

### 1. Silent sensors

Require measured provenance. Quarantine the documented Nord periods. Flag runs of at least six zeros and reconcile with the reviewed workbook.

Of 120,630 in scope hours, 7,750 were excluded. All 333 unscored test cases belong to Süd. We cannot evaluate a missing target.

### 2. When last week’s count is still in the future

Require the reference interval to have ended by issue time. At Monday 05:00, today’s 14:00 cannot be used to predict 14:00 next Monday. Fall back to the historical mean.

The fallback was used in 19,713 scored cases (14.48%). Last week MAE was 353.45 versus 345.96 for the mean.

### 3. Public holidays and observances

Include calendar flags and named Zürich dates. Handle shop closures separately.

MAE fell from 740.53 to 400.36 on 4,536 cases, just 648 distinct hours across 12 dates. Verify special openings before booking.

### 4. Rain and snow

Supply weather category and temperature.

Rain MAE fell from 402.13 to 345.28. Snow fell from 657.47 to 478.61. Snow still had larger absolute errors than the holiday group.

Streamlit reports 344.90 for rain in the Developer view. Its [grouping rule](../tools/install_mlp.py) assigns holidays and observances to their own group first. The 345.28 above includes every rainy case, including those dates.

### 5. Fog

Include a fog flag and audit the subgroup separately. The run includes 205 fog examples in training.

MAE rose from 218.80 to 383.45 on 1,512 cases from 216 sensor hours over 31 dates. The tree scored 128.31. There is no separate rule for fog. Review the benchmark alongside the network.

The increase is 75.2483% using the original scores, or 75.2% to one decimal. Calculating from the two rounded scores displayed on slide 40 gives 75.3%.

### 6. Unexpected crowds

Retain measured extremes that pass source checks. Inspect the largest absolute miss. There is no events feed.

Mitte, 14 June 2026, 19:00 Zürich. The network predicted 1,297 against 12,494 counted. All four candidates predicted roughly 1,258 to 1,372. This one hour appears in seven issues. No cause was verified. Check events manually.

### 7. Future weather

Require an archive with explicit time zones available by the 05:00 issue and a complete hourly forecast. Reject missing fields or later vintages.

The 23 November issue supplies all 504 sensor hours. This verifies the input and export path. There are no measured errors for that forecast in this run.

Counting exclusions. The 7,296 Nord gap hours take precedence over overlapping missing provenance flags. The remaining 454 are 347 additional reviewed exclusions, 74 missing collection types and 33 unverified estimates. A sequence of 47 measured zeros at Süd ran from 2 May 2026 at 05:00 to 4 May at 03:00 inclusive. [Zero run flags](../saved/a366510c3fef/02_audit/zero_runs_for_review.csv) record the automatic pass. [Final review decisions](../saved/a366510c3fef/02_audit/review_decisions.csv.gz) determine acceptance. An automatically retained row can still be excluded in review.

## Where the overall ranking changes

    Test subset                        Cases   Historical MAE   Network MAE   MAE reduction
    Pooled                           136,125           345.96        291.23           15.8%
    Nord                              45,486           385.81        338.41           12.3%
    Mitte                             45,486           368.93        296.06           19.8%
    Süd                               45,153           282.68        238.84           15.5%
    Rain                              12,966           402.13        345.28           14.1%
    Snow                               2,226           657.47        478.61           27.2%
    Fog                                1,512           218.80        383.45     75.2% worse
    Public holidays or observances     4,536           740.53        400.36           45.9%
    School holidays                   30,564           382.86        313.78           18.0%

Percentage reductions use unrounded values. Weather and holiday groups may overlap. Public and local dates and school holidays are separate definitions. The test grid contains no scored case labelled as wind. This leaves performance in that category unknown.

## Why the models disagree

### Decision tree

The network won overall by 4.24 validation MAE (1.64%). The tree had lower MAE in rain (344.68 versus 345.28) and clear weather (273.13 versus 283.91). Selecting a different model after seeing a subgroup would require a new validation rule.
### Gradient boosting

The historical mean beat boosting on validation MAE (279.33 versus 300.10). Boosting narrowly beat it on test MAE (343.08 versus 345.96). The shallow ensemble and the standalone tree have different controls. More trees do not guarantee better performance. In rain, boosting had the lowest RMSE (571.59), while the tree had the lowest MAE.
### Nearest neighbours

Similarity in 21 dimensions may give rare flags too much weight. Standardised numeric month values also separate December and January. These are possible explanations for the high error. The project did not test the effect of removing each input separately.
### Linear regression

It sees only four categorical inputs and learns additive effects. At 15:00, Saturday versus Monday training means rise by about 3,354 at Mitte and 1,512 at Süd. A common weekday effect cannot express both changes. This benchmark has fewer inputs than the candidates.
### Objective differences

Several estimators train with squared loss while the project chooses by MAE. The network uses R² for early stopping. Those decisions answer different questions. None of the scores isolates the causal effect of a single feature.

## Trust and questions for review

### Who is underrepresented?

Nord contributes 17,454 training hours, compared with 24,793 at Mitte and 24,626 at Süd. Three sensors on one street cannot represent other districts or demographic groups. No individual shopping behaviour is inferred.

### What can go wrong?

A false peak can waste staff time and stock. A missed crowd can leave a store with too few staff. Compare the weather, local events and opening times before acting. Keep a manager responsible for the decision. There is no calibrated probability of a successful promotion.

### Why can two activities recommend different times?

The selected three hours maximise either the average synthetic store index or total passing traffic over open windows. On 28 November, the two objectives peak two hours apart. Follow the [Streamlit instructions](../README.md) for the issue dated 23 November and change the activity, keeping the duration at three hours. For a closure case choose Swatch on Sunday 29 November. The street forecast still exists while the shop has no eligible slot.

### Has customer demand been validated?

No. The planning rules and one manager interview motivate a pilot. A useful next measurement would compare recommended slots with door counts, conversions, staffing decisions and the manager’s usual plan.

### How can a reviewer check these conclusions?

Read the summary below Stage 8 or in the Results.md tab. Open `comparison.csv` for all 448 score rows and `case_breakdown.csv` for conditions and forecast days. The website’s Developer view shows the saved November comparison. Changing the shop activity affects the ranking of slots and leaves the network weights untouched.
