# PeakHour

When should a shop on Bahnhofstrasse run a three-hour tasting?

Fabrizio Steiner and Ruben Hidalgo  
Group 6, University of St. Gallen

PeakHour predicts how many pedestrians will pass the Nord, Mitte and Süd sensors in Zürich. A shop manager can use the same forecasts to compare two goals. A tasting favours hours when the shop is likely to be busy. A flyer campaign favours hours when more people pass outside.

## Run PeakHour in your browser

1. [Open PeakHour in GitHub Codespaces](https://codespaces.new/rubenhidalgo-dotcom/PeakHour) and sign in to GitHub. Choose **Create codespace**. You can also open the [public PeakHour repository](https://github.com/rubenhidalgo-dotcom/PeakHour) and choose **Code → Codespaces → Create codespace on main**.
2. A new Codespace installs the packages and starts all eight stages automatically. Follow progress in `results/launch.log`.
3. When the log shows `Evaluation complete`, open the `Results.md` file at the path printed below that message.

The Codespace uses your GitHub account’s allowance. Reopening the same Codespace preserves your results. To train again, run `python3.12 peakhour.py` in its terminal. Stop the Codespace when you finish and download any results you want to keep before deleting it.

## What happens when you rerun the project?

Each run trains the models from scratch and saves them in a new folder under `results/`. After Stage 8, the runner prints `Evaluation complete` and the path to **`results/run-<id>/outputs/Results.md`**, then stops. **No website opens.** The new results stay on your computer or in your Codespace. The run leaves the saved 27 November model and the live website unchanged.

Open `Results.md` to see which model won, how all seven methods scored and how the new results compare with the saved run. In the same folder, `comparison.csv` contains all 448 score rows and `case_breakdown.csv` breaks down the errors by location, weather and forecast day.

## Run the project locally from GitHub

[Download PeakHour from the main branch](https://github.com/rubenhidalgo-dotcom/PeakHour/archive/refs/heads/main.zip) and extract the entire folder. Local runs need [Python 3.12](https://www.python.org/downloads/), a writable folder and internet access for the first package installation.

### Run all eight stages in VS Code

Choose **File → Open Folder** and select the folder containing `peakhour.py`. Choose **Terminal → Run Build Task** or press `⌘ Shift B` on macOS or `Ctrl Shift B` on Windows or Linux. The build task starts training regardless of which file is open.

After Stage 8, the build task tries to open `Results.md` in a VS Code tab. If the tab does not open, use the path printed in the terminal.

### Prefer the notebook?

Open [PeakHour.ipynb](PeakHour.ipynb) in the local folder using JupyterLab or VS Code with the Jupyter extension. Choose a Python kernel and click Run All in the notebook toolbar. Read the results directly below the Stage 8 cell. The GitHub preview displays the notebook without running it.

### Other ways to start locally

Use the launcher for your system. When it finishes, open the printed results path.

1. In macOS Finder, double-click `Run.command`. If needed, run `bash Run.command` in Terminal from the project folder.
2. In Windows File Explorer, double-click `Run.cmd`.
3. In a Linux terminal, run `bash Run.command` from the project folder.

## Open the website separately

[Open the live website](https://peakhour-8xygsmzn52kcwurpq7p2ck.streamlit.app/) or start the included [Streamlit app](app/app.py) on your computer. Neither option requires a training run. Both use the model saved on 27 November 2026. The app never loads a model from `results/`.

To start the local website, use the launcher for your system.

- **macOS** — Double-click `Website.command` in Finder. From VS Code, choose **Terminal → New Terminal** and run `bash Website.command` in the project folder.
- **Windows** — Double-click `Website.cmd` in File Explorer.
- **Linux** — Run `python3.12 website.py` in the project folder.

The first launch installs the website packages. Leave the terminal open while you use the app. Press `Ctrl+C` in that terminal to stop it.

## Weekly forecasts on GitHub

The [Refresh PeakHour forecast workflow](https://github.com/rubenhidalgo-dotcom/PeakHour/actions/workflows/forecast.yml) is scheduled for Mondays at 05:12, 06:12 and 07:12 Zürich time. All three attempts use the same 05:00 weather cutoff. The [workflow](.github/workflows/forecast.yml) checks the forecasts for Nord, Mitte and Süd before saving a new MeteoSwiss input file in [weather/](weather/). If the file already exists, it validates that week and stops.

Select **Forecast issue** in the Streamlit sidebar to view an available week. The app computes pedestrian forecasts from that week’s weather and the saved model. A local copy keeps the weeks included in your download. To add a newer week, copy its CSV from [this repository’s weather folder](https://github.com/rubenhidalgo-dotcom/PeakHour/tree/main/weather) into your local `weather/` folder and reload the app.

## Reproduce the presentation

1. Open the sidebar using the arrow at the top left. Set Forecast issue to 23 November 2026. The app normally opens the newest available week.
2. Choose Stores, Sprüngli and Action planner. Select the tasting activity, a duration of three hours, Saturday 28 November and zero uplift.
3. The best tasting window starts at 13:00 and ends at 16:00. Its synthetic shop index averages 76.10 out of 100.
4. Switch to Flyers and street promotion. Set the duration back to three hours. The best window now runs from 15:00 to 18:00, with 10,084 predicted passings.

The [saved export](saved/a366510c3fef/08_final/website_2026-11-23/) uses weather available by the Monday issue time. The [Mac run](saved/a366510c3fef/) took place on 27 November 2026. These dates describe the forecast inputs and model execution respectively.

## Check the result

You can inspect the [recorded validation scores](saved/a366510c3fef/06_validation/scores.csv) and [recorded test scores](saved/a366510c3fef/08_final/scores.csv) without running the project.

Stage 5 fits four fixed configurations. In [Stage 6](saved/a366510c3fef/06_validation/selection.json), the network scored 254.63 on validation mean absolute error, compared with 258.87 for the tree. This comparison chose the model family. It did not tune the two hidden layer sizes.

Across 136,125 scored historical test cases, the network reduced mean absolute error from 345.96 to 291.23 pedestrians per hour against the historical mean. The 15.8% reduction combines all three sites. In fog, the historical mean was more accurate. Historical scoring used observed weather. Live accuracy, visits and sales remain unmeasured.

## Review the evidence

[Parameter decisions](guide/Parameters.md) explains where each setting enters the code, what it controls and how much we know about its origin.

[Evaluation and difficult cases](guide/Evaluation.md) examines the sensor gaps, fog, holidays, the largest error at Mitte and what a manager should check.

[Data, code and website](guide/Reproduction.md) follows one prediction from the raw counts through the saved network to Streamlit and the weekly forecast schedule.
