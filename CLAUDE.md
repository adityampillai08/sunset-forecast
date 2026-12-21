# CLAUDE.md

Project: sunset-forecast. Predict the probability that tonight's sunset at a US camera site will be a good one, using forecast cloud data sampled along the direction of the sun. Read PLAN.md for the full plan and the list of known risks. This file covers how to work in the repo.

## Ground rules

- Follow the phase order in PLAN.md. Do not start a later phase until the earlier one has a working, tested result.
- Keep changes small. One task per commit, with a clear message.
- Before writing a large piece of code, say in two or three sentences what you plan to do and wait for a go-ahead if it changes the design.
- If a formula, time zone rule, or API detail is not certain, say so and check the source. Do not guess. Geometry and time handling are where silent bugs happen.
- Never commit raw images, GRIB files, API keys, or anything under `data/raw`.
- Prefer boring, readable code over clever code. Plain functions with type hints and short docstrings.

## Decisions already made

- Labels: compute both a pixel color score and a CLIP embedding score. Keep 60 of the 300 hand labels out of both and use whichever agrees better as the v1 label.
- Live predictions: 10 hour lead (HRRR) and 36 hour lead (GFS). The 60 hour lead is offline evaluation only.
- Smoke and aerosol features are out of scope until v1 is live.
- Data size: start with the Lean tier (about 5,000 images, 3 to 4 sites) and get every phase working. Then scale to about 20,000 images across 8 sites, or up to 25,000 if the learning curve is still rising. Stop there. PLAN.md section 14 explains the tiers. Do not go past 25,000 images without asking. The owner has about 122 GB of free disk, so disk is not a constraint, but still report the expected size before any large download.
- Before downloading anything large, check free disk space and tell the owner the expected size.

## Stack

- Python 3.11 or newer, managed with uv (or a virtualenv with a pinned requirements file).
- Data: pandas, numpy, xarray, pyarrow (Parquet), duckdb if needed.
- Weather: herbie-data, cfgrib, xarray.
- Geometry and sun: pvlib (solar position), pyproj or geographiclib (destination points).
- Images: opencv-python, Pillow, optionally open_clip_torch for embeddings.
- Modeling: lightgbm, scikit-learn, shap.
- Plots: matplotlib.
- Tests: pytest.

## Commands

Keep the Makefile as the single entry point:

- `make setup` installs dependencies.
- `make test` runs pytest.
- `make data` downloads and caches images and forecasts (resumable).
- `make features` builds the daily feature table.
- `make train` trains the models.
- `make eval` runs the evaluation and writes plots and a results table.
- `make predict` runs the live prediction job locally.

## Code conventions

- Source lives in `src/sunset/`. Notebooks are for exploration only. Anything a notebook proves goes into `src/` with a test.
- The same feature code must be used for training and for live prediction. Do not copy it.
- All times are stored in UTC internally. Convert to local time only for display and for matching camera filenames, and test that conversion.
- Scripts must be idempotent. Re-running should skip finished work using the manifest files.
- Use a config file (YAML or TOML) for site lists, window sizes, thresholds and lead times. No magic numbers inside functions.
- Fix random seeds and log the config and git commit with every trained model.
- Log to stdout with the `logging` module. No stray prints.

## Testing requirements

Write tests early for:

- Sunset time and azimuth against a few known values for known dates and places.
- Destination point calculation, using a case where the answer is easy to verify (for example due west along a latitude for a short distance).
- Time zone and daylight saving conversion for PhenoCam filenames, including the two DST change dates in a year.
- The sky mask being applied and returning only masked pixels.
- Time-based split code: assert that no test date precedes any train date.

## Evaluation rules

- Never split by random shuffle. Use time-based splits and site hold-out.
- Always report the climatology baseline (site and month base rate) next to the model.
- Report AUC with a block bootstrap interval, plus Brier score and a calibration plot.
- Keep a clear separation between validation data used for tuning and the final test data. The test set is used once per final result.
- Produce a learning curve (test AUC when training on 25, 50 and 100 percent of the training period) and put it in the README. Compare measured numbers with the guesses in PLAN.md section 14 and update that section.

## Data and licensing

- Images come from the PhenoCam Network. Cite it in the README and respect its terms.
- Add delays and retries to downloads. Do not hammer the servers.
- Share derived scores and features, not the images themselves.

## Writing style for docs and README

Write like a person explaining their own project. Plain, specific sentences. Include concrete numbers and honest limitations. Avoid hype, filler openers, and generic summaries at the end of sections. Do not use em dashes or emojis. Use sentence case for headings.

## Things to ask the owner about

- Any change to the list of sites or the label definition.
- Adding a new data source or a paid API.
- Anything that would make the repo larger than a few hundred MB.

