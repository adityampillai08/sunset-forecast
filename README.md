Sunset Forecast

Status
This is a data pipeline in progress, there is no trained model yet, no human ratings, no real CLIP embeddings and no joined image and weather dataset; most tests use mocked or synthetic data, so they show the code runs and not that real data flows.

What is verified
Sunset and image-window code uses pvlib and was checked by hand against a real PhenoCam site (harvardhemlock2, 15 June 2024, sunset about 19:26 local standard time, UTC-5); full-size PhenoCam JPEGs download from each day's real file listing; for that site, filenames are in local standard time, confirmed from the EST - UTC-5 overlay text on the photos and a dusk frame.

What is not verified
Weather ray sampling (experimental, not checked against an independent read of the GRIB files), GFS features, anything about model performance.

A bug worth knowing about
An earlier homemade NOAA sunset routine put sunset about an hour late, which made the image window pick frames 41 and 71 minutes after sunset; it was caught by comparing against pvlib and a hand calculation, and the fix plus tests are in the repo.

Goal
Predict the probability that a sunset at a PhenoCam site looks good, from weather forecasts, with temporal splits and site holdout, LightGBM and SHAP, once real ratings exist.

Setup
python 3.11, create a venv, pip install requirements, run python -m pytest tests/ -q; say PhenoCam and Earthdata credentials are read from environment variables and are never stored in the repo.

Data and credits
Images come from the PhenoCam Network (phenocam.nau.edu), please cite the network if you use them; no data is included in this repo.