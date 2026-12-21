@'
# Sunset Forecast

Predict how likely a sunset is to look good, using weather forecasts and photos from public PhenoCam cameras.

This is a work in progress. There is no trained model yet. The Status table below says what has been checked and what has not.

## The idea

Cameras in the PhenoCam Network photograph the same view every 30 minutes. If the photos taken around sunset get human ratings and are lined up with the cloud forecast for the same place and evening, a model can try to learn which forecasts lead to good sunsets.

The forecast is sampled along rays that point at the setting sun, because the clouds that matter are the ones between the camera and the western horizon, often hundreds of kilometres away.

```
PhenoCam photos -> sunset window -> quality checks -> sky masks -> pixel and CLIP features
                                                                         |
HRRR / GFS cloud forecasts -> rays toward the sun -> 210 values   ->  join -> LightGBM -> SHAP
                                                                         |
                                                              human ratings (1 to 5)
```

Each forecast gives 210 raw values: 5 bearings (centre, plus or minus 15 and 30 degrees) x 14 distances (50 to 700 km) x 3 cloud layers. Photos are taken from 20 minutes before to 40 minutes after sunset.

## Status

| Piece | State |
| --- | --- |
| Sunset time and image window (pvlib) | Checked by hand against a real site |
| PhenoCam download from each day's file listing | Works, real full-size JPEGs |
| Camera time convention | Checked for one site only |
| Quality checks, sky masks, pixel features | Code and unit tests, not run on a rated set |
| HRRR ray sampling | Experimental, not validated |
| GFS features | Not tested |
| CLIP embeddings | Not run, mock fallback exists for unit tests only |
| Human ratings | None yet, an OpenCV rating tool is included |
| Model | Not started |

The test suite has 214 passing tests. Most use mocked or synthetic data, so they show the code runs, not that real data flows end to end.

## A timing bug worth knowing about

An early homemade NOAA sunset routine put sunset at 20:15 for harvardhemlock2 on 15 June 2024. The real value is about 19:26 local standard time (UTC-5), which pvlib and a hand calculation both agree on. The wrong routine had selected frames from 41 and 71 minutes after sunset, when the sky was already almost black.

The camera time convention turned up in the photos themselves. The overlay text reads "EST - UTC-5", and a frame at 20:37 is nearly dark, which only makes sense if filenames are in local standard time with no daylight saving. The fix and its tests are in the repo. The same check has to be repeated for every new site.

## Design rules

- Temporal splits only, never random shuffling. Group by sunset event so one evening never lands in both train and validation. Hold out whole sites once there are enough of them.
- Image quality and sunset quality are separate things. A bright sky is not a good sunset.
- Metrics: ROC-AUC, PR-AUC, Brier score, calibration, and block bootstrap intervals.
- No synthetic images as stand-ins for real data, and no model training until real photos, ratings and valid weather features exist.

## Repo layout

```
src/sunset/     sun, windows, sites, download_images, image_quality, masks,
                pixel_features, clip_features, rays, weather, labels
scripts/        rating tool, review sheets, manifest and data audits, smoke test
tests/          unit tests for each module
notebooks/      early feasibility notebook
```

## Setup

Python 3.11.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests/ -q
```

torch and open_clip are only needed for the CLIP features and are a large download. PhenoCam and Earthdata credentials are read from the environment variables PHENOCAM_USER, PHENOCAM_PASS, EARTHDATA_USER and EARTHDATA_PASS. They are never stored in the repo.

## Roadmap

- [x] Sunset time and window code, checked against a real site
- [x] Real image download from daily listings
- [ ] Choose a site with a wide, open view of the western sky
- [ ] Download a month or two of sunset-window images for it
- [ ] Validate weather ray sampling against an independent read of the GRIB files, then test GFS
- [ ] Rate about 300 images by hand and hold out about 60
- [ ] Run a real CLIP model and compare automated scores with the ratings
- [ ] Weather-only, pixel, CLIP and combined LightGBM models with SHAP
- [ ] Daily forecast pipeline and a static dashboard

## Data and credits

Images come from the PhenoCam Network (https://phenocam.nau.edu). Please cite the network if you use them. No images or data files are included in this repo.
'@ | Set-Content README.md -Encoding ascii
