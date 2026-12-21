# Sunset quality predictor: project plan

Working title: sunset-forecast

## 1. Goal

Predict, from a weather forecast, whether tonight's sunset at a given location will be a good one. The output is a probability between 0 and 1 for each site and evening.

The project is built so that someone reading the repo can see three things quickly: a real data pipeline, an evaluation that was done carefully, and a model that runs every day on its own and builds a public track record.

Inspiration: a video project by another developer who used about 3 million PhenoCam images, LLM-labeled sunsets, and NOAA cloud data along a ray toward the sun. He reported AUC of 0.75 at 10 hours, 0.73 at 36 hours and 0.68 at 60 hours. Those numbers are the reference point, not a target to copy. We are building our own version at a smaller scale and being stricter about how we test it.

## 2. Scope decisions

These keep the project finishable.

- Region: continental US only for v1. PhenoCam coverage and HRRR/GFS forecast products are both strongest there.
- Size: start with about 5,000 sunset-window images from 3 to 4 camera sites, then scale to about 20,000 across 8 sites, or up to 25,000 if the learning curve is still rising. Not 600 GB. Section 14 has the disk and accuracy estimates behind this choice.
- Prediction unit: one row per site per evening, not per image.
- Lead times: 10, 36 and 60 hours in the offline evaluation, matching the reference project so results are comparable. The live job only runs 10 hours (HRRR) and 36 hours (GFS). The 60 hour lead stays offline because it adds download time and the least useful forecast.
- Smoke and aerosol features are deferred until after v1 ships.
- Model family: gradient boosted trees (LightGBM). Simple enough to explain, strong on small tabular data, and gives feature importance.
- Everything must run on a laptop. Raw images are never committed to git.

Out of scope for v1: India or any non-US location, deep learning on images, a mobile app, real-time per-minute prediction.

## 3. System overview

```
PhenoCam images ──► quality filter ──► sky mask ──► color score (label) ─┐
                                                                          ├─► daily table ─► model ─► eval
Sun position (azimuth, sunset time) ──► ray geometry ──► forecast cloud ──┘
                                         sampling (HRRR / GFS)

Live: forecast download ─► same feature code ─► model ─► predictions.json ─► static page
```

The most important design rule: the feature code that runs in training and the feature code that runs in the daily job must be the same module. Two copies will drift apart and quietly break the model.

## 4. Phase 0: feasibility checks (first weekend)

Do not build anything big until these are answered. Each one can kill or reshape the project.

1. How often does a PhenoCam site take pictures? Most take one every 30 minutes. That means a sunset window may contain only one or two frames, and the peak color (usually 5 to 25 minutes after sunset) can fall between them. Download a week of images from three sites and look at the actual timestamps near sunset.
2. Which way do the cameras point? Many PhenoCam cameras look north or down at a forest canopy and barely show sky. Check each candidate site's metadata for orientation and view it by eye. Keep only sites with a wide, clear sky region toward the west or southwest.
3. What time zone are the filenames in? Check against sun elevation: a frame labeled "sunset" should be dim and a frame labeled noon should be bright. A one hour DST mistake would shift every label.
4. Can we get archived forecasts, not just analyses, for the dates we need? This decides how honest the evaluation can be (see risk R1).
5. Can we pull a single HRRR or GFS field for a single time in under a minute, using byte-range downloads? If not, the data plan needs to change.
6. Is the sunset window frame at all predictable by eye? Hand look at 50 images. If you cannot tell good from bad yourself, the label definition needs work before any modeling.

Deliverable: a short notebook with answers and a go or no-go decision. Also the final list of 5 to 10 sites.

Verify all URLs and API names here rather than trusting this plan. The PhenoCam site, its archive layout and filename pattern, and the forecast archive locations on AWS or other mirrors change over time.

## 5. Phase 1: image data

Source: the PhenoCam Network, which publishes site metadata and image archives for free with a citation requirement.

Steps:

1. Build a site table: site name, latitude, longitude, elevation, camera orientation, years of data, image interval.
2. For each site and date, compute sunset time (pvlib or astral) and keep only frames from about 20 minutes before to 40 minutes after sunset.
3. Download only those frames. Cache them under `data/raw/images/<site>/<date>/`. This is a small fraction of the full archive.
4. Record every download in a manifest (site, timestamp, file path, checksum, HTTP status) so a rerun skips finished work.
5. Respect rate limits. Add a delay between requests and retry with backoff. Cite PhenoCam in the README.

Quality filter, applied per image:

- Drop frames that are almost black or fully blown out.
- Drop frames with fog, droplets or a dirty lens. A simple rule is a very low variance across the sky region, checked by eye on a sample.
- Drop frames where the sky mask covers too little of the image.
- Keep a record of why each frame was dropped, so the filter can be tuned later.

## 6. Phase 2: sun geometry and sky mask

Sun position: for each site and date compute sunset time and azimuth at sunset using pvlib's solar position functions. At US latitudes the sunset azimuth moves between roughly 240 degrees in winter and 300 degrees in summer, so the ray direction changes through the year.

Sky mask: for each site, draw one polygon mask over the sky region by hand and save it as a PNG. Cameras do not move much, so one mask per site (or per site per year if the camera was re-aimed) is enough. Everything downstream, labels included, only reads pixels inside the mask.

Camera field of view: the sun will often be outside the frame. That is fine for the color score, since sky color toward the west still reflects the sunset. Record whether the sun disk is likely inside the frame so it can be used as a feature or a filter later.

## 7. Phase 3: weather features

Forecast sources:

- HRRR for short leads (10 hours). It is a 3 km model covering the continental US, run hourly. Access through the Herbie library, which handles the archive layout and lets you download only the needed variables.
- GFS for longer leads (36 and 60 hours). Coarser, global, runs four times a day.

Variables to pull:

- Low, middle and high cloud cover fractions.
- Total cloud cover.
- Relative humidity at a few levels.
- Precipitation and recent precipitation.
- Surface pressure and its change over the past 6 to 12 hours.
- Wind speed at 850 hPa or similar.
- Visibility, if available.
- Optional later: aerosol or smoke information (for example from CAMS or HRRR smoke fields). Wildfire smoke strongly changes sunset color, so this may be one of the most useful extras.

Ray sampling, the core idea:

1. From the camera location, take the sun's sunset azimuth.
2. Walk out along that bearing in steps (for example every 50 km up to 700 km) using a geodesic destination function. Use pyproj or geographiclib.
3. Repeat at plus and minus 15 and 30 degrees from the central bearing.
4. At each sample point and each cloud layer, interpolate the forecast field to get the cloud fraction.
5. Forecast valid time should be the sunset time rounded to the nearest forecast hour, using the model run that was available at the chosen lead time before sunset.

That gives a small structured feature set: 5 bearings, about 14 distances, 3 layers, which is around 210 numbers. Also add summary features that a human would find sensible, for example mean high cloud within 300 km along the center ray, minimum low cloud along the center ray (a clear path for light to reach clouds above you), and local cloud cover overhead.

Physics reminder, useful for naming features and for the writeup: after sunset the light reaches clouds at a very low angle. High clouds can be lit even when the sun is far over the horizon, so they matter at long distances. Low clouds only catch light close to the sun's direction and block it for everything behind them. A thick low cloud layer between you and the sun usually ruins the sunset.

Storage: do not keep raw GRIB files. Extract the numbers you need and save them as Parquet with the site, date, lead time and feature columns. Raw files get deleted after extraction.

## 8. Phase 4: labels

There is no standard measure of a good sunset, so define one and defend it.

Step 1, objective pixel score (free and reproducible). Inside the sky mask, compute:

- Fraction of pixels with warm hues (orange, red, pink, magenta) above a saturation threshold.
- Mean saturation of the warm pixels.
- Color diversity across the sky.
- Brightness contrast between the horizon band and upper sky.

Combine into a single score between 0 and 1. Start with a simple weighted sum and tune the weights against your own judgment.

Step 2, human calibration. Hand label 200 to 300 images yourself on a 1 to 5 scale, spread across sites and seasons. Measure how well the pixel score tracks your ratings (Spearman correlation). If it is high, the pixel score is the label. If not, improve it.

Step 3, learned label as a second candidate. Compute CLIP or SigLIP embeddings for every image (runs on CPU at this volume) and fit a ridge regression on the same hand labels. Keep 60 of the 300 hand labels out of both methods. Whichever label, pixel score or embedding model, agrees better with those 60 (Spearman correlation) becomes the v1 label. This costs nothing and settles the question with data instead of opinion. A paid LLM labeler stays a later experiment only.

Step 4, daily label. Because there are only a few frames per evening, define the evening label as the maximum score across frames in the window. Document this choice, since a sparse camera will underestimate the true peak.

Step 5, binarize. For the classifier, call an evening "good" when its score is in the top 30 percent for that site. Using a per-site threshold removes differences in camera color response. Also keep the continuous score so a regression variant can be tried.

## 9. Phase 5: baselines and model

Baselines, all computed on the same test set:

1. Always predict the base rate.
2. Climatology: the site's average good-sunset rate for that month. This is the baseline that matters most, because it captures the seasonal and per-site effects.
3. Persistence: yesterday's label at that site (only available in the live setting if you can fetch the previous evening's image).
4. One feature only: total forecast cloud cover at the site.
5. A simple logistic regression on a handful of summary features.

Main model: LightGBM classifier on the ray features plus summary features, with site and month as optional inputs. Train one model per lead time. Use early stopping on a validation block and keep hyperparameters modest. Over-tuning on a small dataset overfits.

Explainability: SHAP values or built-in gain importance, plotted by distance and layer. A good result looks physical, for example high cloud at mid distance on the center ray ranking near the top.

## 10. Phase 6: evaluation

How to split, which matters more than the model:

- Time split: train on the earliest period, validate on the next, test on the most recent months. Never shuffle days randomly, because neighboring days share weather patterns and a random split leaks information.
- Site hold-out: separately, train on some sites and test on sites the model has never seen, to see whether it generalizes beyond camera quirks.
- Seasonal coverage: make sure test data includes more than one season, or say clearly that it does not.

Metrics:

- AUC for ranking quality (0.5 is a coin flip).
- Brier score and a reliability (calibration) plot, since the output is a probability that users will read as one.
- Precision at the top, for example how often the days the model rates in its top 20 percent are really good.

Report AUC with confidence intervals using a block bootstrap by week, so the uncertainty reflects correlated days.

Forecast versus observation: compare three feature inputs: archived forecasts at the real lead time, analysis (what the weather actually was), and, if used, ERA5. The gap between "analysis" performance and "forecast" performance shows how much forecast error costs. This is the single most informative plot in the project.

Learning curve: train on 25, 50 and 100 percent of the training period (earliest data first) and plot test AUC against the number of training evenings. This shows whether more images would help, and it replaces the guesses in section 14 with measured numbers.

Compare against the baselines, and against the reference project's numbers, while being clear that the datasets differ.

## 11. Phase 7: deployment

A scheduled GitHub Actions workflow that runs daily:

1. Compute today's sunset time and azimuth for each site.
2. Download the latest HRRR run (10 hour lead) and GFS run (36 hour lead), only the variables required.
3. Run the shared feature code and the trained model.
4. Append the predictions to `predictions/log.csv` and write `docs/predictions.json`.
5. Commit the result.

A second job, run the following day, fetches the observed image for each predicted evening, computes the label, and appends it to the log. Over time this builds a live scoreboard of predicted probability versus what happened, which is stronger evidence than any offline test.

A static page on GitHub Pages reads `predictions.json` and shows one card per site with the probability, the lead time, and the last 30 days of hits and misses.

Notes: cron times in GitHub Actions are in UTC and can be delayed by several minutes. Cache downloaded data between runs. Keep each run under the free minutes quota. Store the trained model as a small file in the repo or as a release asset.

## 12. Phase 8: repo and writeup

Repository layout:

```
sunset-forecast/
  CLAUDE.md
  PLAN.md
  README.md
  Makefile
  pyproject.toml
  data/            (gitignored: raw, interim; small processed parquet may be committed)
  src/sunset/
    sites.py
    download_images.py
    sun.py
    masks.py
    labels.py
    weather.py
    rays.py
    features.py
    train.py
    evaluate.py
    predict.py
  notebooks/       (exploration only, results move into src/)
  tests/
  predictions/
  docs/            (GitHub Pages)
  .github/workflows/
```

README contents, in this order: one-sentence description, a screenshot of the live page, the results table versus baselines, the key plot (forecast versus analysis performance), how to reproduce, data sources and citations, a short "what did not work" section, and limitations.

Write the README like a person explaining their work. Plain sentences, concrete numbers, honest caveats.

## 13. Problems you are likely to hit

R1. Training on analysis and serving on forecasts. If features come from what the weather actually was, but the live system uses forecasts, performance will drop in production. Fix: train on archived forecasts at the real lead time wherever possible, and report the gap.

R2. Seasonal shortcut. A model can score well just by learning that certain months or sites have more good sunsets. Fix: the climatology baseline, and report improvement over it.

R3. Sparse frames. With 30 minute intervals the peak may be missed, adding label noise that no weather model can predict. Fix: use the max over the window, pick sites with finer intervals if any exist, and acknowledge the noise ceiling.

R4. Cameras that do not see the sky. Many PhenoCam cameras point at vegetation. Fix: Phase 0 site screening and hand-drawn sky masks.

R5. Timestamp errors. Wrong time zone or DST handling shifts the sunset window. Fix: sanity check brightness against sun elevation for each site.

R6. Camera drift and changes. Cameras are re-aimed, upgraded, or have exposure changes, which changes color statistics. Fix: per-site normalization, per-year masks, and a check of label distribution over time.

R7. Auto exposure and white balance. The camera's own processing changes color between frames. Fix: use relative measures (percentile-based thresholds per site) and compare against hand labels per site.

R8. Class imbalance and label subjectivity. "Good" depends on your threshold. Fix: per-site top-30-percent definition, plus a regression variant, plus agreement with hand ratings stated in the README.

R9. Leakage through autocorrelation. Neighboring evenings are not independent. Fix: strict time-based splits, block bootstrap, site hold-out.

R10. Small test set, wide error bars. A few hundred test evenings can only distinguish large differences. Fix: report intervals and avoid claiming small gains.

R11. Data volume and download time. HRRR and GFS files are large. Fix: byte-range subsetting through Herbie, caching, downloading at most the hours needed, and deleting raw GRIBs after extraction.

R12. Cloud fraction is by layer, not by height. You cannot know the exact altitude of a cloud, only low, middle and high layers. Fix: build features around the layers and tell the reader this is a limit of the data.

R13. Interpolation along rays near domain edges. Rays toward the west can leave the HRRR domain. Fix: fall back to GFS beyond the edge, or truncate the ray and record how much was missing.

R14. Archive gaps. Some model runs are missing. Fix: log gaps, fall back to the nearest earlier run, and mark the row.

R15. Live image delay. PhenoCam images for last night may upload late. Fix: delay the scoring job by a day and handle missing images without failing the workflow.

R16. Free-tier limits. Actions minutes, disk size, and API rate limits can interrupt jobs. Fix: small cached artifacts, idempotent scripts that resume, and retries.

R17. Licensing and etiquette. Image data is free with citation, but redistributing images may not be allowed. Fix: keep images out of the repo, share only derived scores, and cite the network and site contributors.

R18. Scope creep. Adding smoke data, a deep image model, and a mobile app together would stall the project. Fix: ship the baseline model and the live page first. Extras come after.

R19. Reproducibility. Results that cannot be recreated look weak. Fix: pinned dependencies, fixed random seeds, a Makefile with `make data`, `make train`, `make eval`, and saved configs for each experiment.

R20. Working with Claude Code. It can produce large amounts of code that looks fine but has subtle errors in geometry or time handling. Fix: write tests for the geometry and time-zone code early, review diffs, commit in small steps, and ask it to explain any non-obvious formula before accepting it.

## 14. Dataset size, disk and expected accuracy

This section answers how many images to download, what that costs in disk, and what accuracy and precision to expect at each size. Some numbers are computed and some are my assumptions. They are marked.

Assumptions (check all of them in Phase 0):

- A PhenoCam JPEG is about 200 to 400 KB. This is my estimate, not a measured value.
- The sunset window is 60 minutes and cameras shoot every 30 minutes, so each evening has about 2.5 frames.
- About 75 percent of frames pass the quality filter.
- 20 percent of evenings go to the test set, taken from the most recent dates.
- A good evening is the top 30 percent for a site, so the base rate is 30 percent.
- Consecutive evenings are correlated, so I also show an interval that treats the effective sample as half the size.

Disk and test-set size (computed from the assumptions above):

| Images downloaded | Raw disk at 200 KB | Raw disk at 400 KB | Evenings kept | Test evenings | AUC interval, independent | AUC interval, correlated |
|---|---|---|---|---|---|---|
| 5,000 | 1 GB | 2 GB | 1,500 | 300 | plus or minus 0.067 | plus or minus 0.094 |
| 10,000 | 2 GB | 4 GB | 3,000 | 600 | plus or minus 0.047 | plus or minus 0.067 |
| 20,000 | 4 GB | 8 GB | 6,000 | 1,200 | plus or minus 0.033 | plus or minus 0.047 |
| 50,000 | 10 GB | 20 GB | 15,000 | 3,000 | plus or minus 0.021 | plus or minus 0.030 |
| 100,000 | 20 GB | 40 GB | 30,000 | 6,000 | plus or minus 0.015 | plus or minus 0.021 |
| 250,000 | 50 GB | 100 GB | 75,000 | 15,000 | plus or minus 0.009 | plus or minus 0.013 |

The interval columns are the 95 percent sampling error on the test AUC at a true AUC of about 0.72, from the Hanley and McNeil formula. They are about how well you can measure the model, not how good the model is. At 5,000 images you could not tell a 0.72 model from a 0.65 one. At 20,000 you can separate models about 0.05 apart, which is enough to tell the model from the climatology baseline and the forecast gap from noise.

Expected true accuracy (my guess, not measured):

| Images | Likely test AUC at 10 hour lead | Comment |
|---|---|---|
| 5,000 | 0.62 to 0.68 | Too few evenings for 200 ray features. Expect overfitting. |
| 10,000 | 0.66 to 0.72 | Usable, still noisy. |
| 20,000 | 0.68 to 0.74 | Close to the plateau for this label quality. |
| 50,000 | 0.70 to 0.75 | Small gain, mostly from more seasons and sites. |
| 100,000 and up | 0.70 to 0.76 | Flat. The limit is label noise and forecast error, not data. |

The reference project reported 0.75 with 3 million images, and my guess is that most of that gain was already available at a few tens of thousands. The learning curve in Phase 6 will tell you whether that is true for your data. Replace this table with the measured one.

Precision at the top 20 percent of days (computed, assuming a 30 percent base rate and equal-variance scores):

| Model AUC | Precision when the model's top 20 percent are called good | Share of all good evenings caught |
|---|---|---|
| 0.60 | 41 percent | 27 percent |
| 0.65 | 47 percent | 31 percent |
| 0.68 | 51 percent | 34 percent |
| 0.72 | 56 percent | 37 percent |
| 0.75 | 60 percent | 40 percent |
| 0.80 | 67 percent | 45 percent |

The base rate is 30 percent, so a model with AUC 0.72 lifts the hit rate of its best picks from 30 to about 56 percent. That is a real but modest edge. Say it that way in the README. These percentages come from a statistical model, so treat them as rough guides and compare them with your measured precision.

Three things matter more than raw image count:

- Years of data per site. Six thousand evenings from 8 sites over 2 to 3 years covers every season a couple of times. Six thousand evenings from one site over 16 years of one camera would not.
- Number of sites. Site hold-out testing needs at least 6 sites to mean anything.
- Label quality. Noisy labels cap the AUC regardless of size.

Other storage and transfer numbers:

- Thumbnails: after computing scores and embeddings, keep a 224 pixel copy of each image (about 40 KB). 20,000 of them is about 0.8 GB, so you can delete the full-size originals.
- CLIP embeddings: 512 numbers per image, about 40 MB for 20,000 images.
- Weather features: tens of MB as Parquet.
- Forecast downloads: HRRR and GFS cover the whole US, so one download serves every site on the same date and valid hour. With byte-range subsetting, expect roughly 2 to 10 MB per file. For 2 to 3 years of dates at 2 leads, that is on the order of 10 to 30 GB transferred in total, but almost none of it stays on disk because raw GRIBs are deleted after extraction. Verify the real file sizes in Phase 0.
- Python environment: torch plus cfgrib and friends can take 3 to 5 GB.

Recommended tiers:

| Tier | Images | Sites | Raw images | Free disk needed | Use it for |
|---|---|---|---|---|---|
| Lean | 5,000 | 3 to 4 | 1 to 2 GB | 10 GB | Prove the whole pipeline end to end, no accuracy claims |
| Recommended | 20,000 | 8 | 4 to 8 GB | 25 GB | The version you publish |
| Upper limit | 25,000 | 8 to 10 | 5 to 10 GB | 30 GB | Only if the learning curve is still rising at 20,000 |

Plan: build the Lean tier first and get every phase working on it. Scale to the Recommended tier once the pipeline runs without manual steps. Go from 20,000 to 25,000 only if the measured learning curve says it is worth it. Do not go beyond 25,000 images for this project.

Disk check: the owner has about 122 GB free, which covers every tier here, so disk space does not limit the choice. The real limits are download time and how many usable sites Phase 0 finds. Report the expected download size before any large download anyway.

Training time is not a concern. LightGBM on a few thousand rows trains in seconds. CLIP embeddings for 20,000 images take roughly an hour or two on a laptop CPU, so run them overnight.

## 15. Timeline

Assuming roughly 6 to 8 hours a week. Move faster or slower as needed.

- Week 1: Phase 0 feasibility, site list, go or no-go.
- Week 2: image download, sun geometry, sky masks, quality filter.
- Week 3: pixel-score labels, 300 hand labels, calibration against them.
- Week 4: weather download and ray feature extraction for one site end to end.
- Week 5: scale features to all sites, build the daily table.
- Week 6: baselines, LightGBM, evaluation with proper splits.
- Week 7: deployment workflow, live page, live logging.
- Week 8: README, plots, writeup, cleanup, and tests.
- After that: optional extras (smoke data, more sites, regression variant, calibration improvements).

## 16. Definition of done

- Pipeline reproducible from a clean clone with documented commands.
- Evaluation uses time-based and site-based splits, includes the climatology baseline, and reports confidence intervals.
- Live predictions run daily without manual work and a track record exists for at least two weeks.
- README includes results, the forecast versus analysis comparison, limitations, and data credits.
- Tests exist for sun geometry, ray destination points, and time zone handling.

## 17. Decisions made and questions still open

Decided:

1. Label: compute both the pixel score and a CLIP-based score. Use whichever agrees better with 60 held-out hand labels (see section 8, step 3).
2. Live leads: 10 hours with HRRR and 36 hours with GFS. The 60 hour lead is offline evaluation only.
3. Smoke and aerosol features: deferred until after v1.
4. Data size: build 5,000 images first, then scale to about 20,000 across 8 sites, or up to 25,000 if the learning curve is still rising. See section 14.
5. Disk: about 122 GB free, so disk is not a constraint.

Still open:

1. Which exact sites to use, after the Phase 0 screening.
2. Laptop CPU and RAM, which set how long the CLIP embeddings take (the one to two hour estimate in section 14 assumes a typical laptop CPU).
3. Whether the actual PhenoCam file size and frame interval match the assumptions in section 14.
4. Whether the PhenoCam archive URLs and the HRRR and GFS archive locations still work. Phase 0 has to confirm them.
