# Submission comparison

Reference date: 2026-12-12. Hub commit: `9d339c974ccb4d50662d54a04121073fdd8bcee5`.

Full-season and zoom panels use independent linear scales. Peer percentiles describe forecast magnitude, not accuracy.

Files: 2026-12-12-ACCIDDA-Chromantis-flu-forecast-medians-vs-hub-models.pdf, comparison-<FIPS>.png, forecast-medians.csv, history.csv, positions.csv, manifest.json.

## Model descriptions

- as run (no calendar, half trees): Training seasons, input treatments and prediction labels are not specified in the export note; consult the model record.
- amended (28 Nov rule): Training seasons, input treatments and prediction labels are not specified in the export note; consult the model record.

## Assumptions

- Descriptive forecast comparison, not accuracy scoring.
- Latest target values at the pinned Hub commit, not reconstructed issuance-time truth.
- No history dated after reference minus seven days is shown as current observations.
- Prior season aligned by CDC week; unmatched week 53 omitted, no value rescaling.
- Peer bands weight each available model median equally; local candidates are excluded.
- Partial peer coverage is retained; no missing forecasts or history are imputed.
- Training details are copied only from matching local export metadata; peer training is not inferred.

## Availability

- All requested peer model names are available somewhere in this snapshot; target/location coverage can differ.
