# Data directory

The repository does not bundle municipal records. Use either:

1. `python scripts/download_data.py` to query the City of Kitchener ArcGIS layer; or
2. `python scripts/prepare_data.py --input-csv path/to/cleaned_breaks.csv` for a local snapshot.

The preparation code expects these core columns (case-insensitive aliases are supported):

- `ASSETID`
- `INCIDENT_DATE`
- `ASSET_YEAR_INSTALLED`
- `ASSET_SIZE`
- `ASSET_MATERIAL`

The following event descriptors are used when available:

- `BREAK_TYPE`
- `HOUR_IMPACTED`
- `BREAK_NATURE`
- `BREAK_APPARENT_CAUSE`
- point geometry (`longitude`, `latitude`, `x`, `y`, or ArcGIS geometry fields)

The default configuration filters records at the study closure date (`2022-10-28`) before cohort construction. The public service is updated over time, so a current download may not be byte-identical to an earlier archived snapshot even after date filtering.
