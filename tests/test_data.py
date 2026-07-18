from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dcts_tcn.data import load_cohort, prepare_cohort, save_cohort, split_indices


def make_records(path: Path) -> None:
    rows = [
        {
            "ASSETID": "A",
            "INCIDENT_DATE": "2010-01-15",
            "ASSET_YEAR_INSTALLED": 1980,
            "ASSET_SIZE": 20,
            "ASSET_MATERIAL": "CI",
            "BREAK_TYPE": "MAIN",
            "HOUR_IMPACTED": "4-8 hours",
            "BREAK_NATURE": "CORROSION",
            "BREAK_APPARENT_CAUSE": "AGE/CORROSION",
            "LONGITUDE": -80.5,
            "LATITUDE": 43.4,
        },
        {
            "ASSETID": "A",
            "INCIDENT_DATE": "2014-04-15",
            "ASSET_YEAR_INSTALLED": 1980,
            "ASSET_SIZE": 20,
            "ASSET_MATERIAL": "CI",
            "BREAK_TYPE": "SERVICE",
            "HOUR_IMPACTED": "8 hours",
            "BREAK_NATURE": "FITTING/JOINT",
            "BREAK_APPARENT_CAUSE": "EXTERNAL DAMAGE",
            "LONGITUDE": -80.5,
            "LATITUDE": 43.4,
        },
        {
            "ASSETID": "A",
            "INCIDENT_DATE": "2019-07-15",
            "ASSET_YEAR_INSTALLED": 1980,
            "ASSET_SIZE": 20,
            "ASSET_MATERIAL": "CI",
            "BREAK_TYPE": "MAIN",
            "HOUR_IMPACTED": "12 hours",
            "BREAK_NATURE": "LONGITUDINAL",
            "BREAK_APPARENT_CAUSE": "FROST",
            "LONGITUDE": -80.5,
            "LATITUDE": 43.4,
        },
        {
            "ASSETID": "B",
            "INCIDENT_DATE": "2011-02-01",
            "ASSET_YEAR_INSTALLED": 1990,
            "ASSET_SIZE": 15,
            "ASSET_MATERIAL": "DI",
            "BREAK_TYPE": "MAIN",
            "HOUR_IMPACTED": 5,
            "BREAK_NATURE": "CIRCUMFERENTIAL",
            "BREAK_APPARENT_CAUSE": "CORROSION",
            "LONGITUDE": -80.6,
            "LATITUDE": 43.5,
        },
        {
            "ASSETID": "B",
            "INCIDENT_DATE": "2015-02-01",
            "ASSET_YEAR_INSTALLED": 1990,
            "ASSET_SIZE": 15,
            "ASSET_MATERIAL": "DI",
            "BREAK_TYPE": "MAIN",
            "HOUR_IMPACTED": 5,
            "BREAK_NATURE": "CIRCUMFERENTIAL",
            "BREAK_APPARENT_CAUSE": "CORROSION",
            "LONGITUDE": -80.6,
            "LATITUDE": 43.5,
        },
        {
            "ASSETID": "B",
            "INCIDENT_DATE": "2020-02-01",
            "ASSET_YEAR_INSTALLED": 1990,
            "ASSET_SIZE": 15,
            "ASSET_MATERIAL": "DI",
            "BREAK_TYPE": "MAIN",
            "HOUR_IMPACTED": 5,
            "BREAK_NATURE": "CIRCUMFERENTIAL",
            "BREAK_APPARENT_CAUSE": "CORROSION",
            "LONGITUDE": -80.6,
            "LATITUDE": 43.5,
        },
    ]
    pd.DataFrame(rows).to_csv(path, index=False)


def test_origin_safe_cohort_and_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "breaks.csv"
    make_records(source)
    bundle = prepare_cohort(source)
    assert bundle.dynamic.shape == (6, 32, 12)
    assert bundle.static.shape[0] == 6
    assert np.all(bundle.durations > 0)
    assert bundle.events.tolist() == [1.0, 1.0, 0.0, 1.0, 1.0, 0.0]

    # Each first origin contains only its current incident, not future incidents.
    assert bundle.dynamic[0, :, 0].sum() == 1.0
    assert bundle.dynamic[3, :, 0].sum() == 1.0
    # The second origin can contain the first and current incident within the 8-year window.
    assert bundle.dynamic[1, :, 0].sum() == 2.0

    splits = split_indices(bundle.metadata)
    assert len(splits["train"]) == 2
    assert len(splits["validation"]) == 2
    assert len(splits["test"]) == 2

    output = tmp_path / "processed"
    save_cohort(bundle, output)
    loaded = load_cohort(output)
    np.testing.assert_allclose(loaded.dynamic, bundle.dynamic)
    np.testing.assert_allclose(loaded.static, bundle.static)
    assert loaded.dynamic_feature_names == bundle.dynamic_feature_names


def test_arcgis_millisecond_dates_are_supported(tmp_path: Path) -> None:
    date_ms = int(pd.Timestamp("2010-01-15", tz="UTC").timestamp() * 1000)
    frame = pd.DataFrame(
        [
            {
                "ASSETID": "A",
                "INCIDENT_DATE": date_ms,
                "ASSET_YEAR_INSTALLED": 1980,
                "ASSET_SIZE": 20,
                "ASSET_MATERIAL": "CI",
            }
        ]
    )
    source = tmp_path / "arcgis.csv"
    frame.to_csv(source, index=False)
    bundle = prepare_cohort(source)
    assert bundle.metadata.loc[0, "origin_date"] == "2010-01-15"
