from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests
import torch
from torch.utils.data import Dataset

from .utils import save_json

DEFAULT_ARCGIS_QUERY_URL = (
    "https://services1.arcgis.com/qAo1OsXi67t7XgmS/ArcGIS/rest/services/"
    "Water_Main_Breaks/FeatureServer/0/query"
)

CORE_ALIASES: dict[str, tuple[str, ...]] = {
    "ASSETID": ("ASSETID", "ASSET_ID", "RELATED_ASSET_ID", "PIPE_ID"),
    "INCIDENT_DATE": ("INCIDENT_DATE", "INCIDENTDATE", "BREAK_DATE", "DATE"),
    "ASSET_YEAR_INSTALLED": (
        "ASSET_YEAR_INSTALLED",
        "YEAR_INSTALLED",
        "INSTALL_YEAR",
        "INSTALLATION_YEAR",
    ),
    "ASSET_SIZE": ("ASSET_SIZE", "PIPE_SIZE", "DIAMETER", "DIAMETER_CM"),
    "ASSET_MATERIAL": ("ASSET_MATERIAL", "MATERIAL", "PIPE_MATERIAL"),
    "BREAK_TYPE": ("BREAK_TYPE", "TYPE_OF_ASSET_BROKEN", "ASSET_BROKEN"),
    "HOUR_IMPACTED": ("HOUR_IMPACTED", "HOURS_IMPACTED", "REPAIR_HOURS"),
    "BREAK_NATURE": ("BREAK_NATURE", "NATURE_OF_BREAK", "FAILURE_NATURE"),
    "BREAK_APPARENT_CAUSE": (
        "BREAK_APPARENT_CAUSE",
        "APPARENT_CAUSE",
        "BREAK_CAUSE",
    ),
    "LONGITUDE": ("LONGITUDE", "LON", "X_WGS84", "POINT_X"),
    "LATITUDE": ("LATITUDE", "LAT", "Y_WGS84", "POINT_Y"),
}

DYNAMIC_FEATURE_NAMES = [
    "incident_count",
    "main_break_count",
    "service_break_count",
    "service_impact_days",
    "cause_age",
    "cause_corrosion",
    "cause_external_weather",
    "nature_corrosion",
    "nature_circumferential_longitudinal",
    "nature_joint_fitting",
    "quarter_of_year",
    "cumulative_damage",
]

STATIC_NUMERIC_NAMES = [
    "log1p_diameter_cm",
    "age_at_origin_years",
    "latitude",
    "longitude",
    "previous_incidents_normalized",
]


@dataclass
class CohortBundle:
    dynamic: np.ndarray
    static: np.ndarray
    durations: np.ndarray
    events: np.ndarray
    metadata: pd.DataFrame
    dynamic_feature_names: list[str]
    static_feature_names: list[str]
    scaler: dict[str, Any]


class PipeSurvivalDataset(Dataset[tuple[torch.Tensor, ...]]):
    def __init__(
        self,
        dynamic: np.ndarray,
        static: np.ndarray,
        durations: np.ndarray,
        events: np.ndarray,
        indices: np.ndarray | list[int] | None = None,
    ) -> None:
        if indices is None:
            indices = np.arange(len(durations))
        idx = np.asarray(indices, dtype=np.int64)
        self.dynamic = torch.as_tensor(dynamic[idx], dtype=torch.float32)
        self.static = torch.as_tensor(static[idx], dtype=torch.float32)
        self.durations = torch.as_tensor(durations[idx], dtype=torch.float32)
        self.events = torch.as_tensor(events[idx], dtype=torch.float32)
        self.original_indices = torch.as_tensor(idx, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.durations.numel())

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        return (
            self.dynamic[index],
            self.static[index],
            self.durations[index],
            self.events[index],
            self.original_indices[index],
        )


def download_arcgis_breaks(
    output_csv: str | Path,
    query_url: str = DEFAULT_ARCGIS_QUERY_URL,
    timeout: int = 60,
    chunk_size: int = 1000,
) -> Path:
    """Download all public break records from the ArcGIS feature layer.

    Geometry is requested in WGS84 and flattened to ``longitude`` and ``latitude``.
    """
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        ids_response = requests.get(
            query_url,
            params={"where": "1=1", "returnIdsOnly": "true", "f": "json"},
            timeout=timeout,
        )
        ids_response.raise_for_status()
        ids_payload = ids_response.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(f"Unable to query the ArcGIS layer at {query_url}: {exc}") from exc

    if "error" in ids_payload:
        raise RuntimeError(f"ArcGIS returned an error: {ids_payload['error']}")
    object_ids = sorted(ids_payload.get("objectIds") or [])
    if not object_ids:
        raise RuntimeError("The ArcGIS query returned no object IDs.")

    records: list[dict[str, Any]] = []
    for start in range(0, len(object_ids), chunk_size):
        chunk = object_ids[start : start + chunk_size]
        params = {
            "objectIds": ",".join(str(value) for value in chunk),
            "outFields": "*",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "json",
        }
        try:
            response = requests.get(query_url, params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(f"Failed while downloading ArcGIS records: {exc}") from exc
        if "error" in payload:
            raise RuntimeError(f"ArcGIS returned an error: {payload['error']}")
        for feature in payload.get("features", []):
            row = dict(feature.get("attributes") or {})
            geometry = feature.get("geometry") or {}
            row["longitude"] = geometry.get("x", np.nan)
            row["latitude"] = geometry.get("y", np.nan)
            records.append(row)

    frame = pd.DataFrame.from_records(records)
    frame.to_csv(output, index=False)
    return output


def _canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    lookup = {str(column).strip().upper(): column for column in frame.columns}
    rename: dict[Any, str] = {}
    for canonical, aliases in CORE_ALIASES.items():
        for alias in aliases:
            if alias.upper() in lookup:
                rename[lookup[alias.upper()]] = canonical
                break
    result = frame.rename(columns=rename).copy()
    missing = [
        column
        for column in (
            "ASSETID",
            "INCIDENT_DATE",
            "ASSET_YEAR_INSTALLED",
            "ASSET_SIZE",
            "ASSET_MATERIAL",
        )
        if column not in result.columns
    ]
    if missing:
        raise ValueError(
            "Input data are missing required columns: " + ", ".join(missing)
        )
    for optional in (
        "BREAK_TYPE",
        "HOUR_IMPACTED",
        "BREAK_NATURE",
        "BREAK_APPARENT_CAUSE",
        "LONGITUDE",
        "LATITUDE",
    ):
        if optional not in result.columns:
            result[optional] = np.nan
    return result


def _parse_arcgis_or_standard_date(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    millisecond_mask = numeric.notna() & (numeric.abs() > 1e10)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
    if millisecond_mask.any():
        parsed.loc[millisecond_mask] = pd.to_datetime(
            numeric.loc[millisecond_mask], unit="ms", utc=True, errors="coerce"
        )
    text_mask = ~millisecond_mask
    if text_mask.any():
        parsed.loc[text_mask] = pd.to_datetime(
            series.loc[text_mask], errors="coerce", utc=True
        )
    return parsed.dt.tz_convert(None)


def _parse_hours(value: Any) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0
    if isinstance(value, (int, float, np.number)):
        return max(float(value), 0.0)
    text = str(value).strip().lower()
    if not text:
        return 0.0
    numbers = [float(item) for item in re.findall(r"\d+(?:\.\d+)?", text)]
    if len(numbers) >= 2:
        return max((numbers[0] + numbers[1]) / 2.0, 0.0)
    if len(numbers) == 1:
        if "+" in text or "more" in text or "over" in text:
            return max(numbers[0] * 1.25, numbers[0])
        return max(numbers[0], 0.0)
    return 0.0


def _normalize_material(value: Any) -> str:
    text = str(value).strip().upper()
    text = re.sub(r"[^A-Z0-9]+", " ", text).strip()
    mapping = {
        "CAST IRON": "CI",
        "CI": "CI",
        "DUCTILE IRON": "DI",
        "DI": "DI",
        "POLYVINYL CHLORIDE": "PVC",
        "PVC": "PVC",
        "PVC O": "PVCO",
        "PVCO": "PVCO",
        "CONCRETE PRESSURE PIPE": "CPP",
        "CPP": "CPP",
        "UNKNOWN": "XXX",
        "XXX": "XXX",
        "NONE": "XXX",
        "NAN": "XXX",
    }
    return mapping.get(text, text if text in {"CI", "DI", "PVC", "PVCO", "CPP", "XXX"} else "OTHER")


def _contains(text: Any, patterns: Iterable[str]) -> bool:
    value = str(text).upper()
    return any(pattern in value for pattern in patterns)


def _event_vector(row: pd.Series) -> np.ndarray:
    break_type = str(row.get("BREAK_TYPE", "")).upper()
    cause = row.get("BREAK_APPARENT_CAUSE", "")
    nature = row.get("BREAK_NATURE", "")
    hours = float(row.get("_HOURS", 0.0))
    return np.asarray(
        [
            1.0,
            float("MAIN" in break_type),
            float("SERVICE" in break_type),
            hours / 24.0,
            float(_contains(cause, ("AGE", "OLD"))),
            float(_contains(cause, ("CORROS",))),
            float(
                _contains(
                    cause,
                    (
                        "EXTERNAL",
                        "WEATHER",
                        "FROST",
                        "FREEZ",
                        "TEMPERATURE",
                        "GROUND",
                        "CONSTRUCTION",
                        "THIRD PARTY",
                    ),
                )
            ),
            float(_contains(nature, ("CORROS",))),
            float(_contains(nature, ("CIRCUM", "LONGITUD"))),
            float(_contains(nature, ("JOINT", "FITTING"))),
        ],
        dtype=np.float32,
    )


def _split_label(year: int, train_end: int, validation_end: int, test_end: int) -> str:
    if year <= train_end:
        return "train"
    if year <= validation_end:
        return "validation"
    if year <= test_end:
        return "test"
    return "excluded"


def prepare_cohort(
    input_csv: str | Path,
    closure_date: str = "2022-10-28",
    train_end_year: int = 2012,
    validation_end_year: int = 2016,
    test_end_year: int = 2022,
    history_quarters: int = 32,
    material_vocabulary: list[str] | tuple[str, ...] = (
        "CI",
        "DI",
        "PVC",
        "PVCO",
        "CPP",
        "XXX",
        "OTHER",
    ),
) -> CohortBundle:
    raw = pd.read_csv(input_csv, low_memory=False)
    frame = _canonicalize_columns(raw)
    frame["INCIDENT_DATE"] = _parse_arcgis_or_standard_date(frame["INCIDENT_DATE"])
    frame["ASSET_YEAR_INSTALLED"] = pd.to_numeric(
        frame["ASSET_YEAR_INSTALLED"], errors="coerce"
    )
    frame["ASSET_SIZE"] = pd.to_numeric(frame["ASSET_SIZE"], errors="coerce")
    frame["ASSETID"] = frame["ASSETID"].astype("string")
    frame["LONGITUDE"] = pd.to_numeric(frame["LONGITUDE"], errors="coerce")
    frame["LATITUDE"] = pd.to_numeric(frame["LATITUDE"], errors="coerce")
    frame["_HOURS"] = frame["HOUR_IMPACTED"].map(_parse_hours)
    frame["_MATERIAL"] = frame["ASSET_MATERIAL"].map(_normalize_material)

    closure = pd.Timestamp(closure_date)
    frame = frame[
        frame["INCIDENT_DATE"].notna()
        & frame["ASSETID"].notna()
        & frame["ASSET_YEAR_INSTALLED"].notna()
        & frame["ASSET_SIZE"].notna()
        & (frame["ASSET_SIZE"] > 0)
        & (frame["INCIDENT_DATE"] <= closure)
    ].copy()
    frame = frame.sort_values(["ASSETID", "INCIDENT_DATE"]).reset_index(drop=True)
    if frame.empty:
        raise ValueError("No valid incident rows remain after filtering.")

    dynamic_rows: list[np.ndarray] = []
    numeric_static_rows: list[list[float]] = []
    material_rows: list[str] = []
    durations: list[float] = []
    events: list[int] = []
    metadata_rows: list[dict[str, Any]] = []

    grouped = frame.groupby("ASSETID", sort=False, dropna=False)
    for asset_id, group in grouped:
        group = group.sort_values("INCIDENT_DATE").reset_index(drop=True)
        dates = group["INCIDENT_DATE"].tolist()
        for index, row in group.iterrows():
            origin = pd.Timestamp(row["INCIDENT_DATE"])
            year = int(origin.year)
            split = _split_label(year, train_end_year, validation_end_year, test_end_year)
            if split == "excluded":
                continue

            if index + 1 < len(group):
                target_date = pd.Timestamp(dates[index + 1])
                event = 1
            else:
                target_date = closure
                event = 0
            duration_years = max((target_date - origin).days / 365.25, 1.0 / 365.25)

            origin_period = origin.to_period("Q")
            start_period = origin_period - (history_quarters - 1)
            tensor = np.zeros((history_quarters, len(DYNAMIC_FEATURE_NAMES)), dtype=np.float32)
            for bin_index in range(history_quarters):
                period = start_period + bin_index
                tensor[bin_index, 10] = float((period.quarter - 1) / 3.0)

            history = group.iloc[: index + 1]
            for _, event_row in history.iterrows():
                event_period = pd.Timestamp(event_row["INCIDENT_DATE"]).to_period("Q")
                bin_index = event_period.ordinal - start_period.ordinal
                if 0 <= bin_index < history_quarters:
                    tensor[bin_index, :10] += _event_vector(event_row)

            # Cumulative damage combines incident occurrence and service-impact duration.
            damage_increment = tensor[:, 0] + tensor[:, 3]
            cumulative = np.cumsum(damage_increment)
            denominator = max(float(cumulative[-1]), 1.0)
            tensor[:, 11] = cumulative / denominator

            diameter = float(row["ASSET_SIZE"])
            install_year = float(row["ASSET_YEAR_INSTALLED"])
            age = max(year - install_year, 0.0)
            previous_count = float(index)
            longitude = float(row["LONGITUDE"]) if pd.notna(row["LONGITUDE"]) else 0.0
            latitude = float(row["LATITUDE"]) if pd.notna(row["LATITUDE"]) else 0.0

            dynamic_rows.append(tensor)
            numeric_static_rows.append(
                [math.log1p(diameter), age, latitude, longitude, previous_count]
            )
            material_rows.append(str(row["_MATERIAL"]))
            durations.append(duration_years)
            events.append(event)
            metadata_rows.append(
                {
                    "sample_id": len(metadata_rows),
                    "asset_id": str(asset_id),
                    "origin_date": origin.date().isoformat(),
                    "origin_year": year,
                    "duration_years": duration_years,
                    "event": event,
                    "material": str(row["_MATERIAL"]),
                    "split": split,
                }
            )

    metadata = pd.DataFrame(metadata_rows)
    if metadata.empty:
        raise ValueError("No prediction origins were constructed.")
    dynamic = np.stack(dynamic_rows).astype(np.float32)
    numeric_static = np.asarray(numeric_static_rows, dtype=np.float64)
    event_array = np.asarray(events, dtype=np.float32)
    duration_array = np.asarray(durations, dtype=np.float32)

    train_mask = metadata["split"].eq("train").to_numpy()
    if not train_mask.any():
        raise ValueError("The configured chronological split contains no training samples.")

    # Normalize previous-incident count by the training maximum before z-scoring.
    previous_max = max(float(numeric_static[train_mask, 4].max()), 1.0)
    numeric_static[:, 4] /= previous_max

    means = numeric_static[train_mask].mean(axis=0)
    stds = numeric_static[train_mask].std(axis=0)
    stds = np.where(stds < 1e-8, 1.0, stds)
    numeric_scaled = ((numeric_static - means) / stds).astype(np.float32)

    vocabulary = [str(item).upper() for item in material_vocabulary]
    if "OTHER" not in vocabulary:
        vocabulary.append("OTHER")
    one_hot = np.zeros((len(material_rows), len(vocabulary)), dtype=np.float32)
    for row_index, material in enumerate(material_rows):
        material = material.upper()
        category = material if material in vocabulary else "OTHER"
        one_hot[row_index, vocabulary.index(category)] = 1.0
    static = np.concatenate([numeric_scaled, one_hot], axis=1).astype(np.float32)

    static_names = STATIC_NUMERIC_NAMES + [f"material_{item}" for item in vocabulary]
    scaler = {
        "numeric_feature_names": STATIC_NUMERIC_NAMES,
        "means": means.tolist(),
        "standard_deviations": stds.tolist(),
        "previous_incidents_training_max": previous_max,
        "material_vocabulary": vocabulary,
        "closure_date": closure.date().isoformat(),
        "history_quarters": history_quarters,
        "split_years": {
            "train_end": train_end_year,
            "validation_end": validation_end_year,
            "test_end": test_end_year,
        },
    }
    return CohortBundle(
        dynamic=dynamic,
        static=static,
        durations=duration_array,
        events=event_array,
        metadata=metadata,
        dynamic_feature_names=list(DYNAMIC_FEATURE_NAMES),
        static_feature_names=static_names,
        scaler=scaler,
    )


def save_cohort(bundle: CohortBundle, output_dir: str | Path) -> Path:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset_path = output / "cohort.npz"
    np.savez_compressed(
        dataset_path,
        dynamic=bundle.dynamic,
        static=bundle.static,
        durations=bundle.durations,
        events=bundle.events,
    )
    bundle.metadata.to_csv(output / "metadata.csv", index=False)
    save_json(bundle.scaler, output / "scaler.json")
    save_json(
        {
            "dynamic_feature_names": bundle.dynamic_feature_names,
            "static_feature_names": bundle.static_feature_names,
            "dynamic_shape": list(bundle.dynamic.shape),
            "static_shape": list(bundle.static.shape),
        },
        output / "schema.json",
    )
    return dataset_path


def load_cohort(input_dir: str | Path) -> CohortBundle:
    input_path = Path(input_dir)
    arrays = np.load(input_path / "cohort.npz")
    metadata = pd.read_csv(input_path / "metadata.csv")
    with (input_path / "schema.json").open("r", encoding="utf-8") as handle:
        schema = json.load(handle)
    with (input_path / "scaler.json").open("r", encoding="utf-8") as handle:
        scaler = json.load(handle)
    return CohortBundle(
        dynamic=arrays["dynamic"].astype(np.float32),
        static=arrays["static"].astype(np.float32),
        durations=arrays["durations"].astype(np.float32),
        events=arrays["events"].astype(np.float32),
        metadata=metadata,
        dynamic_feature_names=list(schema["dynamic_feature_names"]),
        static_feature_names=list(schema["static_feature_names"]),
        scaler=scaler,
    )


def split_indices(metadata: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        split: metadata.index[metadata["split"].eq(split)].to_numpy(dtype=np.int64)
        for split in ("train", "validation", "test")
    }
