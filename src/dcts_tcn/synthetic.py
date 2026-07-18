from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def make_synthetic_break_records(
    output_csv: str | Path,
    assets: int = 180,
    seed: int = 2026,
) -> Path:
    rng = np.random.default_rng(seed)
    materials = np.asarray(["CI", "DI", "PVC", "PVCO", "CPP"])
    causes = np.asarray(["AGE", "CORROSION", "FROST", "EXTERNAL DAMAGE"])
    natures = np.asarray(["CIRCUMFERENTIAL", "LONGITUDINAL", "CORROSION", "FITTING/JOINT"])
    hour_categories = np.asarray(["0-4 hours", "4-8 hours", "8-12 hours", "12-24 hours"])
    rows: list[dict[str, object]] = []
    incident_id = 1
    for asset in range(assets):
        install_year = int(rng.integers(1925, 1998))
        material = str(rng.choice(materials, p=[0.48, 0.25, 0.18, 0.05, 0.04]))
        diameter = float(rng.choice([10, 15, 20, 25, 30, 40, 60]))
        longitude = -80.55 + rng.normal(0, 0.045)
        latitude = 43.45 + rng.normal(0, 0.035)
        first_year = int(rng.integers(max(1985, install_year + 5), 2018))
        date = pd.Timestamp(first_year, int(rng.integers(1, 13)), int(rng.integers(1, 25)))
        degradation = rng.lognormal(mean=-0.2 + 0.25 * (material == "CI"), sigma=0.35)
        event_count = int(rng.integers(2, 7))
        for _ in range(event_count):
            if date > pd.Timestamp("2022-10-28"):
                break
            rows.append(
                {
                    "WATBREAKINCIDENTID": incident_id,
                    "ASSETID": f"A{asset:05d}",
                    "INCIDENT_DATE": date.date().isoformat(),
                    "BREAK_TYPE": str(rng.choice(["MAIN", "SERVICE"], p=[0.82, 0.18])),
                    "HOUR_IMPACTED": str(rng.choice(hour_categories)),
                    "BREAK_NATURE": str(rng.choice(natures)),
                    "BREAK_APPARENT_CAUSE": str(rng.choice(causes)),
                    "ASSET_SIZE": diameter,
                    "ASSET_YEAR_INSTALLED": install_year,
                    "ASSET_MATERIAL": material,
                    "longitude": longitude + rng.normal(0, 0.0005),
                    "latitude": latitude + rng.normal(0, 0.0005),
                }
            )
            incident_id += 1
            gap_years = max(rng.weibull(1.5) * 4.5 / degradation, 0.15)
            date = date + pd.to_timedelta(int(gap_years * 365.25), unit="D")
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(["ASSETID", "INCIDENT_DATE"]).to_csv(output, index=False)
    return output
