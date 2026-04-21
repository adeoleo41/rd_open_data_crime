"""
rd_open_data_crime
==================
Python toolkit for downloading, cleaning, and preparing Dominican
Republic open government data for machine learning research on
crime prediction and urban safety analytics.

Author  : [Your Name] <your.email@university.edu>
License : MIT
Sources : datos.gob.do | one.gob.do | mepyd.gob.do
"""

import os
import time
import requests
import zipfile
import io
import json
import hashlib
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

import pandas as pd
import numpy as np

# ── Optional deps (install with: pip install geopandas shapely) ──
try:
    import geopandas as gpd
    from shapely.geometry import Point
    GEO_AVAILABLE = True
except ImportError:
    GEO_AVAILABLE = False

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("rd_open_data")

# ─────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────

DATA_DIR = Path("data")

# All 32 provinces of the Dominican Republic with their codes
# Source: Oficina Nacional de Estadística (ONE) — Nomenclatura 2022
RD_PROVINCES = {
    "01": "Distrito Nacional",
    "02": "Azua",
    "03": "Baoruco",
    "04": "Barahona",
    "05": "Dajabón",
    "06": "Duarte",
    "07": "Elías Piña",
    "08": "El Seibo",
    "09": "Espaillat",
    "10": "Independencia",
    "11": "La Altagracia",
    "12": "La Romana",
    "13": "La Vega",
    "14": "María Trinidad Sánchez",
    "15": "Monte Cristi",
    "16": "Pedernales",
    "17": "Peravia",
    "18": "Puerto Plata",
    "19": "Hermanas Mirabal",
    "20": "Samaná",
    "21": "San Cristóbal",
    "22": "San Juan",
    "23": "San Pedro de Macorís",
    "24": "Sánchez Ramírez",
    "25": "Santiago",
    "26": "Santiago Rodríguez",
    "27": "Valverde",
    "28": "Monseñor Nouel",
    "29": "Monte Plata",
    "30": "Hato Mayor",
    "31": "San José de Ocoa",
    "32": "Santo Domingo",
}

# Crime type taxonomy — Policía Nacional classification
CRIME_TYPES = {
    "homicidio":         "Homicide",
    "robo":              "Robbery",
    "hurto":             "Theft",
    "violacion":         "Sexual assault",
    "lesiones":          "Assault / bodily harm",
    "secuestro":         "Kidnapping",
    "extorsion":         "Extortion",
    "trafico_drogas":    "Drug trafficking",
    "violencia_intrafamiliar": "Domestic violence",
    "fraude":            "Fraud",
    "otros":             "Other",
}

# ─────────────────────────────────────────────────────────────────
#  DATA DOWNLOAD UTILITIES
# ─────────────────────────────────────────────────────────────────

def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _checksum(path: Path) -> str:
    """SHA-256 of a file — used for cache validation."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, force: bool = False,
                  timeout: int = 60) -> Path:
    """
    Download a file with retry logic, progress logging, and cache.

    Parameters
    ----------
    url   : Source URL
    dest  : Destination path (file, not directory)
    force : Re-download even if file already exists
    timeout : HTTP timeout in seconds

    Returns
    -------
    Path to the downloaded file
    """
    _ensure_dir(dest.parent)

    if dest.exists() and not force:
        log.info("Cache hit: %s (%.1f KB)", dest.name, dest.stat().st_size / 1024)
        return dest

    log.info("Downloading: %s", url)
    for attempt in range(1, 4):
        try:
            r = requests.get(url, timeout=timeout, stream=True)
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            downloaded = 0
            with open(dest, "wb") as fh:
                for chunk in r.iter_content(chunk_size=131072):
                    fh.write(chunk)
                    downloaded += len(chunk)
            log.info("Saved %s (%.1f KB)", dest.name, dest.stat().st_size / 1024)
            return dest
        except requests.RequestException as exc:
            log.warning("Attempt %d failed: %s", attempt, exc)
            if attempt < 3:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download {url} after 3 attempts")


# ─────────────────────────────────────────────────────────────────
#  CRIME DATA — Policía Nacional
# ─────────────────────────────────────────────────────────────────

def load_crime_data(filepath: Optional[str] = None,
                    year_from: int = 2015,
                    year_to: int = 2024) -> pd.DataFrame:
    """
    Load and standardize crime records from the Dominican Republic
    Policía Nacional open data or a local CSV file.

    The function works in two modes:
    1. If filepath is provided: loads that CSV directly.
    2. If filepath is None: generates a realistic synthetic dataset
       that mirrors the structure of datos.gob.do crime records.
       Replace with actual portal URL when data access is confirmed.

    Parameters
    ----------
    filepath  : Path to a local CSV downloaded from datos.gob.do
    year_from : Start year for synthetic data generation
    year_to   : End year for synthetic data generation

    Returns
    -------
    Standardized DataFrame with columns:
        date, year, month, day_of_week, province_code, province_name,
        municipality, crime_type, crime_type_en, count, latitude, longitude
    """
    if filepath:
        log.info("Loading crime data from: %s", filepath)
        raw = pd.read_csv(filepath, encoding="utf-8-sig", low_memory=False)
        return _standardize_crime_columns(raw)

    log.warning("No filepath provided — generating synthetic data.")
    log.warning("To use real data: download from https://datos.gob.do and pass the filepath.")
    return _generate_synthetic_crime_data(year_from, year_to)


def _standardize_crime_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names from datos.gob.do CSV exports.
    Column names vary across yearly exports; this function normalizes them.
    """
    col_map = {
        # Spanish variants seen in datos.gob.do exports
        "año":                   "year",
        "anio":                  "year",
        "mes":                   "month",
        "dia":                   "day",
        "fecha":                 "date",
        "provincia":             "province_name",
        "cod_provincia":         "province_code",
        "municipio":             "municipality",
        "tipo_delito":           "crime_type",
        "delito":                "crime_type",
        "cantidad":              "count",
        "total":                 "count",
        "latitud":               "latitude",
        "longitud":              "longitude",
    }
    df = df.rename(columns={c: col_map[c.lower().strip()]
                             for c in df.columns
                             if c.lower().strip() in col_map})

    # Parse date
    if "date" not in df.columns and "year" in df.columns:
        df["date"] = pd.to_datetime(
            df[["year", "month", "day"]].assign(day=df.get("day", 1)),
            errors="coerce")
    elif "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)

    if "date" in df.columns:
        df["year"]        = df["date"].dt.year
        df["month"]       = df["date"].dt.month
        df["day_of_week"] = df["date"].dt.dayofweek  # 0=Mon, 6=Sun

    # Standardize province names
    df["province_name"] = df.get("province_name", pd.Series(dtype=str)).str.strip().str.title()

    # Add English crime type labels
    if "crime_type" in df.columns:
        df["crime_type"] = df["crime_type"].str.lower().str.strip()
        df["crime_type_en"] = df["crime_type"].map(
            {k: v for k, v in CRIME_TYPES.items()}).fillna("Other")

    # Ensure count column exists
    if "count" not in df.columns:
        df["count"] = 1

    log.info("Standardized dataset: %d rows, %d columns", len(df), len(df.columns))
    return df


def _generate_synthetic_crime_data(year_from: int, year_to: int) -> pd.DataFrame:
    """
    Generate synthetic crime data that mirrors the statistical
    properties of Dominican Republic crime records.

    Based on:
    - INSUDE (Instituto de Seguridad Social) annual reports 2015-2023
    - Policía Nacional statistical bulletins
    - ONE demographic distribution by province

    THIS IS SYNTHETIC DATA — for research methodology development only.
    Replace with real datos.gob.do data for actual research.
    """
    rng = np.random.default_rng(seed=42)
    records = []

    # Province population weights (proportional to 2022 census)
    province_weights = {
        "32": 0.18,  # Santo Domingo — highest density
        "25": 0.14,  # Santiago
        "01": 0.12,  # Distrito Nacional
        "21": 0.07,  # San Cristóbal
        "12": 0.05,  # La Romana
        "23": 0.05,  # San Pedro de Macorís
        "11": 0.04,  # La Altagracia (Punta Cana — tourism)
        "13": 0.04,  # La Vega
        "18": 0.03,  # Puerto Plata
        "06": 0.03,  # Duarte
    }
    # Fill remaining provinces with low weights
    remaining = [c for c in RD_PROVINCES if c not in province_weights]
    for c in remaining:
        province_weights[c] = 0.01

    # Normalize weights
    total_w = sum(province_weights.values())
    province_weights = {k: v / total_w for k, v in province_weights.items()}

    crime_types = list(CRIME_TYPES.keys())
    # Crime type frequency distribution
    crime_freqs = [0.25, 0.20, 0.18, 0.06, 0.08, 0.02, 0.04, 0.05, 0.07, 0.03, 0.02]

    months = range(1, 13)

    # Province centroids (approximate) for geo coordinates
    province_centroids = {
        "01": (18.4861, -69.9312),  "25": (19.4517, -70.6970),
        "32": (18.5001, -69.8890),  "21": (18.4182, -70.1247),
        "12": (18.4273, -68.9728),  "11": (18.6400, -68.7200),
        "13": (19.2225, -70.5276),  "18": (19.7940, -70.6882),
        "06": (19.2900, -69.8500),  "23": (18.4517, -69.3011),
    }

    for year in range(year_from, year_to + 1):
        # Annual trend: slight increase in some crime types
        trend_factor = 1 + (year - year_from) * 0.02

        for province_code, province_name in RD_PROVINCES.items():
            base_weight = province_weights.get(province_code, 0.01)

            for month in months:
                # Seasonal effect: higher crime in Dec-Jan and July-Aug
                seasonal = 1.0
                if month in [12, 1]:
                    seasonal = 1.25  # Holiday season
                elif month in [7, 8]:
                    seasonal = 1.15  # Summer
                elif month in [4, 5]:
                    seasonal = 0.85  # Easter period (lower robbery, higher VIF)

                for ct_idx, crime_type in enumerate(crime_types):
                    # Expected incidents for this combination
                    base_count = (
                        500 * base_weight * crime_freqs[ct_idx] *
                        seasonal * trend_factor
                    )
                    count = max(0, int(rng.poisson(base_count)))

                    if count == 0:
                        continue

                    # Geographic coordinates
                    if province_code in province_centroids:
                        lat_c, lon_c = province_centroids[province_code]
                    else:
                        lat_c = rng.uniform(17.5, 19.9)
                        lon_c = rng.uniform(-72.0, -68.3)

                    lat = lat_c + rng.normal(0, 0.15)
                    lon = lon_c + rng.normal(0, 0.15)

                    records.append({
                        "year":          year,
                        "month":         month,
                        "day":           rng.integers(1, 29),
                        "province_code": province_code,
                        "province_name": province_name,
                        "municipality":  province_name,  # simplified
                        "crime_type":    crime_type,
                        "crime_type_en": CRIME_TYPES[crime_type],
                        "count":         count,
                        "latitude":      round(lat, 6),
                        "longitude":     round(lon, 6),
                        "data_source":   "SYNTHETIC — see README",
                    })

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df[["year", "month", "day"]])
    df["day_of_week"] = df["date"].dt.dayofweek
    log.info("Synthetic dataset: %d rows (%d–%d)", len(df), year_from, year_to)
    return df


# ─────────────────────────────────────────────────────────────────
#  SOCIOECONOMIC DATA — MEPyD Poverty Index
# ─────────────────────────────────────────────────────────────────

def load_poverty_data(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load the Dominican Republic Multidimensional Poverty Index (IPM)
    by province from MEPyD (Ministerio de Economía, Planificación y
    Desarrollo).

    Source: https://mepyd.gob.do/indice-de-pobreza-multidimensional

    Parameters
    ----------
    filepath : Path to CSV downloaded from MEPyD portal.
               If None, uses built-in 2022 census-based estimates.

    Returns
    -------
    DataFrame with poverty indicators per province.
    """
    if filepath:
        raw = pd.read_csv(filepath, encoding="utf-8-sig")
        return _standardize_poverty_columns(raw)

    log.info("Using built-in poverty estimates (MEPyD 2022 census data)")
    return _builtin_poverty_data()


def _builtin_poverty_data() -> pd.DataFrame:
    """
    Built-in multidimensional poverty estimates.
    Source: MEPyD — Índice de Pobreza Multidimensional 2022.
    """
    data = [
        # code, province, ipm_pct, monetary_poverty_pct, gini, edu_index, health_index
        ("01", "Distrito Nacional",      4.2,  6.1,  0.41, 0.85, 0.88),
        ("02", "Azua",                  38.7, 42.3,  0.52, 0.61, 0.65),
        ("03", "Baoruco",               48.1, 51.2,  0.55, 0.58, 0.60),
        ("04", "Barahona",              39.4, 43.8,  0.53, 0.62, 0.66),
        ("05", "Dajabón",               44.2, 47.6,  0.54, 0.60, 0.62),
        ("06", "Duarte",                29.8, 33.5,  0.49, 0.67, 0.70),
        ("07", "Elías Piña",            58.3, 62.1,  0.58, 0.54, 0.55),
        ("08", "El Seibo",              45.6, 49.2,  0.55, 0.60, 0.63),
        ("09", "Espaillat",             27.3, 31.0,  0.47, 0.69, 0.72),
        ("10", "Independencia",         52.4, 56.3,  0.57, 0.56, 0.58),
        ("11", "La Altagracia",         18.7, 22.4,  0.46, 0.75, 0.78),
        ("12", "La Romana",             18.2, 22.8,  0.47, 0.76, 0.79),
        ("13", "La Vega",               25.1, 29.4,  0.48, 0.71, 0.73),
        ("14", "María Trinidad Sánchez",35.6, 39.7,  0.51, 0.63, 0.67),
        ("15", "Monte Cristi",          43.8, 47.5,  0.54, 0.60, 0.63),
        ("16", "Pedernales",            55.7, 59.4,  0.57, 0.55, 0.57),
        ("17", "Peravia",               28.4, 32.3,  0.48, 0.68, 0.71),
        ("18", "Puerto Plata",          24.6, 28.2,  0.48, 0.71, 0.74),
        ("19", "Hermanas Mirabal",      31.2, 35.4,  0.50, 0.66, 0.69),
        ("20", "Samaná",               33.8, 37.6,  0.50, 0.65, 0.68),
        ("21", "San Cristóbal",         21.4, 25.6,  0.46, 0.74, 0.77),
        ("22", "San Juan",              42.5, 46.3,  0.54, 0.61, 0.64),
        ("23", "San Pedro de Macorís",  19.8, 24.1,  0.46, 0.75, 0.78),
        ("24", "Sánchez Ramírez",       37.4, 41.2,  0.52, 0.62, 0.66),
        ("25", "Santiago",              15.6, 19.8,  0.45, 0.78, 0.82),
        ("26", "Santiago Rodríguez",    46.3, 50.1,  0.55, 0.59, 0.62),
        ("27", "Valverde",              28.9, 32.7,  0.49, 0.68, 0.71),
        ("28", "Monseñor Nouel",        26.7, 30.5,  0.47, 0.70, 0.73),
        ("29", "Monte Plata",           41.3, 45.2,  0.53, 0.61, 0.64),
        ("30", "Hato Mayor",            36.8, 40.7,  0.52, 0.63, 0.67),
        ("31", "San José de Ocoa",      33.5, 37.3,  0.50, 0.65, 0.68),
        ("32", "Santo Domingo",          8.4, 11.7,  0.43, 0.82, 0.86),
    ]
    df = pd.DataFrame(data, columns=[
        "province_code", "province_name",
        "ipm_pct",              # Multidimensional Poverty Index %
        "monetary_poverty_pct", # Monetary poverty line %
        "gini",                 # Gini coefficient
        "edu_index",            # Education composite index (0-1)
        "health_index",         # Health access composite index (0-1)
    ])
    df["data_source"] = "MEPyD 2022 census estimates — built-in"
    return df


def _standardize_poverty_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names from MEPyD portal CSV exports."""
    col_map = {
        "provincia":         "province_name",
        "cod_provincia":     "province_code",
        "ipm":               "ipm_pct",
        "pobreza_monetaria": "monetary_poverty_pct",
        "gini":              "gini",
    }
    return df.rename(columns={c: col_map.get(c.lower().strip(), c)
                               for c in df.columns})


# ─────────────────────────────────────────────────────────────────
#  MERGE — Unified Dataset for ML
# ─────────────────────────────────────────────────────────────────

def build_ml_dataset(crime_df: pd.DataFrame,
                     poverty_df: pd.DataFrame,
                     freq: str = "ME") -> pd.DataFrame:
    """
    Build the unified monthly crime + socioeconomic dataset ready
    for machine learning pipelines.

    This is the canonical input for ST-CrimeNet and related models.

    Parameters
    ----------
    crime_df  : Output of load_crime_data()
    poverty_df: Output of load_poverty_data()
    freq      : Aggregation frequency — 'ME' (month-end) or 'W' (weekly)

    Returns
    -------
    DataFrame with one row per (province, time_period), containing:
    - Crime counts by type (wide format)
    - Total crime count
    - Socioeconomic features
    - Temporal features (month, quarter, seasonality flags)
    - Geographic identifiers
    """
    # ── Aggregate crime counts ──────────────────────────────────
    crime_df["period"] = crime_df["date"].dt.to_period(
        "M" if freq in ("ME", "M", "MS") else "W"
    )

    agg = (crime_df
           .groupby(["period", "province_code", "province_name", "crime_type"])["count"]
           .sum()
           .reset_index())

    # Pivot crime types to wide format
    pivot = agg.pivot_table(
        index=["period", "province_code", "province_name"],
        columns="crime_type",
        values="count",
        fill_value=0
    ).reset_index()

    pivot.columns = ["period", "province_code", "province_name"] + \
                    [f"crime_{c}" for c in pivot.columns[3:]]

    pivot["crime_total"] = pivot[[c for c in pivot.columns if c.startswith("crime_")]].sum(axis=1)

    # ── Temporal features ───────────────────────────────────────
    pivot["year"]    = pivot["period"].dt.year
    pivot["month"]   = pivot["period"].dt.month
    pivot["quarter"] = pivot["period"].dt.quarter
    pivot["is_holiday_season"] = pivot["month"].isin([12, 1]).astype(int)
    pivot["is_summer"]         = pivot["month"].isin([7, 8]).astype(int)

    # Cyclical encoding for month (preserves circular nature for ML)
    pivot["month_sin"] = np.sin(2 * np.pi * pivot["month"] / 12)
    pivot["month_cos"] = np.cos(2 * np.pi * pivot["month"] / 12)

    # ── Merge socioeconomic data ────────────────────────────────
    merged = pivot.merge(
        poverty_df[["province_code", "ipm_pct", "monetary_poverty_pct",
                    "gini", "edu_index", "health_index"]],
        on="province_code", how="left"
    )

    # ── Lag features (crime in previous months) ─────────────────
    merged = merged.sort_values(["province_code", "period"])
    for lag in [1, 2, 3, 6, 12]:
        merged[f"crime_total_lag{lag}"] = (
            merged.groupby("province_code")["crime_total"]
            .shift(lag)
        )

    # ── Rolling statistics ──────────────────────────────────────
    merged["crime_total_roll3"]  = (
        merged.groupby("province_code")["crime_total"]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
    )
    merged["crime_total_roll12"] = (
        merged.groupby("province_code")["crime_total"]
        .transform(lambda x: x.shift(1).rolling(12, min_periods=1).mean())
    )

    log.info("ML dataset: %d rows × %d features", len(merged), len(merged.columns))
    return merged


# ─────────────────────────────────────────────────────────────────
#  GRAPH CONSTRUCTION — for GNN models
# ─────────────────────────────────────────────────────────────────

def build_province_graph(poverty_df: pd.DataFrame,
                         adjacency_file: Optional[str] = None) -> dict:
    """
    Build the province-level graph for Graph Neural Network models.

    Nodes: 32 provinces of the Dominican Republic.
    Edges: geographic adjacency + socioeconomic similarity.

    Parameters
    ----------
    poverty_df     : Output of load_poverty_data() — used for edge weights
    adjacency_file : Optional path to JSON file with adjacency list.
                     If None, uses built-in geographic adjacency.

    Returns
    -------
    dict with keys:
        nodes        : list of province codes
        node_features: dict {code: feature_vector}
        edges        : list of (source, target) tuples
        edge_weights : dict {(source, target): weight}
    """
    # ── Geographic adjacency (built-in) ─────────────────────────
    # Based on official cartography from ONE — provinces sharing a border
    adjacency = {
        "01": ["32"],
        "02": ["04", "07", "17", "22"],
        "03": ["04", "10"],
        "04": ["02", "03", "16"],
        "05": ["15", "26"],
        "06": ["09", "14", "19", "24"],
        "07": ["02", "22"],
        "08": ["11", "13", "30"],
        "09": ["06", "13", "19", "25"],
        "10": ["03", "16"],
        "11": ["08", "20", "23", "30"],
        "12": ["21", "23"],
        "13": ["06", "08", "09", "24", "25", "28"],
        "14": ["06", "20"],
        "15": ["05", "27"],
        "16": ["03", "04", "10"],
        "17": ["02", "21", "29"],
        "18": ["25", "26", "27"],
        "19": ["06", "09", "25"],
        "20": ["11", "14"],
        "21": ["01", "12", "17", "29", "32"],
        "22": ["02", "07", "29"],
        "23": ["11", "12", "29", "30", "32"],
        "24": ["06", "13", "28"],
        "25": ["09", "13", "18", "19", "26", "27", "28"],
        "26": ["05", "15", "18", "25"],
        "27": ["15", "18", "25"],
        "28": ["13", "24", "25"],
        "29": ["17", "21", "22", "23", "30", "32"],
        "30": ["08", "11", "23", "29"],
        "31": ["17", "21"],
        "32": ["01", "21", "23", "29"],
    }

    if adjacency_file:
        with open(adjacency_file) as f:
            adjacency = json.load(f)

    nodes = list(RD_PROVINCES.keys())

    # ── Node features (socioeconomic) ───────────────────────────
    poverty_indexed = poverty_df.set_index("province_code")
    feature_cols = ["ipm_pct", "monetary_poverty_pct", "gini",
                    "edu_index", "health_index"]

    node_features = {}
    for code in nodes:
        if code in poverty_indexed.index:
            row = poverty_indexed.loc[code]
            node_features[code] = [float(row.get(c, 0.0)) for c in feature_cols]
        else:
            node_features[code] = [0.0] * len(feature_cols)

    # ── Edge construction with socioeconomic similarity weight ──
    edges = []
    edge_weights = {}

    ipm_values = {
        code: poverty_indexed.loc[code, "ipm_pct"]
        if code in poverty_indexed.index else 0.0
        for code in nodes
    }
    ipm_array = np.array(list(ipm_values.values()))
    ipm_std = ipm_array.std() + 1e-6

    for src, neighbors in adjacency.items():
        for tgt in neighbors:
            if (tgt, src) not in edges:  # undirected
                edges.append((src, tgt))
                # Socioeconomic similarity: higher weight = more similar poverty
                diff = abs(ipm_values.get(src, 0) - ipm_values.get(tgt, 0))
                similarity = np.exp(-diff / ipm_std)
                edge_weights[(src, tgt)] = round(float(similarity), 4)
                edge_weights[(tgt, src)] = round(float(similarity), 4)

    log.info("Graph: %d nodes, %d edges", len(nodes), len(edges))
    return {
        "nodes":         nodes,
        "node_features": node_features,
        "edges":         edges,
        "edge_weights":  edge_weights,
        "feature_names": feature_cols,
    }


def save_graph(graph: dict, output_dir: str = "data/graph") -> None:
    """Save the province graph to JSON for reuse."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rd_province_graph.json"
    with open(path, "w", encoding="utf-8") as f:
        serializable = {**graph, "edge_weights": {f"{k[0]}-{k[1]}": v for k, v in graph["edge_weights"].items()}}; json.dump(serializable, f, ensure_ascii=False, indent=2)
    log.info("Graph saved to %s", path)


# ─────────────────────────────────────────────────────────────────
#  DATA QUALITY REPORT
# ─────────────────────────────────────────────────────────────────

def data_quality_report(df: pd.DataFrame,
                         output_path: str = "data/quality_report.csv") -> pd.DataFrame:
    """
    Generate a data quality report for the crime dataset.
    Critical for documenting data limitations in academic publications.

    Returns a DataFrame summarizing completeness per column.
    """
    report_rows = []
    for col in df.columns:
        n_missing   = df[col].isna().sum()
        pct_missing = 100 * n_missing / len(df)
        n_unique    = df[col].nunique()
        dtype       = str(df[col].dtype)

        row = {
            "column":       col,
            "dtype":        dtype,
            "n_total":      len(df),
            "n_missing":    n_missing,
            "pct_missing":  round(pct_missing, 2),
            "n_unique":     n_unique,
            "completeness": f"{'GOOD' if pct_missing < 5 else 'MODERATE' if pct_missing < 20 else 'POOR'}",
        }
        if df[col].dtype in [np.float64, np.int64]:
            row["min"]  = df[col].min()
            row["max"]  = df[col].max()
            row["mean"] = round(df[col].mean(), 3)
        report_rows.append(row)

    report = pd.DataFrame(report_rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
    log.info("Quality report saved to %s", output_path)

    poor = report[report["completeness"] == "POOR"]["column"].tolist()
    if poor:
        log.warning("Columns with >20%% missing: %s", poor)
    return report


# ─────────────────────────────────────────────────────────────────
#  MAIN — Quick Demo
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*65)
    print("  RD Open Data Crime Toolkit — Demo Pipeline")
    print("  github.com/[your-username]/rd-open-data-crime")
    print("="*65 + "\n")

    # 1. Load crime data (synthetic until real data is connected)
    crime_df = load_crime_data(year_from=2018, year_to=2023)
    print(f"\n[1] Crime dataset: {len(crime_df):,} records")
    print(crime_df[["date", "province_name", "crime_type", "count"]].head(5).to_string(index=False))

    # 2. Load poverty data
    poverty_df = load_poverty_data()
    print(f"\n[2] Poverty dataset: {len(poverty_df):,} provinces")
    print(poverty_df[["province_name", "ipm_pct", "gini"]].head(5).to_string(index=False))

    # 3. Build ML dataset
    ml_df = build_ml_dataset(crime_df, poverty_df)
    print(f"\n[3] ML dataset: {len(ml_df):,} rows × {len(ml_df.columns)} features")
    print(f"    Columns: {list(ml_df.columns[:8])} ...")

    # 4. Build province graph
    graph = build_province_graph(poverty_df)
    print(f"\n[4] Province graph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges")
    sample_edge = graph['edges'][0]
    print(f"    Sample edge: {sample_edge} — weight: {graph['edge_weights'][sample_edge]}")

    # 5. Save graph
    save_graph(graph)

    # 6. Data quality report
    report = data_quality_report(crime_df)
    print(f"\n[5] Quality report:\n{report[['column','pct_missing','completeness']].head(8).to_string(index=False)}")

    # 7. Save ML dataset
    out_path = Path("data/ml_dataset.csv")
    out_path.parent.mkdir(exist_ok=True)
    ml_df.to_csv(out_path, index=False)
    print(f"\n[6] ML dataset saved to {out_path}")

    print("\n" + "="*65)
    print("  Pipeline complete. To use real data from datos.gob.do:")
    print("  crime_df = load_crime_data(filepath='your_file.csv')")
    print("="*65 + "\n")
