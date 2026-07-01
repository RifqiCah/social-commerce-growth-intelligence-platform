"""Uplift modeling and marketing experimentation module.

Contains functions to load or generate uplift datasets, calculate uplift metrics
(treatment vs control conversion rate, absolute lift, relative lift, confidence intervals, p-value),
and segment-level uplift calculations.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def load_uplift_data(
    file_path: str | Path | None = None,
    sample_size: int = 100000,
    seed: int = 42,
) -> pd.DataFrame:
    """Search for Criteo uplift files in data/raw or data/processed.
    If found, load and sample it. If not, generate synthetic data as a fallback.
    """
    repo_root = Path(__file__).resolve().parent.parent
    raw_dir = repo_root / "data" / "raw"
    processed_dir = repo_root / "data" / "processed"

    search_paths = []
    if file_path is not None:
        search_paths.append(Path(file_path))
    search_paths.extend([raw_dir, processed_dir])

    target_file = None
    for path in search_paths:
        if path.is_file() and ("criteo" in path.name.lower() or "uplift" in path.name.lower()):
            target_file = path
            break
        elif path.is_dir():
            # Scan directory for criteo/uplift files
            for p in path.iterdir():
                if p.is_file() and ("criteo" in p.name.lower() or "uplift" in p.name.lower()):
                    target_file = p
                    break
        if target_file is not None:
            break

    if target_file is not None:
        print(f"Criteo Uplift dataset found: {target_file}")
        suffix = target_file.suffix.lower()
        
        try:
            if suffix == ".gz":
                df = pd.read_csv(target_file, compression="gzip")
            elif suffix == ".zip":
                df = pd.read_csv(target_file, compression="zip")
            elif suffix == ".parquet":
                df = pd.read_parquet(target_file)
            else:
                df = pd.read_csv(target_file)

            # Standardize columns to standard naming if Criteo format is found
            # Criteo cols: f0, f1, ..., f11, treatment, conversion, visit, exposure
            if "treatment" in df.columns and "conversion" in df.columns:
                if "segment" not in df.columns:
                    if "f0" in df.columns:
                        try:
                            # Bin the first feature f0 into 3 quantiles as segments
                            df["segment"] = pd.qcut(df["f0"], q=3, labels=["Low Value", "Medium Value", "High Value"]).astype(str)
                        except Exception:
                            df["segment"] = "Medium Value"
                    else:
                        df["segment"] = "Medium Value"
            
            if len(df) > sample_size:
                print(f"Dataset is large ({len(df)} rows). Sampling {sample_size} rows for speed...")
                df = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)
                
            return df
        except Exception as e:
            print(f"Error loading file {target_file}: {e}. Falling back to synthetic data...")

    print("Criteo Uplift dataset NOT found. Generating synthetic uplift dataset as fallback...")
    return generate_synthetic_uplift_data(n_samples=10000, seed=seed)


def generate_synthetic_uplift_data(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate marketing campaign A/B testing synthetic dataset with seed-fixed probabilities."""
    np.random.seed(seed)
    
    # Generate features
    recency_score = np.random.normal(0, 1, n_samples)
    spend_score = np.random.normal(0, 1, n_samples)
    segments = np.random.choice(["Low Value", "Medium Value", "High Value"], size=n_samples, p=[0.5, 0.3, 0.2])
    
    # Treatment assignment (50% treatment, 50% control)
    treatment = np.random.binomial(1, 0.5, n_samples)
    
    # Calculate conversion probabilities based on segment and treatment
    # Base conversions (control conversions): Low = 2%, Medium = 5%, High = 10%
    # Uplift conversions (treatment conversion additions): Low = 0.5%, Medium = 4%, High = 1.5%
    p_control = np.zeros(n_samples)
    p_treatment = np.zeros(n_samples)
    
    p_control[segments == "Low Value"] = 0.02
    p_control[segments == "Medium Value"] = 0.05
    p_control[segments == "High Value"] = 0.10
    
    p_treatment[segments == "Low Value"] = 0.025
    p_treatment[segments == "Medium Value"] = 0.090
    p_treatment[segments == "High Value"] = 0.115
    
    prob = np.where(treatment == 1, p_treatment, p_control)
    
    # Add noise based on scores
    prob = 1 / (1 + np.exp(-(np.log(prob / (1 - prob)) + 0.1 * spend_score - 0.05 * recency_score)))
    
    conversion = np.random.binomial(1, prob)
    
    df = pd.DataFrame({
        "user_id": np.arange(1, n_samples + 1),
        "recency_score": recency_score,
        "spend_score": spend_score,
        "segment": segments,
        "treatment": treatment,
        "conversion": conversion
    })
    return df


def calculate_uplift_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate conversion rates, lift (absolute and relative), Wald CI, and p-value."""
    t_group = df[df["treatment"] == 1]
    c_group = df[df["treatment"] == 0]
    
    n_t = len(t_group)
    n_c = len(c_group)
    
    if n_t == 0 or n_c == 0:
        return {
            "n_treatment": n_t,
            "n_control": n_c,
            "conv_treatment": 0.0,
            "conv_control": 0.0,
            "absolute_lift": 0.0,
            "relative_lift": 0.0,
            "p_value": 1.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
        }
        
    conv_t = float(t_group["conversion"].mean())
    conv_c = float(c_group["conversion"].mean())
    
    abs_lift = conv_t - conv_c
    rel_lift = abs_lift / conv_c if conv_c > 0 else 0.0
    
    # Wald CI for absolute lift
    se = np.sqrt((conv_t * (1 - conv_t) / n_t) + (conv_c * (1 - conv_c) / n_c))
    margin = 1.96 * se
    ci_lower = abs_lift - margin
    ci_upper = abs_lift + margin
    
    # Chi-Square Test
    t_conv = int(t_group["conversion"].sum())
    c_conv = int(c_group["conversion"].sum())
    
    contingency = [
        [t_conv, n_t - t_conv],
        [c_conv, n_c - c_conv]
    ]
    try:
        chi2, p_val, dof, expected = chi2_contingency(contingency)
    except Exception:
        p_val = 1.0
        
    return {
        "n_treatment": n_t,
        "n_control": n_c,
        "conv_treatment": conv_t,
        "conv_control": conv_c,
        "absolute_lift": abs_lift,
        "relative_lift": rel_lift,
        "p_value": float(p_val),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
    }


def calculate_segment_uplift(df: pd.DataFrame, segment_col: str = "segment") -> pd.DataFrame:
    """Calculate uplift metrics (lift, p-value, sample sizes) for each user segment."""
    records = []
    segments = df[segment_col].unique()
    
    for seg in segments:
        seg_df = df[df[segment_col] == seg]
        metrics = calculate_uplift_metrics(seg_df)
        records.append({
            "segment": seg,
            **metrics
        })
        
    return pd.DataFrame(records)
