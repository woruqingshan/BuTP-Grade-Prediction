# -*- coding: utf-8 -*-
"""
Task2_update.py

Train a 3-class graduation destination predictor based on:
- Task1 course�?18D ability weights
- 2020 cohort grade records
- Graduation destinations

Features:
- 18D student-level ability vector (credit-weighted average over compulsory courses)

Labels:
- 1: 研究�?
- 2: 境外留学
- 3: 就业（签就业协议形式就业 / 其他录用形式就业�?

Input files (relative to this script):
- Data/Task2/20级电管就业去向_masked_NoPre20SN.xlsx
- Data/Task2/Academic Results_cohort2020_masked_NoPre20SN.xlsx
- result/Task1/2021_iot_result.xlsx
- result/Task1/2021_ecwl_result.xlsx
- result/Task1/2021_tewm_result.xlsx

Run:
    python Task2_update.py
"""

import os
import sys
import json
import logging
import re
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from catboost import CatBoostClassifier


# ------------------------ Logging ------------------------


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("Task2")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


LOG = setup_logger()

MODEL_FILENAME = "task2_destination_catboost_23feat.cbm"
META_FILENAME = "task2_destination_model_meta_23feat.json"
LEGACY_MODEL_FILENAME = "Task2_catboost_2020_18D_19feat.cbm"
LEGACY_META_FILENAME = "Task2_model_meta.json"

# Mapping for derived 5 dimensions (Ability_19~Ability_23)
DERIVED_FEATURE_RULES = {
    "Ability_19": ["Ability_1", "Ability_2"],
    "Ability_20": ["Ability_3", "Ability_4"],
    "Ability_21": ["Ability_7", "Ability_8", "Ability_9", "Ability_16", "Ability_17"],
    "Ability_22": ["Ability_5", "Ability_6", "Ability_12", "Ability_13", "Ability_14", "Ability_15"],
    "Ability_23": ["Ability_10", "Ability_11", "Ability_18"],
}


# ------------------------ Utility helpers ------------------------


def find_column(df: pd.DataFrame, candidates: List[str], fallback_idx: int = None) -> str:
    """
    Find a column name in df that matches any candidate (case-insensitive, whitespace-stripped).
    Returns the first match, or df.columns[fallback_idx] if not found.
    """
    # Strip whitespace from all column names and candidates for matching
    df_cols_normalized = {str(col).strip().lower(): col for col in df.columns}
    candidates_normalized = [str(c).strip().lower() for c in candidates]
    
    # Try exact match first (after normalization)
    for cand_norm in candidates_normalized:
        if cand_norm in df_cols_normalized:
            matched_col = df_cols_normalized[cand_norm]
            LOG.debug(f"Found column '{matched_col}' matching candidate '{cand_norm}'")
            return matched_col
    
    # Try partial match
    for cand_norm in candidates_normalized:
        for df_col_norm, df_col in df_cols_normalized.items():
            if cand_norm in df_col_norm or df_col_norm in cand_norm:
                LOG.debug(f"Found column '{df_col}' by partial match with '{cand_norm}'")
                return df_col
    
    # Fallback to index
    if fallback_idx is not None and 0 <= fallback_idx < len(df.columns):
        col = df.columns[fallback_idx]
        LOG.warning(f"Column not found in candidates {candidates}, fallback to column[{fallback_idx}]='{col}'")
        return col
    raise KeyError(f"None of the columns {candidates} found in DataFrame.")


def map_destination_to_label(text: str):
    """
    Map Chinese graduation destination text to label 1/2/3.
    1: 研究�?
    2: 境外留学
    3: 就业（签就业协议形式就业 / 其他录用形式就业 / 扩展文本�?
    Empty or unknown returns np.nan.
    """
    if not isinstance(text, str):
        return np.nan
    t = text.strip()
    if not t:
        return np.nan
    if "研究�?" in t or "第二学士学位" in t:
        return 1
    if "境外留学" in t or "境外" in t or "出国" in t:
        return 2
    # Extended employment mapping keywords
    employment_keys = [
        "签就业协议形式就�?",
        "其他录用形式就业",
        "就业",
        "科研助理、管理助�?",
        "个体工商户创�?",
        "自由职业",
        "创立公司",
        "地方选调�?",
        "电子商务创业",
    ]
    if any(k in t for k in employment_keys):
        return 3
    # Unknown type is treated as NaN
    LOG.warning(f"Unknown Graduation_Destination text '{t}', drop this row.")
    return np.nan


def normalize_major(raw_major: str) -> str:
    """
    Normalize major string to short code used by Task1 result files.
    Expanded mapping based on actual data.
    """
    if not isinstance(raw_major, str):
        return ""
    t = raw_major.strip()
    t_lower = t.lower()
    
    # Complete mapping dictionary
    mapping = {
        # IoT
        "iot": "iot",
        "物联网工�?": "iot",
        "物联�?": "iot",
        # ECWL (电子商务及法�?)
        "ecwl": "ecwl",
        "电子商务及法�?": "ecwl",
        "电商": "ecwl",
        # TEWM (电信工程及管�?)
        "tewm": "tewm",
        "电信工程及管�?": "tewm",
        "电信": "tewm",
        "通信工程": "tewm",
        "通网": "tewm",
        # AI (智能科学与技�?)
        "ai": "ai",
        "智能科学与技�?": "ai",
        "智能科学": "ai",
        "人工智能": "ai",
        # EE (电子信息工程)
        "ee": "ee",
        "电子信息工程": "ee",
        "电子信息": "ee",
        "电气": "ee",
    }
    
    # First try exact match (case-insensitive)
    for key, value in mapping.items():
        if key.lower() == t_lower:
            return value
    
    # Then try substring match
    for key, value in mapping.items():
        if key in t or t in key:
            return value
    
    # Handle minor/dual degree majors (创新创业 etc.) - these will be skipped
    if "创新创业" in t or "辅修" in t:
        LOG.debug(f"Minor/dual degree major detected: '{raw_major}', will be skipped")
        return t_lower
    
    # If no match found, log warning and return lowercase version
    LOG.warning(f"Unknown major format: '{raw_major}', using lowercase as fallback")
    return t_lower


# ------------------------ Load Task1 ability weights ------------------------


def normalize_course_id(cid: str) -> str:
    """
    Normalize course_id to a consistent format.
    Handles cases where course_id might be stored as float (e.g., '3322100010.0') or string.
    Returns a clean string representation (e.g., '3322100010').
    """
    if not cid:
        return ""
    # Convert to string and strip whitespace
    cid_str = str(cid).strip()
    if not cid_str or cid_str.lower() in ('nan', 'none', ''):
        return ""
    
    # Try to convert to float then int to remove .0 suffix
    try:
        # If it's a pure number (possibly with .0), convert to int
        cid_float = float(cid_str)
        cid_int = int(cid_float)
        # Convert back to string (now it's pure integer string like '3322100010')
        return str(cid_int).lower()
    except (ValueError, OverflowError):
        # If conversion fails, just return lowercase version
        return cid_str.lower()


def load_task1_result_for_major(base_dir: Path, ability_year: int, major_code: str) -> pd.DataFrame:
    """
    Load Task1 result file for a given major.
    Expected file name pattern: result/Task1/{year}_{major}_result.xlsx
    """
    file_name = f"{ability_year}_{major_code}_result.xlsx"
    file_path = base_dir / "result" / "Task1" / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"Task1 result file not found for major '{major_code}': {file_path}")
    LOG.info(f"Loading Task1 ability weights for major '{major_code}' from {file_path}")
    df = pd.read_excel(file_path)
    return df


def build_course_ability_dict(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """
    Build mapping: course_id -> 18D ability weight vector.
    Task1 result files use 'course_id' (lowercase).
    Assumption:
      - df contains a 'course_id' column (Task1 output format).
      - ability columns are either named like 'C1', 'C2', ... or the last 18 numeric columns.
    """
    # Find course_id column (Task1 uses lowercase 'course_id')
    course_col = find_column(df, ["course_id", "Course_ID", "课程代码", "课程编号"], fallback_idx=0)
    LOG.info(f"Using column '{course_col}' as course identifier in Task1 result file")

    # Detect ability columns
    ability_cols = [c for c in df.columns if re.match(r"^C\d+", str(c))]
    if len(ability_cols) == 0:
        # fallback: use last 18 columns
        if df.shape[1] < 19:
            raise ValueError("Not enough columns to infer 18D ability weights.")
        ability_cols = list(df.columns[-18:])
        LOG.warning(f"Ability columns not found by regex, use last 18 columns: {ability_cols}")
    if len(ability_cols) != 18:
        raise ValueError(f"Expected 18 ability columns, got {len(ability_cols)}: {ability_cols}")

    ability_dict: Dict[str, np.ndarray] = {}
    sample_ids = []  # Track sample course_ids for debugging
    for _, row in df[[course_col] + ability_cols].iterrows():
        # Normalize course_id to consistent format (handles float strings like '3322100010.0')
        cid = normalize_course_id(row[course_col])
        if not cid:
            continue
        if len(sample_ids) < 5:  # Collect first 5 course_ids as samples
            sample_ids.append(cid)
        vec = row[ability_cols].astype(float).values
        # Normalize row to sum 1 (safety)
        s = vec.sum()
        if s <= 0:
            LOG.warning(f"Course {cid} has non-positive ability sum, skip.")
            continue
        vec = vec / s
        ability_dict[cid] = vec

    LOG.info(f"Built ability dict with {len(ability_dict)} courses from Task1 result.")
    if sample_ids:
        LOG.info(f"Sample course_ids from Task1 result: {sample_ids[:5]}")
    return ability_dict


# ------------------------ Load destination and grade data ------------------------


def load_destination_df(dest_file: Path) -> pd.DataFrame:
    """
    Load graduation destination Excel and map to numeric labels.
    The file is expected to have at least 3 columns:
      - SNH: student id
      - Major: major name/code
      - Graduation_Destination: Chinese text to be mapped to 1/2/3
    Rows with empty or unknown destination are dropped.
    """
    LOG.info(f"Loading destination data from {dest_file}")
    df = pd.read_excel(dest_file)

    # Guess column names
    snh_col = find_column(df, ["SNH", "snh", "Student_ID", "学号"], fallback_idx=0)
    major_col = find_column(df, ["Current_Major", "Major", "专业"], fallback_idx=1)
    dest_col = find_column(df, ["Graduation_Destination", "graduation_destination", "毕业去向"], fallback_idx=2)

    df["SNH"] = df[snh_col].astype(str).str.strip()
    df["Major_raw"] = df[major_col].astype(str).str.strip()
    df["Major"] = df["Major_raw"].apply(normalize_major)
    df["Label"] = df[dest_col].apply(map_destination_to_label)

    before = len(df)
    df = df.dropna(subset=["Label"])
    after = len(df)
    LOG.info(f"Destination rows: {before}, after dropping empty/unknown: {after}")

    return df[["SNH", "Major", "Label"]].reset_index(drop=True)


def load_grades_df(grades_file: Path) -> pd.DataFrame:
    """
    Load grade Excel and keep only compulsory courses.
    Use the 9th column 'Couorse_Attribute' / 'Course_Attribute' for filtering compulsory ('必修').
    """
    LOG.info(f"Loading grades data from {grades_file}")
    df = pd.read_excel(grades_file)

    # Find columns
    snh_col = find_column(df, ["SNH", "snh", "Student_ID", "学号"], fallback_idx=0)
    major_col = find_column(df, ["Current_Major", "major", "专业"], fallback_idx=1)
    # Grades file uses 'Course_ID' (uppercase), but we normalize to lowercase for matching
    course_id_col = find_column(df, ["Course_ID", "course_id", "课程代码", "课程编号"], fallback_idx=2)
    LOG.info(f"Using column '{course_id_col}' as course identifier in grades file")
    score_col = find_column(df, ["Score", "score", "Final_Score", "成绩", "Grade", "grade"], fallback_idx=3)
    credit_col = find_column(df, ["Credit", "credit", "学分"], fallback_idx=4)
    attr_col = None
    try:
        attr_col = find_column(df, ["Couorse_Attribute", "Course_Attribute", "course_attribute", "课程性质"], fallback_idx=8)
    except KeyError:
        # force fallback to column index 8
        attr_col = df.columns[8]
        LOG.warning(f"'Course Attribute' column not found by name, fallback to 9th column '{attr_col}'")

    df["SNH"] = df[snh_col].astype(str).str.strip()
    df["Major_raw"] = df[major_col].astype(str).str.strip()
    df["Major"] = df["Major_raw"].apply(normalize_major)
    # Normalize course_id to consistent format (handles float strings like '3322100010.0')
    df["course_id"] = df[course_id_col].apply(normalize_course_id)
    df["Score_raw"] = df[score_col]

    # Convert score to numeric; unknown to NaN
    def score_to_float(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, (int, float, np.integer, np.floating)):
            return float(x)
        s = str(x).strip()
        if not s:
            return np.nan
        # basic level-to-score mapping
        mapping = {
            "�?": 95,
            "�?": 85,
            "�?": 75,
            "及格": 65,
            "不及�?": 50
        }
        if s in mapping:
            return float(mapping[s])
        try:
            return float(s)
        except Exception:
            LOG.warning(f"Unknown score format '{s}', treat as NaN.")
            return np.nan

    df["Score"] = df["Score_raw"].apply(score_to_float)
    df["Credit"] = pd.to_numeric(df[credit_col], errors="coerce")
    df["Course_Attribute"] = df[attr_col].astype(str).str.strip()

    before = len(df)
    df = df[(df["Course_Attribute"] == "必修")]
    after = len(df)
    LOG.info(f"Filter compulsory courses by Course_Attribute='必修': {before} -> {after}")

    # Drop rows with missing critical fields
    df = df.dropna(subset=["Score", "Credit"])
    LOG.info(f"After dropping rows with NaN Score/Credit: {len(df)} rows")

    return df[["SNH", "Major", "course_id", "Score", "Credit"]].reset_index(drop=True)


# ------------------------ Build student features ------------------------


def build_student_features(
    dest_df: pd.DataFrame,
    grades_df: pd.DataFrame,
    ability_dicts: Dict[str, Dict[str, np.ndarray]],
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Build student-level 18D abilities + label from destination + grades + ability dicts.
    Only courses whose course_id exists in corresponding major's ability_dict are used.
    """
    # Merge destination and grades by SNH (inner join)
    merged = grades_df.merge(dest_df, on="SNH", how="inner", suffixes=("", "_dest"))
    LOG.info(f"Merged grades with destination: {len(grades_df)} grade rows -> {len(merged)} rows after join")

    records = []
    # Group by student
    for snh, group in merged.groupby("SNH"):
        major_codes = group["Major"].unique()
        if len(major_codes) > 1:
            LOG.warning(f"Student {snh} has multiple majors in data: {major_codes}, use the first one.")
        major = major_codes[0]
        label_vals = group["Label"].unique()
        if len(label_vals) > 1:
            LOG.warning(f"Student {snh} has multiple labels: {label_vals}, use the first one.")
        label = int(label_vals[0])

        ability_dict = ability_dicts.get(major)
        if ability_dict is None:
            # No Task1 result for this major
            LOG.warning(f"No ability dict for major '{major}', skip student {snh}.")
            LOG.warning(f"Available majors in ability_dicts: {list(ability_dicts.keys())}")
            continue

        # Accumulate abilities
        sum_vec = np.zeros(18, dtype=float)
        sum_credit = 0.0
        course_cnt_total = 0
        course_cnt_used = 0

        for _, row in group.iterrows():
            # Normalize course_id to consistent format (handles float strings)
            cid = normalize_course_id(row["course_id"])
            course_cnt_total += 1
            if not cid or cid not in ability_dict:
                # Skip course without ability weights
                if cid and course_cnt_total <= 5:  # Log first 5 failed matches for debugging
                    LOG.warning(f"Course {cid} not found in ability_dict for major '{major}' (dict size={len(ability_dict)})")
                continue
            vec = ability_dict[cid]
            score = float(row["Score"])
            credit = float(row["Credit"])
            if credit <= 0:
                continue
            contrib = score * vec * credit
            sum_vec += contrib
            sum_credit += credit
            course_cnt_used += 1

        if sum_credit <= 0 or course_cnt_used == 0:
            # Log more details for first student failure
            if len(records) == 0:  # First student
                sample_course_ids = [str(row["course_id"]).strip().lower() for _, row in list(group.head(10).iterrows())]
                LOG.warning(
                    f"Student {snh} (major='{major}') has no valid compulsory courses with ability weights "
                    f"(total courses={course_cnt_total}, used={course_cnt_used}), skip."
                )
                LOG.warning(f"Sample course_ids from student grades: {sample_course_ids}")
                LOG.warning(f"Ability dict for major '{major}' has {len(ability_dict)} courses")
                if len(ability_dict) > 0:
                    sample_dict_ids = list(ability_dict.keys())[:5]
                    LOG.warning(f"Sample course_ids from ability_dict: {sample_dict_ids}")
            else:
                LOG.warning(
                    f"Student {snh} has no valid compulsory courses with ability weights "
                    f"(total courses={course_cnt_total}, used={course_cnt_used}), skip."
                )
            continue

        ability_vec = sum_vec / sum_credit  # credit-weighted average
        records.append((snh, major, label, ability_vec))

    LOG.info(f"Built features for {len(records)} students.")

    # Convert to DataFrame
    rows = []
    labels = []
    for snh, major, label, vec in records:
        row = {
            "SNH": snh,
            "Major": major,
        }
        for i in range(18):
            row[f"Ability_{i+1}"] = vec[i]
        rows.append(row)
        labels.append(label)

    features_df = pd.DataFrame(rows)
    labels_arr = np.array(labels, dtype=int)
    LOG.info(f"Feature DataFrame shape: {features_df.shape}")
    return features_df, labels_arr


def add_derived_features_from_abilities(
    features_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Add Ability_19~Ability_23 according to DERIVED_FEATURE_RULES.
    """
    df = features_df.copy()
    new_cols: List[str] = []
    for new_col, src_cols in DERIVED_FEATURE_RULES.items():
        missing = [c for c in src_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns {missing} to compute {new_col}")
        df[new_col] = df[src_cols].mean(axis=1)
        new_cols.append(new_col)
    LOG.info(f"Added derived features: {new_cols}")
    return df, new_cols


# ------------------------ Helper to build 18D dataset for a cohort ------------------------


def build_dataset_for_cohort(
    base_dir: Path,
    cohort_year: int,
    ability_year: int,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[str, Dict[str, np.ndarray]]]:
    """
    Build 18D ability features and labels for a given cohort.
    Steps:
      1) Read destination and grades from Data/Task2/<cohort_year>/
      2) Load Task1 results per major to build course_id -> 18D ability dict
      3) Call build_student_features to get per-student 18D features and labels
    """
    data_task2_dir = base_dir / "Data" / "Task2" / str(cohort_year)
    if not data_task2_dir.exists():
        LOG.error("Data directory not found: %s", data_task2_dir)
        sys.exit(1)

    LOG.info("\n=== Building dataset for cohort %d (ability_year=%d) ===", cohort_year, ability_year)
    LOG.info("Data directory: %s", data_task2_dir)

    # Destination file
    dest_files = list(data_task2_dir.glob("*就业去向*.xlsx"))
    if not dest_files:
        LOG.error("No destination file (*就业去向*.xlsx) found under %s", data_task2_dir)
        sys.exit(1)
    dest_file = dest_files[0]
    LOG.info("Using destination file: %s", dest_file.name)

    # Grades file (exclude destination file)
    grade_files = [f for f in data_task2_dir.glob("*.xlsx") if f.name != dest_file.name and "就业去向" not in f.name]
    if not grade_files:
        LOG.error("No grade file found under %s (excluding destination file)", data_task2_dir)
        sys.exit(1)
    grades_file = grade_files[0]
    LOG.info("Using grades file: %s", grades_file.name)

    # Load destination and grades
    dest_df = load_destination_df(dest_file)
    grades_df = load_grades_df(grades_file)

    # Load Task1 ability dicts per major
    majors = sorted(set(grades_df["Major"].dropna().astype(str).map(normalize_major).unique()))
    ability_dicts: Dict[str, Dict[str, np.ndarray]] = {}
    for major in majors:
        try:
            task1_df = load_task1_result_for_major(base_dir, ability_year, major)
            ability_dicts[major] = build_course_ability_dict(task1_df)
            LOG.info("Loaded %d courses with ability weights for major '%s'", len(ability_dicts[major]), major)
        except FileNotFoundError as e:
            LOG.warning("No Task1 result for major '%s' in year %d: %s", major, ability_year, e)

    # Build features and labels
    features_df, labels = build_student_features(dest_df, grades_df, ability_dicts)
    LOG.info(
        "Cohort %d: built features for %d students with label distribution: %s",
        cohort_year,
        len(labels),
        np.unique(labels, return_counts=True),
    )
    return features_df, labels, ability_dicts


def compute_ability_stats_and_strength(
    features_df: pd.DataFrame,
    train_indices: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """
    Compute ability mean/std on training split and add AcademicStrength as 19th feature.
    Uses only the training subset to compute μ/σ, then applies these stats to all samples.
    
    Args:
        features_df: DataFrame with 18D ability features
        train_indices: Indices of training samples in features_df
    
    Returns:
        features_df: DataFrame with added AcademicStrength column
        ability_stats: Dictionary with mean/std for each ability dimension
    """
    ability_cols = [f"Ability_{i+1}" for i in range(18)]
    X_all = features_df[ability_cols].values
    
    # Compute μ/σ only on training subset
    X_train = X_all[train_indices]
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0] = 1.0  # avoid division by zero
    
    # Save stats
    ability_stats: Dict[str, Dict[str, float]] = {}
    for i in range(18):
        ability_stats[f"Ability_{i+1}"] = {
            "mean": float(mu[i]),
            "std": float(sigma[i]),
        }
    
    # Compute AcademicStrength for all samples using training set stats
    Z = (X_all - mu) / sigma
    academic_strength = Z.mean(axis=1)
    
    features_df = features_df.copy()
    features_df["AcademicStrength"] = academic_strength
    LOG.info(
        f"AcademicStrength column added to features_df "
        f"using stats computed on the final training subset (train size: {len(train_indices)})"
    )
    
    return features_df, ability_stats


# ------------------------ Per-cohort AcademicStrength ------------------------


def compute_ability_stats_and_strength_by_cohort(
    features_df: pd.DataFrame,
    train_indices: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Dict[str, float]]]]:
    """
    Compute per-cohort mean/std for the 18 ability dimensions on the TRAIN subset only,
    then compute AcademicStrength for ALL samples using the stats of their own cohort.

    Returns:
        features_df: DataFrame with 'AcademicStrength' column added
        ability_stats_per_year: {year: {"Ability_1": {"mean": ..., "std": ...}, ...}}
    """
    if "cohort_year" not in features_df.columns:
        raise ValueError("features_df must contain 'cohort_year' column for per-cohort stats.")

    ability_cols = [f"Ability_{i+1}" for i in range(18)]
    features_df = features_df.copy()

    # Mark training rows
    train_mask = np.zeros(len(features_df), dtype=bool)
    train_mask[train_indices] = True

    train_years = sorted(features_df.loc[train_indices, "cohort_year"].unique())
    ability_stats_per_year: Dict[int, Dict[str, Dict[str, float]]] = {}

    for year in train_years:
        year_mask_train = train_mask & (features_df["cohort_year"].values == year)
        X_train_year = features_df.loc[year_mask_train, ability_cols].values
        if X_train_year.shape[0] == 0:
            LOG.warning(f"No training samples for cohort_year={year}, skip stats for this year.")
            continue
        mu = X_train_year.mean(axis=0)
        sigma = X_train_year.std(axis=0)
        sigma[sigma == 0] = 1.0

        stats_for_year: Dict[str, Dict[str, float]] = {}
        for i in range(18):
            stats_for_year[f"Ability_{i+1}"] = {
                "mean": float(mu[i]),
                "std": float(sigma[i]),
            }
        ability_stats_per_year[int(year)] = stats_for_year

    # Compute AcademicStrength for all samples using their cohort stats
    academic_strength = np.zeros(len(features_df), dtype=float)
    for year, stats in ability_stats_per_year.items():
        year_mask_all = (features_df["cohort_year"].values == year)
        if not year_mask_all.any():
            continue
        X_year = features_df.loc[year_mask_all, ability_cols].values
        mu_vec = np.array([stats[f"Ability_{i+1}"]["mean"] for i in range(18)], dtype=float)
        sigma_vec = np.array([stats[f"Ability_{i+1}"]["std"] for i in range(18)], dtype=float)
        Z = (X_year - mu_vec) / sigma_vec
        academic_strength[year_mask_all] = Z.mean(axis=1)

    features_df["AcademicStrength"] = academic_strength
    LOG.info(
        "AcademicStrength column added using per-cohort stats computed on training subset; cohorts=%s",
        list(ability_stats_per_year.keys()),
    )
    return features_df, ability_stats_per_year

# ------------------------ Engineered features from 18D abilities ------------------------


def add_engineered_features_from_abilities(
    features_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Add engineered features derived only from the 18D ability vector.
    This does NOT use labels, so it is safe regarding data leakage.
    Returns: (new_df, new_feature_names)
    """
    ability_cols = [c for c in features_df.columns if str(c).startswith("Ability_")]
    if len(ability_cols) != 18:
        raise ValueError(f"Expected 18 ability columns, got {len(ability_cols)}")

    A = features_df[ability_cols].values.astype(float)

    # Basic statistics along the 18D ability vector
    mean_vals = A.mean(axis=1)
    std_vals = A.std(axis=1)
    max_vals = A.max(axis=1)
    min_vals = A.min(axis=1)
    range_vals = max_vals - min_vals

    # Sort abilities per student to compute top/bottom aggregates
    A_sorted = np.sort(A, axis=1)
    top2_mean = A_sorted[:, -2:].mean(axis=1)
    top3_mean = A_sorted[:, -3:].mean(axis=1)
    bottom2_mean = A_sorted[:, :2].mean(axis=1)

    # Coefficient of variation: std / mean (protect against division by zero)
    denom = np.where(mean_vals != 0.0, mean_vals, 1.0)
    cv_vals = std_vals / denom

    # Entropy of normalized ability distribution: measure of concentration
    row_sum = A.sum(axis=1, keepdims=True)
    prob = np.divide(A, row_sum, out=np.zeros_like(A), where=row_sum != 0)
    eps = 1e-8
    entropy_vals = -(prob * np.log(prob + eps)).sum(axis=1)

    df_new = features_df.copy()
    df_new["Feat_AbilityMean"] = mean_vals
    df_new["Feat_AbilityStd"] = std_vals
    df_new["Feat_AbilityMax"] = max_vals
    df_new["Feat_AbilityMin"] = min_vals
    df_new["Feat_AbilityRange"] = range_vals
    df_new["Feat_Top2Mean"] = top2_mean
    df_new["Feat_Top3Mean"] = top3_mean
    df_new["Feat_Bottom2Mean"] = bottom2_mean
    df_new["Feat_AbilityCV"] = cv_vals
    df_new["Feat_AbilityEntropy"] = entropy_vals

    extra_cols = [
        "Feat_AbilityMean",
        "Feat_AbilityStd",
        "Feat_AbilityMax",
        "Feat_AbilityMin",
        "Feat_AbilityRange",
        "Feat_Top2Mean",
        "Feat_Top3Mean",
        "Feat_Bottom2Mean",
        "Feat_AbilityCV",
        "Feat_AbilityEntropy",
    ]
    return df_new, extra_cols

# ------------------------ Model training ------------------------


def compute_class_weights(labels: np.ndarray, class2_boost: float = 1.5) -> Dict[int, float]:
    """
    Compute inverse-frequency class weights.
    Labels are 0-based (0, 1, 2) for CatBoost internal use.
    """
    unique, counts = np.unique(labels, return_counts=True)
    total = labels.shape[0]
    class_weights = {}
    for cls, cnt in zip(unique, counts):
        weight = float(total / (len(unique) * cnt))
        if int(cls) == 1:
            weight *= class2_boost
        class_weights[int(cls)] = weight
    LOG.info(f"Class weights (0-based, class2_boost={class2_boost}): {class_weights}")
    return class_weights


def train_catboost_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    class_weights: Dict[int, float],
) -> CatBoostClassifier:
    """
    Train CatBoost multi-class classifier.
    Labels are 0-based (0, 1, 2) for CatBoost internal use.
    """
    # Convert class_weights dict to list ordered by class index (0-based)
    # class_weights is {0: w0, 1: w1, 2: w2}
    max_class = int(max(class_weights.keys()))
    weight_list = [class_weights.get(i, 1.0) for i in range(max_class + 1)]
    LOG.debug(f"Class weight list for CatBoost (0-based): {weight_list}")

    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        depth=5,
        learning_rate=0.05,
        iterations=1000,
        l2_leaf_reg=3.0,
        random_seed=42,
        class_weights=weight_list,
        verbose=100,
        od_type="Iter",
        od_wait=50,
        use_best_model=True,
    )
    model.fit(X_train, y_train, eval_set=(X_valid, y_valid))
    return model


def grid_search_catboost_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    class_weights: Dict[int, float],
) -> Tuple[CatBoostClassifier, Dict[str, float]]:
    """
    Small grid search over a few CatBoost hyperparameters.
    Evaluated by validation macro-F1; returns best model and params.
    """
    max_class = int(max(class_weights.keys()))
    weight_list = [class_weights.get(i, 1.0) for i in range(max_class + 1)]

    param_grid = {
        "depth": [5, 6, 7],
        "learning_rate": [0.03, 0.05],
        "l2_leaf_reg": [3.0, 5.0, 7.0],
        "iterations": [400, 800, 1200],
    }

    best_model = None
    best_params: Dict[str, float] = {}
    best_score = -np.inf

    for depth in param_grid["depth"]:
        for lr in param_grid["learning_rate"]:
            for l2 in param_grid["l2_leaf_reg"]:
                for iters in param_grid["iterations"]:
                    LOG.info("[Grid] Try params: depth=%d, lr=%.3f, l2=%.1f, iters=%d", depth, lr, l2, iters)
                    model = CatBoostClassifier(
                        loss_function="MultiClass",
                        eval_metric="MultiClass",
                        depth=depth,
                        learning_rate=lr,
                        iterations=iters,
                        l2_leaf_reg=l2,
                        random_seed=42,
                        class_weights=weight_list,
                        verbose=0,
                        od_type="Iter",
                        od_wait=50,
                        use_best_model=True,
                    )
                    model.fit(X_train, y_train, eval_set=(X_valid, y_valid), verbose=False)
                    preds = model.predict(X_valid).reshape(-1).astype(int)
                    # Class 2 corresponds to index 1 (出国) in 0-based labels
                    class2_recall = recall_score(
                        y_valid,
                        preds,
                        labels=[1],
                        average="macro",
                        zero_division=0,
                    )
                    LOG.info("[Grid] class-2 recall=%.4f", class2_recall)
                    if class2_recall > best_score:
                        best_score = class2_recall
                        best_model = model
                        best_params = {
                            "depth": depth,
                            "learning_rate": lr,
                            "l2_leaf_reg": l2,
                            "iterations": float(model.tree_count_),
                        }
    LOG.info("[Grid] Best params: %s (valid macro-F1=%.4f)", best_params, best_score)
    return best_model, best_params

# ------------------------ Evaluation ------------------------

def evaluate_and_log(model: CatBoostClassifier, X: np.ndarray, y: np.ndarray, desc: str, 
                     label_mapping: Dict[int, int] = None) -> Dict:
    """
    Evaluate model on given split and print metrics.
    y and preds are 0-based (0, 1, 2) internally, but displayed as 1-based (1, 2, 3).
    label_mapping: {0: 1, 1: 2, 2: 3} for converting back to original labels for display.
    """
    preds_0based = model.predict(X)
    preds_0based = preds_0based.reshape(-1).astype(int)
    
    # Convert predictions and labels to 1-based for display (1, 2, 3)
    if label_mapping is None:
        label_mapping = {0: 1, 1: 2, 2: 3}
    y_1based = np.array([label_mapping.get(int(l), l+1) for l in y])
    preds_1based = np.array([label_mapping.get(int(p), p+1) for p in preds_0based])
    
    LOG.info(f"=== Evaluation on {desc} set (displayed as 1-based: 1=保研, 2=出国, 3=就业) ===")
    report = classification_report(y_1based, preds_1based, digits=4, target_names=['保研(1)', '出国(2)', '就业(3)'])
    LOG.info("\n" + report)
    cm = confusion_matrix(y_1based, preds_1based)
    LOG.info(f"Confusion matrix ({desc}):\n{cm}")

    # Build metrics summary
    metrics = {
        "report": report,
        "confusion_matrix": cm.tolist(),
    }
    return metrics


# ------------------------ Save model and metadata ------------------------


def save_model_and_metadata(
    base_dir: Path,
    model: CatBoostClassifier,
    features_df: pd.DataFrame,
    labels: np.ndarray,
    ability_stats: Dict[int, Dict[str, Dict[str, float]]],
    class_weights: Dict[int, float],
    train_metrics: Dict,
    valid_metrics: Dict,
    test_metrics: Dict,
    label_mapping: Dict[int, int] = None,
    best_params: Dict[str, float] = None,
    feature_cols: List[str] = None,
    extra_feature_cols: List[str] = None,
):
    """
    Save CatBoost model and auxiliary metadata for later prediction (Task3).
    labels are 0-based (0, 1, 2) internally, but saved as 1-based (1, 2, 3) for Task3.
    """
    if label_mapping is None:
        label_mapping = {0: 1, 1: 2, 2: 3}
    
    out_dir = base_dir / "result" / "Task2"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = out_dir / MODEL_FILENAME
    model.save_model(str(model_path))
    LOG.info(f"Model saved to {model_path}")

    legacy_model_path = out_dir / LEGACY_MODEL_FILENAME
    model.save_model(str(legacy_model_path))
    LOG.info(f"Legacy-compatible model saved to {legacy_model_path}")

    # Feature names
    if feature_cols is None:
        feature_cols = [f"Ability_{i+1}" for i in range(18)]
    ability_only_cols = [c for c in feature_cols if c.startswith("Ability_")]
    if extra_feature_cols is None:
        extra_feature_cols = []

    # Class priors (convert from 0-based to 1-based for storage)
    unique_0based, counts = np.unique(labels, return_counts=True)
    total = labels.shape[0]
    priors_1based = {label_mapping.get(int(k), k+1): float(v / total) for k, v in zip(unique_0based, counts)}
    
    # Also save class_weights as 1-based for Task3
    class_weights_1based = {label_mapping.get(k, k+1): v for k, v in class_weights.items()}

    # If best_params not provided, fallback to model attributes/defaults
    if best_params is None:
        best_params = {
            "depth": 5,
            "learning_rate": 0.05,
            "iterations": float(model.tree_count_),
            "l2_leaf_reg": 3.0,
        }

    meta = {
        "model_file": MODEL_FILENAME,
        "metadata_file": META_FILENAME,
        "training_cohorts": [2020, 2021],
        "feature_version": "23feat",
        "feature_columns": feature_cols,
        "ability_columns": ability_only_cols,
        "extra_engineered_columns": extra_feature_cols,
        "ability_stats": ability_stats,  # per-cohort stats now
        "class_weights": class_weights_1based,  # Saved as 1-based for Task3
        "class_priors": priors_1based,  # Saved as 1-based for Task3
        "label_mapping": label_mapping,  # {0: 1, 1: 2, 2: 3} for reference
        "reverse_mapping": {v: k for k, v in label_mapping.items()},  # {1: 0, 2: 1, 3: 2}
        "model_params": {
            "loss_function": "MultiClass",
            "depth": best_params.get("depth", 5),
            "learning_rate": best_params.get("learning_rate", 0.05),
            "iterations": float(best_params.get("iterations", float(model.tree_count_))),
            "l2_leaf_reg": best_params.get("l2_leaf_reg", 3.0),
            "random_seed": 42,
        },
        "metrics": {
            "train": train_metrics,
            "valid": valid_metrics,
            "test": test_metrics,
        },
    }

    meta_path = out_dir / META_FILENAME
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    LOG.info(f"Metadata saved to {meta_path}")

    legacy_meta_path = out_dir / LEGACY_META_FILENAME
    with legacy_meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    LOG.info(f"Legacy-compatible metadata saved to {legacy_meta_path}")


# ------------------------ Main pipeline ------------------------


def main():
    base_dir = Path(__file__).resolve().parent

    LOG.info("=" * 79)
    LOG.info("=== COMBINED TRAINING: 2020 + 2021 cohorts (18D abilities only) ===")
    LOG.info("=" * 79)

    # 1) Build datasets for 2020 and 2021
    features_list: List[pd.DataFrame] = []
    labels_list: List[np.ndarray] = []
    cohort_ids: List[int] = []
    for cohort_year in [2020, 2021]:
        feat_df, labels_1based, _ = build_dataset_for_cohort(
            base_dir=base_dir,
            cohort_year=cohort_year,
            ability_year=cohort_year,
        )
        # mark cohort year for per-cohort stats
        feat_df["cohort_year"] = cohort_year
        features_list.append(feat_df)
        labels_list.append(labels_1based)
        cohort_ids.extend([cohort_year] * len(labels_1based))

    # 2) Merge
    features_df = pd.concat(features_list, ignore_index=True)
    labels_1based = np.concatenate(labels_list)
    cohort_ids = np.array(cohort_ids, dtype=int)
    LOG.info(
        "Merged dataset: %d samples; label distribution (1-based): %s",
        len(labels_1based),
        np.unique(labels_1based, return_counts=True),
    )

    # 3) Convert labels to 0-based
    label_mapping = {0: 1, 1: 2, 2: 3}
    reverse_mapping = {v: k for k, v in label_mapping.items()}
    y_all = np.array([reverse_mapping[int(v)] for v in labels_1based], dtype=int)

    # 4) 60/20/20 split with stratification on (cohort, label)
    indices = np.arange(len(y_all))
    strata = np.array([f"{cohort_ids[i]}_{y_all[i]}" for i in indices])

    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=strata
    )
    y_train_val = y_all[train_val_idx]

    train_idx, valid_idx = train_test_split(
        train_val_idx, test_size=0.25, random_state=42, stratify=y_train_val
    )

    LOG.info(
        "Index split sizes: train=%d, valid=%d, test=%d (total=%d)",
        len(train_idx), len(valid_idx), len(test_idx), len(indices)
    )

    # 5) Use only the original 18D ability features (no AcademicStrength / engineered features)
    ability_stats: Dict[int, Dict[str, Dict[str, float]]] = {}
    ability_cols = [f"Ability_{i+1}" for i in range(18)]
    features_df, derived_cols = add_derived_features_from_abilities(features_df)
    extra_feature_cols: List[str] = derived_cols
    feature_cols = ability_cols + derived_cols
    X_all = features_df[feature_cols].values
    X_train = X_all[train_idx]
    X_valid = X_all[valid_idx]
    X_test = X_all[test_idx]
    y_train, y_valid, y_test = y_all[train_idx], y_all[valid_idx], y_all[test_idx]

    LOG.info(
        "Final feature shape: %s (train=%s, valid=%s, test=%s; %d features)",
        X_all.shape, X_train.shape, X_valid.shape, X_test.shape, len(feature_cols)
    )

    # 7) Train CatBoost with small grid search (optimized for class-2 accuracy)
    class_weights = compute_class_weights(y_train, class2_boost=1.7)
    model, best_params = grid_search_catboost_model(
        X_train=X_train, y_train=y_train, X_valid=X_valid, y_valid=y_valid, class_weights=class_weights
    )

    # 8) Evaluate
    train_metrics = evaluate_and_log(model, X_train, y_train, "train_all", label_mapping)
    valid_metrics = evaluate_and_log(model, X_valid, y_valid, "valid_all", label_mapping)
    test_metrics = evaluate_and_log(model, X_test, y_test, "test_all", label_mapping)

    # 9) Report predicted distribution on test set
    test_preds = model.predict(X_test).reshape(-1).astype(int)
    unique_preds, counts_preds = np.unique(test_preds, return_counts=True)
    total_preds = len(test_preds)
    for idx, cnt in zip(unique_preds, counts_preds):
        label = label_mapping.get(idx, idx + 1)
        ratio = cnt / total_preds if total_preds else 0.0
        LOG.info("Test predictions -> label %s: count=%d (ratio=%.4f)", label, cnt, ratio)

    # 10) Save model and metadata
    save_model_and_metadata(
        base_dir=base_dir,
        model=model,
        features_df=features_df,
        labels=y_all,
        ability_stats=ability_stats,
        class_weights=class_weights,
        train_metrics=train_metrics,
        valid_metrics=valid_metrics,
        test_metrics=test_metrics,
        label_mapping=label_mapping,
        best_params=best_params,
        feature_cols=feature_cols,
        extra_feature_cols=extra_feature_cols,
    )

    LOG.info("=== COMBINED TRAINING COMPLETED (2020 + 2021) ===")


if __name__ == "__main__":
    main()
