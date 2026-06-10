# -*- coding: utf-8 -*-
"""
Task3_update.py

Inverse search for graduation destination prediction using Task2's 23-feature ability model.
Given student current grades, predict current destination and search for minimum
uniform scores for un-taken required courses to achieve target destinations (保研/出国).

Input:
- Student grades: Data/Task3/{year}/Cohort{year}_NoPre20SN_masked Aug25.xlsx
- Task1 ability weights: result/Task1/{year}_{major}_result.xlsx
- Task2 model: result/Task2/task2_destination_catboost_23feat.cbm
- Task2 metadata: result/Task2/task2_destination_model_meta_23feat.json

Output:
- Excel file with predictions and inverse search results for each student

Run:
    python Task3_update.py
"""

import os
import sys
import json
import logging
import re
import pickle
import argparse
from pathlib import Path
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd

from catboost import CatBoostClassifier

# Reuse utilities from Task2_update.py
sys.path.insert(0, str(Path(__file__).parent))

# ------------------------ Configuration ------------------------

MIN_SEARCH_GRADE = 60  # default lower bound for uniform score search
MAX_SEARCH_GRADE = 98  # default upper bound for uniform score search
TASK2_MODEL_CANDIDATES = [
    "task2_destination_catboost_23feat.cbm",
    "Task2_catboost_2020_2021_23feat.cbm",
    "Task2_catboost_2020_18D_19feat.cbm",
]
TASK2_META_CANDIDATES = [
    "task2_destination_model_meta_23feat.json",
    "Task2_model_meta_2020_2021_23feat.json",
    "Task2_model_meta.json",
]
DERIVED_FEATURE_RULES = {
    "Ability_19": ["Ability_1", "Ability_2"],
    "Ability_20": ["Ability_3", "Ability_4"],
    "Ability_21": ["Ability_7", "Ability_8", "Ability_9", "Ability_16", "Ability_17"],
    "Ability_22": ["Ability_5", "Ability_6", "Ability_12", "Ability_13", "Ability_14", "Ability_15"],
    "Ability_23": ["Ability_10", "Ability_11", "Ability_18"],
}
TRAINING_PLAN_NAMES = {
    "ai": "智能科学与技术",
    "iot": "物联网工程",
    "ee": "电子信息工程",
    "tewm": "电信工程及管理",
    "ecwl": "电子商务及法律",
}

TARGET_MAJOR_CODES = {"ai", "iot", "ee", "tewm"}

# ------------------------ Logging ------------------------


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("Task3")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


LOG = setup_logger()

# ------------------------ Utility helpers ------------------------


def find_column(df: pd.DataFrame, candidates: List[str], fallback_idx: int = None) -> str:
    """Find a column name in df that matches any candidate (case-insensitive, whitespace-stripped)."""
    df_cols_normalized = {str(col).strip().lower(): col for col in df.columns}
    candidates_normalized = [str(c).strip().lower() for c in candidates]
    
    for cand_norm in candidates_normalized:
        if cand_norm in df_cols_normalized:
            return df_cols_normalized[cand_norm]
    
    for cand_norm in candidates_normalized:
        for df_col_norm, df_col in df_cols_normalized.items():
            if cand_norm in df_col_norm or df_col_norm in cand_norm:
                return df_col
    
    if fallback_idx is not None and 0 <= fallback_idx < len(df.columns):
        return df.columns[fallback_idx]
    raise KeyError(f"None of the columns {candidates} found in DataFrame.")


def normalize_course_id(cid: str) -> str:
    """Normalize course_id to consistent format (handles float strings like '3322100010.0')."""
    if not cid:
        return ""
    cid_str = str(cid).strip()
    if not cid_str or cid_str.lower() in ('nan', 'none', ''):
        return ""
    try:
        cid_float = float(cid_str)
        cid_int = int(cid_float)
        return str(cid_int).lower()
    except (ValueError, OverflowError):
        return cid_str.lower()


def normalize_major(raw_major: str) -> str:
    """Normalize major string to short code used by Task1 result files."""
    if not isinstance(raw_major, str):
        return ""
    t = raw_major.strip()
    t_lower = t.lower()
    
    mapping = {
        "iot": "iot", "物联网工程": "iot", "物联网": "iot",
        "ecwl": "ecwl", "电子商务及法律": "ecwl", "电商": "ecwl",
        "tewm": "tewm", "电信工程及管理": "tewm", "电信": "tewm", "通信工程": "tewm", "通网": "tewm",
        "ai": "ai", "智能科学与技术": "ai", "智能科学": "ai", "人工智能": "ai",
        "ee": "ee", "电子信息工程": "ee", "电子信息": "ee", "电气": "ee",
    }
    
    for key, value in mapping.items():
        if key.lower() == t_lower:
            return value
    
    for key, value in mapping.items():
        if key in t or t in key:
            return value
    
    if "创新创业" in t or "辅修" in t:
        LOG.debug(f"Minor/dual degree major detected: '{raw_major}', will be skipped")
        return t_lower
    
    LOG.warning(f"Unknown major format: '{raw_major}', using lowercase as fallback")
    return t_lower


def parse_cohort_year(filename: str) -> int:
    """Parse cohort year from filename (e.g., 'Cohort2023_NoPre20SN_masked Aug25.xlsx' -> 2023)."""
    match = re.search(r'Cohort(\d{4})', filename)
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot parse cohort year from filename: {filename}")


# ------------------------ Load Task2 model and metadata ------------------------


def load_task2_artifacts(model_dir: Path) -> Tuple[CatBoostClassifier, Optional[object], Dict, List[str]]:
    """
    Load Task2 model, scaler (if exists), metadata, and feature columns.
    Returns: (model, scaler_or_none, metadata_dict, feature_columns_list)
    """
    LOG.info(f"Loading Task2 artifacts from {model_dir}")
    
    # Load model. Prefer the normalized 2020+2021 23-feature name, keep legacy fallback.
    model_file = next((model_dir / name for name in TASK2_MODEL_CANDIDATES if (model_dir / name).exists()), None)
    if model_file is None:
        cbm_files = sorted(model_dir.glob("*.cbm"))
        if not cbm_files:
            raise FileNotFoundError(f"CatBoost model file not found in {model_dir}")
        model_file = cbm_files[0]
        LOG.warning(f"Using fallback model file: {model_file}")
    
    model = CatBoostClassifier()
    model.load_model(str(model_file))
    LOG.info(f"Loaded CatBoost model from {model_file}")
    
    # Load scaler if exists
    scaler_file = model_dir / "scaler.pkl"
    scaler = None
    if scaler_file.exists():
        with open(scaler_file, 'rb') as f:
            scaler = pickle.load(f)
        LOG.info(f"Loaded scaler from {scaler_file}")
    else:
        LOG.info("No scaler.pkl found, model will use raw features")
    
    # Load metadata. It defines the authoritative feature order used by Task3.
    meta_file = next((model_dir / name for name in TASK2_META_CANDIDATES if (model_dir / name).exists()), None)
    if meta_file is None:
        raise FileNotFoundError(f"Task2 metadata file not found in {model_dir}")
    
    with open(meta_file, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    
    feature_columns = metadata.get('feature_columns', [])
    if not feature_columns:
        raise ValueError("feature_columns not found in metadata")
    
    LOG.info(f"Loaded metadata: {len(feature_columns)} features")
    return model, scaler, metadata, feature_columns


# ------------------------ Load Task1 ability weights ------------------------


def load_task1_ability_for_major(base_dir: Path, ability_year: int, major_code: str) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """
    Load Task1 ability weights for a given major.
    Returns: (ability_dict, credit_dict)
    """
    file_name = f"{ability_year}_{major_code}_result.xlsx"
    file_path = base_dir / "result" / "Task1" / file_name
    
    if not file_path.exists():
        raise FileNotFoundError(f"Task1 result file not found for major '{major_code}': {file_path}")
    
    LOG.info(f"Loading Task1 ability weights for major '{major_code}' from {file_path}")
    df = pd.read_excel(file_path)
    
    # Find course_id column
    course_col = find_column(df, ["course_id", "Course_ID", "课程代码", "课程编号"], fallback_idx=0)
    
    # Detect ability columns (C1..C18 or last 18 numeric columns)
    ability_cols = [c for c in df.columns if re.match(r"^C\d+", str(c))]
    if len(ability_cols) == 0:
        if df.shape[1] < 19:
            raise ValueError("Not enough columns to infer 18D ability weights.")
        ability_cols = list(df.columns[-18:])
        LOG.warning(f"Ability columns not found by regex, use last 18 columns: {ability_cols}")
    if len(ability_cols) != 18:
        raise ValueError(f"Expected 18 ability columns, got {len(ability_cols)}: {ability_cols}")
    
    ability_dict: Dict[str, np.ndarray] = {}
    
    for _, row in df[[course_col] + ability_cols].iterrows():
        cid = normalize_course_id(row[course_col])
        if not cid:
            continue
        
        vec = row[ability_cols].astype(float).values
        s = vec.sum()
        if s <= 0:
            LOG.warning(f"Course {cid} has non-positive ability sum, skip.")
            continue
        vec = vec / s  # Normalize to sum 1
        ability_dict[cid] = vec
    
    LOG.info(f"Built ability dict with {len(ability_dict)} courses for major '{major_code}'")
    
    # Credit dict will be built from grades file later (not available here)
    credit_dict: Dict[str, float] = {}
    
    return ability_dict, credit_dict


# ------------------------ Load student grades ------------------------


def load_student_grades(scores_file: Path) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Load student grades from Excel/CSV file. Returns (DataFrame with SNH, Major, course_id, Score, Credit, credit_dict)."""
    LOG.info(f"Loading student grades from {scores_file}")
    suffix = scores_file.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(scores_file)
    elif suffix in (".xls", ".xlsx", ".xlsm", ".xlsb"):
        df = pd.read_excel(scores_file)
    else:
        raise ValueError(f"Unsupported grade file extension: {suffix}")
    
    # Find columns
    snh_col = find_column(df, ["SNH", "snh", "Student_ID", "学号"], fallback_idx=0)
    major_col = find_column(df, ["Current_Major", "Major", "专业"], fallback_idx=1)
    course_id_col = find_column(df, ["course_id", "Course_ID", "课程编号", "课程号"], fallback_idx=3)
    score_col = find_column(df, ["Score", "score", "Final_Score", "成绩", "Grade", "grade"])
    credit_col = find_column(df, ["Credit", "credit", "学分"], fallback_idx=9)
    attr_col = find_column(df, ["Course_Attribute", "course_attribute", "课程属性"], fallback_idx=8)
    
    # Normalize and filter
    df["SNH"] = df[snh_col].astype(str).str.strip()

    df["Major_raw"] = df[major_col].astype(str).str.strip()
    df["Major"] = df["Major_raw"].apply(normalize_major)
    
    # Filter: only keep the four target majors supported by the current Task3 data
    target_majors = TARGET_MAJOR_CODES
    before_major_filter = len(df)
    df = df[df["Major"].str.lower().isin(target_majors)]
    after_major_filter = len(df)
    LOG.info(f"Filter target majors ({', '.join(sorted(target_majors))}): {before_major_filter} -> {after_major_filter} rows")
    
    df["course_id"] = df[course_id_col].apply(normalize_course_id)
    
    # Convert score to numeric
    def score_to_float(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, (int, float, np.integer, np.floating)):
            return float(x)
        s = str(x).strip()
        if not s:
            return np.nan
        mapping = {"优": 95, "良": 85, "中": 75, "及格": 65, "不及格": 50}
        if s in mapping:
            return float(mapping[s])
        try:
            return float(s)
        except Exception:
            LOG.warning(f"Unknown score format '{s}', treat as NaN.")
            return np.nan
    
    df["Score"] = df[score_col].apply(score_to_float)

    df["Credit"] = pd.to_numeric(df[credit_col], errors="coerce")
    df["Course_Attribute"] = df[attr_col].astype(str).str.strip()
    
    # Filter: only compulsory courses
    before = len(df)
    df = df[(df["Course_Attribute"] == "必修")]
    after = len(df)
    LOG.info(f"Filter compulsory courses: {before} -> {after}")
    
    # Drop rows with missing critical fields
    df = df.dropna(subset=["Score", "Credit"])
    df = df[(df["Score"] >= 0) & (df["Score"] <= 100)]  # Valid score range
    
    LOG.info(f"Final grades DataFrame: {len(df)} rows")
    
    # Build credit dict from grades file (for each course_id, use the maximum credit if duplicates)
    credit_dict = {}
    for _, row in df.iterrows():
        cid = normalize_course_id(row["course_id"])
        credit = float(row["Credit"])
        if cid and credit > 0:
            if cid not in credit_dict or credit > credit_dict[cid]:
                credit_dict[cid] = credit
    
    LOG.info(f"Built credit dict with {len(credit_dict)} courses from grades file")

    return df[["SNH", "Major", "course_id", "Score", "Credit"]].reset_index(drop=True), credit_dict


def load_training_plan_credits(
    plan_dir: Path,
    cohort_year: int,
    major_code: str,
) -> Tuple[Dict[str, float], List[str]]:
    """
    Load credit and required_courses from the training plan for the specified major.
    Expected file pattern: {cohort_year}级{display_name}培养方案.xlsx
    """
    display_name = TRAINING_PLAN_NAMES.get(major_code.lower())
    if not display_name:
        LOG.warning(f"No training plan mapping defined for major '{major_code}', skip.")
        return {}, []

    plan_file = plan_dir / f"{cohort_year}级{display_name}培养方案.xlsx"
    if not plan_file.exists():
        LOG.warning(f"Training plan file not found for major '{major_code}': {plan_file}")
        return {}, []

    LOG.info(f"Loading training plan credits and required courses for major '{major_code}' from {plan_file}")
    df = pd.read_excel(plan_file)
    try:
        course_col = find_column(df, ["course_id", "Course_ID", "课程代码", "课程编号"], fallback_idx=0)
    except KeyError:
        LOG.error(f"Cannot find course_id column in training plan for major '{major_code}'")
        return {}, []
    try:
        credit_col = find_column(df, ["Credit", "credit", "学分"], fallback_idx=1)
    except KeyError:
        LOG.error(f"Cannot find credit column in training plan for major '{major_code}'")
        return {}, []

    # Find required column
    required_col = None
    try:
        required_col = find_column(df, ["required", "Required", "必修"])
    except KeyError:
        LOG.warning(f"Cannot find required column in training plan for major '{major_code}', no required_courses loaded")

    plan_dict: Dict[str, float] = {}
    required_courses: List[str] = []
    for _, row in df.iterrows():
        cid = normalize_course_id(row[course_col])
        credit = pd.to_numeric(row[credit_col], errors="coerce")
        if cid and pd.notna(credit):
            plan_dict[cid] = float(credit)

        # Check required
        if required_col:
            req_val = str(row[required_col]).strip().lower()
            if req_val == "必修" or req_val == "required":
                required_courses.append(cid)

    LOG.info(f"Loaded {len(plan_dict)} course credits and {len(required_courses)} required courses from training plan for major '{major_code}'")
    return plan_dict, required_courses


# ------------------------ Feature computation (18D abilities only) ------------------------


def compute_student_18d_ability(
    scores: Dict[str, float],  # course_id -> score
    ability_dict: Dict[str, np.ndarray],  # course_id -> 18D ability vector
    credit_dict: Dict[str, float],  # course_id -> credit
) -> np.ndarray:
    """
    Compute student's 18D ability vector from course scores.
    Formula: Ability_k = Σ(score_c × ability_c[k] × credit_c) / Σ(credit_c)
    """
    sum_vec = np.zeros(18, dtype=float)
    sum_credit = 0.0
    
    for cid, score in scores.items():
        cid_norm = normalize_course_id(cid)
        if cid_norm not in ability_dict:
            continue
        if cid_norm not in credit_dict or credit_dict[cid_norm] <= 0:
            continue
        
        vec = ability_dict[cid_norm]
        credit = credit_dict[cid_norm]
        contrib = score * vec * credit
        sum_vec += contrib
        sum_credit += credit
    
    if sum_credit <= 0:
        return np.zeros(18, dtype=float)
    
    ability_vec = sum_vec / sum_credit
    return ability_vec


def build_full_feature_dict_from_vec(ability_vec: np.ndarray) -> Dict[str, float]:
    base = {f"Ability_{i+1}": float(ability_vec[i]) for i in range(18)}
    for new_col, src_cols in DERIVED_FEATURE_RULES.items():
        values = [base.get(col, 0.0) for col in src_cols]
        base[new_col] = float(np.mean(values)) if values else 0.0
    return base


def assemble_features_with_derived(
    scores: Dict[str, float],
    ability_dict: Dict[str, np.ndarray],
    credit_dict: Dict[str, float],
    feature_columns: List[str],
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Assemble feature vector containing 18D abilities plus derived features."""
    ability_vec = compute_student_18d_ability(scores, ability_dict, credit_dict)
    feature_dict = build_full_feature_dict_from_vec(ability_vec)
    row = {col: feature_dict.get(col, 0.0) for col in feature_columns}
    return pd.DataFrame([row], columns=feature_columns), feature_dict


# ------------------------ Prediction ------------------------


def predict_current_destination(
    scores: Dict[str, float],
    ability_dict: Dict[str, np.ndarray],
    credit_dict: Dict[str, float],
    feature_columns: List[str],
    model: CatBoostClassifier,
    scaler: Optional[object],
    label_mapping: Dict,
) -> Tuple[int, np.ndarray]:
    """
    Predict current graduation destination from student's current scores.
    Returns: (pred_label_1based, proba_vector)
    """
    X, _ = assemble_features_with_derived(scores, ability_dict, credit_dict, feature_columns)
    
    # Transform if scaler exists
    if scaler is not None:
        if hasattr(scaler, 'feature_names_in_'):
            X.columns = scaler.feature_names_in_
        X_scaled = scaler.transform(X.values)
    else:
        X_scaled = X.values
    
    # Predict
    proba = model.predict_proba(X_scaled)[0]  # shape: (3,)
    pred_0based = int(np.argmax(proba))
    
    # Convert to 1-based label (label_mapping: {0: 1, 1: 2, 2: 3})
    if isinstance(label_mapping, dict):
        # Try both int and str keys
        pred_1based = label_mapping.get(pred_0based) or label_mapping.get(str(pred_0based)) or (pred_0based + 1)
    else:
        pred_1based = pred_0based + 1
    
    return pred_1based, proba


# ------------------------ Uniform threshold inverse search ------------------------


def find_ranges(predictions: List[Tuple[int, int]], target_class: int) -> List[Tuple[int, int]]:
    """Find score ranges where prediction equals target_class."""
    ranges = []
    start = None
    for score, pred in predictions:
        if pred == target_class:
            if start is None:
                start = score
        else:
            if start is not None:
                ranges.append((start, score - 1))
                start = None
    if start is not None:
        # Find max_score from predictions
        max_score = max(s for s, _ in predictions) if predictions else MAX_SEARCH_GRADE
        ranges.append((start, max_score))
    return ranges


def uniform_threshold_search_18d(
    current_scores: Dict[str, float],
    missing_courses: List[str],
    ability_dict: Dict[str, np.ndarray],
    credit_dict: Dict[str, float],
    feature_columns: List[str],
    model: CatBoostClassifier,
    scaler: Optional[object],
    label_mapping: Dict,
    plan_credit_dict: Dict[str, float],
    current_prediction: int,
    min_grade: int = MIN_SEARCH_GRADE,
    max_grade: int = MAX_SEARCH_GRADE,
) -> Dict:
    """
    Search for minimum uniform score for all missing courses to achieve target destinations.
    Implements Case1/Case2 policies from Optimization_model_func3_1.py.
    """
    plan_credit_dict = plan_credit_dict or {}
    missing_credits = 0.0
    for cid in missing_courses:
        credit_val = plan_credit_dict.get(cid)
        if credit_val is None:
            credit_val = credit_dict.get(cid, 0.0)
        try:
            credit_float = float(credit_val)
        except (TypeError, ValueError):
            credit_float = 0.0
        if credit_float > 0:
            missing_credits += credit_float
    
    LOG.info(f"已修课程: {len(current_scores)} 门")
    LOG.info(f"未修课程: {len(missing_courses)} 门，总学分: {missing_credits:.1f}")
    
    if len(missing_courses) == 0:
        LOG.info("所有必修课程都已修完，无需逆推")
        return {
            's_min_for_1': np.nan,
            's_min_for_2': np.nan,
            'UnknownCredits': 0.0,
            'Cost_1': 0.0,
            'Cost_2': 0.0,
            'Ranges_1': '[]',
            'Ranges_2': '[]',
            'missing_courses': [],
            'target1_scores': {},
            'target2_scores': {},
            's_min_for_1_policy': 'no_missing_courses',
            's_min_for_2_policy': 'no_missing_courses',
            'MultipleIntervalsFlag_1': 0,
            'MultipleIntervalsFlag_2': 0,
            'DominatedBy1': 0
        }
    
    # Brute-force search
    LOG.info(f"开始暴力搜索分数区间 [{min_grade}, {max_grade}]...")
    predictions = []
    for score in range(min_grade, max_grade + 1):
        plan = {cid: score for cid in missing_courses}
        all_scores = {**current_scores, **plan}
        pred_1based, _ = predict_current_destination(
            all_scores, ability_dict, credit_dict,
            feature_columns, model, scaler, label_mapping
        )
        predictions.append((score, pred_1based))
        if score % 20 == 0 or score == max_grade:
            LOG.info(f"分数 {score}: 预测去向 {pred_1based}")
    
    pred_map = {s: p for s, p in predictions}
    pred_values = [p for _, p in predictions]
    always_class1 = len(pred_values) > 0 and all(p == 1 for p in pred_values)
    always_class3 = len(pred_values) > 0 and all(p == 3 for p in pred_values)
    
    # Find ranges for target 1 and 2
    ranges_1 = find_ranges(predictions, 1)
    ranges_2 = find_ranges(predictions, 2)
    LOG.info(f"目标类1(保研)命中区间: {ranges_1}")
    LOG.info(f"目标类2(出国)命中区间: {ranges_2}")
    
    # Raw minima from first intervals
    raw_s1 = ranges_1[0][0] if ranges_1 else MAX_SEARCH_GRADE
    raw_s2 = ranges_2[0][0] if ranges_2 else max_grade
    if always_class1 and current_prediction == 1:
        raw_s1 = min_grade
        raw_s2 = min_grade
    if always_class3 and current_prediction == 3:
        raw_s1 = max_grade
        raw_s2 = max_grade
    
    multi1 = 1 if len(ranges_1) >= 2 else 0
    multi2 = 1 if len(ranges_2) >= 2 else 0
    dominated_by_1 = 1 if (len(ranges_1) == 1 and ranges_1[0] == (min_grade, max_grade)) else 0
    
    # Case 1: policy for Target=2 when multiple intervals
    s2 = raw_s2
    if always_class1 and current_prediction == 1 and not ranges_2:
        s2 = min_grade
        s2_policy = 'always_class1_target2_unreachable'
    elif always_class3 and current_prediction == 3 and not ranges_2:
        s2 = max_grade
        s2_policy = 'always_class3_target2_unreachable'
    elif not ranges_2:
        s2_policy = 'unreachable_no_interval'
    else:
        s2_policy = 'first_left_or_single'
        if raw_s2 == min_grade and multi2:
            second_left = ranges_2[1][0]
            if second_left < 70:
                s2 = second_left
                s2_policy = 'use_second_left_lt70'
            else:
                s2_policy = 'keep_60_stable_ge70'
    
    # Costs from credits
    cost_1_raw = missing_credits * (raw_s1 - min_grade) if raw_s1 < MAX_SEARCH_GRADE else np.nan
    cost_2_raw = missing_credits * (raw_s2 - min_grade) if raw_s2 < MAX_SEARCH_GRADE else np.nan
    
    # Case 2: enforce s_min_for_1 > s_min_for_2
    s1 = raw_s1
    if always_class1 and current_prediction == 1:
        s1_policy = 'always_class1_use_min_grade'
    else:
        s1_policy = 'first_left' if raw_s1 < MAX_SEARCH_GRADE else 'unreachable'
    
    if s1 <= s2:
        if ranges_1:
            widths = [(r[1] - r[0] + 1, r) for r in ranges_1]
            _, rstar = max(widths, key=lambda x: x[0])
            found = None
            for ss in range(max(s2 + 1, rstar[0]), rstar[1] + 1):
                if pred_map.get(ss) == 1:
                    found = ss
                    break
            if found is not None:
                s1 = found
                s1_policy = 'adjust_to_min_>s2_in_widest_interval'
            else:
                candidates = [r[0] for r in ranges_1 if r[0] > s2]
                if candidates:
                    s1 = min(candidates)
                    s1_policy = 'use_next_interval_left'
                else:
                    fallback = min(s2 + 10, MAX_SEARCH_GRADE)
                    s1 = fallback
                    s1_policy = 'fallback_force_s2_plus_10_cap90'
    
    # Final costs with adjusted minima
    cost_1 = missing_credits * (s1 - min_grade) if s1 < MAX_SEARCH_GRADE else np.nan
    cost_2 = missing_credits * (s2 - min_grade) if s2 < MAX_SEARCH_GRADE else np.nan
    
    LOG.info(f"保研最低分(raw→adj): {raw_s1} → {s1}, 代价: {cost_1}")
    LOG.info(f"出国最低分(raw→adj): {raw_s2} → {s2}, 代价: {cost_2}")
    
    t1_scores = {course: s1 for course in missing_courses} if s1 < MAX_SEARCH_GRADE else {}
    t2_scores = {course: s2 for course in missing_courses} if s2 < MAX_SEARCH_GRADE else {}
    
    return {
        's_min_for_1': s1,
        's_min_for_2': s2,
        'UnknownCredits': missing_credits,
        'Cost_1': cost_1,
        'Cost_2': cost_2,
        'Ranges_1': str(ranges_1),
        'Ranges_2': str(ranges_2),
        'missing_courses': missing_courses,
        'target1_scores': t1_scores,
        'target2_scores': t2_scores,
        's_min_for_1_policy': s1_policy,
        's_min_for_2_policy': s2_policy,
        'MultipleIntervalsFlag_1': multi1,
        'MultipleIntervalsFlag_2': multi2,
        'DominatedBy1': dominated_by_1
    }


# ------------------------ Main processing ------------------------


def process_single_student(
    snh: str,
    student_courses: pd.DataFrame,
    ability_dict: Dict[str, np.ndarray],
    credit_dict: Dict[str, float],
    required_courses: List[str],
    plan_credit_dict: Dict[str, float],
    feature_columns: List[str],
    model: CatBoostClassifier,
    scaler: Optional[object],
    label_mapping: Dict,
    min_grade: int = MIN_SEARCH_GRADE,
    max_grade: int = MAX_SEARCH_GRADE,
) -> Tuple[Optional[Dict], Dict]:
    """Process a single student: predict current destination and inverse search."""
    # Build current scores dict
    current_scores = {}
    for _, row in student_courses.iterrows():
        cid = normalize_course_id(row["course_id"])
        score = float(row["Score"])
        if cid and cid in ability_dict:  # Only include courses with ability weights
            current_scores[cid] = score
    
    if len(current_scores) == 0:
        LOG.warning(f"Student {snh} has no valid courses with ability weights, skip.")
        return None, {}
    
    # Find missing required courses (in required list and ability_dict)
    taken_set = set(current_scores.keys())
    missing_courses = [
        cid for cid in required_courses
        if cid not in taken_set and cid in ability_dict
    ]
    
    # Predict current destination
    pred_current, proba_current = predict_current_destination(
        current_scores, ability_dict, credit_dict,
        feature_columns, model, scaler, label_mapping
    )
    
    # Compute current 18D abilities
    ability_vec = compute_student_18d_ability(current_scores, ability_dict, credit_dict)
    ability_feature_dict = build_full_feature_dict_from_vec(ability_vec)
    
    # Inverse search
    uni_result = uniform_threshold_search_18d(
        current_scores, missing_courses, ability_dict, credit_dict,
        feature_columns, model, scaler, label_mapping,
        plan_credit_dict=plan_credit_dict,
        current_prediction=pred_current,
        min_grade=min_grade, max_grade=max_grade
    )
    
    # Build result dict
    result = {
        'SNH': snh,
        'prediction': pred_current,  # Use 'prediction' as required
        'current_prob1': float(proba_current[0]) if len(proba_current) > 0 else np.nan,
        'current_prob2': float(proba_current[1]) if len(proba_current) > 1 else np.nan,
        'current_prob3': float(proba_current[2]) if len(proba_current) > 2 else np.nan,
        'target1_min_required_score': uni_result.get('s_min_for_1', np.nan),
        'target2_min_required_score': uni_result.get('s_min_for_2', np.nan),
        'Cost_1': uni_result.get('Cost_1', np.nan),
        'Cost_2': uni_result.get('Cost_2', np.nan),
        'Ranges_1': uni_result.get('Ranges_1', '[]'),
        'Ranges_2': uni_result.get('Ranges_2', '[]'),
    }
    
    # Add 18D abilities (use C1-C18 naming as required)
    for i in range(18):
        result[f'C{i+1}'] = float(ability_feature_dict.get(f"Ability_{i+1}", 0.0))
    for idx, col in enumerate(sorted(DERIVED_FEATURE_RULES.keys(), key=lambda x: int(x.split("_")[1])), start=19):
        result[f'C{idx}'] = float(ability_feature_dict.get(col, 0.0))
    
    # Add course scores (for all required courses)
    for cid in required_courses:
        if cid in current_scores:
            result[cid] = np.nan  # 已修课程显示为空
        else:
            result[cid] = -1  # 未修课程填 -1 以示缺失
    
    return result, uni_result


def predict_students(
    scores_file: str,
    model_dir: str,
    out_dir: str,
    min_grade: int = MIN_SEARCH_GRADE,
    max_grade: int = MAX_SEARCH_GRADE,
):
    """Main function: process all students and generate predictions with inverse search. Output by major separately."""
    base_dir = Path(__file__).parent
    scores_path = base_dir / "Data" / "Task3" / scores_file if not Path(scores_file).is_absolute() else Path(scores_file)
    model_dir_path = base_dir / model_dir if not Path(model_dir).is_absolute() else Path(model_dir)
    out_dir_path = base_dir / out_dir if not Path(out_dir).is_absolute() else Path(out_dir)
    
    # Parse cohort year from filename
    cohort_year = parse_cohort_year(scores_path.name)
    LOG.info(f"Parsed cohort year: {cohort_year}")
    
    # Load Task2 model and metadata
    model, scaler, metadata, feature_columns = load_task2_artifacts(model_dir_path)
    label_mapping_raw = metadata.get('label_mapping', {})
    # Convert label_mapping to use int keys: {0: 1, 1: 2, 2: 3}
    label_mapping = {int(k): int(v) for k, v in label_mapping_raw.items()}
    LOG.info(f"Label mapping: {label_mapping}")
    
    # Load student grades and build credit dict
    grades_df, global_credit_dict = load_student_grades(scores_path)
    
    # Load Task1 ability weights and required courses for each major
    ability_dicts = {}
    required_courses_dict = {}
    plan_credit_dicts = {}
    majors_in_data = grades_df["Major"].unique()
    
    for major_code in majors_in_data:
        if not major_code or major_code.lower() in ('nan', 'none', ''):
            continue
        if "创新创业" in major_code or "辅修" in major_code:
            LOG.debug(f"Skipping minor/dual degree major: {major_code}")
            continue
        try:
            ability_dict, _ = load_task1_ability_for_major(base_dir, cohort_year, major_code)
            ability_dicts[major_code] = ability_dict
            LOG.info(f"Loaded ability weights for major '{major_code}'")
        except FileNotFoundError as e:
            LOG.warning(f"Cannot load Task1 ability weights for major '{major_code}': {e}")

    # Load from training plan
    plan_dir = base_dir / "Data" / "Task3" / str(cohort_year)
    for major_code in ability_dicts.keys():
        plan_credit_dict, required_courses = load_training_plan_credits(plan_dir, cohort_year, major_code)
        plan_credit_dicts[major_code] = plan_credit_dict
        required_courses_dict[major_code] = required_courses
        LOG.info(f"Loaded {len(required_courses)} required courses for major '{major_code}' from training plan")
        # Save required course IDs for quick inspection and print the target path
        req_txt_dir = base_dir / "result" / "Task3" / "required_course_snapshots"
        req_txt_dir.mkdir(parents=True, exist_ok=True)
        req_txt_path = req_txt_dir / f"{cohort_year}_{major_code}_required_courses.txt"
        with open(req_txt_path, "w", encoding="utf-8") as req_file:
            for cid in required_courses:
                req_file.write(f"{cid}\n")
        LOG.info(f"Required course list for major '{major_code}' saved to {req_txt_path}")

    

    if len(ability_dicts) == 0:
        raise ValueError("No valid Task1 ability weights loaded for any major")

    LOG.info(f"Loaded ability weights for {len(ability_dicts)} majors: {list(ability_dicts.keys())}")

    # Process students by major and output separately
    out_dir_path.mkdir(parents=True, exist_ok=True)
    
    combined_pred_results: List[pd.DataFrame] = []
    combined_uni_results: List[pd.DataFrame] = []
    
    for major_code, ability_dict in ability_dicts.items():
        LOG.info(f"\n=== Processing major: {major_code} ===")
        major_students = grades_df[grades_df["Major"] == major_code]
        required_courses = required_courses_dict.get(major_code, [])
        
        if len(major_students) == 0:
            LOG.warning(f"No students found for major '{major_code}'")
            continue
        
        LOG.info(f"Found {len(major_students)} students for major '{major_code}'")
        LOG.info(f"Required courses for inverse search: {len(required_courses)}")
        
        # Build credit dict for this major (merge global credit dict with Task1 courses)
        credit_dict = global_credit_dict.copy()
        plan_credit_dict = plan_credit_dicts.get(major_code, {})
        
        # Process each student
        all_results = []
        all_uni_results = []
        
        for snh, group in major_students.groupby("SNH"):
            try:
                result, uni_result = process_single_student(
                    snh, group, ability_dicts[major_code], credit_dict, required_courses,
                    plan_credit_dict, feature_columns, model, scaler,
                    label_mapping, min_grade=min_grade, max_grade=max_grade
                )
                if result is not None:
                    result['Major'] = major_code
                    all_results.append(result)
                    uni_result['SNH'] = snh
                    uni_result['Major'] = major_code
                    all_uni_results.append(uni_result)
            except Exception as e:
                LOG.error(f"Error processing student {snh} (major={major_code}): {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if len(all_results) == 0:
            LOG.warning(f"No valid results generated for major '{major_code}'")
            continue
        
        LOG.info(f"\n=== Generated results for {len(all_results)} students in major '{major_code}' ===")
        
        # Build output DataFrames
        pred_df = pd.DataFrame(all_results)
        uni_df = pd.DataFrame(all_uni_results) if all_uni_results else pd.DataFrame()
        
        combined_pred_results.append(pred_df.assign(Major=major_code))
        if not uni_df.empty:
            combined_uni_results.append(uni_df.assign(Major=major_code))
        
        # Save to Excel by major
        out_filename = f"Cohort{cohort_year}_Predictions_{major_code}.xlsx"
        out_path_full = out_dir_path / out_filename
        
        LOG.info(f"Saving results for major '{major_code}' to {out_path_full}")
        
        with pd.ExcelWriter(out_path_full, engine='xlsxwriter') as writer:
            pred_df.to_excel(writer, index=False, sheet_name='Predictions')
            if not uni_df.empty:
                uni_df.to_excel(writer, index=False, sheet_name='UniformThresholds')
        
        LOG.info(f"Major '{major_code}' completed. Output saved to {out_path_full}")
    
    if combined_pred_results:
        combined_pred_df = pd.concat(combined_pred_results, ignore_index=True)
        combined_pred_path = out_dir_path / f"Cohort{cohort_year}_Predictions_all_majors.xlsx"
        LOG.info(f"Saving combined predictions to {combined_pred_path}")
        with pd.ExcelWriter(combined_pred_path, engine='xlsxwriter') as writer:
            combined_pred_df.to_excel(writer, index=False, sheet_name='Predictions')
            if combined_uni_results:
                combined_uni_df = pd.concat(combined_uni_results, ignore_index=True)
                combined_uni_df.to_excel(writer, index=False, sheet_name='UniformThresholds')
    LOG.info(f"\nTask3 completed successfully. Results saved to {out_dir_path}")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(description="Task3: Inverse search for graduation destination prediction")
    parser.add_argument("--scores", type=str, default="2025/Cohort2025_masked Apr26.xlsx",
                        help="Student grades file (relative to Data/Task3/)")
    parser.add_argument("--model_dir", type=str, default="result/Task2",
                        help="Task2 model directory (relative to script dir or absolute)")
    parser.add_argument("--out_dir", type=str, default="result/Task3/latest",
                        help="Output directory (relative to script dir or absolute). Results will be saved by major separately.")
    parser.add_argument("--min_grade", type=int, default=MIN_SEARCH_GRADE, help="Minimum grade for search")
    parser.add_argument("--max_grade", type=int, default=MAX_SEARCH_GRADE, help="Maximum grade for search")
    
    args = parser.parse_args()
    
    predict_students(
        scores_file=args.scores,
        model_dir=args.model_dir,
        out_dir=args.out_dir,
        min_grade=args.min_grade,
        max_grade=args.max_grade,
    )


if __name__ == "__main__":
    main()
