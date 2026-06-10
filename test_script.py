"""
Test script: compute current prediction for a student and compare with a
uniform missing-course score scenario (all missing courses assigned the
same score).

Inputs (CLI):
  --snh            Target hashed student ID (required)
  --scores         Path to grades file (default: Data/Task3/2023/Cohort2023_NoPre20SN_masked Sep25.xlsx)
  --model_dir      Path to Task2 model dir (default: result/Task2)
  --missing_score  Uniform score applied to all missing required courses (default: 90)

Behavior:
  - Load grades, locate the student, detect major (2023 cohort).
  - Load Task1 ability weights for that major (2023_{major}_result.xlsx).
  - Load training plan to get required courses and plan credits.
  - Compute current ability vector and prediction (pro1/2/3).
  - Assign missing_score to all missing required courses, recompute ability
    and prediction.
  - Print comparison of probabilities and counts; no files written.
"""

'''
python test_script.py --snh 24b56f91ab67af4531242999abd99e154df308220eb51f08e7c0dfff51d25889 --missing_score 90

'''


import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

# ----------------------- Helpers -----------------------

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


def find_column(df: pd.DataFrame, candidates: List[str], fallback_idx: int = None) -> str:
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
    if cid is None:
        return ""
    cid_str = str(cid).strip()
    if not cid_str or cid_str.lower() in ("nan", "none"):
        return ""
    try:
        cid_float = float(cid_str)
        cid_int = int(cid_float)
        return str(cid_int).lower()
    except (ValueError, OverflowError):
        return cid_str.lower()


def normalize_major(raw_major: str) -> str:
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
    return t_lower


def parse_cohort_year(filename: str) -> int:
    match = re.search(r"Cohort(\d{4})", filename)
    if match:
        return int(match.group(1))
    raise ValueError(f"Cannot parse cohort year from filename: {filename}")


# ----------------------- Loading artifacts -----------------------

def load_task2_artifacts(model_dir: Path) -> Tuple[CatBoostClassifier, Optional[object], Dict, List[str]]:
    model_file = model_dir / "Task2_catboost_2020_18D_19feat.cbm"
    if not model_file.exists():
        cbm_files = list(model_dir.glob("*.cbm"))
        if not cbm_files:
            raise FileNotFoundError(f"No CatBoost model found in {model_dir}")
        model_file = cbm_files[0]
    model = CatBoostClassifier()
    model.load_model(str(model_file))

    scaler_file = model_dir / "scaler.pkl"
    scaler = None
    if scaler_file.exists():
        import pickle
        with open(scaler_file, "rb") as f:
            scaler = pickle.load(f)

    meta_file = model_dir / "Task2_model_meta.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"Task2 metadata file not found: {meta_file}")
    with open(meta_file, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    feature_columns = metadata.get("feature_columns", [])
    if not feature_columns:
        raise ValueError("feature_columns not found in metadata")
    return model, scaler, metadata, feature_columns


def load_task1_ability_for_major(base_dir: Path, ability_year: int, major_code: str) -> Dict[str, np.ndarray]:
    file_name = f"{ability_year}_{major_code}_result.xlsx"
    file_path = base_dir / "result" / "Task1" / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"Task1 result file not found: {file_path}")
    df = pd.read_excel(file_path)
    course_col = find_column(df, ["course_id", "Course_ID", "课程代码", "课程编号"], fallback_idx=0)
    ability_cols = [c for c in df.columns if re.match(r"^C\d+", str(c))]
    if len(ability_cols) == 0:
        if df.shape[1] < 19:
            raise ValueError("Not enough columns to infer 18D ability weights.")
        ability_cols = list(df.columns[-18:])
    if len(ability_cols) != 18:
        raise ValueError(f"Expected 18 ability columns, got {len(ability_cols)}")
    ability_dict: Dict[str, np.ndarray] = {}
    for _, row in df[[course_col] + ability_cols].iterrows():
        cid = normalize_course_id(row[course_col])
        if not cid:
            continue
        vec = row[ability_cols].astype(float).values
        s = vec.sum()
        if s <= 0:
            continue
        vec = vec / s  # normalize per course to sum 1
        ability_dict[cid] = vec
    return ability_dict


def load_training_plan_credits(plan_dir: Path, cohort_year: int, major_code: str) -> Tuple[Dict[str, float], List[str]]:
    display_name = TRAINING_PLAN_NAMES.get(major_code.lower())
    if not display_name:
        return {}, []
    plan_file = plan_dir / f"{cohort_year}级{display_name}培养方案.xlsx"
    if not plan_file.exists():
        return {}, []
    df = pd.read_excel(plan_file)
    try:
        course_col = find_column(df, ["course_id", "Course_ID", "课程代码", "课程编号"], fallback_idx=0)
    except KeyError:
        return {}, []
    try:
        credit_col = find_column(df, ["Credit", "credit", "学分"], fallback_idx=1)
    except KeyError:
        return {}, []
    required_col = None
    try:
        required_col = find_column(df, ["required", "Required", "必修"])
    except KeyError:
        required_col = None

    plan_dict: Dict[str, float] = {}
    required_courses: List[str] = []
    for _, row in df.iterrows():
        cid = normalize_course_id(row[course_col])
        credit = pd.to_numeric(row[credit_col], errors="coerce")
        if cid and pd.notna(credit):
            plan_dict[cid] = float(credit)
        if required_col:
            req_val = str(row[required_col]).strip().lower()
            if req_val in ("必修", "required"):
                required_courses.append(cid)
    return plan_dict, required_courses


def load_student_grades(scores_file: Path) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = pd.read_excel(scores_file)
    snh_col = find_column(df, ["SNH", "snh", "Student_ID", "学号"], fallback_idx=0)
    major_col = find_column(df, ["Current_Major", "Major", "专业"], fallback_idx=1)
    course_id_col = find_column(df, ["course_id", "Course_ID", "课程编号", "课程号"], fallback_idx=3)
    score_col = find_column(df, ["Score", "score", "Final_Score", "成绩", "Grade", "grade"])
    credit_col = find_column(df, ["Credit", "credit", "学分"], fallback_idx=9)
    attr_col = find_column(df, ["Course_Attribute", "course_attribute", "课程属性"], fallback_idx=8)

    df["SNH"] = df[snh_col].astype(str).str.strip()
    df["Major_raw"] = df[major_col].astype(str).str.strip()
    df["Major"] = df["Major_raw"].apply(normalize_major)
    df["course_id"] = df[course_id_col].apply(normalize_course_id)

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
            return np.nan

    df["Score"] = df[score_col].apply(score_to_float)
    df["Credit"] = pd.to_numeric(df[credit_col], errors="coerce")
    df["Course_Attribute"] = df[attr_col].astype(str).str.strip()

    # Keep compulsory only
    df = df[df["Course_Attribute"] == "必修"]
    df = df.dropna(subset=["Score", "Credit"])
    df = df[(df["Score"] >= 0) & (df["Score"] <= 100)]

    # credit dict (max credit per course)
    credit_dict: Dict[str, float] = {}
    for _, row in df.iterrows():
        cid = normalize_course_id(row["course_id"])
        credit = float(row["Credit"])
        if cid and credit > 0:
            if cid not in credit_dict or credit > credit_dict[cid]:
                credit_dict[cid] = credit

    return df[["SNH", "Major", "course_id", "Score", "Credit"]].reset_index(drop=True), credit_dict


# ----------------------- Ability & features -----------------------

def compute_student_18d_ability(
    scores: Dict[str, float],
    ability_dict: Dict[str, np.ndarray],
    credit_dict: Dict[str, float],
) -> np.ndarray:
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
        sum_vec += score * vec * credit
        sum_credit += credit
    if sum_credit <= 0:
        return np.zeros(18, dtype=float)
    return sum_vec / sum_credit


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
    ability_vec = compute_student_18d_ability(scores, ability_dict, credit_dict)
    feature_dict = build_full_feature_dict_from_vec(ability_vec)
    row = {col: feature_dict.get(col, 0.0) for col in feature_columns}
    return pd.DataFrame([row], columns=feature_columns), feature_dict


def predict_current_destination(
    scores: Dict[str, float],
    ability_dict: Dict[str, np.ndarray],
    credit_dict: Dict[str, float],
    feature_columns: List[str],
    model: CatBoostClassifier,
    scaler: Optional[object],
    label_mapping: Dict,
) -> Tuple[int, np.ndarray]:
    X, _ = assemble_features_with_derived(scores, ability_dict, credit_dict, feature_columns)
    if scaler is not None:
        if hasattr(scaler, "feature_names_in_"):
            X.columns = scaler.feature_names_in_
        X_scaled = scaler.transform(X.values)
    else:
        X_scaled = X.values
    proba = model.predict_proba(X_scaled)[0]
    pred_0based = int(np.argmax(proba))
    pred_1based = label_mapping.get(pred_0based) or label_mapping.get(str(pred_0based)) or (pred_0based + 1)
    return pred_1based, proba


# ----------------------- Main routine -----------------------

def main():
    parser = argparse.ArgumentParser(description="Test single student with hypothetical missing-course score")
    parser.add_argument("--snh", required=True, help="Target hashed student ID (2023 cohort)")
    parser.add_argument("--scores", type=str, default="Data/Task3/2023/Cohort2023_NoPre20SN_masked Sep25.xlsx")
    parser.add_argument("--model_dir", type=str, default="result/Task2")
    parser.add_argument("--missing_score", type=float, default=90.0)
    args = parser.parse_args()

    base_dir = Path(__file__).parent
    scores_path = Path(args.scores) if Path(args.scores).is_absolute() else base_dir / args.scores
    model_dir_path = Path(args.model_dir) if Path(args.model_dir).is_absolute() else base_dir / args.model_dir

    cohort_year = parse_cohort_year(scores_path.name)

    # Load model/meta
    model, scaler, metadata, feature_columns = load_task2_artifacts(model_dir_path)
    label_mapping_raw = metadata.get("label_mapping", {})
    label_mapping = {int(k): int(v) for k, v in label_mapping_raw.items()}

    # Load grades
    grades_df, credit_dict = load_student_grades(scores_path)
    student_df = grades_df[grades_df["SNH"] == args.snh]
    if len(student_df) == 0:
        print(f"[ERROR] Student {args.snh} not found in grades file.")
        sys.exit(1)

    major_code = student_df["Major"].iloc[0]
    if not major_code:
        print(f"[ERROR] Student {args.snh} has empty major.")
        sys.exit(1)

    # Load Task1 ability & training plan
    ability_dict = load_task1_ability_for_major(base_dir, cohort_year, major_code)
    plan_dir = base_dir / "Data" / "Task3" / str(cohort_year)
    plan_credit_dict, required_courses = load_training_plan_credits(plan_dir, cohort_year, major_code)

    # Build current scores
    current_scores: Dict[str, float] = {}
    for _, row in student_df.iterrows():
        cid = normalize_course_id(row["course_id"])
        score = float(row["Score"])
        if cid and cid in ability_dict:
            current_scores[cid] = score

    if not current_scores:
        print(f"[ERROR] Student {args.snh} has no valid courses with ability weights.")
        sys.exit(1)

    # Current prediction
    pred_cur, pro_cur = predict_current_destination(
        current_scores, ability_dict, credit_dict,
        feature_columns, model, scaler, label_mapping
    )

    # Missing courses (required & in ability dict)
    taken_set = set(current_scores.keys())
    missing_courses = [cid for cid in required_courses if cid in ability_dict and cid not in taken_set]

    merged_credit_dict = {**credit_dict, **plan_credit_dict}
    plan_missing = {cid: args.missing_score for cid in missing_courses}
    all_scores = {**current_scores, **plan_missing}

    pred_new, pro_new = predict_current_destination(
        all_scores, ability_dict, merged_credit_dict,
        feature_columns, model, scaler, label_mapping
    )

    # Outputs
    print("\n=== Student test ===")
    print(f"SNH: {args.snh}")
    print(f"Major: {major_code}")
    print(f"Cohort year: {cohort_year}")
    print(f"Current courses: {len(current_scores)}")
    print(f"Missing required courses (in ability dict): {len(missing_courses)}")
    print(f"Missing score applied: {args.missing_score}")

    def fmt_pro(p):
        return f"{p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}"

    print("\n-- Current prediction --")
    print(f"pred: {pred_cur}, pro1/2/3 = {fmt_pro(pro_cur)}")

    print("\n-- After assigning missing_score to all missing courses --")
    print(f"pred: {pred_new}, pro1/2/3 = {fmt_pro(pro_new)}")

    delta = pro_new - pro_cur
    print("\n-- Probability delta (new - current) --")
    print(f"Δpro1/2/3 = {fmt_pro(delta)}")

    if missing_courses:
        print("\nMissing courses (first 10):")
        for cid in missing_courses[:10]:
            credit_src = merged_credit_dict.get(cid, "N/A")
            print(f"  {cid} (credit={credit_src})")
    else:
        print("\nNo missing required courses found.")


if __name__ == "__main__":
    main()
