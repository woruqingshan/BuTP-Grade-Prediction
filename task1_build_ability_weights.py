# -*- coding: utf-8 -*-
"""
task1_build_ability_weights.py

Goal:
- Read 2023 course Excel files (format: course_id, course_name, category, description).
- Use hardcoded 18-dimensional ability definitions (C1-C18).
- Translate all course texts to Simplified Chinese first (cloud API, e.g., Azure).
- Build sentence embeddings (prefer sentence-transformers; fallback to TF-IDF).
- Compute a positive affinity matrix A between courses and 18 abilities.
- Scale A with Sinkhorn so each row sums to 1 and each column sums to N/18.
- Export results to Excel with validation.
- Provide interactive histogram visualization for course ability weights.

Run:
    python task1_build_ability_weights.py [--input <path>] [--out <output.xlsx>] [--viz]

Notes:
- All comments are in English per requirement.
- This file is standalone. No code reuse from the old notebook.
- 18D ability definitions are hardcoded in ABILITY_18D_DEFINITIONS.
- Cloud translation needs environment variables:
    AZURE_TRANSLATOR_KEY, AZURE_TRANSLATOR_REGION, AZURE_TRANSLATOR_ENDPOINT
- If translation is unavailable, the original text is used.
- Visualization requires matplotlib and ipywidgets (Jupyter environment).
"""

import os
import re
import sys
import json
import time
import math
import glob
import uuid
import shutil
import string
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd

# Optional deps. Code will fallback if unavailable.
try:
    from sentence_transformers import SentenceTransformer
    _HAS_ST = True
except Exception:
    _HAS_ST = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize as sk_normalize
    _HAS_SK = True
except Exception:
    _HAS_SK = False

try:
    import requests
    _HAS_REQUESTS = True
except Exception:
    _HAS_REQUESTS = False

try:
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    _HAS_MATPLOTLIB = True
except Exception:
    _HAS_MATPLOTLIB = False

try:
    import ipywidgets as widgets
    from IPython.display import display, clear_output
    _HAS_IPYWIDGETS = True
except Exception:
    _HAS_IPYWIDGETS = False


# -------------------------- Logging --------------------------

def setup_logger() -> logging.Logger:
    log = logging.getLogger("Task1_update")
    if not log.handlers:
        log.setLevel(logging.INFO)
        h = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s")
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


LOG = setup_logger()


# -------------------------- Text utils --------------------------

_CN_RANGE = re.compile(r'[\u4e00-\u9fff]')

def non_cn_ratio(text: str) -> float:
    """Approximate ratio of non-Chinese characters."""
    if not text:
        return 1.0
    total = len(text)
    if total == 0:
        return 1.0
    cn = len(_CN_RANGE.findall(text))
    return max(0.0, min(1.0, 1.0 - (cn / total)))


def norm_space(t: str) -> str:
    """Normalize spaces and punctuation."""
    if not t:
        return ""
    t = t.replace("\u3000", " ").replace("\xa0", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def join_course_text(name: str, description: str) -> str:
    """Compose the course text for embedding."""
    name = norm_space(name or "")
    description = norm_space(description or "")
    if not name and not description:
        return ""
    if not description:
        return name
    if not name:
        return description
    return f"{name}。{description}"


# -------------------------- IO: courses --------------------------

COLUMN_ALIASES = {
    "course_id": {"course_id"},
    "course_name": {"course_name"},
    "category": {"category"},
    "description": {"description"}
}

def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map headers to fixed keys: course_id, course_name, category, required, description."""
    mapping = {}
    cols = list(df.columns)
    for c in cols:
        c_str = str(c).strip()
        c_lower = c_str.lower().strip()
        
        # Check for exact match (case-insensitive)
        if c_lower == "course_id":
            mapping[c] = "course_id"
        elif c_lower == "course_name":
            mapping[c] = "course_name"
        elif c_lower == "category":
            mapping[c] = "category"
        elif c_lower == "required":
            mapping[c] = "required"
        elif c_lower == "description":
            mapping[c] = "description"
    
    df = df.rename(columns=mapping)
    
    # Ensure all required keys exist
    for k in ["course_id", "course_name", "category", "required", "description"]:
        if k not in df.columns:
            df[k] = ""  # Default empty string for missing columns
    
    return df[["course_id", "course_name", "category", "required", "description"]]


def scan_excel_files(prime_dir: str) -> List[str]:
    """
    Scan Excel files in prime directory.
    Returns list of full file paths.
    """
    p = Path(prime_dir)
    if not p.exists():
        raise FileNotFoundError(f"Prime directory not found: {prime_dir}")
    
    files = sorted(glob.glob(str(p / "*.xlsx"))) + sorted(glob.glob(str(p / "*.xls")))
    return files


def select_excel_file_interactive(prime_dir: str) -> str:
    """
    Interactive file selection from prime directory.
    Returns full path of selected file.
    """
    files = scan_excel_files(prime_dir)
    
    if not files:
        raise FileNotFoundError(f"No Excel files found in {prime_dir}")
    
    print("\n" + "="*60)
    print("发现以下Excel文件：")
    print("="*60)
    for idx, f in enumerate(files, 1):
        filename = Path(f).name
        print(f"[{idx}] {filename}")
    print("="*60)
    
    while True:
        try:
            choice = input(f"\n请选择要处理的文件（输入序号 1-{len(files)}）：").strip()
            choice_num = int(choice)
            if 1 <= choice_num <= len(files):
                selected_file = files[choice_num - 1]
                print(f"\n已选择：{Path(selected_file).name}")
                return selected_file
            else:
                print(f"无效的序号，请输入 1-{len(files)} 之间的数字")
        except ValueError:
            print("请输入有效的数字")
        except KeyboardInterrupt:
            print("\n\n程序已取消")
            sys.exit(0)


def get_chinese_file_path(prime_file_path: str, chinese_dir: str) -> Path:
    """
    Generate Chinese file path from prime file path.
    Rule: replace 'prime' with 'chinese' in filename.
    Example: 2023_iot_prime.xlsx -> 2023_iot_chinese.xlsx
    """
    prime_file = Path(prime_file_path)
    chinese_filename = prime_file.name.replace('prime', 'chinese')
    return Path(chinese_dir) / chinese_filename


def load_courses_from_file(file_path: str) -> pd.DataFrame:
    """
    Load courses from a single Excel file.
    Expected Excel format: course_id, course_name, category, description
    Returns DataFrame with columns: course_id, course_name, category, description.
    Filters out rows where the first column (course_id) is empty.
    """
    try:
        df = pd.read_excel(file_path)
        df = _standardize_columns(df)
        LOG.info(f"Loaded {len(df)} rows from {file_path}")
        
        # Filter out rows where the first column (course_id) is empty
        # Check for both NaN and empty string
        before_filter = len(df)
        df = df.copy()
        df = df.fillna("")  # Fill NaN with empty string for consistent checking
        
        # Filter: keep rows where course_id is not empty
        # Check if course_id is not empty string and not whitespace-only
        mask = df["course_id"].astype(str).str.strip() != ""
        df = df[mask].reset_index(drop=True)
        after_filter = len(df)
        
        if before_filter != after_filter:
            LOG.info(f"Filtered out {before_filter - after_filter} rows with empty course_id. Remaining: {after_filter} rows")
        
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to load Excel file {file_path}: {e}")


# -------------------------- IO: abilities --------------------------

# 18维能力定义（硬编码在代码中）
ABILITY_18D_DEFINITIONS = [
    {
        "id": "C1",
        "name": "科学、数学和工程原理",
        "desc": "应用数学、统计学、自然科学和工程原理知识解决复杂问题。其中一些是处于特定学科前沿的知识。"
    },
    {
        "id": "C2",
        "name": "问题分析",
        "desc": "应用数学、统计学、自然科学和工程原理的基本原理分析复杂问题，得出有根据的结论。"
    },
    {
        "id": "C3",
        "name": "分析工具和技术",
        "desc": "选择并应用适当的计算和分析技术来模拟复杂问题，认识到所用技术的局限性。"
    },
    {
        "id": "C4",
        "name": "技术文献",
        "desc": "选择和评估技术文献和其他信息来源，以解决复杂问题。"
    },
    {
        "id": "C5",
        "name": "设计",
        "desc": "为复杂问题设计解决方案，适当地满足社会、用户、业务和客户的需求。这将涉及考虑适用的健康与安全、多样性、包容性、文化、社会、环境和商业事项、业务守则和行业标准。"
    },
    {
        "id": "C6",
        "name": "综合/系统方法",
        "desc": "应用综合或系统的方法来解决复杂问题。"
    },
    {
        "id": "C7",
        "name": "可持续发展",
        "desc": "评估和分析复杂问题的解决方案对环境和社会的影响，尽量减少不利影响。"
    },
    {
        "id": "C8",
        "name": "职业道德",
        "desc": "识别和分析道德问题，并根据专业行为准则做出合理的道德选择。"
    },
    {
        "id": "C9",
        "name": "风险",
        "desc": "通过风险管理流程来识别、评估和减轻与特定项目或活动相关的风险（不确定性的影响）。"
    },
    {
        "id": "C10",
        "name": "安全",
        "desc": "采取全面和适度的方法降低安全风险。"
    },
    {
        "id": "C11",
        "name": "平等、多样性和包容性（EDI）",
        "desc": "在工程实践中采用包容性方法，并认识到支持平等、多样性和包容性的责任、益处和重要性。"
    },
    {
        "id": "C12",
        "name": "实践和工作坊技能",
        "desc": "运用实验室和工作坊实践技能研究复杂问题。"
    },
    {
        "id": "C13",
        "name": "材料、设备、技术和工艺",
        "desc": "选择和应用合适的材料、设备、工程技术和工艺，认识到它们的局限性。"
    },
    {
        "id": "C14",
        "name": "质量管理",
        "desc": "讨论质量管理体系和持续改进在复杂问题中的作用。认识和讨论质量管理体系的作用。"
    },
    {
        "id": "C15",
        "name": "工程与项目管理",
        "desc": "运用工程管理原则、商业环境、项目和变更管理以及相关法律事宜的知识，包括知识产权。"
    },
    {
        "id": "C16",
        "name": "团队合作",
        "desc": "作为个人，作为团队成员或领导者，有效地发挥作用。"
    },
    {
        "id": "C17",
        "name": "沟通",
        "desc": "与技术人员和非技术人员就复杂的工程问题进行有效沟通。"
    },
    {
        "id": "C18",
        "name": "终身学习",
        "desc": "计划和记录自我学习和发展，作为终身学习/持续专业进修的基础。"
    }
]


def load_abilities() -> List[Dict[str, str]]:
    """
    Load 18-dimensional ability definitions from hardcoded data.
    Returns a list of dicts [{id:'C1', name:..., desc:..., text: name+'。'+desc}, ...] length 18.
    """
    abilities = []
    for ab in ABILITY_18D_DEFINITIONS:
        name = ab["name"]
        desc = ab["desc"]
        text = f"{name}。{desc}" if desc else name
        abilities.append({
            "id": ab["id"],
            "name": name,
            "desc": desc,
            "text": text
        })
    return abilities


# -------------------------- Cloud translation --------------------------

class TranslatorConfig:
    def __init__(self):
        self.key = os.getenv("AZURE_TRANSLATOR_KEY", "").strip()
        self.region = os.getenv("AZURE_TRANSLATOR_REGION", "").strip()
        self.endpoint = os.getenv("AZURE_TRANSLATOR_ENDPOINT", "").strip()
        # Typical endpoint: https://api.cognitive.microsofttranslator.com/translate

        # Cache path
        self.cache_dir = Path(".cache")
        self.cache_dir.mkdir(exist_ok=True)
        self.cache_file = self.cache_dir / "translator_cache.json"
        self._cache = {}
        if self.cache_file.exists():
            try:
                self._cache = json.loads(self.cache_file.read_text(encoding="utf-8"))
            except Exception:
                self._cache = {}

    def save_cache(self):
        try:
            self.cache_file.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            LOG.warning(f"Failed to save translation cache: {e}")


def translate_batch_azure(texts: List[str], cfg: TranslatorConfig, target_lang: str = "zh-Hans") -> List[str]:
    """
    Translate texts to Simplified Chinese using Azure.
    If env is not configured or requests not available, returns original texts.
    Includes cache and basic backoff.
    """
    if not texts:
        return []
    if not _HAS_REQUESTS or not (cfg.key and cfg.region and cfg.endpoint):
        # No translation available
        LOG.warning("Translation disabled (missing env or requests). Using original texts.")
        return texts

    out = []
    BATCH = 50
    headers = {
        "Ocp-Apim-Subscription-Key": cfg.key,
        "Ocp-Apim-Subscription-Region": cfg.region,
        "Content-type": "application/json"
    }
    params = {"api-version": "3.0", "to": target_lang}

    for i in range(0, len(texts), BATCH):
        chunk = texts[i:i+BATCH]
        # Check cache
        req_body = []
        cache_idx = []
        for idx, s in enumerate(chunk):
            s = s or ""
            key = f"{hash(s)}"
            if key in cfg._cache:
                out.append(cfg._cache[key])
            else:
                req_body.append({"text": s})
                cache_idx.append((len(out), key))
                out.append(None)  # placeholder

        if not req_body:
            continue

        # Backoff loop
        success = False
        delay = 1.0
        for attempt in range(5):
            try:
                resp = requests.post(cfg.endpoint, params=params, headers=headers, json=req_body, timeout=20)
                if resp.status_code == 200:
                    data = resp.json()
                    for j, item in enumerate(data):
                        trans = item.get("translations", [{}])[0].get("text", "")
                        pos, key = cache_idx[j]
                        out[pos] = trans
                        cfg._cache[key] = trans
                    success = True
                    break
                else:
                    LOG.warning(f"Translate HTTP {resp.status_code}: {resp.text[:200]}")
            except Exception as e:
                LOG.warning(f"Translate error: {e}")
            time.sleep(delay)
            delay *= 2.0

        if not success:
            # Fallback to original for this chunk
            LOG.warning("Translation failed for a chunk. Use original for that chunk.")
            # Fill None with originals
            idx2 = 0
            for pos, key in cache_idx:
                # out[pos] remains None, replace with original
                out[pos] = chunk[idx2]
                idx2 += 1

        # Save cache every chunk
        cfg.save_cache()

    return out


def translate_courses_to_cn(course_texts: List[str], cfg: TranslatorConfig, cn_threshold: float = 0.5) -> List[str]:
    """
    Only translate when non-Chinese ratio is high.
    """
    todo_idx = [i for i, t in enumerate(course_texts) if non_cn_ratio(t) >= cn_threshold]
    out = list(course_texts)
    if not todo_idx:
        return out
    to_trans = [course_texts[i] for i in todo_idx]
    LOG.info(f"Translating {len(to_trans)} course texts to Chinese...")
    transed = translate_batch_azure(to_trans, cfg, target_lang="zh-Hans")
    for k, i in enumerate(todo_idx):
        out[i] = transed[k]
    return out


def translate_and_save_to_chinese(prime_file_path: str, chinese_dir: str, 
                                  courses_df: pd.DataFrame, cfg: TranslatorConfig) -> str:
    """
    Translate course texts and save to chinese directory.
    Returns path to saved Chinese file.
    """
    # Ensure chinese directory exists
    chinese_path = Path(chinese_dir)
    chinese_path.mkdir(parents=True, exist_ok=True)
    
    # Generate chinese file path
    chinese_file_path = get_chinese_file_path(prime_file_path, chinese_dir)
    
    # Get course texts
    course_names = courses_df["course_name"].astype(str).tolist()
    descriptions = courses_df["description"].astype(str).tolist()
    course_texts = [join_course_text(n, d) for n, d in zip(course_names, descriptions)]
    
    # Translate
    translated_texts = translate_courses_to_cn(course_texts, cfg, cn_threshold=0.5)
    
    # Update dataframe with translated texts
    # Split translated texts back to name and description (simple approach: assume format is "name。description")
    translated_df = courses_df.copy()
    for idx, trans_text in enumerate(translated_texts):
        if "。" in trans_text and trans_text != course_texts[idx]:
            # If translation occurred, update description
            parts = trans_text.split("。", 1)
            if len(parts) == 2:
                translated_df.at[idx, "course_name"] = parts[0]
                translated_df.at[idx, "description"] = parts[1]
            else:
                translated_df.at[idx, "description"] = trans_text
    
    # Save to chinese file
    translated_df.to_excel(chinese_file_path, index=False)
    LOG.info(f"翻译完成，已保存到：{chinese_file_path}")
    
    return str(chinese_file_path)


# -------------------------- Embedding --------------------------

def build_embeddings(texts: List[str],
                     model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
                     device: Optional[str] = None) -> np.ndarray:
    """
    Prefer sentence-transformers. Fallback to TF-IDF when ST is unavailable.
    Returns L2-normalized vectors (num_texts x dim).
    """
    texts = [t or "" for t in texts]
    if _HAS_ST:
        LOG.info(f"Embedding with SentenceTransformer: {model_name}")
        model = SentenceTransformer(model_name, device=device if device else None)
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        return np.asarray(vecs, dtype=np.float32)

    # Fallback: TF-IDF with char n-grams as a sentence embedding
    if not _HAS_SK:
        raise RuntimeError("Neither sentence-transformers nor scikit-learn is available.")
    LOG.warning("SentenceTransformer not available. Fallback to TF-IDF char n-gram embeddings.")
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
    X = vec.fit_transform(texts)
    # L2 normalize rows
    X = sk_normalize(X, norm="l2", axis=1, copy=False)
    return X.toarray().astype(np.float32)


# -------------------------- Affinity construction --------------------------

def softmax_row(X: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Row-wise softmax with temperature."""
    X = X / max(1e-12, float(tau))
    X = X - X.max(axis=1, keepdims=True)
    np.exp(X, out=X)
    denom = X.sum(axis=1, keepdims=True) + 1e-12
    return X / denom


def softmax_col(X: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Column-wise softmax with temperature."""
    X = X / max(1e-12, float(tau))
    X = X - X.max(axis=0, keepdims=True)
    np.exp(X, out=X)
    denom = X.sum(axis=0, keepdims=True) + 1e-12
    return X / denom


def cosine_sim(E: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Cosine similarity given L2-normalized embeddings."""
    return E @ G.T  # assuming rows are normalized


def _build_ability_vocab(ability_texts: List[str]) -> List[str]:
    """Build a small vocabulary from abilities. Use char 2–4 grams (language-agnostic)."""
    voc = set()
    for t in ability_texts:
        t = norm_space(t or "")
        # collect raw tokens or n-grams; here we rely on char n-gram later via TF-IDF
        # keep words to encourage shared units in Latin texts as well
        for w in re.split(r"[\s,;，；。.!?？：:、/]+", t):
            w = w.strip()
            if len(w) >= 2:
                voc.add(w)
    # Top level: we will pass None vocabulary to TfidfVectorizer with char n-grams.
    # But we keep voc as a marker list for ability coverage extraction.
    return sorted(voc)


def compute_tfidf_coverage(course_texts: List[str], ability_texts: List[str]) -> np.ndarray:
    """
    Compute coverage c[i,k] in [0,1] using TF-IDF overlap on char n-grams.
    c[i,k] ~ normalized dot between course i tf-idf and ability k tf-idf (binarized ability).
    """
    if not _HAS_SK:
        # No sklearn; return zeros
        return np.zeros((len(course_texts), len(ability_texts)), dtype=np.float32)

    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
    Xc = vec.fit_transform(course_texts)         # N x V
    Xa = vec.transform(ability_texts)            # K x V

    # Binarize ability features to emphasize coverage
    Xa_bin = (Xa > 0).astype(np.float32)

    # Compute coverage: (Xc * Xa_bin^T) / (sum(Xa_bin))
    # Note: Xc is tf-idf weights; Xa_bin is binary mask of ability features
    den = np.asarray(Xa_bin.sum(axis=1)).reshape(-1) + 1e-12  # K
    C = Xc @ Xa_bin.T                                         # N x K
    C = C.toarray().astype(np.float32)
    C = C / den.reshape(1, -1)
    # Clip to [0,1] since it is a coverage ratio
    np.clip(C, 0.0, 1.0, out=C)
    return C


def compute_affinity(E: np.ndarray,
                     G: np.ndarray,
                     course_texts_cn: List[str],
                     ability_texts_cn: List[str],
                     course_names_cn: Optional[List[str]] = None,
                     course_descriptions_cn: Optional[List[str]] = None,
                     ability_names_cn: Optional[List[str]] = None,
                     ability_descriptions_cn: Optional[List[str]] = None,
                     name_weight: float = 0.5,
                     alpha: float = 1.0,
                     beta: float = 0.3,
                     gamma: float = 0.2,
                     delta: float = 1e-6,
                     tau: float = 1.0) -> np.ndarray:
    """
    Build a positive affinity matrix A (N x 18).
    A = alpha*S+ + beta*C + gamma*(P ⊙ Q) + delta*U
      where:
        S+ = relu(cosine(E, G)) + eps
        C  = tf-idf coverage (weighted combination of name and description if provided)
        P  = softmax_row(S+ / tau)
        Q  = softmax_col(S+ / tau)
        U  = all-ones matrix
    
    Args:
        E: Course embeddings (N x d), already weighted combination of name and description
        G: Ability embeddings (18 x d), already weighted combination of name and description
        course_texts_cn: Combined course texts (for backward compatibility)
        ability_texts_cn: Combined ability texts (for backward compatibility)
        course_names_cn: Course names (optional, for weighted TF-IDF coverage)
        course_descriptions_cn: Course descriptions (optional, for weighted TF-IDF coverage)
        ability_names_cn: Ability names (optional, for weighted TF-IDF coverage)
        ability_descriptions_cn: Ability descriptions (optional, for weighted TF-IDF coverage)
        name_weight: Weight for name in TF-IDF coverage (default: 0.5, applies to both courses and abilities)
    """
    N = E.shape[0]
    K = G.shape[0]

    S = cosine_sim(E, G)  # N x K
    # Non-negative similarity with small epsilon
    eps = 1e-6
    S_pos = np.maximum(S, 0.0) + eps

    # Row/col softmax components
    P = softmax_row(S_pos.copy(), tau=tau)
    Q = softmax_col(S_pos.copy(), tau=tau)

    # Coverage by TF-IDF
    # If names and descriptions are provided separately for both courses and abilities,
    # use weighted combination (50-50 for both sides)
    if (course_names_cn is not None and course_descriptions_cn is not None and
        ability_names_cn is not None and ability_descriptions_cn is not None):
        # Compute 4 combinations: course_name vs ability_name, course_name vs ability_desc,
        #                         course_desc vs ability_name, course_desc vs ability_desc
        C_nn = compute_tfidf_coverage(course_names_cn, ability_names_cn)  # name vs name
        C_nd = compute_tfidf_coverage(course_names_cn, ability_descriptions_cn)  # name vs desc
        C_dn = compute_tfidf_coverage(course_descriptions_cn, ability_names_cn)  # desc vs name
        C_dd = compute_tfidf_coverage(course_descriptions_cn, ability_descriptions_cn)  # desc vs desc
        
        # Weighted combination: (name_weight * course_name + desc_weight * course_desc) 
        #                     vs (name_weight * ability_name + desc_weight * ability_desc)
        desc_weight = 1.0 - name_weight
        C = (name_weight * name_weight * C_nn +  # course_name vs ability_name
             name_weight * desc_weight * C_nd +   # course_name vs ability_desc
             desc_weight * name_weight * C_dn +   # course_desc vs ability_name
             desc_weight * desc_weight * C_dd)    # course_desc vs ability_desc
        LOG.info(f"TF-IDF coverage: using weighted combination (course name: {name_weight:.1%}, course desc: {desc_weight:.1%}, "
                f"ability name: {name_weight:.1%}, ability desc: {desc_weight:.1%})")
    elif course_names_cn is not None and course_descriptions_cn is not None:
        # Only course side is weighted, ability side uses combined text
        C_names = compute_tfidf_coverage(course_names_cn, ability_texts_cn)
        C_descriptions = compute_tfidf_coverage(course_descriptions_cn, ability_texts_cn)
        desc_weight = 1.0 - name_weight
        C = name_weight * C_names + desc_weight * C_descriptions
        LOG.info(f"TF-IDF coverage: using weighted combination for courses only (name: {name_weight:.1%}, description: {desc_weight:.1%})")
    else:
        # Fallback to combined text (for backward compatibility)
        C = compute_tfidf_coverage(course_texts_cn, ability_texts_cn)
        LOG.info("TF-IDF coverage: using combined text (fallback mode)")

    # Blend
    A = alpha * S_pos + beta * C + gamma * (P * Q) + delta * np.ones_like(S_pos, dtype=np.float32)

    # Ensure strictly positive
    A = np.maximum(A, 1e-12)
    return A.astype(np.float64)  # use float64 for Sinkhorn stability


# -------------------------- Sinkhorn scaling --------------------------

def sinkhorn_scale(A: np.ndarray,
                   r: np.ndarray,
                   c: np.ndarray,
                   tol: float = 1e-8,
                   max_iter: int = 10000) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Scale positive matrix A by diagonal factors to achieve row sums r and column sums c.
    W = diag(u) A diag(v), s.t. W 1 = r, W^T 1 = c.
    Use iterative scaling (Sinkhorn-Knopp) in log-space for stability.

    Requirements:
      - A > 0 (strictly positive). Add epsilon if needed.

    Returns:
      W, info dict with max_error and iters.
    """
    if np.any(A <= 0):
        raise ValueError("Matrix A must be strictly positive.")

    N, K = A.shape
    if r.shape[0] != N or c.shape[0] != K:
        raise ValueError("Shape mismatch in r or c.")

    # Convert to log-space
    logA = np.log(A)
    logu = np.zeros(N, dtype=np.float64)
    logv = np.zeros(K, dtype=np.float64)

    # Precompute logs of targets
    logr = np.log(r + 1e-300)
    logc = np.log(c + 1e-300)

    # Iterations
    for it in range(max_iter):
        # Update u to match rows
        # row_sums = exp(logu) * (A * exp(logv)) summed over cols
        # In log: log_row = logsumexp(logA + logv)
        log_row = logsumexp(logA + logv.reshape(1, -1), axis=1)
        logu = logr - log_row

        # Update v to match cols
        log_col = logsumexp((logA + logu.reshape(-1, 1)), axis=0)
        logv = logc - log_col

        if it % 50 == 0 or it == max_iter - 1:
            W = np.exp(logu.reshape(-1, 1) + logA + logv.reshape(1, -1))
            rs = W.sum(axis=1)
            cs = W.sum(axis=0)
            err = max(float(np.max(np.abs(rs - r))), float(np.max(np.abs(cs - c))))
            if err < tol:
                return W, {"iters": it + 1, "max_error": err}
    # Final check
    W = np.exp(logu.reshape(-1, 1) + logA + logv.reshape(1, -1))
    rs = W.sum(axis=1)
    cs = W.sum(axis=0)
    err = max(float(np.max(np.abs(rs - r))), float(np.max(np.abs(cs - c))))
    return W, {"iters": max_iter, "max_error": err}


def logsumexp(X: np.ndarray, axis: int) -> np.ndarray:
    """Stable log-sum-exp."""
    m = np.max(X, axis=axis, keepdims=True)
    Y = np.log(np.sum(np.exp(X - m), axis=axis, keepdims=True)) + m
    return Y.squeeze(axis=axis)


# -------------------------- Pipeline --------------------------

def analyze(prime_file_path: str,
            chinese_dir: str,
            result_dir: str,
            model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
            device: Optional[str] = None,
            alpha: float = 1.0,
            beta: float = 0.3,
            gamma: float = 0.2,
            delta: float = 1e-6,
            tau: float = 1.0,
            tol: float = 1e-8,
            max_iter: int = 10000) -> Tuple[pd.DataFrame, np.ndarray, str]:
    """
    End-to-end analysis with interactive workflow.
    Returns: (courses_df, ability_matrix, result_file_path)
    """
    # 1) Check if Chinese file exists
    chinese_file_path = get_chinese_file_path(prime_file_path, chinese_dir)
    
    if chinese_file_path.exists():
        LOG.info(f"找到对应的中文文件：{chinese_file_path.name}")
        LOG.info("跳过翻译阶段，直接使用中文文件")
        courses_df = load_courses_from_file(str(chinese_file_path))
    else:
        LOG.info(f"未找到对应的中文文件：{chinese_file_path.name}")
        LOG.info("开始翻译...")
        # Load from prime file
        courses_df = load_courses_from_file(prime_file_path)
        # Translate and save to chinese
        cfg = TranslatorConfig()
        translate_and_save_to_chinese(prime_file_path, chinese_dir, courses_df, cfg)
        # Reload translated file
        chinese_file_path = get_chinese_file_path(prime_file_path, chinese_dir)
        courses_df = load_courses_from_file(str(chinese_file_path))
    
    # 2) Prepare course texts
    course_names = courses_df["course_name"].astype(str).tolist()
    descriptions = courses_df["description"].astype(str).tolist()
    # Normalize names and descriptions separately
    course_names_norm = [norm_space(n or "") for n in course_names]
    descriptions_norm = [norm_space(d or "") for d in descriptions]
    # Keep combined text for backward compatibility (optional, not used for embedding)
    course_texts = [join_course_text(n, d) for n, d in zip(course_names_norm, descriptions_norm)]
    LOG.info(f"Total courses: {len(course_texts)}")

    # 3) Load abilities (hardcoded)
    abilities = load_abilities()
    ability_ids = [a["id"] for a in abilities]
    ability_names = [a["name"] for a in abilities]
    ability_descriptions = [a["desc"] for a in abilities]
    # Normalize ability names and descriptions separately
    ability_names_norm = [norm_space(n or "") for n in ability_names]
    ability_descriptions_norm = [norm_space(d or "") for d in ability_descriptions]
    # Keep combined text for backward compatibility (optional, not used for embedding)
    ability_texts = [a["text"] for a in abilities]
    K = len(ability_texts)
    assert K == 18, f"Expect 18 abilities, got {K}"

    # 4) Embeddings (Chinese)
    # Embed course names and descriptions separately to ensure 50-50 semantic weight
    # This ensures course name contributes 50% regardless of description length
    LOG.info("Embedding course names separately...")
    E_names = build_embeddings(course_names_norm, model_name=model_name, device=device)  # N x d
    LOG.info("Embedding course descriptions separately...")
    E_descriptions = build_embeddings(descriptions_norm, model_name=model_name, device=device)  # N x d
    
    # Note: build_embeddings already returns L2-normalized vectors
    # Weighted combination: 50% name + 50% description
    NAME_WEIGHT = 0.5
    DESC_WEIGHT = 0.5
    E = NAME_WEIGHT * E_names + DESC_WEIGHT * E_descriptions
    
    # L2 normalize the combined embedding (weighted sum of normalized vectors is not normalized)
    E = row_l2_normalize(E)
    LOG.info(f"Course embeddings: using weighted combination (name: {NAME_WEIGHT:.1%}, description: {DESC_WEIGHT:.1%})")
    
    # Embed ability names and descriptions separately to ensure 50-50 semantic weight
    # This ensures ability name contributes 50% regardless of description length
    LOG.info("Embedding ability names separately...")
    G_names = build_embeddings(ability_names_norm, model_name=model_name, device=device)  # 18 x d
    LOG.info("Embedding ability descriptions separately...")
    G_descriptions = build_embeddings(ability_descriptions_norm, model_name=model_name, device=device)  # 18 x d
    
    # Note: build_embeddings already returns L2-normalized vectors
    # Weighted combination: 50% name + 50% description
    G = NAME_WEIGHT * G_names + DESC_WEIGHT * G_descriptions
    
    # L2 normalize the combined embedding (weighted sum of normalized vectors is not normalized)
    G = row_l2_normalize(G)
    LOG.info(f"Ability embeddings: using weighted combination (name: {NAME_WEIGHT:.1%}, description: {DESC_WEIGHT:.1%})")

    # 5) Affinity matrix A (positive)
    # Pass names and descriptions separately for weighted TF-IDF coverage calculation
    # Both course and ability sides use 50-50 weighted combination
    A = compute_affinity(E, G, course_texts, ability_texts,
                         course_names_cn=course_names_norm,
                         course_descriptions_cn=descriptions_norm,
                         ability_names_cn=ability_names_norm,
                         ability_descriptions_cn=ability_descriptions_norm,
                         name_weight=NAME_WEIGHT,
                         alpha=alpha, beta=beta, gamma=gamma, delta=delta, tau=tau)

    # 6) Sinkhorn scaling
    N = A.shape[0]
    r = np.ones(N, dtype=np.float64)                # each row sums to 1
    c = np.full(18, float(N) / 18.0, dtype=np.float64)  # each column sums to N/18
    LOG.info("Running Sinkhorn scaling...")
    W, info = sinkhorn_scale(A, r, c, tol=tol, max_iter=max_iter)
    LOG.info(f"Sinkhorn done. iters={info['iters']} max_error={info['max_error']:.3e}")

    # 7) Export results
    result_file_path = export_results(result_dir, prime_file_path, courses_df, ability_ids, W)
    
    return courses_df, W, result_file_path


def row_l2_normalize(X: np.ndarray) -> np.ndarray:
    """L2-normalize rows."""
    denom = np.linalg.norm(X, ord=2, axis=1, keepdims=True) + 1e-12
    return (X / denom).astype(np.float32)


def export_results(result_dir: str,
                   prime_file_path: str,
                   courses_df: pd.DataFrame,
                   ability_ids: List[str],
                   W: np.ndarray) -> str:
    """
    Save analysis results to Excel.
    Table format: course_id, course_name, required, C1, C2, ..., C18
    Returns path to saved result file.
    """
    # Ensure result directory exists
    result_path = Path(result_dir)
    result_path.mkdir(parents=True, exist_ok=True)
    
    # Generate result file name
    prime_file = Path(prime_file_path)
    result_filename = prime_file.name.replace('prime', 'result')
    result_file_path = result_path / result_filename
    
    # Build result DataFrame
    N, K = W.shape
    
    # Create DataFrame with course_id, course_name, required, and 18 ability columns (C1-C18)
    result_dict = {
        "course_id": courses_df["course_id"].astype(str).tolist(),
        "course_name": courses_df["course_name"].astype(str).tolist(),
        "required": courses_df["required"].astype(str).tolist() if "required" in courses_df.columns else [""] * len(courses_df)
    }
    
    # Add 18 ability columns
    for j in range(K):
        result_dict[ability_ids[j]] = W[:, j]
    
    result_df = pd.DataFrame(result_dict)
    
    # Save to Excel
    result_df.to_excel(result_file_path, index=False)
    LOG.info(f"分析完成！结果已保存到：{result_file_path}")
    
    return str(result_file_path)


# -------------------------- Visualization --------------------------

def setup_chinese_fonts():
    """Setup Chinese fonts for matplotlib."""
    if not _HAS_MATPLOTLIB:
        return False
    
    available_fonts = {f.name for f in fm.fontManager.ttflist}
    chinese_fonts = ['SimHei', 'Microsoft YaHei', 'SimSun', 'WenQuanYi Micro Hei', 'Heiti TC']
    
    for font in chinese_fonts:
        if font in available_fonts:
            plt.rcParams["font.family"] = font
            plt.rcParams['axes.unicode_minus'] = False
            LOG.info(f"Set Chinese font: {font}")
            return True
    
    plt.rcParams["font.family"] = ["sans-serif"]
    LOG.warning("No Chinese font found. Chinese text may not display correctly.")
    return False


class CourseAbilityHistogram:
    """
    Interactive histogram visualization for course ability weights.
    Similar to RadarChart in Function1.6.ipynb but using bar chart instead of radar chart.
    """
    def __init__(self, courses_df: pd.DataFrame, ability_ids: List[str], 
                 ability_names: List[str], ability_matrix: np.ndarray):
        """
        Initialize the histogram visualizer.
        
        Args:
            courses_df: DataFrame with course information
            ability_ids: List of ability IDs (C1-C18)
            ability_names: List of ability names
            ability_matrix: Nx18 matrix of ability weights
        """
        if not _HAS_MATPLOTLIB or not _HAS_IPYWIDGETS:
            raise RuntimeError("matplotlib and ipywidgets are required for visualization")
        
        self.courses_df = courses_df.reset_index(drop=True)
        self.ability_ids = ability_ids
        self.ability_names = ability_names
        self.ability_matrix = ability_matrix
        self.N = len(courses_df)
        
        # Setup Chinese fonts
        setup_chinese_fonts()
        
        # Create interactive widgets (use course_id as identifier)
        course_options = [f"{row['course_id']} - {row['course_name']}" 
                         for idx, row in courses_df.iterrows()]
        
        self.course_selector = widgets.Dropdown(
            options=course_options,
            description='选择课程:',
            value=course_options[0] if course_options else None,
            style={'description_width': 'initial'}
        )
        
        # Store course_id to row index mapping (ensure course_id is string type)
        self.course_id_to_idx = {str(row['course_id']): idx for idx, row in courses_df.iterrows()}
        
        self.score_multiplier = widgets.BoundedFloatText(
            value=100.0,
            min=0.0,
            max=200.0,
            step=1.0,
            description='成绩系数:',
            style={'description_width': 'initial'}
        )
        
        self.plot_button = widgets.Button(
            description='生成直方图',
            button_style='primary',
            tooltip='生成课程能力权重直方图'
        )
        
        self.output = widgets.Output()
        
        # Bind events
        self.plot_button.on_click(self._on_plot_click)
        self.course_selector.observe(self._on_course_change, names='value')
        
        # Create initial layout
        self._display_widgets()
    
    def _display_widgets(self):
        """Display the interactive widgets."""
        display(widgets.VBox([
            widgets.HBox([self.course_selector, self.score_multiplier, self.plot_button]),
            self.output
        ]))
    
    def _on_course_change(self, change):
        """Handle course selection change."""
        pass  # Could auto-refresh plot if desired
    
    def _on_plot_click(self, b):
        """Handle plot button click."""
        with self.output:
            clear_output(wait=True)
            try:
                # Get selected course index (using course_id)
                selected_text = self.course_selector.value
                # Extract course_id from selection text (format: "course_id - course_name")
                course_id = selected_text.split(" - ")[0].strip() if " - " in selected_text else None
                
                # Ensure course_id is string type for matching
                if course_id is not None:
                    course_id = str(course_id)
                
                if course_id is None or course_id not in self.course_id_to_idx:
                    print(f"Error: Course not found (course_id: {course_id})")
                    return
                
                course_idx = self.course_id_to_idx[course_id]
                
                # Get course information
                course_row = self.courses_df.iloc[course_idx]
                course_id = course_row['course_id']
                course_name = course_row['course_name']
                category = course_row.get('category', '')  # May not exist in result file
                description = course_row.get('description', '')  # May not exist in result file
                
                # Get ability weights for this course
                ability_weights = self.ability_matrix[course_idx, :]  # Shape: (18,)
                
                # Scale by score multiplier
                score_mult = self.score_multiplier.value
                scaled_weights = ability_weights * score_mult
                
                # Display course information
                print(f"课程ID: {course_id}")
                print(f"课程名称: {course_name}")
                if category:
                    print(f"课程类别: {category}")
                print(f"\n课程描述:\n{description}\n")
                print("=" * 80)
                
                # Plot histogram
                self._plot_histogram(course_name, course_id, ability_weights, scaled_weights, score_mult)
                
                # Display detailed scores
                self._display_scores(ability_weights, scaled_weights)
                
            except Exception as e:
                print(f"绘图失败: {str(e)}")
                import traceback
                traceback.print_exc()
    
    def _plot_histogram(self, course_name: str, course_id: str, 
                       weights: np.ndarray, scaled_weights: np.ndarray, 
                       score_mult: float):
        """Plot horizontal bar chart (histogram-style) for ability weights."""
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Prepare data
        y_pos = np.arange(len(self.ability_ids))
        colors = plt.cm.viridis(weights / weights.max()) if weights.max() > 0 else plt.cm.viridis(np.zeros_like(weights))
        
        # Create horizontal bar chart
        bars = ax.barh(y_pos, scaled_weights, align='center', color=colors, alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # Set y-axis labels (shortened ability names)
        ax.set_yticks(y_pos)
        short_names = [f"{ab_id}: {ab_name[:15]}" if len(ab_name) > 15 else f"{ab_id}: {ab_name}"
                       for ab_id, ab_name in zip(self.ability_ids, self.ability_names)]
        ax.set_yticklabels(short_names, fontsize=9)
        
        # Set x-axis
        ax.set_xlabel(f'能力值 (原始权重 × {score_mult:.1f})', fontsize=12, fontweight='bold')
        ax.set_xlim(0, max(scaled_weights.max() * 1.1, 10))
        
        # Add value labels on bars
        for i, (bar, weight, scaled) in enumerate(zip(bars, weights, scaled_weights)):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'  {weight:.3f}',
                   ha='left', va='center', fontsize=8, fontweight='bold')
        
        # Title
        ax.set_title(f'{course_name} ({course_id})\n18维能力权重分布 (成绩系数: {score_mult:.1f})',
                    fontsize=14, fontweight='bold', pad=20)
        
        # Grid
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        # Invert y-axis to show C1 at top
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.show()
    
    def _display_scores(self, weights: np.ndarray, scaled_weights: np.ndarray):
        """Display detailed ability scores."""
        print("\n能力权重详情 (按权重排序):")
        print("-" * 80)
        
        # Sort by weight (descending)
        sorted_indices = np.argsort(weights)[::-1]
        
        print(f"{'排名':<6} {'能力ID':<6} {'能力名称':<25} {'原始权重':<12} {'加权值':<12}")
        print("-" * 80)
        
        for rank, idx in enumerate(sorted_indices, 1):
            ab_id = self.ability_ids[idx]
            ab_name = self.ability_names[idx]
            weight = weights[idx]
            scaled = scaled_weights[idx]
            
            # Truncate long names
            display_name = ab_name[:23] + "..." if len(ab_name) > 23 else ab_name
            
            print(f"{rank:<6} {ab_id:<6} {display_name:<25} {weight:<12.4f} {scaled:<12.2f}")
        
        print("=" * 80)


def load_results_from_file(result_file_path: str) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Load results from Excel file.
    Expected format: course_id, course_name, required, C1, C2, ..., C18 (or course_id, course_name, C1, C2, ..., C18 for backward compatibility)
    Returns: (courses_df, ability_matrix)
    """
    df = pd.read_excel(result_file_path)
    
    # Extract course info (ensure required columns exist)
    if "course_id" not in df.columns or "course_name" not in df.columns:
        raise ValueError(f"Result file must contain 'course_id' and 'course_name' columns. Found: {df.columns.tolist()}")
    
    courses_df = df[["course_id", "course_name"]].copy()
    
    # Ensure course_id is string type to avoid type mismatch issues
    courses_df["course_id"] = courses_df["course_id"].astype(str)
    courses_df["course_name"] = courses_df["course_name"].astype(str)
    
    # Add optional columns if they exist (for backward compatibility)
    if "category" in df.columns:
        courses_df["category"] = df["category"].astype(str)
    else:
        courses_df["category"] = ""
    
    if "required" in df.columns:
        courses_df["required"] = df["required"].astype(str)
    else:
        courses_df["required"] = ""  # Default empty for backward compatibility
    
    if "description" in df.columns:
        courses_df["description"] = df["description"].astype(str)
    else:
        courses_df["description"] = ""
    
    # Extract ability columns (C1-C18)
    ability_ids = [f"C{i}" for i in range(1, 19)]
    ability_cols = [col for col in df.columns if col in ability_ids]
    
    if len(ability_cols) != 18:
        raise ValueError(f"Expected 18 ability columns (C1-C18), found {len(ability_cols)}: {ability_cols}")
    
    # Ensure columns are in order C1, C2, ..., C18
    ability_cols_sorted = sorted(ability_cols, key=lambda x: int(x[1:]))
    ability_matrix = df[ability_cols_sorted].values.astype(np.float64)
    
    return courses_df, ability_matrix

def visualize_results(courses_df: pd.DataFrame, ability_ids: List[str], 
                     ability_names: List[str], ability_matrix: np.ndarray):
    """
    Create interactive histogram visualization for course ability weights.
    
    Args:
        courses_df: DataFrame with course information
        ability_ids: List of ability IDs (C1-C18)
        ability_names: List of ability names
        ability_matrix: Nx18 matrix of ability weights
    """
    if not _HAS_MATPLOTLIB or not _HAS_IPYWIDGETS:
        LOG.warning("Visualization skipped: matplotlib or ipywidgets not available")
        return
    
    try:
        visualizer = CourseAbilityHistogram(courses_df, ability_ids, ability_names, ability_matrix)
        LOG.info("Interactive visualization created. Use the widgets to explore courses.")
        return visualizer
    except Exception as e:
        LOG.error(f"Failed to create visualization: {e}")
        raise

def visualize_from_result_file(result_file_path: str):
    """
    Load results from file and create visualization.
    """
    LOG.info(f"正在从结果文件加载数据：{result_file_path}")
    courses_df, ability_matrix = load_results_from_file(result_file_path)
    
    # Get ability names from hardcoded definitions
    abilities = load_abilities()
    ability_ids = [a["id"] for a in abilities]
    ability_names = [a["name"] for a in abilities]
    
    return visualize_results(courses_df, ability_ids, ability_names, ability_matrix)

# -------------------------- Main --------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Task1 18D ability weighting with Sinkhorn.")
    parser.add_argument("--base_dir", type=str, default="Task_revise/Data/Task1/2023",
                        help="Base directory containing prime/ and chinese/ folders")
    parser.add_argument("--result_dir", type=str, default="Task_revise/result/Task1",
                        help="Directory to save result files")
    parser.add_argument("--model", type=str, default="paraphrase-multilingual-MiniLM-L12-v2",
                        help="SentenceTransformer model name")
    parser.add_argument("--device", type=str, default=None,
                        help="Torch device for embeddings, e.g., cpu / cuda")
    parser.add_argument("--alpha", type=float, default=1.0, help="Weight for similarity S+")
    parser.add_argument("--beta", type=float, default=0.3, help="Weight for TF-IDF coverage C")
    parser.add_argument("--gamma", type=float, default=0.2, help="Weight for P⊙Q")
    parser.add_argument("--delta", type=float, default=1e-6, help="Uniform smoothing")
    parser.add_argument("--tau", type=float, default=1.0, help="Softmax temperature")
    parser.add_argument("--tol", type=float, default=1e-8, help="Sinkhorn tolerance")
    parser.add_argument("--max_iter", type=int, default=10000, help="Sinkhorn max iterations")
    return parser.parse_args()


def ask_visualization() -> bool:
    """Ask user if they want to enable visualization."""
    while True:
        try:
            choice = input("\n是否启用可视化？(y/n): ").strip().lower()
            if choice in ['y', 'yes', '是']:
                return True
            elif choice in ['n', 'no', '否']:
                return False
            else:
                print("请输入 y 或 n")
        except KeyboardInterrupt:
            print("\n\n程序已取消")
            return False


def main():
    args = parse_args()
    
    # Setup directories
    base_dir = Path(args.base_dir)
    prime_dir = base_dir / "prime"
    chinese_dir = base_dir / "chinese"
    result_dir = Path(args.result_dir)
    
    # Interactive file selection
    try:
        selected_file = select_excel_file_interactive(str(prime_dir))
    except FileNotFoundError as e:
        LOG.error(str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n\n程序已取消")
        sys.exit(0)
    
    # Run analysis
    try:
        courses_df, ability_matrix, result_file_path = analyze(
            prime_file_path=selected_file,
            chinese_dir=str(chinese_dir),
            result_dir=str(result_dir),
            model_name=args.model,
            device=args.device,
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            delta=args.delta,
            tau=args.tau,
            tol=args.tol,
            max_iter=args.max_iter,
        )
        
        LOG.info(f"分析完成！结果文件已保存至: {result_file_path}")
        LOG.info("如需可视化，请在 Task1_GUI.ipynb 中使用可视化功能。")
        
    except Exception as e:
        LOG.error(f"Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
