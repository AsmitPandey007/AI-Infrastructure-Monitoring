import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing.parser import extract_block_id

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "processed"
DEFAULT_HDFS_PREPROCESSED_DIR = PROJECT_ROOT / "HDFS_v1" / "preprocessed"
DEFAULT_RAW_HDFS_LOG = PROJECT_ROOT / "data" / "raw" / "hdfs_sample.log"

EVENT_COLS: List[str] = [f"E{i}" for i in range(1, 30)]


def _parse_embedding(emb: Union[str, List[float], None]) -> List[float]:
    """Normalize the embedding field to a list of floats."""
    if emb is None:
        return []
    if isinstance(emb, list):
        return emb
    if isinstance(emb, str):
        try:
            return json.loads(emb)
        except json.JSONDecodeError:
            return []
    return []


def _load_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "embedding" in df.columns:
        df["embedding"] = df["embedding"].apply(_parse_embedding)
    return df


def _load_jsonl(jsonl_path: Path, limit: Optional[int] = None) -> pd.DataFrame:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if limit is not None and len(records) >= limit:
                break
            if line.strip():
                records.append(json.loads(line))
    df = pd.DataFrame.from_records(records)
    if "embedding" in df.columns:
        df["embedding"] = df["embedding"].apply(_parse_embedding)
    return df


def load_preprocessed(limit: Optional[int] = None, data_path: Optional[Path] = None) -> pd.DataFrame:
    """Load pre-processed line-level log records (Contract A.1)."""
    if data_path is None:
        data_path = DEFAULT_DATA_PATH
    if not data_path.exists():
        raise FileNotFoundError(f"Processed data directory not found: {data_path}")

    csv_file = data_path / "preprocessed_logs.csv"
    jsonl_file = data_path / "preprocessed_logs.jsonl"
    if csv_file.is_file():
        df = _load_csv(csv_file)
        if limit is not None:
            df = df.head(limit)
    elif jsonl_file.is_file():
        df = _load_jsonl(jsonl_file, limit=limit)
    else:
        raise FileNotFoundError(
            "Neither preprocessed_logs.csv nor preprocessed_logs.jsonl found in the processed data directory."
        )

    return df


def load_hdfs_templates(templates_path: Optional[Path] = None) -> Dict[str, str]:
    """Load HDFS event ID -> template mapping from HDFS.log_templates.csv."""
    path = Path(templates_path) if templates_path else (DEFAULT_HDFS_PREPROCESSED_DIR / "HDFS.log_templates.csv")
    if not path.is_file():
        raise FileNotFoundError(f"HDFS templates file not found: {path}")
    df = pd.read_csv(path)
    return dict(zip(df["EventId"], df["EventTemplate"]))


def _compile_template_patterns(templates_map: Dict[str, str]) -> List[Tuple[int, re.Pattern]]:
    """Compile HDFS template patterns ordered from most specific to least specific."""
    ordered = sorted(
        templates_map.items(),
        key=lambda kv: len(kv[1].replace("[*]", "")),
        reverse=True,
    )
    compiled: List[Tuple[int, re.Pattern]] = []
    for event_id, template in ordered:
        idx = int(event_id[1:]) - 1
        parts = re.split(r"(\[\*\])", template)
        regex_str = "".join(re.escape(p) if p != "[*]" else ".*?" for p in parts)
        compiled.append((idx, re.compile(regex_str)))
    return compiled


def group_logs_by_block(
    raw_log_path: Optional[Union[str, Path]] = None,
    templates_path: Optional[Union[str, Path]] = None,
    max_lines: Optional[int] = None,
) -> Tuple[List[str], np.ndarray, Dict[str, List[str]]]:
    """Group raw HDFS log lines by block_id and build 29-dim event-count vectors (E1..E29).

    Returns
    -------
    block_ids : List[str]
        Ordered list of unique block IDs encountered.
    feature_matrix : np.ndarray
        Float32 array of shape (n_blocks, 29) containing event counts E1..E29 per block.
    block_logs : Dict[str, List[str]]
        Mapping from block_id to its raw chronological log lines.
    """
    log_path = Path(raw_log_path) if raw_log_path else DEFAULT_RAW_HDFS_LOG
    if not log_path.is_file():
        raise FileNotFoundError(f"Raw HDFS log file not found: {log_path}")

    templates_map = load_hdfs_templates(Path(templates_path) if templates_path else None)
    patterns = _compile_template_patterns(templates_map)

    block_counts: Dict[str, np.ndarray] = {}
    block_logs: Dict[str, List[str]] = {}

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line_idx, line in enumerate(f):
            if max_lines is not None and line_idx >= max_lines:
                break
            clean = line.strip()
            if not clean:
                continue
            block_id = extract_block_id(clean)
            if not block_id:
                continue

            if block_id not in block_counts:
                block_counts[block_id] = np.zeros(len(EVENT_COLS), dtype=np.float32)
                block_logs[block_id] = []

            block_logs[block_id].append(clean)
            for event_idx, pattern in patterns:
                if pattern.search(clean):
                    block_counts[block_id][event_idx] += 1.0
                    break

    block_ids = list(block_counts.keys())
    if not block_ids:
        return [], np.empty((0, len(EVENT_COLS)), dtype=np.float32), {}

    feature_matrix = np.vstack([block_counts[b] for b in block_ids]).astype(np.float32)
    return block_ids, feature_matrix, block_logs


def build_block_logs_lookup(
    raw_log_path: Optional[Union[str, Path]] = None,
    max_lines_per_block: int = 5,
) -> Dict[str, List[str]]:
    """Build a lightweight block_id -> sample raw log lines lookup for context display."""
    log_path = Path(raw_log_path) if raw_log_path else DEFAULT_RAW_HDFS_LOG
    if not log_path.is_file():
        return {}

    lookup: Dict[str, List[str]] = {}
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            clean = line.strip()
            if not clean:
                continue
            block_id = extract_block_id(clean)
            if not block_id:
                continue
            bucket = lookup.setdefault(block_id, [])
            if len(bucket) < max_lines_per_block:
                bucket.append(clean)
    return lookup


def format_block_event_summary(
    block_id: str,
    event_counts: np.ndarray,
    templates_map: Dict[str, str],
    max_events: int = 5,
) -> List[str]:
    """Create readable context lines summarizing a block's event occurrence counts."""
    nonzero = [(i, int(event_counts[i])) for i in range(len(EVENT_COLS)) if event_counts[i] > 0]
    # Surface rarer/error-prone events (higher event IDs or lower counts) alongside frequent ones
    nonzero.sort(key=lambda item: (item[1], -item[0]))
    lines: List[str] = []
    for idx, count in nonzero[:max_events]:
        eid = f"E{idx + 1}"
        tpl = templates_map.get(eid, eid).replace("[*]", "<*>").strip()
        lines.append(f"[{block_id}] {eid} (x{count}): {tpl}")
    if not lines:
        lines.append(f"[{block_id}] No HDFS event occurrences recorded.")
    return lines


def load_block_matrix(
    matrix_path: Optional[Union[str, Path]] = None,
    limit: Optional[int] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load block-level HDFS event occurrence matrix from Event_occurrence_matrix.csv.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with BlockId, Label, and E1..E29 columns.
    X : np.ndarray
        Float32 matrix of shape (n_blocks, 29).
    y : np.ndarray
        Int32 binary labels (0=Success/Normal, 1=Fail/Anomaly).
    """
    path = Path(matrix_path) if matrix_path else (DEFAULT_HDFS_PREPROCESSED_DIR / "Event_occurrence_matrix.csv")
    if not path.is_file():
        raise FileNotFoundError(f"Event_occurrence_matrix.csv not found at: {path}")

    usecols = ["BlockId", "Label"] + EVENT_COLS
    df = pd.read_csv(path, usecols=usecols)
    df = df.dropna(subset=["BlockId", "Label"]).reset_index(drop=True)

    y_all = (df["Label"].astype(str).str.strip() == "Fail").astype(np.int32).to_numpy()

    if limit is not None and 0 < limit < len(df):
        _, sampled_idx = train_test_split(
            np.arange(len(df)),
            test_size=limit,
            stratify=y_all,
            random_state=random_state,
        )
        sampled_idx = np.sort(sampled_idx)
        df = df.iloc[sampled_idx].reset_index(drop=True)
        y_all = y_all[sampled_idx]

    X = df[EVENT_COLS].to_numpy(dtype=np.float32)
    return df, X, y_all


def split_block_dataset(
    X: np.ndarray,
    y: np.ndarray,
    block_ids: np.ndarray,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """Perform a stratified leak-free train/validation/test split on block-level features.

    - 80% train / 20% unseen test (default test_size=0.2)
    - Train split is further divided into fit (80% of train) and validation (20% of train)
      for unsupervised fitting on normal blocks and leak-free threshold selection.
    """
    idx_all = np.arange(len(y))
    idx_train, idx_test = train_test_split(
        idx_all,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    idx_fit, idx_val = train_test_split(
        idx_train,
        test_size=val_size,
        stratify=y[idx_train],
        random_state=random_state,
    )

    return {
        "X_fit": X[idx_fit],
        "y_fit": y[idx_fit],
        "ids_fit": block_ids[idx_fit],
        "X_val": X[idx_val],
        "y_val": y[idx_val],
        "ids_val": block_ids[idx_val],
        "X_test": X[idx_test],
        "y_test": y[idx_test],
        "ids_test": block_ids[idx_test],
    }
