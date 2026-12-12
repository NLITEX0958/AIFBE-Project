import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List


def find_dataset_file(data_dir: Path) -> Path:
    candidates = (
        list(data_dir.glob("*.csv"))
        + list(data_dir.glob("*.xlsx"))
        + list(data_dir.glob("*.xls"))
    )
    if not candidates:
        raise FileNotFoundError(f"No dataset file found in '{data_dir}'.")
    return candidates[0]


def load_and_prepare_dataset(
    data_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, pd.Series], Dict]:
    file_path = find_dataset_file(data_dir)
    print(f"[DATA] Loading dataset: {file_path.name}")

    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    df.columns = [str(c).strip() for c in df.columns]

    eui_col = None
    oe_col = None
    for col in df.columns:
        low = col.lower()
        if "eui" in low or "energy use intensity" in low:
            eui_col = col
        elif (
            low == "oe"
            or "operational energy" in low
            or low.startswith("oe_")
            or "(oe)" in low
        ):
            oe_col = col

    if eui_col is None or oe_col is None:
        raise ValueError(
            f"Target columns (EUI/OE) could not be detected. Available columns: {list(df.columns)}"
        )

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    lifespan_cols = [
        c for c in df.columns if "lifespan" in c.lower() or "life span" in c.lower()
    ]
    id_cols = [
        c for c in df.columns if "model id" in c.lower() or c.lower() == "id"
    ]
    drop_cols = sorted(set(constant_cols + lifespan_cols + id_cols))

    feature_cols = [
        c for c in df.columns if c not in [eui_col, oe_col] and c not in drop_cols
    ]

    X = df[feature_cols].copy()
    targets = {
        "EUI": pd.to_numeric(df[eui_col], errors="coerce"),
        "OE": pd.to_numeric(df[oe_col], errors="coerce"),
    }

    valid_mask = targets["EUI"].notna() & targets["OE"].notna()
    X = X.loc[valid_mask].reset_index(drop=True)
    targets["EUI"] = targets["EUI"].loc[valid_mask].reset_index(drop=True)
    targets["OE"] = targets["OE"].loc[valid_mask].reset_index(drop=True)

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    desc_num = df[num_cols + [eui_col, oe_col]].describe().T
    desc_num["missing_count"] = df[num_cols + [eui_col, oe_col]].isna().sum()
    desc_num["skewness"] = df[num_cols + [eui_col, oe_col]].skew(numeric_only=True)

    cat_summary_rows: List[Dict] = []
    for c in cat_cols:
        vc = X[c].value_counts(dropna=False)
        cat_summary_rows.append(
            {
                "Feature": c,
                "Unique_Count": X[c].nunique(dropna=True),
                "Missing_Count": int(X[c].isna().sum()),
                "Top_Category": str(vc.index[0]),
                "Top_Frequency": int(vc.iloc[0]),
                "Categories": ", ".join([f"{k} ({v})" for k, v in vc.items()]),
            }
        )
    desc_cat = pd.DataFrame(cat_summary_rows)

    meta = {
        "file_name": file_path.name,
        "n_samples": len(X),
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "dropped_cols": drop_cols,
        "target_cols": {"EUI": eui_col, "OE": oe_col},
        "desc_num": desc_num.reset_index().rename(columns={"index": "Attribute"}),
        "desc_cat": desc_cat,
    }

    print(
        f"[DATA] Samples: {meta['n_samples']} | Features ({meta['n_features']}): {feature_cols}"
    )
    print(f"[DATA] Dropped columns: {drop_cols}")
    print(f"[DATA] Numerical ({len(num_cols)}): {num_cols}")
    print(f"[DATA] Categorical ({len(cat_cols)}): {cat_cols}")

    return X, targets, meta