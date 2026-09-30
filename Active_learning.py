from __future__ import annotations

import itertools
from dataclasses import dataclass
from datetime import datetime
from itertools import islice
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor


# =========================================================
# Configuration
# =========================================================

@dataclass
class Config:
    project_root: Path = Path(__file__).resolve().parent
    input_excel: str = "DATA.xlsx"

    # Set the target column name here.
    # It must be one of the six X_Target columns from columns 32-37 in DATA.xlsx.
    target_column: str = "X_Ec"

    top_features_n: int = 8
    top_results_n: int = 1000
    n_levels: int = 10
    chunk_size: int = 50000
    random_state: int = 0


CONFIG = Config()


# Initial medium composition:
# components not selected in top feature importance remain fixed at these values.
BASE_MEDIUM = {
    "Casein": 2,
    "Soybean Peptone": 2,
    "Meat-derived peptone": 1,
    "Yeast Extract": 1,
    "NaCl": 1,
    "Na2S2O3": 0.2,
    "Na3C6H5O7": 0.5,
    "CH3COONa": 0.1,
    "(NH4)5[Fe(C6H4O7)2]": 0.5,
    "MnSO4": 0.05,
    "KH2PO4": 1,
    "K2HPO4": 1,
    "Sucrose": 1,
    "Lactose": 1,
    "Glucose": 1,
    "Xylose": 0.5,
    "Mannose": 0.5,
    "Mannitol": 0.5,
    "MgCl2": 0.5,
    "MgSO4": 0.5,
    "FeSO4": 0.5,
    "C3H3NaO3": 0.5,
    "Sodium Cholate": 0.05,
    "Leucine": 0.2,
    "Serine": 0.2,
    "Glycine": 0.2,
    "Glutamic Acid": 0.2,
    "Cystine": 0.2,
    "Lysine": 0.2,
    "Tween80": 0.1,
}


# Scaling type for generating concentration levels
VAR_TYPES = {
    "Casein": "linear",
    "Soybean Peptone": "linear",
    "Meat-derived peptone": "linear",
    "Yeast Extract": "linear",
    "NaCl": "linear",
    "Na2S2O3": "linear",
    "Na3C6H5O7": "linear",
    "CH3COONa": "linear",
    "(NH4)5[Fe(C6H4O7)2]": "linear",
    "MnSO4": "linear",
    "KH2PO4": "linear",
    "K2HPO4": "linear",
    "Sucrose": "linear",
    "Lactose": "linear",
    "Glucose": "linear",
    "Xylose": "linear",
    "Mannose": "linear",
    "Mannitol": "linear",
    "MgCl2": "linear",
    "MgSO4": "linear",
    "FeSO4": "linear",
    "C3H3NaO3": "linear",
    "Sodium Cholate": "linear",
    "Leucine": "linear",
    "Serine": "linear",
    "Glycine": "linear",
    "Glutamic Acid": "linear",
    "Cystine": "linear",
    "Lysine": "linear",
    "Tween80": "linear",
}


# =========================================================
# Utility functions
# =========================================================

def make_output_dir(project_root: Path) -> Path:
    today = datetime.today().strftime("%y%m%d")
    output_dir = project_root / "results" / f"run_{today}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_training_data(project_root: Path, excel_file: str, target_column: str) -> tuple[pd.DataFrame, list[str]]:
    excel_path = project_root / excel_file
    pkl_path = excel_path.with_suffix(excel_path.suffix + ".pkl")

    if pkl_path.exists():
        data = pd.read_pickle(pkl_path)
        print(f"Loaded pickle: {pkl_path}")
    else:
        data = pd.read_excel(excel_path)
        data.to_pickle(pkl_path)
        print(f"Loaded Excel and cached pickle: {pkl_path}")

    data = data.dropna(how="all")

    if target_column not in data.columns:
        raise ValueError(f"target_column '{target_column}' not found in Excel columns")

    feature_cols = data.columns[1:31].tolist()
    data = data.dropna(subset=[target_column])

    return data, feature_cols


def train_model(
    data: pd.DataFrame,
    feature_cols: list[str],
    target_column: str,
    random_state: int,
) -> GradientBoostingRegressor:
    shuffled = data.sample(frac=1, random_state=random_state)
    model = GradientBoostingRegressor(random_state=random_state)
    model.fit(shuffled[feature_cols], shuffled[target_column])
    return model


def get_feature_importance(model: GradientBoostingRegressor, feature_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "compound": feature_cols,
            "importance": model.feature_importances_,
        }
    )
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def build_level_dict(
    data: pd.DataFrame,
    selected_features: list[str],
    n_levels: int,
) -> dict[str, list[float]]:
    if n_levels < 2:
        raise ValueError("n_levels must be >= 2")

    level_dict: dict[str, list[float]] = {}
    intervals = n_levels - 1

    for col in selected_features:
        min_val = data[col].min()
        max_val = data[col].max() / 2
        scale_type = VAR_TYPES[col]

        values: list[float] = []

        if scale_type == "linear":
            step = (max_val - min_val) / intervals
            for i in range(n_levels):
                values.append(min_val + i * step)

        elif scale_type == "exponential":
            if min_val <= 0:
                raise ValueError(f"{col} uses exponential scaling but min value <= 0")
            ratio = (max_val / min_val) ** (1 / intervals)
            value = min_val
            for _ in range(n_levels):
                values.append(value)
                value *= ratio

        else:
            raise ValueError(f"Unknown scale type for {col}: {scale_type}")

        level_dict[col] = values

    return level_dict


def build_product_inputs(
    feature_cols: list[str],
    selected_features: list[str],
    level_dict: dict[str, list[float]],
) -> list[list[float]]:
    product_inputs = []
    for col in feature_cols:
        if col in selected_features:
            product_inputs.append(level_dict[col])
        else:
            product_inputs.append([BASE_MEDIUM[col]])
    return product_inputs


def count_total_combinations(product_inputs: list[list[float]]) -> int:
    total = 1
    for values in product_inputs:
        total *= len(values)
    return total


def chunked_product(product_inputs: list[list[float]], chunk_size: int):
    product_iter = itertools.product(*product_inputs)
    while True:
        chunk = list(islice(product_iter, chunk_size))
        if not chunk:
            break
        yield chunk


def predict_top_n(
    model: GradientBoostingRegressor,
    product_inputs: list[list[float]],
    feature_cols: list[str],
    top_n: int,
    chunk_size: int,
) -> pd.DataFrame:
    top_results = pd.DataFrame(columns=feature_cols + ["predict"])
    processed = 0

    for chunk in chunked_product(product_inputs, chunk_size):
        chunk_df = pd.DataFrame(chunk, columns=feature_cols)
        chunk_df["predict"] = model.predict(chunk_df[feature_cols])

        top_results = pd.concat([top_results, chunk_df], ignore_index=True)
        top_results = top_results.nlargest(top_n, "predict").reset_index(drop=True)

        processed += len(chunk)
        print(f"Processed {processed:,} combinations")

    return top_results


def main() -> None:
    output_dir = make_output_dir(CONFIG.project_root)

    data, feature_cols = load_training_data(
        project_root=CONFIG.project_root,
        excel_file=CONFIG.input_excel,
        target_column=CONFIG.target_column,
    )

    model = train_model(
        data=data,
        feature_cols=feature_cols,
        target_column=CONFIG.target_column,
        random_state=CONFIG.random_state,
    )

    fi_df = get_feature_importance(model, feature_cols)
    fi_df.to_excel(output_dir / f"feature_importance_{CONFIG.target_column}.xlsx", index=False)

    selected_features = fi_df["compound"].head(CONFIG.top_features_n).tolist()
    print("Selected top features:", selected_features)

    pd.DataFrame({"selected_features": selected_features}).to_excel(
        output_dir / f"selected_top_{CONFIG.top_features_n}_features_{CONFIG.target_column}.xlsx",
        index=False,
    )

    level_dict = build_level_dict(
        data=data,
        selected_features=selected_features,
        n_levels=CONFIG.n_levels,
    )

    product_inputs = build_product_inputs(
        feature_cols=feature_cols,
        selected_features=selected_features,
        level_dict=level_dict,
    )

    total_combinations = count_total_combinations(product_inputs)
    print(f"Total combinations: {total_combinations:,}")

    top_results = predict_top_n(
        model=model,
        product_inputs=product_inputs,
        feature_cols=feature_cols,
        top_n=CONFIG.top_results_n,
        chunk_size=CONFIG.chunk_size,
    )

    top_results.to_excel(
        output_dir / f"predicted_top_{CONFIG.top_results_n}_{CONFIG.target_column}.xlsx",
        index=False,
    )

    print(f"Results saved to: {output_dir}")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
