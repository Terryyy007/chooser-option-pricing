"""Create SHAP feature-importance tables and plots for the final Week 6 models."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

try:
    from scripts.ml_common import PROJECT_ROOT, load_json, load_labeled_modeling_frame, resolve_project_path
except ModuleNotFoundError:
    from ml_common import PROJECT_ROOT, load_json, load_labeled_modeling_frame, resolve_project_path


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "week6_tuning.json"


def _explain_pipeline(pipeline, x: pd.DataFrame, route: str, plots_dir: Path) -> pd.DataFrame:
    selector = pipeline.named_steps["drop_constant"]
    model = pipeline.named_steps["model"]
    transformed = selector.transform(x)
    names = np.asarray(x.columns)[selector.get_support()].tolist()
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(transformed)

    shap.summary_plot(
        shap_values,
        transformed,
        feature_names=names,
        plot_type="bar",
        show=False,
        max_display=15,
    )
    plt.title(f"{route} mean absolute SHAP importance")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{route}_shap_bar.png", dpi=180, bbox_inches="tight")
    plt.close()

    shap.summary_plot(
        shap_values,
        transformed,
        feature_names=names,
        show=False,
        max_display=15,
    )
    plt.title(f"{route} SHAP distribution")
    plt.tight_layout()
    plt.savefig(plots_dir / f"{route}_shap_beeswarm.png", dpi=180, bbox_inches="tight")
    plt.close()
    return pd.DataFrame(
        {
            "route": route,
            "feature": names,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)


def run(config: dict) -> pd.DataFrame:
    week5_config = load_json(resolve_project_path(config["week5_config_path"]))
    frame = load_labeled_modeling_frame(week5_config)
    test = frame.loc[frame["split"] == "test"].copy()
    sample = test.tail(min(len(test), 250)).copy()
    features = week5_config["features"]
    route2_features = [week5_config["spot_column"], *features]
    output = config["outputs"]
    models_dir = resolve_project_path(output["models_directory"])
    plots_dir = resolve_project_path(output["plots_directory"])
    plots_dir.mkdir(parents=True, exist_ok=True)
    route1 = joblib.load(models_dir / "route1_random_forest_final.pkl")
    route2 = joblib.load(models_dir / "route2_gradient_boosting_final.pkl")
    importance = pd.concat(
        [
            _explain_pipeline(route1, sample[features], "route1", plots_dir),
            _explain_pipeline(route2, sample[route2_features], "route2", plots_dir),
        ],
        ignore_index=True,
    )
    importance.to_csv(resolve_project_path(output["feature_importance"]), index=False)
    return importance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    importance = run(load_json(args.config))
    print(importance.groupby("route").head(10).to_string(index=False))


if __name__ == "__main__":
    main()
