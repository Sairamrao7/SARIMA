import numpy as np
import pandas as pd
from typing import List, Dict, Optional
SCENARIO_LIBRARY = {
    "industrial_growth": {
        "label":       "Industrial Growth (+15%)",
        "description": "15% load increase from new industrial zones or SEZ expansion",
        "type":        "multiplicative",
        "params":      { "rate": 0.15 },
        "color":       "#2563eb",
    },
    "high_industrial_growth": {
        "label":       "High Industrial Growth (+30%)",
        "description": "30% load increase — aggressive industrial expansion",
        "type":        "multiplicative",
        "params":      { "rate": 0.30 },
        "color":       "#1d4ed8",
    },
    "festival_demand": {
        "label":       "Festival Demand (Oct–Jan spike)",
        "description": "Diwali, Christmas, and harvest season demand spike for Oct–Jan months",
        "type":        "seasonal_additive",
        "params":      { "months": [10,11,12,1], "pct": 0.12 },
        "color":       "#d97706",
    },
    "summer_peak": {
        "label":       "Summer Peak (Apr–Jun +20%)",
        "description": "AC and cooling load increase during summer months",
        "type":        "seasonal_additive",
        "params":      { "months": [4,5,6], "pct": 0.20 },
        "color":       "#dc2626",
    },
    "efficiency_reduction": {
        "label":       "Efficiency Reduction (-10%)",
        "description": "10% demand reduction from solar adoption and conservation programs",
        "type":        "multiplicative",
        "params":      { "rate": -0.10 },
        "color":       "#16a34a",
    },
    "aggressive_solar": {
        "label":       "Aggressive Solar Adoption (-20%)",
        "description": "20% net load reduction from rooftop solar in peak months",
        "type":        "seasonal_additive",
        "params":      { "months": [4,5,6,7,8,9], "pct": -0.20 },
        "color":       "#059669",
    },
    "climate_stress": {
        "label":       "Climate Stress (+25% summer)",
        "description": "Extended heat wave driving 25% extra cooling demand Apr–Sep",
        "type":        "seasonal_additive",
        "params":      { "months": [4,5,6,7,8,9], "pct": 0.25 },
        "color":       "#9333ea",
    },
    "demand_collapse": {
        "label":       "Demand Collapse (-30%)",
        "description": "Economic downturn or major load migration scenario",
        "type":        "multiplicative",
        "params":      { "rate": -0.30 },
        "color":       "#be123c",
    },
}


class ScenarioEngine:
    MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

    def __init__(self):
        self.library = SCENARIO_LIBRARY

    def run(
        self,
        baseline_forecast: np.ndarray,
        error_std: float,
        area: str,
        scenarios: Optional[List[str]] = None,
        start_month: int = 1,         # calendar month of first forecast step
        custom_multipliers: Optional[Dict[str, list]] = None,
        confidence_level: float = 0.95,
    ) -> dict:
        baseline = np.array(baseline_forecast, dtype=float)
        horizon  = len(baseline)
        z        = 1.96 if confidence_level >= 0.95 else 1.0

        if scenarios is None:
            scenarios = list(self.library.keys())[:4]
        cal_months = [(start_month - 1 + i) % 12 + 1 for i in range(horizon)]
        month_labels = [self.MONTHS[(start_month - 1 + i) % 12] for i in range(horizon)]
        results = {
            "baseline": {
                "label":       "Baseline (no change)",
                "description": "Current SARIMA + LSTM hybrid forecast",
                "forecast":    baseline.tolist(),
                "lower":       (baseline - z * error_std).tolist(),
                "upper":       (baseline + z * error_std).tolist(),
                "color":       "#6366f1",
            }
        }
        for sc_key in scenarios:
            if sc_key not in self.library:
                continue
            sc = self.library[sc_key]
            adj = self._apply_scenario(baseline, sc, cal_months)
            ratio = adj / np.where(np.abs(baseline) < 1e-6, 1.0, baseline)
            adj_std = error_std * np.mean(np.abs(ratio))

            results[sc_key] = {
                "label":       sc["label"],
                "description": sc["description"],
                "forecast":    np.round(adj, 2).tolist(),
                "lower":       np.round(adj - z * adj_std, 2).tolist(),
                "upper":       np.round(adj + z * adj_std, 2).tolist(),
                "color":       sc["color"],
                "delta_mean":  round(float(np.mean(adj - baseline)), 2),
                "delta_pct":   round(float(np.mean((adj - baseline) / np.maximum(np.abs(baseline), 1))) * 100, 1),
            }
        if custom_multipliers:
            for label, mults in custom_multipliers.items():
                mults_arr = np.array(mults[:horizon], dtype=float)
                adj = baseline * mults_arr
                results[f"custom_{label}"] = {
                    "label":       f"Custom: {label}",
                    "description": "User-defined multipliers",
                    "forecast":    np.round(adj, 2).tolist(),
                    "lower":       np.round(adj - z * error_std, 2).tolist(),
                    "upper":       np.round(adj + z * error_std, 2).tolist(),
                    "color":       "#7c3aed",
                    "delta_mean":  round(float(np.mean(adj - baseline)), 2),
                    "delta_pct":   round(float(np.mean((adj - baseline) / np.maximum(np.abs(baseline), 1))) * 100, 1),
                }

        rows = []
        for key, sc_data in results.items():
            fc = np.array(sc_data["forecast"])
            rows.append({
                "scenario":    sc_data["label"],
                "mean_forecast": round(float(np.mean(fc)), 1),
                "peak":        round(float(np.max(fc)), 1),
                "trough":      round(float(np.min(fc)), 1),
                "total_12mo":  round(float(np.sum(fc)), 0),
                "vs_baseline": round(float(np.mean(fc) - np.mean(baseline)), 1) if key != "baseline" else 0.0,
                "vs_baseline_pct": round(float((np.mean(fc) - np.mean(baseline)) / max(np.mean(baseline), 1) * 100), 1) if key != "baseline" else 0.0,
            })

        comparison_df = pd.DataFrame(rows)

        return {
            "area":             area,
            "horizon":          horizon,
            "month_labels":     month_labels,
            "confidence_level": confidence_level,
            "n_scenarios":      len(results),
            "results":          results,
            "comparison_table": comparison_df.to_dict(orient="records"),
            "scenario_library": {k: {"label": v["label"], "description": v["description"]}
                                  for k, v in self.library.items()},
        }

    def _apply_scenario(self, baseline: np.ndarray, sc: dict, cal_months: list) -> np.ndarray:
        """Apply one scenario definition to the baseline forecast."""
        adj = baseline.copy()
        t   = sc["type"]
        p   = sc["params"]

        if t == "multiplicative":
            adj = baseline * (1 + p["rate"])

        elif t == "seasonal_additive":
            for i, m in enumerate(cal_months):
                if m in p["months"]:
                    adj[i] = baseline[i] * (1 + p["pct"])

        elif t == "ramp":
            rates = np.linspace(0, p["final_rate"], len(baseline))
            adj = baseline * (1 + rates)

        elif t == "step":
            adj[:p["step_at"]] = baseline[:p["step_at"]]
            adj[p["step_at"]:] = baseline[p["step_at"]:] * (1 + p["rate"])

        return np.clip(adj, 0, None)

    def add_custom_scenario(self, key: str, label: str, description: str,
                             sc_type: str, params: dict, color: str = "#374151"):
        self.library[key] = {
            "label": label, "description": description,
            "type": sc_type, "params": params, "color": color
        }

    def list_scenarios(self) -> list:
        """Return all available scenario keys and labels."""
        return [{"key": k, "label": v["label"], "description": v["description"]}
                for k, v in self.library.items()]

if __name__ == "__main__":
    import pickle, os
    import pandas as pd
    from src.data_loader import load_monthly_data
    from src.hybrid_model import HybridForecaster

    area = "Siddipet"

    with open(f"models/sarima/{area}.pkl", "rb") as f:
        sarima = pickle.load(f)

    residuals = pd.read_csv(f"models/sarima/{area}_residuals.csv", index_col=0).squeeze()
    hybrid    = HybridForecaster()
    baseline  = hybrid.forecast(sarima, area, residuals, horizon=12)

    engine    = ScenarioEngine()
    result    = engine.run(
        baseline_forecast = baseline,
        error_std         = float(np.std(residuals) * 0.1),
        area              = area,
        scenarios         = ["industrial_growth", "festival_demand",
                              "efficiency_reduction", "climate_stress"],
    )

    print(f"\nScenario simulation for {area}")
    print("=" * 60)
    for sc_key, sc_data in result["results"].items():
        fc = np.array(sc_data["forecast"])
        print(f"  {sc_data['label'][:45]:45s} mean={np.mean(fc):.1f}")
    print()
    df = pd.DataFrame(result["comparison_table"])
    print(df[["scenario","mean_forecast","vs_baseline_pct"]].to_string(index=False))
