def select_best_model(sarima_metrics: dict, hybrid_metrics: dict, mape_threshold: float = 1.0) -> dict:

    sarima_mape = sarima_metrics["mape_mean"]
    hybrid_mape = hybrid_metrics["mape_mean"]
    sarima_r2 = sarima_metrics["r2_mean"]
    hybrid_r2 = hybrid_metrics["r2_mean"]

    improvement = sarima_mape - hybrid_mape

    if improvement >= mape_threshold and hybrid_r2 >= sarima_r2:
        return {
            "selected_model": "hybrid",
            "reason": "Hybrid improves MAPE and maintains R²",
            "mape_improvement": improvement,
        }

    return {
        "selected_model": "sarima",
        "reason": "Hybrid does not provide sufficient improvement",
        "mape_improvement": improvement,
    }
