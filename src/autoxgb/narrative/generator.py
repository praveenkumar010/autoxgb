"""LLM-powered narrative generation for ML insights."""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union


class LLMNarrativeGenerator:
    """Generate natural language narratives for ML model insights.

    This class creates business-friendly summaries using template-based
    narrative generation. Can be extended with LLM APIs (OpenAI, Anthropic, etc.)
    for more sophisticated narratives.
    """

    def __init__(
        self,
        llm_provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        """Initialize narrative generator.

        Args:
            llm_provider: LLM provider ('openai', 'anthropic', 'local', None for templates)
            api_key: API key for LLM provider
            model_name: Model name to use (e.g., 'gpt-4', 'claude-3')
        """
        self.llm_provider = llm_provider
        self.api_key = api_key
        self.model_name = model_name

        # For this implementation, we'll use template-based generation
        # Can be extended to call actual LLM APIs
        self.use_llm = llm_provider is not None

    def generate_performance_summary(
        self,
        metrics: Dict[str, float],
        task_type: str,
        model_name: str = "XGBoost Model",
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate narrative summary of model performance.

        Args:
            metrics: Performance metrics; MAPE values use the canonical fraction
                convention (0.1 means 10%).
            task_type: 'classification' or 'regression'
            model_name: Name of the model
            context: Additional context (baseline, previous metrics, etc.)

        Returns:
            Natural language performance summary
        """
        if task_type == "classification":
            return self._generate_classification_summary(metrics, model_name, context)
        else:
            return self._generate_regression_summary(metrics, model_name, context)

    def _generate_classification_summary(
        self,
        metrics: Dict[str, float],
        model_name: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate classification performance summary."""
        # Extract key metrics
        accuracy = metrics.get("accuracy", 0.0)
        precision = metrics.get("precision", 0.0)
        recall = metrics.get("recall", 0.0)
        f1 = metrics.get("f1_score", 0.0)
        auc = metrics.get("roc_auc", metrics.get("auc_roc", 0.0))

        # Determine performance level
        if accuracy >= 0.9:
            performance_level = "excellent"
        elif accuracy >= 0.8:
            performance_level = "good"
        elif accuracy >= 0.7:
            performance_level = "acceptable"
        else:
            performance_level = "needs improvement"

        # Build narrative
        narrative = f"## 📊 Performance Summary for {model_name}\n\n"
        narrative += f"The model demonstrates **{performance_level}** performance overall. "

        # Accuracy narrative
        narrative += f"With an accuracy of **{accuracy:.1%}**, the model correctly classifies "
        narrative += f"approximately {int(accuracy * 100)} out of every 100 predictions.\n\n"

        # Precision-Recall balance
        if abs(precision - recall) < 0.05:
            narrative += (
                f"The model shows **balanced performance** with precision ({precision:.1%}) "
            )
            narrative += f"and recall ({recall:.1%}) closely aligned. "
        elif precision > recall:
            narrative += f"The model is **conservative**, with higher precision ({precision:.1%}) "
            narrative += (
                f"than recall ({recall:.1%}). It prioritizes accuracy of positive predictions "
            )
            narrative += "over catching all positive cases. "
        else:
            narrative += f"The model is **inclusive**, with higher recall ({recall:.1%}) "
            narrative += f"than precision ({precision:.1%}). It catches more positive cases "
            narrative += "but with more false positives. "

        narrative += f"The F1-score of {f1:.1%} reflects this balance.\n\n"

        # AUC interpretation
        if auc >= 0.9:
            auc_level = "exceptional discrimination ability"
        elif auc >= 0.8:
            auc_level = "strong discrimination ability"
        elif auc >= 0.7:
            auc_level = "acceptable discrimination ability"
        else:
            auc_level = "limited discrimination ability"

        narrative += (
            f"The AUC-ROC score of {auc:.3f} indicates **{auc_level}** between classes.\n\n"
        )

        # Comparison with baseline if available
        if context and "baseline_metrics" in context:
            baseline = context["baseline_metrics"]
            narrative += self._generate_comparison(metrics, baseline)

        # Recommendations
        narrative += "### 💡 Recommendations\n\n"
        if accuracy < 0.8:
            narrative += "- Consider additional feature engineering or hyperparameter tuning\n"
        if precision < 0.7:
            narrative += "- To reduce false positives, adjust the classification threshold upward\n"
        if recall < 0.7:
            narrative += (
                "- To reduce false negatives, adjust the classification threshold downward\n"
            )
        if abs(precision - recall) > 0.2:
            narrative += (
                "- Evaluate if the precision-recall tradeoff aligns with business objectives\n"
            )

        return narrative

    def _generate_regression_summary(
        self,
        metrics: Dict[str, float],
        model_name: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate regression performance summary."""
        # Extract key metrics
        mae = metrics.get("mae", 0.0)
        rmse = metrics.get("rmse", 0.0)
        r2 = metrics.get("r2_score", 0.0)
        mape = metrics.get("mape", 0.0)
        mape_percent = mape * 100

        # Determine performance level based on R²
        if r2 >= 0.9:
            performance_level = "excellent"
        elif r2 >= 0.7:
            performance_level = "good"
        elif r2 >= 0.5:
            performance_level = "acceptable"
        else:
            performance_level = "needs improvement"

        # Build narrative
        narrative = f"## 📊 Performance Summary for {model_name}\n\n"
        narrative += f"The model demonstrates **{performance_level}** predictive performance. "

        # R² interpretation
        narrative += f"With an R² score of **{r2:.3f}**, the model explains "
        narrative += f"approximately {int(r2 * 100)}% of the variance in the target variable.\n\n"

        # Error metrics
        narrative += "### Error Analysis\n\n"
        narrative += f"- **Mean Absolute Error (MAE)**: {mae:.3f} - "
        narrative += f"On average, predictions deviate by {mae:.3f} units from actual values.\n"
        narrative += f"- **Root Mean Squared Error (RMSE)**: {rmse:.3f} - "
        narrative += "This metric penalizes larger errors more heavily.\n"

        if mape > 0:
            narrative += f"- **Mean Absolute Percentage Error (MAPE)**: {mape_percent:.1f}% - "
            narrative += f"Predictions are typically off by {mape_percent:.1f}% from actual values.\n"

        narrative += "\n"

        # RMSE vs MAE comparison
        if rmse > mae * 1.5:
            narrative += "The RMSE being significantly higher than MAE suggests the presence of "
            narrative += "**outliers or large errors** that may need investigation.\n\n"
        else:
            narrative += "The RMSE and MAE being relatively close indicates **consistent error distribution** "
            narrative += "without extreme outliers.\n\n"

        # Comparison with baseline if available
        if context and "baseline_metrics" in context:
            baseline = context["baseline_metrics"]
            narrative += self._generate_comparison(metrics, baseline)

        # Recommendations
        narrative += "### 💡 Recommendations\n\n"
        if r2 < 0.7:
            narrative += "- Explore additional features or feature interactions\n"
        if mape_percent > 20:
            narrative += "- High MAPE suggests predictions may be unreliable for some ranges\n"
        if rmse > mae * 2:
            narrative += "- Investigate outliers and consider robust regression techniques\n"

        return narrative

    def _generate_comparison(
        self,
        current: Dict[str, float],
        baseline: Dict[str, float],
    ) -> str:
        """Generate comparison narrative."""
        narrative = "### 📈 Performance Comparison\n\n"

        # Compare each metric
        for metric, value in current.items():
            if metric in baseline:
                baseline_value = baseline[metric]
                change = value - baseline_value
                change_pct = (change / baseline_value * 100) if baseline_value != 0 else 0

                # Determine if improvement (depends on metric)
                is_improvement = False
                if metric in ["mae", "rmse", "mse", "mape"]:
                    is_improvement = change < 0  # Lower is better
                else:
                    is_improvement = change > 0  # Higher is better

                direction = "improved" if is_improvement else "declined"
                emoji = "✅" if is_improvement else "⚠️"

                if metric == "mape":
                    baseline_display = f"{baseline_value:.1%}"
                    current_display = f"{value:.1%}"
                else:
                    baseline_display = f"{baseline_value:.3f}"
                    current_display = f"{value:.3f}"
                narrative += f"{emoji} **{metric.upper()}** {direction} by {abs(change_pct):.1f}% "
                narrative += f"(from {baseline_display} to {current_display})\n"

        return narrative + "\n"

    def generate_drift_narrative(
        self,
        drift_report: Dict[str, Any],
        severity: str = "moderate",
    ) -> str:
        """Generate narrative for drift detection results.

        Args:
            drift_report: Drift detection report
            severity: Drift severity ('low', 'moderate', 'high')

        Returns:
            Natural language drift summary
        """
        drift_detected = drift_report.get("overall_drift", False)
        drift_score = drift_report.get("drift_score", 0.0)
        drifted_features = drift_report.get("drifted_features", [])

        narrative = "## 🔍 Data Drift Analysis\n\n"

        if not drift_detected:
            narrative += "**No significant drift detected** in the current data batch. "
            narrative += (
                f"The overall drift score of {drift_score:.1%} is within acceptable bounds.\n\n"
            )
            narrative += "The model can continue operating without immediate retraining.\n"
        else:
            # Severity-based messaging
            if severity == "high" or drift_score > 0.5:
                urgency = "**immediate attention**"
                action = "should be retrained soon"
            elif severity == "moderate" or drift_score > 0.3:
                urgency = "**monitoring**"
                action = "may need retraining"
            else:
                urgency = "**awareness**"
                action = "should continue to be monitored"

            narrative += f"**⚠️ Data drift has been detected** requiring {urgency}. "
            narrative += f"The overall drift score of **{drift_score:.1%}** indicates that "
            narrative += f"{int(drift_score * 100)}% of features have shifted significantly.\n\n"

            # Drifted features
            narrative += f"### Affected Features ({len(drifted_features)})\n\n"
            for feature in drifted_features[:10]:  # Top 10
                narrative += f"- `{feature}`\n"

            if len(drifted_features) > 10:
                narrative += f"\n_...and {len(drifted_features) - 10} more features._\n"

            narrative += "\n### Recommended Actions\n\n"
            narrative += f"The model {action}. Consider:\n\n"
            narrative += "1. Investigating the root cause of distribution changes\n"
            narrative += "2. Validating that input data quality remains high\n"
            narrative += "3. Planning model retraining with recent data\n"
            narrative += "4. Adjusting monitoring thresholds if appropriate\n"

        return narrative

    def generate_insight_summary(
        self,
        feature_importance: Dict[str, float],
        top_n: int = 10,
    ) -> str:
        """Generate insights from feature importance.

        Args:
            feature_importance: Feature importance scores
            top_n: Number of top features to highlight

        Returns:
            Natural language feature insights
        """
        # Sort by importance
        sorted_features = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True,
        )[:top_n]

        narrative = "## 🎯 Key Model Drivers\n\n"
        narrative += "The following features have the strongest influence on model predictions:\n\n"

        # Top features
        for rank, (feature, importance) in enumerate(sorted_features, 1):
            if rank == 1:
                impact = "**most influential**"
            elif rank <= 3:
                impact = "**highly influential**"
            elif rank <= 5:
                impact = "**moderately influential**"
            else:
                impact = "influential"

            narrative += f"{rank}. **{feature}** ({importance:.1%}) - {impact}\n"

        # Summary
        total_top_importance = sum(imp for _, imp in sorted_features)
        narrative += f"\nThese top {len(sorted_features)} features collectively account for "
        narrative += f"**{total_top_importance:.1%}** of the model's decision-making.\n"

        return narrative

    def generate_retraining_summary(
        self,
        trigger_reason: str,
        old_metrics: Dict[str, float],
        new_metrics: Dict[str, float],
        training_duration: float,
    ) -> str:
        """Generate summary of retraining event.

        Args:
            trigger_reason: Why retraining was triggered
            old_metrics: Previous model metrics
            new_metrics: New model metrics
            training_duration: Training time in seconds

        Returns:
            Natural language retraining summary
        """
        narrative = "## 🔄 Model Retraining Summary\n\n"
        narrative += f"**Trigger:** {trigger_reason}\n\n"
        narrative += f"**Training Duration:** {training_duration:.1f} seconds\n\n"

        narrative += "### Performance Comparison\n\n"

        # Compare metrics
        improvements = []
        declines = []

        for metric, new_value in new_metrics.items():
            if metric in old_metrics:
                old_value = old_metrics[metric]
                change = new_value - old_value
                change_pct = (change / old_value * 100) if old_value != 0 else 0

                # Determine if improvement
                is_improvement = False
                if metric in ["mae", "rmse", "mse", "mape"]:
                    is_improvement = change < 0
                else:
                    is_improvement = change > 0

                if metric == "mape":
                    old_display = f"{old_value:.1%}"
                    new_display = f"{new_value:.1%}"
                else:
                    old_display = f"{old_value:.3f}"
                    new_display = f"{new_value:.3f}"
                item = f"**{metric}**: {old_display} → {new_display} ({abs(change_pct):.1f}%)"

                if is_improvement:
                    improvements.append(item)
                else:
                    declines.append(item)

        if improvements:
            narrative += "#### ✅ Improvements\n\n"
            for item in improvements:
                narrative += f"- {item}\n"
            narrative += "\n"

        if declines:
            narrative += "#### ⚠️ Declines\n\n"
            for item in declines:
                narrative += f"- {item}\n"
            narrative += "\n"

        # Overall assessment
        if len(improvements) > len(declines):
            narrative += "**Overall:** The retrained model shows **improved performance** and is ready for deployment.\n"
        elif len(improvements) == 0:
            narrative += "**Overall:** The retrained model shows **no improvements**. Further investigation recommended.\n"
        else:
            narrative += "**Overall:** The retrained model shows **mixed results**. Review metrics carefully before deployment.\n"

        return narrative

    def save_narrative(self, narrative: str, output_path: Union[str, Path]) -> Path:
        """Save narrative to file.

        Args:
            narrative: Generated narrative text
            output_path: Path to save narrative

        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Add metadata
        full_content = f"""# AutoXGBoost Narrative Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

---

{narrative}

---

*Generated by AutoXGBoost Narrative Generator*
"""

        output_path.write_text(full_content)
        return output_path
