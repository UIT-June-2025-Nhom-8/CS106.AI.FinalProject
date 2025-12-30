"""
Visualization Utilities
Author: CS106.TTNT Final Project
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path


# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def _save_figure(fig: plt.Figure, save_path: Optional[str]) -> None:
    """
    Save figure to file with consistent formatting.

    Args:
        fig: Figure to save
        save_path: Path to save figure (None to skip)
    """
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to {save_path}")


def plot_actual_vs_predicted(y_true: np.ndarray,
                            y_pred: np.ndarray,
                            model_name: str = "Model",
                            save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot actual vs predicted values with performance metrics and error zones

    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Name of the model
        save_path: Path to save figure

    Returns:
        Figure object
    """
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

    fig, ax = plt.subplots(figsize=(10, 7))

    # Calculate metrics
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    # Calculate residuals for coloring
    residuals = np.abs(y_true - y_pred)

    # Scatter plot with color-coded errors
    scatter = ax.scatter(y_true, y_pred, c=residuals, cmap='RdYlGn_r',
                        alpha=0.6, s=25, edgecolors='none')

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, label='Absolute Error (billion VND)')
    cbar.ax.tick_params(labelsize=9)

    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2.5,
            label='Perfect Prediction', zorder=5)

    # Error bands (±10%, ±20%)
    x_range = np.linspace(min_val, max_val, 100)
    for pct, alpha, style in [(0.1, 0.15, '-.'), (0.2, 0.1, ':')]:
        ax.fill_between(x_range, x_range * (1 - pct), x_range * (1 + pct),
                        alpha=alpha, color='gray', linewidth=0)
        ax.plot(x_range, x_range * (1 + pct), style, color='gray',
                lw=1, alpha=0.5, label=f'±{int(pct*100)}%')
        ax.plot(x_range, x_range * (1 - pct), style, color='gray',
                lw=1, alpha=0.5)

    # Add metrics text box
    textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}\nMAPE = {mape:.2f}%'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, family='monospace')

    # Labels and title
    ax.set_xlabel('Actual Price (billion VND)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Predicted Price (billion VND)', fontsize=12, fontweight='bold')
    ax.set_title(f'Actual vs Predicted - {model_name}', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    _save_figure(fig, save_path)

    return fig


def plot_residuals(y_true: np.ndarray,
                  y_pred: np.ndarray,
                  model_name: str = "Model",
                  save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot residuals with smoothing trend and detailed distribution analysis

    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Name of the model
        save_path: Path to save figure

    Returns:
        Figure object
    """
    from scipy import stats
    from scipy.ndimage import gaussian_filter1d

    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Residual plot with smoothing
    abs_residuals = np.abs(residuals)

    # Color-code by error magnitude
    scatter = axes[0].scatter(y_pred, residuals, c=abs_residuals, cmap='RdYlGn_r',
                             alpha=0.5, s=20, edgecolors='none')
    axes[0].axhline(y=0, color='black', linestyle='--', lw=2, label='Zero Error')

    # Add smoothing line (LOWESS-like)
    try:
        sorted_idx = np.argsort(y_pred)
        y_pred_sorted = y_pred[sorted_idx]
        residuals_sorted = residuals[sorted_idx]

        # Simple moving average smoothing
        window_size = max(len(residuals) // 20, 10)
        smoothed = gaussian_filter1d(residuals_sorted, sigma=window_size)
        axes[0].plot(y_pred_sorted, smoothed, 'b-', lw=2.5,
                    label='Trend (smoothed)', zorder=5)

        # Confidence bands (±1.96 std)
        std_resid = np.std(residuals)
        axes[0].fill_between(y_pred_sorted, -1.96*std_resid, 1.96*std_resid,
                            alpha=0.2, color='blue', label='95% CI')
    except:
        pass

    axes[0].set_xlabel('Predicted Price (billion VND)', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('Residuals (billion VND)', fontsize=11, fontweight='bold')
    axes[0].set_title('Residual Plot with Trend', fontsize=12, fontweight='bold')
    axes[0].legend(fontsize=9, loc='best')
    axes[0].grid(True, alpha=0.3, linestyle='--')

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=axes[0])
    cbar.set_label('|Residual|', fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    # 2. Residuals distribution with normal overlay
    n, bins, patches = axes[1].hist(residuals, bins=50, density=True,
                                     edgecolor='black', alpha=0.7, color='skyblue')

    # Overlay normal distribution
    mu, sigma = residuals.mean(), residuals.std()
    x = np.linspace(residuals.min(), residuals.max(), 100)
    axes[1].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', lw=2.5,
                label=f'Normal(μ={mu:.2f}, σ={sigma:.2f})')

    # Add vertical lines
    axes[1].axvline(x=0, color='black', linestyle='--', lw=2, label='Zero')
    axes[1].axvline(x=mu, color='red', linestyle=':', lw=2, alpha=0.7, label=f'Mean={mu:.2f}')

    # Add percentiles
    p25, p75 = np.percentile(residuals, [25, 75])
    axes[1].axvline(x=p25, color='orange', linestyle='-.', lw=1.5, alpha=0.6, label='25th/75th %ile')
    axes[1].axvline(x=p75, color='orange', linestyle='-.', lw=1.5, alpha=0.6)

    axes[1].set_xlabel('Residuals (billion VND)', fontsize=11, fontweight='bold')
    axes[1].set_ylabel('Density', fontsize=11, fontweight='bold')
    axes[1].set_title('Distribution vs Normal', fontsize=12, fontweight='bold')
    axes[1].legend(fontsize=8, loc='best')
    axes[1].grid(True, alpha=0.3, linestyle='--')

    # 3. Q-Q plot for normality check
    stats.probplot(residuals, dist="norm", plot=axes[2])
    axes[2].get_lines()[0].set_marker('o')
    axes[2].get_lines()[0].set_markersize(4)
    axes[2].get_lines()[0].set_alpha(0.6)
    axes[2].get_lines()[0].set_markerfacecolor('steelblue')
    axes[2].get_lines()[1].set_color('red')
    axes[2].get_lines()[1].set_linewidth(2)
    axes[2].set_title('Q-Q Plot (Normality Check)', fontsize=12, fontweight='bold')
    axes[2].set_xlabel('Theoretical Quantiles', fontsize=11, fontweight='bold')
    axes[2].set_ylabel('Sample Quantiles', fontsize=11, fontweight='bold')
    axes[2].grid(True, alpha=0.3, linestyle='--')

    # Add Shapiro-Wilk test result
    if len(residuals) <= 5000:  # Shapiro-Wilk test limit
        _, p_value = stats.shapiro(residuals)
        normality_text = f'Shapiro-Wilk p={p_value:.4f}\n'
        normality_text += 'Normal' if p_value > 0.05 else 'Non-normal'
        axes[2].text(0.05, 0.95, normality_text, transform=axes[2].transAxes,
                    fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    fig.suptitle(f'Residual Analysis - {model_name}', fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    _save_figure(fig, save_path)

    return fig


def plot_feature_importance(importance_df: pd.DataFrame,
                           model_name: str = "Model",
                           top_n: int = 15,
                           save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot feature importance with cumulative contribution

    Args:
        importance_df: DataFrame with features and importance/coefficient
        model_name: Name of the model
        top_n: Number of top features to show
        save_path: Path to save figure

    Returns:
        Figure object
    """
    # Get top N features
    top_features = importance_df.head(top_n).copy()

    # Determine column name (importance or coefficient)
    value_col = 'importance' if 'importance' in top_features.columns else 'coefficient'

    # Calculate cumulative percentage
    total_importance = importance_df[value_col].sum()
    top_features['percentage'] = (top_features[value_col] / total_importance) * 100
    top_features['cumulative'] = top_features['percentage'].cumsum()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # Plot 1: Bar chart with percentages
    y_pos = np.arange(len(top_features))
    bars = ax1.barh(y_pos, top_features[value_col])

    # Color gradient
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top_features)))
    for bar, color in zip(bars, colors[::-1]):  # Reverse for top=green
        bar.set_color(color)

    # Add value labels with percentages
    for i, (idx, row) in enumerate(top_features.iterrows()):
        value = row[value_col]
        pct = row['percentage']
        ax1.text(value, i, f' {value:.4f} ({pct:.1f}%)',
                va='center', fontsize=9, fontweight='bold')

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top_features['feature'], fontsize=10)
    ax1.set_xlabel(f'{value_col.capitalize()} Value', fontsize=12, fontweight='bold')
    ax1.set_title(f'Top {top_n} Features', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='x', linestyle='--')
    ax1.invert_yaxis()  # Highest at top

    # Plot 2: Cumulative importance
    ax2.plot(range(1, len(top_features) + 1), top_features['cumulative'].values,
            'o-', linewidth=2.5, markersize=8, color='steelblue', label='Cumulative %')
    ax2.fill_between(range(1, len(top_features) + 1), 0, top_features['cumulative'].values,
                     alpha=0.3, color='steelblue')

    # Add 80% line (Pareto principle)
    ax2.axhline(y=80, color='red', linestyle='--', linewidth=2, alpha=0.7, label='80% threshold')

    # Find where we cross 80%
    cross_80 = (top_features['cumulative'] >= 80).idxmax()
    n_features_80 = top_features.index.get_loc(cross_80) + 1 if cross_80 in top_features.index else len(top_features)
    ax2.axvline(x=n_features_80, color='orange', linestyle=':', linewidth=2,
               alpha=0.7, label=f'{n_features_80} features = 80%')

    # Annotations
    for i, (idx, row) in enumerate(top_features.iterrows(), 1):
        if i % 3 == 0 or i == 1 or i == len(top_features):  # Label every 3rd
            ax2.annotate(f"{row['cumulative']:.1f}%", (i, row['cumulative']),
                        xytext=(5, 5), textcoords='offset points', fontsize=8)

    ax2.set_xlabel('Number of Features', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Cumulative Importance (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Cumulative Feature Contribution', fontsize=13, fontweight='bold')
    ax2.set_xlim(0, len(top_features) + 1)
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(loc='lower right', fontsize=10)

    fig.suptitle(f'Feature Importance Analysis - {model_name}',
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    _save_figure(fig, save_path)

    return fig


def plot_model_comparison(comparison_df: pd.DataFrame,
                         metric: str = 'R² Score',
                         save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot model comparison for a specific metric

    Args:
        comparison_df: DataFrame with model comparison
        metric: Metric to plot
        save_path: Path to save figure

    Returns:
        Figure object
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # Sort by metric
    df_sorted = comparison_df.sort_values(metric, ascending=True)

    # Bar plot
    bars = ax.barh(df_sorted['Model'], df_sorted[metric])

    # Color bars
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(df_sorted)))
    for bar, color in zip(bars, colors):
        bar.set_color(color)

    # Labels
    ax.set_xlabel(metric, fontsize=12)
    ax.set_title(f'Model Comparison - {metric}', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    # Add value labels on bars
    for i, (idx, row) in enumerate(df_sorted.iterrows()):
        value = row[metric]
        ax.text(value, i, f' {value:.4f}', va='center', fontsize=10)

    plt.tight_layout()
    _save_figure(fig, save_path)

    return fig


def plot_all_metrics_comparison(comparison_df: pd.DataFrame,
                                save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot comparison of all metrics across models (optimized for tree-based models)

    Args:
        comparison_df: DataFrame with model comparison
        save_path: Path to save figure

    Returns:
        Figure object
    """
    # Define metrics and their properties
    metrics_info = {
        'R² Score': {'higher_better': True, 'format': '.4f'},
        'Adjusted R²': {'higher_better': True, 'format': '.4f'},
        'RMSE': {'higher_better': False, 'format': '.4f'},
        'MAE': {'higher_better': False, 'format': '.4f'},
        'MAPE (%)': {'higher_better': False, 'format': '.2f'},
        'Training Time (s)': {'higher_better': False, 'format': '.2f'}
    }

    # Create figure with 3x2 layout
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.25)

    # Plot each metric
    metric_idx = 0
    for metric, info in metrics_info.items():
        if metric not in comparison_df.columns:
            continue

        row = metric_idx // 2
        col = metric_idx % 2
        ax = fig.add_subplot(gs[row, col])

        # Sort values
        df_sorted = comparison_df.sort_values(
            metric,
            ascending=(not info['higher_better'])
        )

        # Create bar plot
        bars = ax.barh(df_sorted['Model'], df_sorted[metric])

        # Color gradient based on performance
        if info['higher_better']:
            # Green for higher values (better)
            colors = plt.cm.Greens(np.linspace(0.4, 0.9, len(df_sorted)))
        else:
            # Red to Green gradient (lower is better, so reverse)
            norm_values = (df_sorted[metric] - df_sorted[metric].min()) / (df_sorted[metric].max() - df_sorted[metric].min() + 1e-10)
            colors = plt.cm.RdYlGn_r(norm_values * 0.6 + 0.3)

        for bar, color in zip(bars, colors):
            bar.set_color(color)

        # Add value labels on bars
        for i, (_, row_data) in enumerate(df_sorted.iterrows()):
            value = row_data[metric]
            format_str = '{:' + info['format'] + '}'
            label = format_str.format(value)
            ax.text(value, i, f' {label}', va='center', fontsize=10, fontweight='bold')

        # Styling
        ax.set_xlabel(metric, fontsize=11, fontweight='bold')
        ax.set_title(f'{metric}', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        ax.tick_params(axis='y', labelsize=10)

        metric_idx += 1

    # Overall title
    fig.suptitle('Tree-Based Models Performance Comparison',
                 fontsize=16, fontweight='bold', y=0.98)

    _save_figure(fig, save_path)
    return fig


def plot_models_overview(comparison_df: pd.DataFrame,
                        save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot normalized metrics comparison for tree-based models overview

    Args:
        comparison_df: DataFrame with model comparison
        save_path: Path to save figure

    Returns:
        Figure object
    """
    # Select key metrics to display
    metrics_to_plot = ['R² Score', 'RMSE', 'MAE', 'MAPE (%)']

    # Prepare data for plotting
    models = comparison_df['Model'].values
    n_models = len(models)
    n_metrics = len(metrics_to_plot)

    # Normalize metrics to 0-1 scale for comparison
    normalized_data = {}
    for metric in metrics_to_plot:
        values = comparison_df[metric].values
        if metric == 'R² Score':
            # Higher is better - normalize to 0-1
            normalized = (values - values.min()) / (values.max() - values.min() + 1e-10)
        else:
            # Lower is better - invert and normalize
            normalized = 1 - (values - values.min()) / (values.max() - values.min() + 1e-10)
        normalized_data[metric] = normalized

    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

    # Plot 1: Grouped Bar Chart
    x = np.arange(n_models)
    width = 0.2

    for i, metric in enumerate(metrics_to_plot):
        offset = (i - n_metrics/2 + 0.5) * width
        bars = ax1.bar(x + offset, normalized_data[metric], width, label=metric)

    ax1.set_xlabel('Models', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Normalized Score (0-1, higher is better)', fontsize=12, fontweight='bold')
    ax1.set_title('Normalized Metrics Comparison', fontsize=14, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim([0, 1.1])

    # Plot 2: Performance vs Speed scatter
    if 'Training Time (s)' in comparison_df.columns:
        r2_scores = comparison_df['R² Score'].values
        training_times = comparison_df['Training Time (s)'].values

        scatter = ax2.scatter(training_times, r2_scores, s=300, alpha=0.6, c=range(n_models), cmap='viridis')

        # Add model labels
        for i, model in enumerate(models):
            ax2.annotate(model, (training_times[i], r2_scores[i]),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=11, fontweight='bold')

        ax2.set_xlabel('Training Time (seconds)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('R² Score', fontsize=12, fontweight='bold')
        ax2.set_title('Performance vs Training Speed', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # Add quadrant lines
        mean_time = training_times.mean()
        mean_r2 = r2_scores.mean()
        ax2.axvline(mean_time, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax2.axhline(mean_r2, color='gray', linestyle='--', alpha=0.5, linewidth=1)

    fig.suptitle('Tree-Based Models Overview', fontsize=16, fontweight='bold')
    plt.tight_layout()
    _save_figure(fig, save_path)

    return fig


def create_report_figures(results: Dict[str, Any],
                         comparison_df: pd.DataFrame,
                         save_dir: str):
    """
    Create and save all report figures

    Args:
        results: Dictionary with all model results
        comparison_df: DataFrame with model comparison
        save_dir: Directory to save figures
    """
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    print("Generating report figures...")

    # 1. Models overview (new)
    plot_models_overview(
        comparison_df,
        save_path=f"{save_dir}/models_overview.png"
    )
    plt.close()

    # 2. Model comparison - all metrics
    plot_all_metrics_comparison(
        comparison_df,
        save_path=f"{save_dir}/model_comparison_all_metrics.png"
    )
    plt.close()

    # 2. Individual model plots
    for model_name, result in results.items():
        model_dir = f"{save_dir}/{model_name.lower().replace(' ', '_')}"
        Path(model_dir).mkdir(parents=True, exist_ok=True)

        # Actual vs Predicted
        if 'y_test' in result and 'y_pred' in result:
            plot_actual_vs_predicted(
                result['y_test'],
                result['y_pred'],
                model_name,
                save_path=f"{model_dir}/actual_vs_predicted.png"
            )
            plt.close()

            # Residuals
            plot_residuals(
                result['y_test'],
                result['y_pred'],
                model_name,
                save_path=f"{model_dir}/residuals.png"
            )
            plt.close()

        # Feature importance
        if 'feature_importance' in result and result['feature_importance'] is not None:
            plot_feature_importance(
                result['feature_importance'],
                model_name,
                save_path=f"{model_dir}/feature_importance.png"
            )
            plt.close()

    print(f"All figures saved to {save_dir}")


def plot_prediction_errors(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          model_name: str = "Model",
                          save_path: Optional[str] = None) -> plt.Figure:
    """
    Plot prediction error distribution

    Args:
        y_true: True values
        y_pred: Predicted values
        model_name: Name of the model
        save_path: Path to save figure

    Returns:
        Figure object
    """
    errors = y_true - y_pred
    percentage_errors = (errors / y_true) * 100

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Absolute errors
    axes[0].hist(np.abs(errors), bins=50, edgecolor='black', alpha=0.7, color='skyblue')
    axes[0].axvline(x=np.mean(np.abs(errors)), color='r', linestyle='--', lw=2,
                   label=f'Mean: {np.mean(np.abs(errors)):.2f}')
    axes[0].set_xlabel('Absolute Error (billion VND)', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title(f'Absolute Error Distribution - {model_name}', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Percentage errors
    axes[1].hist(np.abs(percentage_errors), bins=50, edgecolor='black', alpha=0.7, color='lightcoral')
    axes[1].axvline(x=np.mean(np.abs(percentage_errors)), color='r', linestyle='--', lw=2,
                   label=f'Mean: {np.mean(np.abs(percentage_errors)):.2f}%')
    axes[1].set_xlabel('Absolute Percentage Error (%)', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title(f'Percentage Error Distribution - {model_name}', fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    _save_figure(fig, save_path)

    return fig
