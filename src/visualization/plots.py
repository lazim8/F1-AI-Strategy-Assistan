from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from src.utils.logger import get_logger

logger = get_logger("F1-AI.Visualization")

# Apply modern aesthetic theme
plt.style.use("dark_background" if "dark_background" in plt.style.available else "default")
sns.set_theme(style="darkgrid", palette="muted")


def plot_driver_pace_comparison(df: pd.DataFrame, output_path: Optional[str] = None) -> plt.Figure:
    """
    Generates driver lap time comparison boxplot ordered by median pace.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Sort drivers by median lap time
    driver_order = df.groupby("Driver")["LapTimeSeconds"].median().sort_values().index
    
    sns.boxplot(
        data=df,
        x="Driver",
        y="LapTimeSeconds",
        order=driver_order,
        palette="viridis",
        ax=ax,
        fliersize=2,
    )
    
    ax.set_title("Driver Racing Pace Comparison (Cleaned Laps)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Driver Code", fontsize=11)
    ax.set_ylabel("Lap Time (Seconds)", fontsize=11)
    plt.xticks(rotation=45)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved driver pace chart to {output_path}")

    return fig


def plot_tyre_degradation(df: pd.DataFrame, output_path: Optional[str] = None) -> plt.Figure:
    """
    Plots lap time degradation as a function of TyreAge across tyre compounds.
    """
    fig, ax = plt.subplots(figsize=(11, 6))
    
    compounds = df["Compound"].unique() if "Compound" in df.columns else []
    colors = {"SOFT": "#FF3333", "MEDIUM": "#FFF033", "HARD": "#FFFFFF", "INTERMEDIATE": "#33FF33", "WET": "#3399FF"}
    
    sns.regplot(
        data=df,
        x="TyreAge",
        y="LapTimeSeconds",
        scatter_kws={"alpha": 0.3, "s": 20},
        line_kws={"color": "orange", "linewidth": 2.5},
        ax=ax,
    )
    
    ax.set_title("Tyre Degradation Curve: Lap Time vs. Tyre Age", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Tyre Age (Laps Driven)", fontsize=11)
    ax.set_ylabel("Lap Time (Seconds)", fontsize=11)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved tyre degradation chart to {output_path}")

    return fig


def plot_lap_distribution(df: pd.DataFrame, output_path: Optional[str] = None) -> plt.Figure:
    """
    Plots overall lap time distribution and density estimation.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    sns.histplot(
        df["LapTimeSeconds"],
        kde=True,
        color="#3399FF",
        bins=30,
        ax=ax,
    )
    
    median_val = df["LapTimeSeconds"].median()
    mean_val = df["LapTimeSeconds"].mean()
    
    ax.axvline(median_val, color="red", linestyle="--", label=f"Median: {median_val:.2f}s")
    ax.axvline(mean_val, color="yellow", linestyle=":", label=f"Mean: {mean_val:.2f}s")
    
    ax.set_title("Lap Time Distribution (Seconds)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Lap Time (Seconds)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend()
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved lap distribution chart to {output_path}")

    return fig


def plot_weather_effects(df: pd.DataFrame, output_path: Optional[str] = None) -> plt.Figure:
    """
    Plots Track Temperature vs. Lap Time with trendline.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    if "TrackTemp" in df.columns:
        sns.scatterplot(
            data=df,
            x="TrackTemp",
            y="LapTimeSeconds",
            hue="Compound" if "Compound" in df.columns else None,
            alpha=0.6,
            ax=ax,
        )
        ax.set_xlabel("Track Temperature (°C)", fontsize=11)
    else:
        ax.text(0.5, 0.5, "Track Temperature Data Unavailable", ha="center", va="center")

    ax.set_title("Weather & Atmospheric Impact on Pace", fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Lap Time (Seconds)", fontsize=11)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved weather effects chart to {output_path}")

    return fig


def plot_pit_stop_analysis(df: pd.DataFrame, output_path: Optional[str] = None) -> plt.Figure:
    """
    Plots stint length distribution by tyre compound.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    if "StintNumber" in df.columns and "TyreAge" in df.columns:
        stint_max = df.groupby(["Driver", "StintNumber", "Compound"])["TyreAge"].max().reset_index()
        sns.barplot(
            data=stint_max,
            x="Compound",
            y="TyreAge",
            estimator=np.mean,
            errorbar=None,
            palette="Set2",
            ax=ax,
        )
        ax.set_ylabel("Average Stint Length (Laps)", fontsize=11)
        ax.set_xlabel("Tyre Compound", fontsize=11)
    else:
        ax.text(0.5, 0.5, "Stint Data Unavailable", ha="center", va="center")

    ax.set_title("Average Stint Length by Tyre Compound", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved pit stop analysis chart to {output_path}")

    return fig
