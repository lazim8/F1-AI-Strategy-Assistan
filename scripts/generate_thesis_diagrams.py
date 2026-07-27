import os
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Ensure output directory exists
OUTPUT_DIR = Path("reports/figures/thesis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Custom Styling Palette for M.Tech Thesis Diagrams
BG_COLOR = "#0E1117"
CARD_BG = "#161B22"
BORDER_COLOR = "#30363D"
TEXT_COLOR = "#FFFFFF"
SUBTEXT_COLOR = "#8B949E"
PRIMARY_RED = "#FF1801"
ACCENT_BLUE = "#388BFD"
ACCENT_GREEN = "#2EA043"
ACCENT_GOLD = "#D29922"
ACCENT_PURPLE = "#A371F7"


def setup_canvas(width=12, height=7):
    """Initializes matplotlib canvas with thesis dark theme."""
    fig, ax = plt.subplots(figsize=(width, height), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def draw_box(ax, x, y, w, h, title, subtitle="", color=CARD_BG, border=BORDER_COLOR, title_color=TEXT_COLOR):
    """Draws a rounded card box with title and subtitle."""
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.8,rounding_size=2.0",
        facecolor=color,
        edgecolor=border,
        linewidth=1.8,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h * 0.65, title, color=title_color, fontsize=10, fontweight="bold", ha="center", va="center")
    if subtitle:
        ax.text(x + w / 2, y + h * 0.3, subtitle, color=SUBTEXT_COLOR, fontsize=8, ha="center", va="center")


def draw_arrow(ax, start, end, label=""):
    """Draws a directed arrow with label."""
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="->", color=ACCENT_BLUE, lw=2.0, mutation_scale=15),
    )
    if label:
        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2
        ax.text(mid_x, mid_y + 2, label, color=ACCENT_GOLD, fontsize=8, ha="center", va="bottom", fontweight="bold")


def save_diagram(fig, name):
    """Saves diagram as SVG and high-res 300 DPI PNG."""
    svg_path = OUTPUT_DIR / f"{name}.svg"
    png_path = OUTPUT_DIR / f"{name}.png"
    
    plt.tight_layout()
    fig.savefig(svg_path, format="svg", facecolor=BG_COLOR, bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, facecolor=BG_COLOR, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name} -> SVG & PNG successfully.")


# 1. System Architecture Diagram
def generate_system_architecture():
    fig, ax = setup_canvas(14, 8)
    ax.text(50, 93, "F1-AI System Architecture", color=TEXT_COLOR, fontsize=16, fontweight="bold", ha="center")
    ax.text(50, 88, "End-to-End Modular Strategy Assistance System", color=SUBTEXT_COLOR, fontsize=11, ha="center")

    draw_box(ax, 5, 55, 20, 25, "FastF1 API", "Data Ingestion Engine", border=PRIMARY_RED)
    draw_box(ax, 35, 55, 22, 25, "Feature Engineer", "77 Features Engine", border=ACCENT_BLUE)
    draw_box(ax, 70, 55, 25, 25, "ML Models", "Gradient Boosting / RF", border=ACCENT_GREEN)

    draw_box(ax, 20, 15, 25, 25, "Strategy Engine", "Multi-Factor Decision", border=ACCENT_GOLD)
    draw_box(ax, 55, 15, 25, 25, "Streamlit Dashboard", "Pit Wall Command Center", border=ACCENT_PURPLE)

    draw_arrow(ax, (25, 68), (35, 68), "Raw Laps")
    draw_arrow(ax, (57, 68), (70, 68), "ML Matrix")
    draw_arrow(ax, (82, 55), (32, 40), "Pace Preds")
    draw_arrow(ax, (45, 28), (55, 28), "Strategy Call")
    
    save_diagram(fig, "system_architecture")


# 2. Data Pipeline Flowchart
def generate_data_pipeline():
    fig, ax = setup_canvas(14, 7)
    ax.text(50, 93, "Data Ingestion & Cleaning Pipeline", color=TEXT_COLOR, fontsize=16, fontweight="bold", ha="center")

    draw_box(ax, 5, 40, 18, 28, "FastF1 Fetcher", "2022-2024 Seasons", border=PRIMARY_RED)
    draw_box(ax, 28, 40, 18, 28, "Raw Parquet Cache", "Session Caching", border=BORDER_COLOR)
    draw_box(ax, 52, 40, 18, 28, "DataCleaner", "Pit & SC Filter", border=ACCENT_BLUE)
    draw_box(ax, 76, 40, 19, 28, "Cleaned Telemetry", "Processed Laps", border=ACCENT_GREEN)

    draw_arrow(ax, (23, 54), (28, 54), "Download")
    draw_arrow(ax, (46, 54), (52, 54), "Load Raw")
    draw_arrow(ax, (70, 54), (76, 54), "Clean Laps")

    save_diagram(fig, "data_pipeline")


# 3. Feature Engineering Flowchart
def generate_feature_engineering_flow():
    fig, ax = setup_canvas(14, 8)
    ax.text(50, 93, "Feature Engineering Pipeline Flow", color=TEXT_COLOR, fontsize=16, fontweight="bold", ha="center")

    draw_box(ax, 5, 50, 22, 30, "Cleaned Laps", "Pace & Weather Vectors", border=PRIMARY_RED)
    draw_box(ax, 38, 65, 24, 20, "Pace Windows", "Rolling 3/5 Laps, Deltas", border=ACCENT_BLUE)
    draw_box(ax, 38, 35, 24, 20, "Tyre & Stint Life", "Remaining Life & Deg", border=ACCENT_GREEN)
    draw_box(ax, 72, 50, 23, 30, "ML Feature Matrix", "37 Predictors (77 Cols)", border=ACCENT_GOLD)

    draw_arrow(ax, (27, 65), (38, 75), "Pace Transforms")
    draw_arrow(ax, (27, 55), (38, 45), "Tyre Transforms")
    draw_arrow(ax, (62, 75), (72, 65), "Assemble")
    draw_arrow(ax, (62, 45), (72, 55), "Encode")

    save_diagram(fig, "feature_engineering_flow")


# 4. Machine Learning Pipeline Diagram
def generate_ml_pipeline():
    fig, ax = setup_canvas(14, 8)
    ax.text(50, 93, "Machine Learning Training & Validation Pipeline", color=TEXT_COLOR, fontsize=16, fontweight="bold", ha="center")

    draw_box(ax, 5, 50, 20, 30, "Temporal Split", "Train:22-23, Test:24", border=PRIMARY_RED)
    draw_box(ax, 32, 50, 20, 30, "TimeSeriesSplit CV", "5-Fold Time CrossVal", border=ACCENT_BLUE)
    draw_box(ax, 58, 50, 18, 30, "Model Benchmark", "RF, XGBoost, LGBM", border=ACCENT_GREEN)
    draw_box(ax, 81, 50, 15, 30, "SQLite Log", "experiments.db", border=ACCENT_GOLD)

    draw_arrow(ax, (25, 65), (32, 65), "Temporal Split")
    draw_arrow(ax, (52, 65), (58, 65), "Train Folds")
    draw_arrow(ax, (76, 65), (81, 65), "Log Run")

    save_diagram(fig, "ml_pipeline")


# 5. Strategy Engine Flowchart
def generate_strategy_engine_flowchart():
    fig, ax = setup_canvas(14, 8)
    ax.text(50, 93, "Multi-Factor Strategy Recommendation Engine Flow", color=TEXT_COLOR, fontsize=16, fontweight="bold", ha="center")

    draw_box(ax, 5, 50, 20, 30, "Race Inputs", "Pace, SC, Weather, Gaps", border=PRIMARY_RED)
    draw_box(ax, 32, 50, 22, 30, "Dynamic Pit Loss", "Green:22s, SC:10.5s, VSC:13s", border=ACCENT_BLUE)
    draw_box(ax, 60, 50, 20, 30, "Pace Loss vs Gain", "Net Time Gain (+sec)", border=ACCENT_GREEN)
    draw_box(ax, 84, 50, 14, 30, "Strategy Call", "Pit Call & Reasoning", border=ACCENT_GOLD)

    draw_arrow(ax, (25, 65), (32, 65), "Multi-Factor")
    draw_arrow(ax, (54, 65), (60, 65), "Evaluate Loss")
    draw_arrow(ax, (80, 65), (84, 65), "Output Call")

    save_diagram(fig, "strategy_engine_flowchart")


# 6. Dashboard Architecture Diagram
def generate_dashboard_architecture():
    fig, ax = setup_canvas(14, 8)
    ax.text(50, 93, "Streamlit Pit Wall Command Center Dashboard Architecture", color=TEXT_COLOR, fontsize=16, fontweight="bold", ha="center")

    draw_box(ax, 5, 55, 20, 25, "Sidebar Controls", "Driver, Lap, Track Status", border=PRIMARY_RED)
    draw_box(ax, 32, 55, 36, 25, "KPI Top Banner", "5 Cards + Primary Reasoning Callout", border=ACCENT_GOLD)
    draw_box(ax, 74, 55, 22, 25, "6 Analytics Tabs", "Pace, Deg, SHAP, Tracking", border=ACCENT_GREEN)

    draw_box(ax, 32, 15, 36, 25, "Session History & Export", "In-Memory Log & CSV Download", border=ACCENT_PURPLE)

    draw_arrow(ax, (25, 68), (32, 68), "User Query")
    draw_arrow(ax, (68, 68), (74, 68), "Render Tabs")
    draw_arrow(ax, (50, 55), (50, 40), "Log Query")

    save_diagram(fig, "dashboard_architecture")


# 7. Prediction Workflow Sequence
def generate_prediction_workflow():
    fig, ax = setup_canvas(14, 8)
    ax.text(50, 93, "Real-Time Prediction & Strategy Execution Workflow", color=TEXT_COLOR, fontsize=16, fontweight="bold", ha="center")

    draw_box(ax, 5, 45, 16, 32, "Step 1: Input", "Race Parameters", border=PRIMARY_RED)
    draw_box(ax, 26, 45, 16, 32, "Step 2: Vector", "77 Feature Row", border=ACCENT_BLUE)
    draw_box(ax, 47, 45, 16, 32, "Step 3: Model", "Pace Inference", border=ACCENT_GREEN)
    draw_box(ax, 68, 45, 16, 32, "Step 4: Strategy", "Loss/Gain Math", border=ACCENT_GOLD)
    draw_box(ax, 87, 45, 11, 32, "Step 5: Call", "UI Display", border=ACCENT_PURPLE)

    draw_arrow(ax, (21, 61), (26, 61))
    draw_arrow(ax, (42, 61), (47, 61))
    draw_arrow(ax, (63, 61), (68, 61))
    draw_arrow(ax, (84, 61), (87, 61))

    save_diagram(fig, "prediction_workflow")


def main():
    print("Generating all 7 publication-quality M.Tech thesis diagrams...")
    generate_system_architecture()
    generate_data_pipeline()
    generate_feature_engineering_flow()
    generate_ml_pipeline()
    generate_strategy_engine_flowchart()
    generate_dashboard_architecture()
    generate_prediction_workflow()
    print("All 7 M.Tech thesis diagrams exported to SVG and PNG cleanly!")


if __name__ == "__main__":
    main()
