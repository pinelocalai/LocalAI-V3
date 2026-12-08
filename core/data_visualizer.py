from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless rendering
import matplotlib.pyplot as plt
import pandas as pd

try:
    import seaborn as sns
except ImportError:
    sns = None

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class DataVisualizer:
    """
    Automated data analysis, statistical trend computation,
    and chart generation engine for LocalAI_V3.
    """

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else ROOT_DIR
        self.charts_dir = self.root_dir / "data" / "charts"
        self.charts_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str)
        if not p.is_absolute():
            p = (self.root_dir / p).resolve()
        return p

    def analyze_and_plot(
        self,
        data_source: str | list[dict[str, Any]],
        chart_type: str = "line",
        x_col: str | None = None,
        y_col: str | None = None,
        title: str = "Data Trend Analysis",
        output_image_path: str | None = None,
        sheet_name: str | None = None,
        theme: str = "dark",
    ) -> dict[str, Any]:
        """
        Analyze dataset and generate a high-resolution trend or comparison chart.

        :param data_source: File path to .xlsx / .csv or a raw list of dict records.
        :param chart_type: 'line', 'trend', 'bar', 'scatter', 'pie', 'histogram', 'box'
        :param x_col: Name of column for X-axis (if None, auto-detected)
        :param y_col: Name of column for Y-axis (if None, auto-detected)
        :param title: Chart title
        :param output_image_path: Custom path to save the chart PNG (optional)
        :param theme: 'dark' (Gemini Deep Space) or 'light'
        :return: Analysis summary, metrics, and generated chart image path.
        """
        # 1. Load DataFrame
        if isinstance(data_source, list):
            df = pd.DataFrame(data_source)
        else:
            file_path = self._resolve_path(str(data_source))
            if not file_path.exists():
                raise FileNotFoundError(f"Data file not found: {file_path}")

            ext = file_path.suffix.lower()
            if ext == ".csv":
                df = pd.read_csv(file_path)
            elif ext in {".xlsx", ".xls", ".xlsm"}:
                df = pd.read_excel(file_path, sheet_name=sheet_name or 0)
            else:
                raise ValueError(f"Unsupported data format: {ext}")

        if df.empty:
            raise ValueError("The provided dataset is empty.")

        # Clean column names
        df.columns = [str(c).strip() for c in df.columns]

        # 2. Auto-detect columns if not specified
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "string", "category", "datetime"]).columns.tolist()

        if not y_col:
            if num_cols:
                y_col = num_cols[0]
            else:
                raise ValueError("No numeric column found for Y-axis.")

        if not x_col:
            if cat_cols:
                x_col = cat_cols[0]
            elif len(num_cols) > 1:
                x_col = [c for c in num_cols if c != y_col][0]
            else:
                x_col = df.index.name or "Index"
                df[x_col] = df.index

        # 3. Statistical Analysis & Insights
        stats_summary: dict[str, Any] = {}
        trend_direction = "N/A"
        growth_rate = 0.0

        if y_col in df.columns and pd.api.types.is_numeric_dtype(df[y_col]):
            y_series = df[y_col].dropna()
            if len(y_series) > 0:
                stats_summary["mean"] = round(float(y_series.mean()), 2)
                stats_summary["min"] = round(float(y_series.min()), 2)
                stats_summary["max"] = round(float(y_series.max()), 2)
                stats_summary["sum"] = round(float(y_series.sum()), 2)
                stats_summary["count"] = int(len(y_series))

                if len(y_series) >= 2:
                    first_val = float(y_series.iloc[0])
                    last_val = float(y_series.iloc[-1])
                    if first_val != 0:
                        growth_rate = round(((last_val - first_val) / abs(first_val)) * 100, 2)
                    trend_direction = "📈 Upward Growth" if last_val > first_val else ("📉 Downward Trend" if last_val < first_val else "➡️ Stable")
                    stats_summary["growth_rate_pct"] = growth_rate
                    stats_summary["trend"] = trend_direction

        # 4. Prepare Destination Image Path
        if output_image_path:
            dest_img = self._resolve_path(output_image_path)
        else:
            timestamp = int(time.time() * 1000)
            safe_title = "".join(c if c.isalnum() else "_" for c in title)[:30]
            dest_img = self.charts_dir / f"chart_{safe_title}_{timestamp}.png"

        dest_img.parent.mkdir(parents=True, exist_ok=True)

        # 5. Styling & Plotting
        plt.style.use("default")
        fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

        # Color Palette
        if theme == "dark":
            fig.patch.set_facecolor("#0b1120")
            ax.set_facecolor("#0f172a")
            text_color = "#f8fafc"
            grid_color = "#1e293b"
            primary_color = "#38bdf8"
            secondary_color = "#818cf8"
            accent_palette = ["#38bdf8", "#818cf8", "#34d399", "#f472b6", "#fbbf24", "#a78bfa"]
        else:
            fig.patch.set_facecolor("#ffffff")
            ax.set_facecolor("#f8fafc")
            text_color = "#0f172a"
            grid_color = "#e2e8f0"
            primary_color = "#2563eb"
            secondary_color = "#7c3aed"
            accent_palette = ["#2563eb", "#7c3aed", "#10b981", "#f43f5e", "#f59e0b", "#8b5cf6"]

        ax.grid(True, linestyle="--", alpha=0.5, color=grid_color)
        for spine in ax.spines.values():
            spine.set_color(grid_color)

        chart_type = chart_type.lower()

        if chart_type in {"line", "trend"}:
            ax.plot(
                df[x_col].astype(str),
                df[y_col],
                marker="o",
                linewidth=2.8,
                markersize=6,
                color=primary_color,
                label=f"{y_col} trend",
            )
            # Add subtle area gradient/fill
            ax.fill_between(range(len(df)), df[y_col], alpha=0.18, color=primary_color)

            # Trend line fit
            if len(df) >= 3 and pd.api.types.is_numeric_dtype(df[y_col]):
                import numpy as np
                x_indices = np.arange(len(df))
                z = np.polyfit(x_indices, df[y_col], 1)
                p = np.poly1d(z)
                ax.plot(x_indices, p(x_indices), "--", color="#f472b6" if theme == "dark" else "#e11d48", linewidth=1.8, label="Linear Trend Line")

        elif chart_type == "bar":
            bars = ax.bar(df[x_col].astype(str), df[y_col], color=primary_color, width=0.55, edgecolor=secondary_color, linewidth=1.2)
            # Annotate values on top of bars
            for bar in bars:
                height = bar.get_height()
                ax.annotate(
                    f"{height:,.1f}" if isinstance(height, float) else f"{height}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color=text_color,
                    fontsize=9,
                    fontweight="bold",
                )

        elif chart_type == "scatter":
            ax.scatter(df[x_col], df[y_col], color=secondary_color, s=80, alpha=0.85, edgecolors=primary_color, linewidth=1.5)

        elif chart_type == "pie":
            pie_data = df.groupby(x_col)[y_col].sum() if y_col in df.columns else df[x_col].value_counts()
            wedges, texts, autotexts = ax.pie(
                pie_data.values,
                labels=pie_data.index.astype(str),
                autopct="%1.1f%%",
                startangle=140,
                colors=accent_palette[: len(pie_data)],
                wedgeprops=dict(width=0.7, edgecolor=fig.patch.get_facecolor(), linewidth=2),
            )
            for t in texts:
                t.set_color(text_color)
                t.set_fontsize(10)
            for at in autotexts:
                at.set_color("#ffffff")
                at.set_fontweight("bold")

        elif chart_type == "histogram":
            ax.hist(df[y_col].dropna(), bins=12, color=primary_color, edgecolor=secondary_color, alpha=0.85)

        else:
            # Fallback to line
            ax.plot(df[x_col].astype(str), df[y_col], marker="o", color=primary_color, linewidth=2.5)

        # Labels & Typography
        ax.set_title(title, fontsize=15, fontweight="bold", color=text_color, pad=15)
        if chart_type != "pie":
            ax.set_xlabel(str(x_col), fontsize=12, fontweight="bold", color=text_color, labelpad=10)
            ax.set_ylabel(str(y_col), fontsize=12, fontweight="bold", color=text_color, labelpad=10)
            ax.tick_params(colors=text_color, labelsize=10)
            if len(df) > 8:
                plt.xticks(rotation=35, ha="right")
            if ax.get_legend_handles_labels()[0]:
                legend = ax.legend(facecolor=ax.get_facecolor(), edgecolor=grid_color, labelcolor=text_color)

        plt.tight_layout()
        fig.savefig(dest_img, facecolor=fig.patch.get_facecolor(), bbox_inches="tight", dpi=150)
        plt.close(fig)

        # 6. Format Output Summary
        analysis_lines = [
            f"### 📊 Chart Generated: {title}",
            f"- **Chart Type**: `{chart_type.upper()}`",
            f"- **X-Axis**: `{x_col}` | **Y-Axis**: `{y_col}`",
            f"- **Saved Image**: `{dest_img.resolve()}`",
        ]
        if stats_summary:
            analysis_lines.append(f"- **Statistics**: Total `{stats_summary.get('sum', 'N/A')}`, Mean `{stats_summary.get('mean', 'N/A')}`, Min `{stats_summary.get('min', 'N/A')}`, Max `{stats_summary.get('max', 'N/A')}`")
        if trend_direction != "N/A":
            analysis_lines.append(f"- **Trend Direction**: **{trend_direction}** ({growth_rate:+0.2f}%)")

        return {
            "status": "success",
            "image_path": str(dest_img.resolve()),
            "chart_type": chart_type,
            "title": title,
            "statistics": stats_summary,
            "trend_direction": trend_direction,
            "growth_rate_pct": growth_rate,
            "markdown_summary": "\n".join(analysis_lines),
        }
