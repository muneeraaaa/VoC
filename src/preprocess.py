# File: src/clean.py

import re
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from pathlib import Path


def clean_text(text: str) -> str:
    """
    Cleans a raw review string.
    """
    if not isinstance(text, str):
        return ""

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Remove HTML entities like &amp;
    text = re.sub(r"&[a-z]+;", " ", text)

    # Remove special characters, keep letters, numbers, spaces, and basic punctuation
    text = re.sub(r"[^\w\s\.\!\?\,]", " ", text)

    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text).strip()

    # Lowercase everything
    return text.lower()


def main():
    """
    Load raw reviews, clean them, and create EDA visualizations.
    """

    # Find the most recent raw review file
    raw_files = list(Path("data/raw").glob("reviews_*.csv"))

    if not raw_files:
        print("ERROR: No raw review files found in data/raw/")
        print("Please run collect.py first.")
        return

    latest_file = sorted(raw_files)[-1]
    print(f"Loading: {latest_file}")

    # Load raw data
    df = pd.read_csv(latest_file)

    # Convert important columns to correct types
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Drop rows with missing important values
    df = df.dropna(subset=["text", "rating", "date"]).copy()

    print("\nDataset Overview:")
    print(f"  Total reviews    : {len(df):,}")
    print(f"  Date range       : {df['date'].min()} → {df['date'].max()}")
    print(f"  Missing text     : {df['text'].isna().sum()}")

    print("\nRating breakdown:")
    print(df["rating"].value_counts().sort_index())

    # Clean review text
    print("\nCleaning text...")
    df["text_clean"] = df["text"].apply(clean_text)

    # Remove very short reviews after cleaning
    df = df[df["text_clean"].str.len() > 10].copy()

    print(f"  ✓ {len(df):,} reviews after cleaning")

    # Create day column for daily trend analysis
    df["day"] = df["date"].dt.floor("D")

    # Create processed folder
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    # ==========================================================
    # Figure 1: Rating Distribution
    # ==========================================================

    rating_counts = df["rating"].value_counts().sort_index()

    fig1, ax1 = plt.subplots(figsize=(9, 5))

    rating_counts.plot(
        kind="bar",
        ax=ax1,
        color="steelblue",
        edgecolor="none"
    )

    ax1.set_title("Rating Distribution", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Star Rating")
    ax1.set_ylabel("Number of Reviews")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    # Add count labels above bars
    for index, value in enumerate(rating_counts):
        ax1.text(
            index,
            value,
            f"{value:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.tight_layout()
    fig1.savefig(
        "data/processed/rating_distribution.png",
        dpi=150,
        bbox_inches="tight"
    )

    # ==========================================================
    # Figure 2: Reviews Per Day
    # ==========================================================

    daily_counts = df.groupby("day").size().sort_index()

    fig2, ax2 = plt.subplots(figsize=(14, 5))

    daily_counts.plot(
        ax=ax2,
        color="steelblue",
        marker="o",
        linewidth=2,
        markersize=4
    )

    ax2.set_title("Reviews Per Day", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Day")
    ax2.set_ylabel("Number of Reviews")
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    # Clean weekly date labels
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")

    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig2.savefig(
        "data/processed/reviews_per_day.png",
        dpi=150,
        bbox_inches="tight"
    )

    # ==========================================================
    # Figure 3: Combined EDA Overview
    # ==========================================================

    fig3, axes = plt.subplots(1, 2, figsize=(17, 5))

    # Left chart: rating distribution
    rating_counts.plot(
        kind="bar",
        ax=axes[0],
        color="steelblue",
        edgecolor="none"
    )

    axes[0].set_title("Rating Distribution", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Star Rating")
    axes[0].set_ylabel("Number of Reviews")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    # Right chart: reviews per day
    daily_counts.plot(
        ax=axes[1],
        color="steelblue",
        marker="o",
        linewidth=2,
        markersize=4
    )

    axes[1].set_title("Reviews Per Day", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Number of Reviews")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    # Clean weekly date labels for combined chart
    axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha="right")

    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig3.savefig(
        "data/processed/eda_overview.png",
        dpi=150,
        bbox_inches="tight"
    )

    print("\n✓ Visualizations saved:")
    print("  data/processed/rating_distribution.png")
    print("  data/processed/reviews_per_day.png")
    print("  data/processed/eda_overview.png")

    # Show all figures
    plt.show()

    # ==========================================================
    # Daily Average Rating
    # ==========================================================

    daily_avg = df.groupby("day")["rating"].mean()

    print("\nDaily Average Rating:")
    print(daily_avg.to_string())

    # Save cleaned data
    output_file = "data/processed/reviews_clean.csv"
    df.to_csv(output_file, index=False)

    print(f"\n✓ Cleaned reviews saved: {output_file}")


if __name__ == "__main__":
    main()