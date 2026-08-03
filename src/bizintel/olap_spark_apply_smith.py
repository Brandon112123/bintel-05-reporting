"""Phase 5 Spark executive sales dashboard.

This project creates an executive dashboard showing key sales metrics,
monthly trends, category revenue share, and category performance.

Author: Brandon Smith
Date: 2026-08

Run from the project root:

uv run python -m bizintel.olap_spark_apply_smith
"""

from pathlib import Path

import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

REPORTING_FILE = Path("data/reporting/sales_reporting_case.csv")
OUTPUT_DIR = Path("docs/images")
OUTPUT_FILE = OUTPUT_DIR / "Phase5_Executive_Dashboard.png"


def main() -> None:
    """Create and save the Phase 5 executive dashboard."""

    if not REPORTING_FILE.exists():
        raise FileNotFoundError(
            "Reporting CSV not found. Run 'uv run python -m bizintel.olap_case' first."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder.appName("SmithExecutiveDashboard")
        .master("local[*]")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    try:
        sales_data = (
            spark.read.option("header", True)
            .option("inferSchema", True)
            .csv(str(REPORTING_FILE))
        )

        category_results = (
            sales_data.groupBy("Category")
            .agg(
                F.round(F.sum("SaleAmount"), 2).alias("TotalSales"),
                F.round(F.avg("SaleAmount"), 2).alias("AverageSale"),
                F.count("TransactionID").alias("Transactions"),
            )
            .orderBy(F.desc("TotalSales"))
        )

        monthly_results = (
            sales_data.groupBy("YearMonth")
            .agg(F.round(F.sum("SaleAmount"), 2).alias("TotalSales"))
            .orderBy("YearMonth")
        )

        summary = sales_data.agg(
            F.round(F.sum("SaleAmount"), 2).alias("TotalRevenue"),
            F.count("TransactionID").alias("Transactions"),
            F.round(F.avg("SaleAmount"), 2).alias("AverageSale"),
        ).first()

        category_df = category_results.toPandas()
        monthly_df = monthly_results.toPandas()

        total_revenue = float(summary["TotalRevenue"])
        total_transactions = int(summary["Transactions"])
        average_sale = float(summary["AverageSale"])
        top_category = str(category_df.iloc[0]["Category"])

        print("\nPhase 5 category results:")
        category_results.show()

        figure = plt.figure(figsize=(15, 10))
        grid = figure.add_gridspec(
            3,
            4,
            height_ratios=[1, 3, 3],
        )

        figure.suptitle(
            "Executive Sales Performance Dashboard",
            fontsize=20,
            fontweight="bold",
        )

        metrics = [
            ("Total Revenue", f"${total_revenue:,.0f}"),
            ("Transactions", f"{total_transactions:,}"),
            ("Average Sale", f"${average_sale:,.2f}"),
            ("Top Category", top_category),
        ]

        metric_colors = [
            "#1F4E78",
            "#2E75B6",
            "#548235",
            "#BF8F00",
        ]

        for position, (label, value) in enumerate(metrics):
            axis = figure.add_subplot(grid[0, position])
            axis.set_facecolor(metric_colors[position])
            axis.text(
                0.5,
                0.65,
                value,
                ha="center",
                va="center",
                fontsize=18,
                fontweight="bold",
                color="white",
            )
            axis.text(
                0.5,
                0.25,
                label,
                ha="center",
                va="center",
                fontsize=11,
                color="white",
            )
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)

        trend_axis = figure.add_subplot(grid[1, :2])
        trend_axis.plot(
            monthly_df["YearMonth"],
            monthly_df["TotalSales"],
            marker="o",
            linewidth=2,
            color="#2E75B6",
        )
        trend_axis.set_title("Monthly Sales Trend")
        trend_axis.set_xlabel("Month")
        trend_axis.set_ylabel("Total Sales ($)")
        trend_axis.tick_params(axis="x", rotation=45)
        trend_axis.grid(alpha=0.25)

        share_axis = figure.add_subplot(grid[1, 2:])
        share_axis.pie(
            category_df["TotalSales"],
            labels=category_df["Category"],
            autopct="%1.1f%%",
            startangle=90,
            colors=plt.cm.Set2.colors,
            wedgeprops={"width": 0.45},
        )
        share_axis.set_title("Revenue Share by Category")

        performance_axis = figure.add_subplot(grid[2, :])

        bubble_sizes = category_df["TotalSales"] / 300

        performance_axis.scatter(
            category_df["Transactions"],
            category_df["AverageSale"],
            s=bubble_sizes,
            c=range(len(category_df)),
            cmap="viridis",
            alpha=0.75,
            edgecolors="black",
        )

        for _, row in category_df.iterrows():
            performance_axis.annotate(
                str(row["Category"]),
                (row["Transactions"], row["AverageSale"]),
                xytext=(6, 6),
                textcoords="offset points",
            )

        performance_axis.set_title("Category Performance: Demand, Value, and Revenue")
        performance_axis.set_xlabel("Number of Transactions")
        performance_axis.set_ylabel("Average Sale Amount ($)")
        performance_axis.grid(alpha=0.25)

        figure.tight_layout(rect=[0, 0, 1, 0.96])

        figure.savefig(
            OUTPUT_FILE,
            dpi=300,
            bbox_inches="tight",
        )

        print("\nPHASE 5 SUMMARY")
        print(f"Total revenue: ${total_revenue:,.2f}")
        print(f"Total transactions: {total_transactions:,}")
        print(f"Average sale: ${average_sale:,.2f}")
        print(f"Top category: {top_category}")
        print(f"Dashboard saved to: {OUTPUT_FILE}")
        print("Executed successfully!")

        plt.show()

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
