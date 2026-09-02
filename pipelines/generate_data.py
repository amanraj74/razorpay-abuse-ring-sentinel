"""Generate synthetic transactions with planted fraud rings.

Usage:
    python -m pipelines.generate_data --n-transactions 15000 --n-rings 7
"""

from __future__ import annotations

from pathlib import Path

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

from src.data.generator import (
    generate_transactions,
    split_train_test,
    write_transactions,
)
from src.data.loader import save_parquet
from src.data.schema import RingTier, RingType

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    n_transactions: int = typer.Option(15000, "--n-transactions", help="Total transaction count"),
    n_rings: int = typer.Option(7, "--n-rings", help="Number of planted fraud rings"),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducibility"),
    output_dir: Path = typer.Option(Path("data/raw"), "--output-dir", help="Raw output directory"),
) -> None:
    logger.info(
        "Generating {} transactions with {} planted rings (seed={})",
        n_transactions, n_rings, seed,
    )

    df = generate_transactions(n_transactions=n_transactions, n_rings=n_rings, seed=seed)
    fraud_rate = df["is_fraud"].mean()
    ring_counts = (
        df[df["ring_type"].notna()]
        .groupby("ring_type")
        .size()
        .reset_index(name="transaction_count")
    )
    ring_counts["tier"] = ring_counts["ring_type"].apply(
        lambda x: RingTier.OBVIOUS.value
        if RingType(x).name in {"VELOCITY_RING", "MULE_CHAIN", "DISTRIBUTED_PROBE", "COD_FRAUD_RING"}
        else RingTier.ADVERSARIAL.value
    )

    raw_path = write_transactions(df, output_dir)
    logger.success("Wrote {} rows to {}", len(df), raw_path)

    train, test = split_train_test(df, test_days=18)
    test_dir = output_dir.parent / "test_set"
    save_parquet(test, test_dir / "test_transactions.parquet")
    save_parquet(train, output_dir.parent / "processed" / "train_transactions.parquet")
    logger.success("Train: {} rows ({:.2%} fraud)", len(train), train["is_fraud"].mean())
    logger.success("Test:  {} rows ({:.2%} fraud)", len(test), test["is_fraud"].mean())

    table = Table(title="Planted Fraud Rings", show_lines=False)
    table.add_column("Ring Type", style="cyan")
    table.add_column("Tier", style="magenta")
    table.add_column("Transactions", justify="right", style="green")
    for _, row in ring_counts.iterrows():
        table.add_row(row["ring_type"], row["tier"], str(row["transaction_count"]))
    console.print(table)


if __name__ == "__main__":
    app()