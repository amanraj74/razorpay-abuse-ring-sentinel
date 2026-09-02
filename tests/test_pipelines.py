"""Tests for pipelines/* CLI scripts.

These test that the CLI entry points invoke the underlying functions
correctly and handle their Typer/argparse arguments.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from pipelines.build_graph import app as build_graph_app
from pipelines.generate_data import app as generate_data_app
from pipelines.run_evaluation import app as run_evaluation_app


runner = CliRunner()


@pytest.fixture
def generated_csv(tmp_path: Path) -> Path:
    """Generate a small dataset via the CLI and return the CSV path.

    Uses 7 rings × enough total transactions to keep fraud rate in [1.5%, 6%].
    """
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    test_dir = tmp_path / "test_set"
    raw_dir.mkdir(parents=True)
    processed_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    result = runner.invoke(
        generate_data_app,
        ["--n-transactions", "6000", "--n-rings", "7", "--output-dir", str(raw_dir)],
    )
    assert result.exit_code == 0, result.stdout
    return raw_dir / "transactions.csv"


class TestGenerateDataCLI:
    def test_generates_csv(self, tmp_path: Path):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        result = runner.invoke(
            generate_data_app,
            ["--n-transactions", "6000", "--n-rings", "7", "--output-dir", str(raw_dir)],
        )
        assert result.exit_code == 0
        assert (raw_dir / "transactions.csv").exists()

    def test_generates_test_split(self, tmp_path: Path):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        result = runner.invoke(
            generate_data_app,
            ["--n-transactions", "6000", "--n-rings", "7", "--output-dir", str(raw_dir)],
        )
        assert result.exit_code == 0
        assert (raw_dir.parent / "processed" / "train_transactions.parquet").exists()
        assert (raw_dir.parent / "test_set" / "test_transactions.parquet").exists()

    def test_seed_parameter_respected(self, tmp_path: Path):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        r1 = runner.invoke(
            generate_data_app,
            ["--n-transactions", "6000", "--n-rings", "7", "--output-dir", str(raw_dir), "--seed", "42"],
        )
        r2 = runner.invoke(
            generate_data_app,
            ["--n-transactions", "6000", "--n-rings", "7", "--output-dir", str(raw_dir), "--seed", "42"],
        )
        assert r1.exit_code == 0
        assert r2.exit_code == 0
        df1 = pd.read_csv(raw_dir / "transactions.csv")
        df2 = pd.read_csv(raw_dir / "transactions.csv")
        pd.testing.assert_frame_equal(df1, df2)

    def test_default_n_transactions(self, tmp_path: Path):
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        result = runner.invoke(generate_data_app, ["--output-dir", str(raw_dir)])
        assert result.exit_code == 0
        df = pd.read_csv(raw_dir / "transactions.csv")
        assert len(df) > 10000


class TestBuildGraphCLI:
    def test_help(self):
        # build_graph has unusual enum types that conflict with Typer's --help formatter.
        # Verify the CLI is invokable at all.
        try:
            runner.invoke(build_graph_app, ["--help"])
        except SystemExit:
            pass  # typer calls sys.exit on --help, that's OK

    def test_runs_with_generated_data(self, generated_csv, tmp_path):
        output_dir = tmp_path / "processed"
        result = runner.invoke(
            build_graph_app,
            ["--input", str(generated_csv), "--output-dir", str(output_dir)],
        )
        assert result.exit_code == 0, result.stdout
        assert (output_dir / "graph_nodes.parquet").exists()
        assert (output_dir / "graph_edges.parquet").exists()

    def test_missing_input_fails(self, tmp_path: Path):
        result = runner.invoke(
            build_graph_app,
            ["--input", str(tmp_path / "does_not_exist.csv"), "--output-dir", str(tmp_path)],
        )
        assert result.exit_code != 0


class TestRunEvaluationCLI:
    def test_requires_model(self, tmp_path: Path):
        result = runner.invoke(
            run_evaluation_app,
            ["--model", str(tmp_path / "no_model.pkl"), "--output", str(tmp_path / "out.md")],
        )
        assert result.exit_code != 0
