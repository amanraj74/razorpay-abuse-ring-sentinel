"""Quick test that the Ring Explorer data source works."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

# Import directly to avoid namespace package issue
import importlib.util

def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ring_explorer = load_module(
    "ring_explorer_test",
    Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "2_ring_explorer.py",
)

rings_df = ring_explorer.get_planted_rings_with_detection.__wrapped__()
if rings_df.empty:
    print("No rings found")
else:
    print(f"Found {len(rings_df)} planted rings:")
    print(rings_df[['ring_id', 'ring_type', 'n_test_txns', 'max_risk', 'detected', 'signals_fired']].to_string())
