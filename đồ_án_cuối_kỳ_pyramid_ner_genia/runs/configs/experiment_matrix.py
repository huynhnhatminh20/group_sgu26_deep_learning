"""Print and validate the locked 31-run GENIA V1 inventory, without training."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from runs.full_matrix import validate_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.parse_args()
    rows = validate_rows()
    print(json.dumps({"total": len(rows), "completed": 2, "pending": 29,
                      "training_started": False, "runs": rows}, indent=2))


if __name__ == "__main__":
    main()
