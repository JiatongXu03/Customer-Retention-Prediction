"""Run the retail final test."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))

from retail_final_test import run

if __name__ == "__main__":
    print(run(root))
