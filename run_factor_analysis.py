"""Run the factor analysis and write tables and figures to outputs/factor_analysis/."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))

import factor_figures
import project_figures
from factor_analysis import run

if __name__ == '__main__':
    out = ROOT / 'outputs/factor_analysis'
    run(ROOT, out)
    factor_figures.make_all(ROOT, out)
    project_figures.make_all(ROOT, out)
