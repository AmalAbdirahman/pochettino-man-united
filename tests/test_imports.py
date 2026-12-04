"""The forecast path must not import statsmodels.api: it loads time-series extensions (a compiled Kalman
filter) that the forecast never uses and that some locked-down Windows machines refuse to load."""

import subprocess
import sys


def test_strength_model_does_not_load_statsmodels_tsa() -> None:
    code = "import sys, pochettino_fit.strength_model; print('statsmodels.tsa' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
