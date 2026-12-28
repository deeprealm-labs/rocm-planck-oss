import pathlib
import sys

# Make tests/reference.py importable as `reference` from any test module.
sys.path.insert(0, str(pathlib.Path(__file__).parent))
