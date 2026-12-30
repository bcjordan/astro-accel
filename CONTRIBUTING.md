# Contributing

Please open an issue with a small synthetic example, expected result, actual result, Python and package versions, and device information when relevant. Remove private data, credentials and machine-specific paths. For conduct or security concerns use a private channel as described in the [code of conduct](CODE_OF_CONDUCT.md).

Use Python 3.11 or newer and a fresh environment. Build and test the installed wheel from the project root.

```sh
python -m pip install build ruff mypy pytest astropy zfpy
python -m build
python -m pip install --force-reinstall dist/*.whl
ruff check src tests benchmarks
mypy src/astro_accel/{_common,_core_imaging,_core_spectral,events,period}.py --follow-imports=silent --ignore-missing-imports --check-untyped-defs
python -m pytest -q
```

For device tests install the matching CuPy extra, CUDA 12 compiler and OptiX headers on an SM 8.9 host. Set `EXPECTED_BACKEND=cuda`. CPU-only runs skip CUDA tests. Include regression tests for both paths when changing a statistic. State the normalization, units, missing-data handling, tie rule and tolerances. Compare every output field with a small independent reference. Keep input generation and thresholds fixed for performance comparisons. Explain any changes and report slower cases as well as improvements. See the [benchmark protocol](BENCHMARKS.md).

Submit a focused change with a short explanation of its scientific consequences, test results and any remaining limitations. Contributions use the project’s [MIT license](LICENSE).
