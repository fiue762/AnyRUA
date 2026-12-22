# Contributing to AnyRUA

For a setup problem, include the OS, simulator revision, cockpit and worker Python versions and the command you ran. For a control issue, add the task, seed, input, expected movement and observed result. Remove credentials, private images and local paths. Use [private reporting](SECURITY.md) for security issues.

## Run the checks

From a checkout with Python 3.12 or 3.13, use a dedicated virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

The default tests use local fixtures. Install Node.js for the browser input and motion tests. The optional LIBERO test needs a working native worker configured through `ANYRUA_LIBERO_PYTHON`. No provider credentials are required for these tests.

## Changes to control or evaluation

- Keep model decisions limited to the task, sensor observations, robot feedback and command history. Verify native task success separately from execution receipts.
- Preserve independent height, horizontal and gripper controls. Test hold, cancellation, invalid input and missing feedback where relevant.
- Keep simulator imports inside adapters and native dependencies outside the cockpit environment. Follow the [adapter guide](docs/ADDING_BENCHMARKS.md) when adding a benchmark.
- Keep [repository presets](configs) and [packaged presets](src/freefall/sim/configs) in sync. Include a regression test and update both README files when the user workflow changes.

Describe the checks you ran in the pull request, including any skipped native tests.
