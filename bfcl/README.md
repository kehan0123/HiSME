# BFCL-v4 setup

Run in the [client environment](../README.md#install) from the repository root.

```bash
python -m pip download --only-binary=:all: --no-deps -d data/vendor bfcl-eval==2026.3.23
python -m zipfile -e data/vendor/bfcl_eval-2026.3.23-py3-none-any.whl data/bfcl
export BFCL_OFFICIAL_UNPACK="$PWD/data/bfcl"
python -m bfcl --mode validate-manifest
python -m bfcl --mode validate-config
```

[Run BFCL-v4](../README.md#bfcl-v4)
