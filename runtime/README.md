# MineDojo server

Use Python 3.9 and Java 8 in a separate terminal at the repository root. Run the server and client in isolated environments because both execute generated Python.

## Install

```bash
python3.9 -m venv .venv-simulator
source .venv-simulator/bin/activate
python -m pip install 'pip<24.1' setuptools==65.5.0 'wheel<0.40'
python -m pip install --no-build-isolation gym==0.21.0 numpy==1.26.4
python -m pip install minedojo==0.1 numpy==1.26.4 opencv-python==4.9.0.80 imageio imageio-ffmpeg
site_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
patch -p1 -d "$site_dir" < runtime/minedojo-0.1.patch
python runtime/check_runtime.py
```

## Start the server

```bash
source .venv-simulator/bin/activate
bash minedojo_code/server/serve_env.sh
```

[Run the MineDojo client](../README.md#minedojo)
