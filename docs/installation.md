# Installation

NumPy and SciPy provide the CPU implementation. A C++14 compiler enables the optional FP64 prefix filter.
Without a compiler the same search uses NumPy SVD. Call `prefix_backend()` to see which filter is active.
NumPy array inputs work without PyTorch. If you already have a working PyTorch environment, activate it
and run `uv pip install fast-molecular-rmsd`. The library uses the device of the candidate tensor.

## Native builds on macOS and Windows

The [release workflow](../.github/workflows/release.yml) builds separate wheels for Intel Macs,
Apple silicon and Windows x64 from the same source distribution as the Linux wheels.
Installing a matching wheel requires no local compiler.

To build from a checkout, install uv and a C++14 toolchain for your platform.

- On macOS, run `xcode-select --install` to install the Command Line Tools. Use a Python
  interpreter matching the target architecture (`arm64` or `x86_64`).
- On Windows x64, install Visual Studio Build Tools with **Desktop development with C++**
  and a Windows SDK. Run the commands in an x64 Developer PowerShell.

From the repository root, build the source distribution and wheel with CPython 3.11.
Use an empty output directory so the check installs only the wheel you just built.

```sh
uv build --python 3.11 --out-dir dist/native
uv venv --python 3.11 .venv-wheel
```

On macOS, install and check the wheel in the new environment.

```sh
uv pip install --python .venv-wheel dist/native/*.whl
.venv-wheel/bin/python -c "from fast_molecular_rmsd import prefix_backend; print(prefix_backend())"
```

On Windows, use PowerShell to select the wheel.

```powershell
uv pip install --python .venv-wheel (Get-ChildItem dist/native/*.whl).FullName
.\.venv-wheel\Scripts\python.exe -c "from fast_molecular_rmsd import prefix_backend; print(prefix_backend())"
```

The check should print `native`. If it prints `numpy`, inspect the CMake output for a missing
C++ compiler or Python development headers, then rebuild.

## NVIDIA CUDA

On a machine with a working NVIDIA driver, create a separate environment and let uv select a compatible wheel.

```sh
uv venv --python 3.11 .venv-cuda
source .venv-cuda/bin/activate
uv pip install --torch-backend auto 'fast-molecular-rmsd[torch]'
python -c "import torch; print(torch.ones(1, device='cuda').device)"
```

To select a specific CUDA build, replace `auto` with a supported backend such as `cu128`
for CUDA 12.8. [uv PyTorch guide](https://docs.astral.sh/uv/guides/integration/pytorch/)

## Ascend NPU

Choose the PyTorch and torch-npu versions for your installed CANN release and driver.
For example, on Linux with CANN 9.0.0 and Python 3.11, load CANN from its installation directory
and install the following pair. The CPU PyTorch wheel supplies the base framework and torch-npu
provides NPU execution. [Ascend compatibility table](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.en.md)

```sh
source /usr/local/Ascend/cann-9.0.0/set_env.sh
uv venv --python 3.11 .venv-npu
source .venv-npu/bin/activate
uv pip install --torch-backend cpu 'torch==2.9.0' 'torch-npu==2.9.0.post2' fast-molecular-rmsd
python -c "import torch, torch_npu; print(torch.ones(1, device='npu').device)"
```
