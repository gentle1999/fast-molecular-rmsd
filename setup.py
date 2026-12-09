from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "fast_molecular_rmsd._rmsd_prefix",
            ["src/fast_molecular_rmsd/_rmsd_prefix.cpp"],
            cxx_std=14,
            optional=True,
        )
    ],
)
