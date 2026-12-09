"""Version-aware normalization for the UniTS-compatible molecular RMSD."""

from __future__ import annotations

import math
import warnings
from functools import lru_cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as distribution_version
from typing import Any

import numpy as np
from packaging.version import InvalidVersion, Version

PYMATGEN_MOLECULAR_RMSD_FIX_VERSION = Version("2026.5.18")
"""First pymatgen-core release with the molecular RMSD formula."""

MOLECULAR_RMSD_FACTOR = math.sqrt(3.0)

_WARNED_LEGACY_VERSIONS: set[str] = set()


def normalize_pymatgen_rmsd(value: float, *, version: str | Version | None = None) -> float:
    """Return a pymatgen matcher value in molecular-RMSD units.

    Before ``pymatgen-core==2026.5.18``, ``molecule_matcher`` averaged the
    squared x/y/z coordinate residuals together.  Its value is therefore a
    molecular RMSD divided by ``sqrt(3)``.  Newer releases already return the
    molecular RMSD and must not be scaled again.
    """
    resolved_version = resolve_pymatgen_version(version)
    if uses_legacy_pymatgen_rmsd(resolved_version):
        _warn_legacy_formula(resolved_version)
        return float(value) * MOLECULAR_RMSD_FACTOR
    return float(value)


def pymatgen_matcher_rmsd(residual: np.ndarray, *, version: str | Version | None = None) -> float:
    """Evaluate a residual with the formula used by the installed pymatgen.

    This is used by the local UniTS genetic matcher for its thresholded
    partial matches.  It intentionally returns the version-specific raw
    matcher value; the final result is normalized by
    :func:`normalize_pymatgen_rmsd`.
    """
    squared = np.square(residual)
    if uses_legacy_pymatgen_rmsd(version):
        return float(np.sqrt(np.mean(squared)))
    return float(np.sqrt(np.mean(np.sum(squared, axis=-1))))


def uses_legacy_pymatgen_rmsd(version: str | Version | None = None) -> bool:
    """Whether a pymatgen version has the pre-2026.5.18 RMSD bug."""
    return resolve_pymatgen_version(version) < PYMATGEN_MOLECULAR_RMSD_FIX_VERSION


def warn_if_legacy_pymatgen_rmsd(version: str | Version | None = None) -> None:
    """Emit the compatibility warning when an old pymatgen is installed."""
    resolved_version = resolve_pymatgen_version(version)
    if uses_legacy_pymatgen_rmsd(resolved_version):
        _warn_legacy_formula(resolved_version)


def pymatgen_rmsd_metadata(*, version: str | Version | None = None) -> dict[str, Any]:
    """Describe the version branch used for a molecular RMSD result."""
    resolved_version = resolve_pymatgen_version(version)
    legacy_correction = uses_legacy_pymatgen_rmsd(resolved_version)
    return {
        "pymatgen_version": str(resolved_version),
        "molecular_rmsd_fix_version": str(PYMATGEN_MOLECULAR_RMSD_FIX_VERSION),
        "legacy_sqrt3_correction": legacy_correction,
        "normalization": "molecular_rmsd",
    }


def resolve_pymatgen_version(version: str | Version | None = None) -> Version:
    """Resolve an explicit or installed pymatgen version."""
    if version is not None:
        return _parse_version(version)
    return _installed_pymatgen_version()


@lru_cache(maxsize=1)
def _installed_pymatgen_version() -> Version:
    for package_name in ("pymatgen-core", "pymatgen"):
        try:
            return _parse_version(distribution_version(package_name))
        except PackageNotFoundError:
            continue

    try:
        import pymatgen
    except ImportError as error:
        raise RuntimeError("Cannot determine the pymatgen version; install pymatgen or pymatgen-core") from error

    package_version = getattr(pymatgen, "__version__", None)
    if package_version is None:
        raise RuntimeError("Cannot determine the pymatgen version from package metadata or pymatgen.__version__")
    return _parse_version(package_version)


def _parse_version(value: str | Version) -> Version:
    if isinstance(value, Version):
        return value
    try:
        return Version(str(value))
    except InvalidVersion as error:
        raise RuntimeError(f"Unsupported pymatgen version {value!r}; cannot select the RMSD formula") from error


def _warn_legacy_formula(version: Version) -> None:
    version_text = str(version)
    if version_text in _WARNED_LEGACY_VERSIONS:
        return
    _WARNED_LEGACY_VERSIONS.add(version_text)
    warnings.warn(
        f"pymatgen {version_text} (<{PYMATGEN_MOLECULAR_RMSD_FIX_VERSION}) uses the historical coordinate-wise "
        "molecule_matcher RMSD formula "
        f"(pymatgen-core issue #44); multiplying the matcher value by sqrt(3) to report molecular RMSD. "
        f"Upgrade to pymatgen-core>={PYMATGEN_MOLECULAR_RMSD_FIX_VERSION} to remove this correction.",
        RuntimeWarning,
        stacklevel=3,
    )
