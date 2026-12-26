"""Configuration of the ORCS test suite.

Run with::

    pytest tests                      # check against the reference values
    pytest tests --update-reference   # rewrite the reference values
    pytest tests --runslow            # also run the slow tests

The tests are run on a small synthetic spectral cube (see
simcube.py) which is built once per session in a temporary folder.
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from refcheck import (  # noqa: E402,F401
    add_option, ref, _reference_store, check_fit)
import simcube  # noqa: E402

# no attempt to download the Earth rotation data (used for the
# heliocentric correction): the tests must run without network.
try:
    from astropy.utils import iers
    iers.conf.auto_download = False
except Exception:
    pass


def pytest_addoption(parser):
    add_option(parser)
    parser.addoption('--runslow', action='store_true', default=False,
                     help='also run the slow tests')


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: slow test (run with --runslow)')


def pytest_collection_modifyitems(config, items):
    if config.getoption('--runslow'):
        return
    skip_slow = pytest.mark.skip(reason='slow test: use --runslow to run it')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture(scope='session')
def workdir(tmp_path_factory):
    """Folder containing the synthetic cubes. All the tests are run
    from this folder since ORCS writes its outputs relatively to the
    working directory."""
    path = tmp_path_factory.mktemp('orcs')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        simcube.make_spectral_cube(str(path / 'simu.hdf5'), calibrated=True)
        simcube.make_spectral_cube(str(path / 'simu_uncal.hdf5'),
                                   calibrated=False)
    return path


@pytest.fixture(autouse=True)
def _quiet_and_seeded(workdir, monkeypatch):
    """Run the test from the working directory, seed the legacy numpy
    generator (its stream is stable across numpy versions) and
    silence the numerous runtime warnings."""
    monkeypatch.chdir(workdir)
    np.random.seed(12345)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


@pytest.fixture
def cube(workdir):
    """The synthetic cube, calibrated in wavenumber like the cubes
    produced by ORBS."""
    import orcs.process
    return orcs.process.SpectralCube(str(workdir / 'simu.hdf5'))


@pytest.fixture
def cube_uncal(workdir):
    """The synthetic cube, not calibrated in wavenumber (each pixel
    has its own axis)."""
    import orcs.process
    return orcs.process.SpectralCube(str(workdir / 'simu_uncal.hdf5'))


@pytest.fixture(scope='session')
def truth():
    """Maps used to build the synthetic cube."""
    return simcube.get_truth()


@pytest.fixture
def lines():
    return list(simcube.LINES)


# fitted maps and their uncertainty
MAPS_PARAMS = ('velocity', 'flux', 'amplitude', 'fwhm', 'sigma', 'height')


@pytest.fixture
def check_maps(ref):
    """Compare the maps of a fit (orcs.core.LineMaps) to the reference.

    As for a single fit (see check_fit), a fitted parameter is
    considered as unchanged if it is reproduced within a small
    fraction (sigma_tol) of its own uncertainty or within a relative
    tolerance rtol. The set of fitted pixels must be exactly the same.
    """
    def _check_maps(maps, prefix='', params=MAPS_PARAMS, rtol=1e-4,
                    sigma_tol=0.02, err_rtol=2e-2):
        for key in params:
            try:
                value = np.array(maps.get_map(key), dtype=float)
            except KeyError:
                continue
            atol = None
            try:
                err = np.array(maps.get_map(key + '-err'), dtype=float)
            except KeyError:
                err = None
            if err is not None:
                ref.check(prefix + key + '-err', err, rtol=err_rtol)
                ref_err = ref.get(prefix + key + '-err')
                if ref_err is not None:
                    atol = (sigma_tol * np.nan_to_num(np.abs(ref_err))
                            + rtol * 1e-3 * np.nanmax(np.abs(value)))
            ref.check(prefix + key, value, rtol=rtol, atol=atol)
    return _check_maps
