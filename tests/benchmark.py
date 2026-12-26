"""Benchmark of the fits of ORCS on a synthetic spectral cube.

Usage::

    python tests/benchmark.py --output bench.json
    python tests/benchmark.py --compare tests/reference/benchmark_master.json bench.json

The reference timings obtained with the code as it was before the
modernization are in tests/reference/benchmark_master.json (they
depend on the machine: run the benchmark on your own machine with
the original code to get a meaningful comparison).
"""
import logging
import os
import sys
import tempfile
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import benchtools  # noqa: E402

LINES = ['[NII]6548', 'Halpha', '[NII]6584', '[SII]6717', '[SII]6731']
SINC = dict(fmodel='sinc', pos_def='1', pos_cov=40.)
SINCGAUSS = dict(fmodel='sincgauss', pos_def='1', pos_cov=40.,
                 sigma_def='1', sigma_cov=10.)
NX, NY, STEP_NB = 48, 48, 600


def run_all(bench):
    import orb.fft
    import orcs.core
    import orcs.process
    import simcube

    workdir = tempfile.mkdtemp(prefix='orcs_bench_')
    os.chdir(workdir)
    path = os.path.join(workdir, 'bench.hdf5')
    bench.run('build_cube_{}x{}x{}'.format(NX, NY, STEP_NB),
              lambda: simcube.make_spectral_cube(
                  path, nx=NX, ny=NY, step_nb=STEP_NB),
              repeat=1, items=NX * NY, unit='pixel')
    if not os.path.exists(path):
        simcube.make_spectral_cube(path, nx=NX, ny=NY, step_nb=STEP_NB)
    cube = orcs.process.SpectralCube(path)
    cx, cy = NX // 2, NY // 2

    # ---- data extraction
    bench.run('get_spectrum_r0', lambda: cube.get_spectrum(cx, cy, 0))
    bench.run('get_spectrum_r10', lambda: cube.get_spectrum(cx, cy, 10))

    # ---- fit of one spectrum (whole machinery: preparation + fit)
    spectrum = cube.get_spectrum(cx, cy, 2)
    bench.run('spectrum_fit_sinc', lambda: spectrum.fit(LINES, **SINC),
              repeat=7, unit='fit')
    bench.run('spectrum_fit_sincgauss',
              lambda: spectrum.fit(LINES, **SINCGAUSS), repeat=7, unit='fit')
    bench.run('spectrum_fit_sinc_filter',
              lambda: spectrum.fit(LINES, nofilter=False, **SINC),
              repeat=7, unit='fit')
    bench.run('spectrum_fit_sincgauss_2_components',
              lambda: spectrum.fit(
                  LINES + LINES, fmodel='sincgauss',
                  pos_def=['1'] * 5 + ['2'] * 5, pos_cov=[40., 150.],
                  sigma_def=['1'] * 5 + ['2'] * 5, sigma_cov=[10., 30.]),
              repeat=5, unit='fit')

    # ---- core of the pixel by pixel fit, without the parallel server
    for name, kwargs in (('sinc', SINC), ('sincgauss', SINCGAUSS)):
        inputparams, fkwargs = spectrum.prepare_fit(LINES, **dict(kwargs))
        bench.run('prepare_fit_' + name,
                  lambda: spectrum.prepare_fit(LINES, **dict(kwargs)),
                  repeat=7, unit='call')
        spectra = [cube.get_spectrum(cx - 4 + i % 8, cy - 2 + i // 8)
                   for i in range(32)]

        def fit_all():
            return [isp.prepared_fit(inputparams, **dict(fkwargs))
                    for isp in spectra]
        bench.run('prepared_fit_' + name + '_serial', fit_all, repeat=3,
                  items=len(spectra), unit='fit')

    # ---- maps (parallel fit of all the pixels of a region)
    def fit_region(*args, **kwargs):
        # with the original code the maps of a fit were kept in a
        # shared default argument of process_by_pixel(): it is
        # emptied so that the same benchmark can run on all versions.
        for value in orcs.core.SpectralCube.process_by_pixel.__defaults__:
            if isinstance(value, dict):
                value.clear()
        return cube.fit_lines_in_region(*args, **kwargs)

    region = 'circle({},{},12)'.format(cx, cy)
    npix = np.size(cube.get_region(region)[0])
    bench.run('fit_lines_in_region_sinc',
              lambda: fit_region(region, LINES, **SINC),
              repeat=2, items=npix, unit='pixel')
    bench.run('fit_lines_in_region_sincgauss',
              lambda: fit_region(region, LINES, **SINCGAUSS),
              repeat=2, items=npix, unit='pixel')
    bench.run('fit_lines_in_region_sinc_binning_3',
              lambda: fit_region(
                  'box({},{},42,42,0)'.format(cx, cy), LINES, binning=3,
                  **SINC),
              repeat=2, items=14 * 14, unit='pixel')
    bench.run('estimate_parameters_in_region',
              lambda: cube.estimate_parameters_in_region(
                  region, LINES, [-300, 300], precision=5),
              repeat=2, items=npix // 9, unit='pixel')
    bench.run('fit_lines_in_integrated_region',
              lambda: cube.fit_lines_in_integrated_region(
                  region, LINES, **SINCGAUSS),
              repeat=3, unit='fit')


if __name__ == '__main__':
    warnings.simplefilter('ignore')
    logging.getLogger().setLevel(logging.ERROR)
    benchtools.main(run_all, __doc__)
