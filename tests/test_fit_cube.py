"""Tests of the fits of ORCS (orcs.fit.SpectralCube) on the synthetic
cube: single spectra, integrated regions and pixel by pixel maps.

The reference values fix the *current* behaviour of the code. They
are not a proof of correctness: in particular the uncertainties
returned by the fit are known to be underestimated (see the data
quality report).
"""
import os

import numpy as np
import pytest

import orb.fit
import orb.fft
import orcs.core
import orcs.process

import simcube

SINC = dict(fmodel='sinc', pos_def='1', pos_cov=40.)
SINCGAUSS = dict(fmodel='sincgauss', pos_def='1', pos_cov=40.,
                 sigma_def='1', sigma_cov=10.)


@pytest.fixture(autouse=True)
def _clear_shared_default_arguments():
    """In the original code process_by_pixel() was declared with
    out=dict(): the maps of a fit were kept and reused by the next
    one. The shared dict is emptied here so that the reference values
    of each test can be computed independently with the original
    code. test_successive_fits_are_independent checks the correction."""
    defaults = orcs.core.SpectralCube.process_by_pixel.__defaults__
    for value in defaults:
        if isinstance(value, dict):
            value.clear()
        elif isinstance(value, list):
            del value[:]
    yield


# ---------------------------------------------------------------- spectra

def test_spectrum_fit_sinc(cube, lines, truth, check_fit):
    spectrum = cube.get_spectrum(12, 10, 3)
    fit = spectrum.fit(lines, **SINC)
    check_fit(fit)
    # same velocity for all the lines, compatible with the injected one
    np.testing.assert_allclose(
        fit['velocity'], fit['velocity'][0], rtol=1e-10)
    assert abs(fit['velocity'][0] - truth['vel'][12, 10]) < 2.


def test_spectrum_fit_sincgauss(cube, lines, truth, check_fit):
    spectrum = cube.get_spectrum(12, 10, 3)
    fit = spectrum.fit(lines, **SINCGAUSS)
    check_fit(fit)
    assert abs(fit['velocity'][0] - truth['vel'][12, 10]) < 2.
    # broadening = injected broadening + velocity gradient in the aperture
    assert 10. < fit['broadening'][0] < 25.


def test_spectrum_fit_single_pixel(cube, lines, truth, check_fit):
    for ix, iy in ((12, 10), (4, 10), (20, 15)):
        fit = cube.get_spectrum(ix, iy).fit(lines, **SINCGAUSS)
        check_fit(fit, prefix='{}_{}.'.format(ix, iy))
        assert abs(fit['velocity'][0] - truth['vel'][ix, iy]) < (
            5 * fit['velocity_err'][0] + 1.)


def test_spectrum_fit_uncalibrated(cube_uncal, lines, truth, check_fit):
    fit = cube_uncal.get_spectrum(4, 10).fit(lines, **SINCGAUSS)
    check_fit(fit)
    assert abs(fit['velocity'][0] - truth['vel'][4, 10]) < (
        5 * fit['velocity_err'][0] + 1.)


def test_fit_lines_in_spectrum(cube, lines, check_fit, ref):
    axis, spectrum, fit = cube.fit_lines_in_spectrum(12, 10, 3, lines, **SINC)
    ref.check('axis', axis)
    ref.check('spectrum', spectrum, rtol=1e-6)
    check_fit(fit)
    # same as the fit of the extracted spectrum
    fit2 = cube.get_spectrum(12, 10, 3).fit(lines, **SINC)
    np.testing.assert_allclose(fit['velocity'], fit2['velocity'], rtol=1e-9)
    np.testing.assert_allclose(fit['flux'], fit2['flux'], rtol=1e-9)


def test_fit_lines_in_spectrum_options(cube, lines, check_fit):
    # mean flux
    _, _, fit = cube.fit_lines_in_spectrum(
        12, 10, 3, lines, mean_flux=True, **SINC)
    check_fit(fit, prefix='mean_flux.')
    # filter model
    _, _, fit = cube.fit_lines_in_spectrum(
        12, 10, 3, lines, nofilter=False, **SINC)
    check_fit(fit, prefix='filter.')
    # sky subtraction
    sky = cube.get_spectrum(2, 2, 1, mean_flux=True).data.real * 29
    _, _, fit = cube.fit_lines_in_spectrum(
        12, 10, 3, lines, subtract_spectrum=sky, **SINC)
    check_fit(fit, prefix='subtract.')
    # free amplitude ratio fixed between the two [NII] lines
    ratio = cube.get_amp_ratio_from_flux_ratio('[NII]6583', '[NII]6548', 3.)
    _, _, fit = cube.fit_lines_in_spectrum(
        12, 10, 3, lines, amp_def=('1', '2', '1', '3', '4'),
        amp_guess=(1, 1, ratio, 1, 1), **SINC)
    check_fit(fit, prefix='amp_ratio.')
    np.testing.assert_allclose(fit['flux'][2] / fit['flux'][0], 3., rtol=1e-3)


def test_fit_lines_in_spectrum_bin(cube, lines, check_fit, ref):
    axis, spectrum, fit = cube.fit_lines_in_spectrum_bin(
        12, 10, 3, lines, **SINCGAUSS)
    ref.check('spectrum', spectrum, rtol=1e-6)
    check_fit(fit)


def test_fit_lines_in_integrated_region(cube, lines, check_fit, ref):
    axis, spectrum, fit = cube.fit_lines_in_integrated_region(
        'circle(12,10,4)', lines, **SINCGAUSS)
    ref.check('spectrum', spectrum, rtol=1e-6)
    check_fit(fit)


def test_fit_integrated_spectra(cube, lines, workdir, ref):
    path = str(workdir / 'integrated.reg')
    with open(path, 'w') as f:
        f.write('# Region file format: DS9 version 4.1\nimage\n'
                'circle(8,8,3)\ncircle(16,12,3)\n')
    results = cube.fit_integrated_spectra(
        path, lines, plot=False, verbose=False, **SINC)
    assert len(results) == 2 * len(lines)
    for key, rtol in (('v', 1e-4), ('flux', 1e-4), ('fwhm', 1e-5),
                      ('v_err', 2e-2), ('flux_err', 2e-2)):
        values = np.array([ires[key] for ires in results], dtype=float)
        errs = np.array([ires.get(key + '_err', 0.) for ires in results],
                        dtype=float)
        ref.check(key, values, rtol=rtol,
                  atol=0.02 * errs + 1e-7 * np.max(np.abs(values)))
    assert [ires['reg_index'] for ires in results] == [0] * 5 + [1] * 5
    assert os.path.exists('SIMU_SN3/INTEGRATED')


# ------------------------------------------------------------------- maps

def _region_mask(cube, region):
    mask = np.zeros((cube.dimx, cube.dimy), dtype=bool)
    mask[cube.get_region(region)] = True
    return mask


def test_fit_lines_in_region(cube, lines, truth, check_maps):
    region = 'circle(12,10,3)'
    maps = cube.fit_lines_in_region(region, lines, **SINC)
    assert isinstance(maps, orcs.core.LineMaps)
    check_maps(maps)
    vel = np.array(maps.get_map('velocity'))
    assert vel.shape == (cube.dimx, cube.dimy, len(lines))
    # only the pixels of the region are fitted
    mask = _region_mask(cube, region)
    assert np.all(~np.isnan(vel[mask]))
    assert np.all(np.isnan(vel[~mask]))
    # the injected velocity is recovered within the uncertainties
    err = np.array(maps.get_map('velocity-err'))
    pull = (vel[..., 0] - truth['vel'])[mask] / err[..., 0][mask]
    assert np.abs(np.mean(pull)) < 1.
    assert np.std(pull) < 3.
    # maps are written as FITS files
    assert os.path.exists(
        'SIMU_SN3/MAPS/SIMU_SN3.LineMaps.map.all.1x1.velocity.fits')
    assert os.path.exists(
        'SIMU_SN3/MAPS/SIMU_SN3.LineMaps.map.6563.1x1.flux.fits')


def test_fit_lines_in_region_sincgauss_binned(cube, lines, truth, check_maps):
    maps = cube.fit_lines_in_region(
        'circle(12,10,6)', lines, binning=2, **SINCGAUSS)
    check_maps(maps)
    vel = np.array(maps.get_map('velocity'))
    assert vel.shape == (cube.dimx // 2, cube.dimy // 2, len(lines))
    assert np.sum(~np.isnan(vel[..., 0])) > 20
    sigma = np.array(maps.get_map('sigma'))
    assert 8. < np.nanmedian(sigma) < 25.


def test_fit_lines_in_region_mask_and_mapped_params(cube, lines, truth,
                                                    check_maps):
    """The region can be a boolean mask and the parameters of the fit
    can be given as maps (suffix _map)."""
    mask = np.zeros((cube.dimx, cube.dimy), dtype=bool)
    mask[9:15, 8:12] = True
    maps = cube.fit_lines_in_region(
        mask, lines, fmodel='sinc', pos_def='1',
        pos_cov_map=truth['vel'] + 3.)
    check_maps(maps)
    vel = np.array(maps.get_map('velocity'))[..., 0]
    assert np.all(~np.isnan(vel[mask]))
    assert np.all(np.isnan(vel[~mask]))
    assert np.nanmax(np.abs(vel - truth['vel'])) < 8.


def test_fit_lines_in_region_subtract_spectrum(cube, lines, check_maps):
    sky = cube.get_spectrum(2, 2, 1, mean_flux=True).data.real
    maps = cube.fit_lines_in_region(
        'box(12,10,4,4,0)', lines, subtract_spectrum=sky, **SINC)
    check_maps(maps)


def test_fit_lines_in_region_uncalibrated(cube_uncal, lines, truth,
                                          check_maps):
    region = 'box(6,8,4,4,0)'
    maps = cube_uncal.fit_lines_in_region(region, lines, **SINC)
    check_maps(maps)
    mask = _region_mask(cube_uncal, region)
    vel = np.array(maps.get_map('velocity'))[..., 0]
    err = np.array(maps.get_map('velocity-err'))[..., 0]
    assert np.all(np.abs(vel - truth['vel'])[mask] < 5 * err[mask] + 1.)


def test_successive_fits_are_independent(cube, lines):
    """The maps of a fit must not contain the results of the
    preceding one, and the binning can change between two fits (both
    were wrong in the original code because of a shared default
    argument)."""
    cube.fit_lines_in_region('box(5,5,2,2,0)', lines, **SINC)
    region = 'box(18,14,2,2,0)'
    maps = cube.fit_lines_in_region(region, lines, **SINC)
    vel = np.array(maps.get_map('velocity'))[..., 0]
    mask = _region_mask(cube, region)
    assert np.all(~np.isnan(vel[mask]))
    assert np.all(np.isnan(vel[~mask]))
    maps = cube.fit_lines_in_region('box(12,10,6,6,0)', lines, binning=2,
                                    **SINC)
    vel = np.array(maps.get_map('velocity'))[..., 0]
    assert vel.shape == (cube.dimx // 2, cube.dimy // 2)
    assert 0 < np.sum(~np.isnan(vel)) <= 16


def test_linemaps(cube, lines, ref):
    maps = cube.fit_lines_in_region('box(12,10,3,3,0)', lines, **SINC)
    path = maps._get_hdf5_path()
    assert os.path.exists(path)
    assert list(maps.line_names) == ['6548', '6563', '6583', '6716', '6731']
    ref.check('lines', maps.lines)
    for param in ('height', 'amplitude', 'velocity', 'fwhm', 'sigma', 'flux'):
        assert param in maps.lineparams
        assert param + '-err' in maps.lineparams
    # reconstruction of the fitted spectrum
    spectrum = maps.get_spectrum(cube, 12, 10)
    assert isinstance(spectrum, orb.fft.Spectrum)
    ref.check('model', spectrum.data, rtol=1e-3,
              atol=1e-3 * np.nanmax(np.abs(spectrum.data)))
    # partial maps
    part = maps.get_map('flux', x_range=[10, 14], y_range=[8, 12])
    assert part.shape == (4, 4, 5)
    del maps
    loaded = orcs.core.LineMaps.load(path)
    assert loaded.binning == 1
    ref.check('loaded_velocity', np.array(loaded.get_map('velocity')),
              rtol=1e-3, atol=0.05)


def test_estimate_parameters_in_region(cube, lines, truth, ref, check_maps):
    estimate = cube.estimate_parameters_in_region(
        'circle(12,10,5)', lines, [-300, 300], precision=5)
    assert estimate.shape == (cube.dimx // 3, cube.dimy // 3, 7)
    ref.check('estimate', estimate, rtol=1e-3, atol=1e-3 * np.nanmax(
        np.abs(estimate)))
    assert os.path.exists('SIMU_SN3/Estimated_3x3')
    # nothing is returned: the maps are written on disk
    cube.fit_lines_in_region_from_estimate(1, lines=lines, binning=3)
    maps = orcs.core.LineMaps.load(
        'SIMU_SN3/MAPS/SIMU_SN3.LineMaps.maps.3x3.hdf5')
    check_maps(maps)
    vel = np.array(maps.get_map('velocity'))[..., 0]
    assert np.sum(~np.isnan(vel)) > 5
    binned_truth = truth['vel'][:24, :18].reshape(8, 3, 6, 3).mean(axis=(1, 3))
    assert np.nanmax(np.abs(vel[:8, :6] - binned_truth)) < 8.


def test_get_emission_map(cube, ref):
    emission = cube.get_emission_map('circle(12,10,4)')
    assert emission.shape == (cube.dimx, cube.dimy, 2)
    ref.check('emission', emission, rtol=1e-5,
              atol=1e-5 * np.nanmax(np.abs(emission)))


@pytest.mark.slow
def test_detect_sources(cube, ref):
    cube.detect_sources(fast=True)
    path = 'SIMU_SN3/SIMU_SN3.SpectralCube.detection_frame.fits'
    assert os.path.exists(path)
    frame = orb.utils.io.read_fits(path)
    ref.check('detection_frame', frame, rtol=1e-4,
              atol=1e-4 * np.nanmax(np.abs(frame)))
