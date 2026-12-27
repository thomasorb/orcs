"""Tests of the data extraction of orcs.process.SpectralCube (the
methods inherited from orb.cube.SpectralCube included) on the
synthetic cube."""
import numpy as np
import pytest

import orb.fft
import orb.core
import orcs.core
import orcs.process


def test_cube_params(cube, ref):
    assert (cube.dimx, cube.dimy, cube.dimz) == (24, 20, 400)
    assert cube.get_level() == 3
    assert cube.has_wavenumber_calibration()
    assert cube.has_wcs_calibration()
    assert not cube.has_flux_calibration()
    for key in ('step', 'order', 'zpd_index', 'axis_corr', 'resolution',
                'nm_laser', 'axis_min', 'axis_max', 'axis_step', 'line_fwhm',
                'filter_range', 'filter_cm1_min', 'filter_cm1_max'):
        ref.check(key, cube.params[key])
    ref.check('base_axis', cube.get_base_axis().data)
    ref.check('filter_range', cube.get_filter_range())
    ref.check('filter_range_pix', cube.get_filter_range_pix())
    ref.check('filter_range_pix_xy', cube.get_filter_range_pix(xy=(3, 4)))


def test_uncalibrated_cube_params(cube_uncal, ref):
    assert not cube_uncal.has_wavenumber_calibration()
    ref.check('axis_corr', cube_uncal.params.axis_corr)
    ref.check('resolution', cube_uncal.params.resolution)
    with pytest.raises(Exception):
        cube_uncal.get_filter_range_pix()
    ref.check('filter_range_pix_xy', cube_uncal.get_filter_range_pix(xy=(3, 4)))


def test_calibration_maps(cube, cube_uncal, truth, ref):
    # calibrated cube: same axis everywhere, the original calibration
    # is kept to compute the width of the instrumental line shape
    coeff = cube.get_calibration_coeff_map()
    assert np.allclose(coeff, cube.params.axis_corr, rtol=1e-12)
    np.testing.assert_allclose(
        cube.get_calibration_coeff_map_orig(), truth['corr'], rtol=1e-6)
    np.testing.assert_allclose(cube.get_theta_map(), truth['theta'], rtol=1e-5)
    ref.check('laser_map', cube.get_calibration_laser_map())
    ref.check('laser_map_orig', cube.get_calibration_laser_map_orig())
    ref.check('theta_map', cube.get_theta_map(), rtol=1e-6)
    ref.check('fwhm_map', cube.get_fwhm_map(), rtol=1e-6)
    # uncalibrated cube: one axis per pixel
    np.testing.assert_allclose(
        cube_uncal.get_calibration_coeff_map(), truth['corr'], rtol=1e-6)
    ref.check('uncal_laser_map', cube_uncal.get_calibration_laser_map())
    ref.check('uncal_fwhm_map', cube_uncal.get_fwhm_map(), rtol=1e-6)


def test_calibration_maps_do_not_depend_on_call_order(cube, truth):
    """Asking first for the original calibration (theta map, fwhm map)
    must not change the axis of the spectra extracted afterwards. In
    the original code the original map was then used in place of the
    uniform map of a calibrated cube: off-axis velocities were wrong
    by hundreds of km/s."""
    cube.get_theta_map()
    cube.get_fwhm_map()
    np.testing.assert_allclose(
        cube.get_calibration_coeff_map(), cube.params.axis_corr, rtol=1e-12)
    spectrum = cube.get_spectrum(4, 15, 1)
    np.testing.assert_allclose(spectrum.params.calib_coeff,
                               cube.params.axis_corr, rtol=1e-12)
    np.testing.assert_allclose(spectrum.axis.data, cube.get_base_axis().data)
    fit = spectrum.fit(['Halpha'], fmodel='sinc', pos_def='1', pos_cov=40.)
    assert abs(fit['velocity'][0] - truth['vel'][4, 15]) < 5.


def test_get_axis(cube, cube_uncal, ref):
    axis = cube.get_axis(3, 4)
    assert isinstance(axis, orb.core.Axis)
    ref.check('axis', axis.data)
    np.testing.assert_allclose(axis.data, cube.get_axis(20, 15).data)
    ref.check('uncal_axis', cube_uncal.get_axis(3, 4).data)
    assert not np.allclose(cube_uncal.get_axis(3, 4).data,
                           cube_uncal.get_axis(20, 15).data)


def test_deep_frame_and_wcs(cube, truth, ref):
    df = cube.get_deep_frame()
    np.testing.assert_allclose(df.data, truth['flux'] * 400 * 5., rtol=1e-6)
    wcs = cube.get_wcs()
    ref.check('crval', wcs.wcs.crval)
    ref.check('crpix', wcs.wcs.crpix)
    ref.check('pix2world', np.array(cube.pix2world([[0., 0.], [12., 10.],
                                                    [23., 19.]])), rtol=1e-9)
    radec = cube.pix2world([[5., 7.]])
    np.testing.assert_allclose(cube.world2pix(radec), [[5., 7.]], atol=1e-5)
    header = cube.get_wcs_header()
    assert 'CRVAL1' in header
    ref.check('target', [cube.params.target_ra, cube.params.target_dec,
                         cube.params.target_x, cube.params.target_y,
                         cube.params.wcs_rotation,
                         cube.params.delta_x, cube.params.delta_y], rtol=1e-6)


def _check_spectrum(ref, key, spectrum, rtol=1e-6):
    assert isinstance(spectrum, orb.fft.RealSpectrum)
    scale = np.nanmax(np.abs(spectrum.data))
    ref.check(key + '.data', spectrum.data, rtol=rtol, atol=rtol * scale)
    ref.check(key + '.axis', spectrum.axis.data)
    ref.check(key + '.err', spectrum.err, rtol=rtol)
    ref.check(key + '.params', [spectrum.params.pixels,
                                spectrum.params.calib_coeff,
                                spectrum.params.calib_coeff_orig,
                                spectrum.params.source_counts])


@pytest.mark.parametrize('which', ['cal', 'uncal'])
def test_get_spectrum(cube, cube_uncal, which, ref):
    icube = cube if which == 'cal' else cube_uncal
    sp = icube.get_spectrum(12, 10)
    assert sp.params.pixels == 1
    _check_spectrum(ref, 'pixel', sp)
    # a single pixel is the raw data
    np.testing.assert_allclose(sp.data, icube[12, 10, :], rtol=1e-6)
    sp = icube.get_spectrum(12, 10, 3)
    assert sp.params.pixels == 29
    _check_spectrum(ref, 'r3', sp)
    _check_spectrum(ref, 'r3_mean', icube.get_spectrum(12, 10, 3, mean_flux=True))
    _check_spectrum(ref, 'r3_median', icube.get_spectrum(12, 10, 3, median=True))
    _check_spectrum(ref, 'off_center', icube.get_spectrum(4, 15, 2))


def test_get_spectrum_mean_flux(cube):
    total = cube.get_spectrum(12, 10, 3)
    mean = cube.get_spectrum(12, 10, 3, mean_flux=True)
    np.testing.assert_allclose(mean.data * 29, total.data, rtol=1e-6)
    np.testing.assert_allclose(mean.err * 29, total.err, rtol=1e-6)


def test_get_spectrum_other_shapes(cube, ref):
    sp = cube.get_spectrum_bin(12, 10, 3)
    assert sp.params.pixels == 9
    _check_spectrum(ref, 'bin', sp)
    _check_spectrum(ref, 'annulus', cube.get_spectrum_in_annulus(12, 10, 2, 5))
    _check_spectrum(ref, 'region_str', cube.get_spectrum_from_region(
        'circle(12,10,3)'))
    _check_spectrum(ref, 'region_box', cube.get_spectrum_from_region(
        'box(10,8,6,4,0)'))
    X, Y = np.mgrid[5:9, 6:9]
    sp = cube.get_spectrum_from_region((X.flatten(), Y.flatten()))
    assert sp.params.pixels == 12
    # the borders of the spectra of a calibrated cube are NaNs (the
    # axis of each pixel does not cover exactly the base axis)
    np.testing.assert_allclose(
        sp.data, np.nansum(cube[5:9, 6:9, :], axis=(0, 1)), rtol=1e-5)
    _check_spectrum(ref, 'region_pixels', sp)


def test_region_file(cube, workdir, ref):
    path = str(workdir / 'regions.reg')
    with open(path, 'w') as f:
        f.write('# Region file format: DS9 version 4.1\nimage\n'
                'circle(6,6,2)\nbox(16,12,4,4,0)\n')
    region = cube.get_region(path)
    assert len(region) == 2
    ref.check('region_x', region[0])
    ref.check('region_y', region[1])
    assert np.size(region[0]) == 13 + 25
    pixels = cube.get_mask_from_ds9_region_file(path)
    np.testing.assert_array_equal(pixels[0], region[0])
    np.testing.assert_array_equal(pixels[1], region[1])
    regions = cube.get_mask_from_ds9_region_file(path, integrate=False)
    assert [np.size(ireg[0]) for ireg in regions] == [13, 25]
    _check_spectrum(ref, 'spectrum', cube.get_spectrum_from_region(path))


def test_extract_spectrum_old_api(cube, ref):
    """extract_* methods: older interface returning (axis, spectrum)"""
    axis, spectrum = cube.extract_spectrum(12, 10, 3)
    np.testing.assert_allclose(spectrum, cube.get_spectrum(12, 10, 3).data)
    ref.check('axis', axis)
    ref.check('spectrum', spectrum, rtol=1e-6)
    axis, spectrum = cube.extract_spectrum_bin(12, 10, 3)
    ref.check('bin', spectrum, rtol=1e-6)
    axis, spectrum = cube.extract_integrated_spectrum('circle(12,10,3)')
    ref.check('integrated', spectrum, rtol=1e-6)
    axis, spectrum = cube.extract_spectrum_in_annulus(12, 10, 2, 5)
    ref.check('annulus', spectrum, rtol=1e-6)


def test_data_access(cube, ref):
    assert cube[3, 4, :].shape == (400,)
    assert cube[3:6, 4:9, 10:20].shape == (3, 5, 10)
    assert np.iscomplexobj(cube[3, 4, :])
    ref.check('zvector', cube[3, 4, :], rtol=1e-6)
    ref.check('frame', cube[:, :, 150], rtol=1e-6)
    ref.check('get_data', cube.get_data(2, 5, 3, 7, 100, 110), rtol=1e-6)
    ref.check('binned', cube.get_binned_cube(4)[:, :, 140:160], rtol=1e-5)


def test_sky_lines_and_flux_uncertainty(cube, ref):
    ref.check('sky_lines', cube.get_sky_lines())
    unc = cube.get_flux_uncertainty()
    if unc is not None:
        ref.check('flux_uncertainty', unc, rtol=1e-6)


def test_amp_ratio_from_flux_ratio(cube, ref):
    ref.check('ratio', cube.get_amp_ratio_from_flux_ratio(
        '[NII]6583', '[NII]6548', 3.))
    ref.check('ratio_cm1', cube.get_amp_ratio_from_flux_ratio(
        15000., 15200., 1.))


def test_radial_velocity_correction(cube, ref):
    """Depends on the Earth rotation data shipped with astropy: the
    tolerance is 1 m/s."""
    for kind in ('heliocentric', 'barycentric'):
        corr = cube.get_radial_velocity_correction(
            kind=kind, date='2020-01-01T00:00:00')
        ref.check(kind, corr, rtol=1e-4, atol=1e-3)
