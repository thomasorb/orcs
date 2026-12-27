#!/usr/bin/python
# *-* coding: utf-8 *-*
# Author: Thomas Martin <thomas.martin.1@ulaval.ca>
# File: fit.py

# Copyright (c) 2010-2018 Thomas Martin <thomas.martin.1@ulaval.ca>
#
# This file is part of ORCS
#
# ORCS is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# ORCS is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
# or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public
# License for more details.
#
# You should have received a copy of the GNU General Public License
# along with ORCS.  If not, see <http://www.gnu.org/licenses/>.

"""
ORCS (Outils de Réduction de Cubes Spectraux) provides tools to
extract data from ORBS spectral cubes.

This module contains the fitting classes
"""
import os
import time
import warnings
import logging
import numpy as np
import gvar
from datetime import datetime
import orb.utils.spectrum
import orb.utils.log
import orb.utils.io
import orcs.core
from . import utils

from orcs.core import LineMaps

#################################################
#### CLASS SpectralCube #########################
#################################################

class SpectralCube(orcs.core.SpectralCube):
    """Extension of :py:class:`orcs.core.SpectralCube`

    Gives access to an HDF5 cube with extended fit functionalities.

    The child class :py:class:`~orcs.process.SpectralCube` may be prefered in
    general for its broader functionality.

    .. seealso:: :py:class:`orb.core.SpectralCube`
    """

    def _get_integrated_spectrum_fit_path(self, region_name):
        """Return the path to an integrated spectrum fit

        :param region_name: Name of the region
        """
        dirname = os.path.dirname(self._data_path_hdr)
        basename = os.path.basename(self._data_path_hdr)
        return (dirname + os.sep + "INTEGRATED"
                + os.sep + basename + "integrated_spectrum_fit_{}.hdf5".format(region_name))

    def _get_integrated_spectrum_path(self, region_name):
        """Return the path to an integrated spectrum

        :param region_name: Name of the region
        """
        dirname = os.path.dirname(self._data_path_hdr)
        basename = os.path.basename(self._data_path_hdr)
        return (dirname + os.sep + "INTEGRATED"
                + os.sep + basename + "integrated_spectrum_{}.hdf5".format(region_name))

    def _get_estimated_frame_path(self, param, binning, comp):
        """Return path to the estimated parameter frame (see
        :py:meth:`~SpectralCube.estimate_parameters_in_region`).

        :param param: Name of the parameter: 'velocity', 'score' or the name (or the
          wavenumber) of a line for its flux.

        :param binning: Binning of the estimate

        :param comp: Index of the component (starts at 0)
        """
        param = str(param).replace('[','').replace(']','')
        dirname = os.path.dirname(self._data_path_hdr)
        basename = os.path.basename(self._data_path_hdr)
        return (dirname + os.sep + f"Estimated_{int(binning)}x{int(binning)}"
                + os.sep + basename + f"estimated_{str(param)}.{int(comp)}.fits")


    def fit_integrated_spectra(self, regions_file_path, lines,
                               fmodel='sinc',
                               nofilter=True,
                               subtract_spectrum=None,
                               plot=True,
                               verbose=True,
                               max_iter=None,
                               **kwargs):
        """Fit integrated spectra and their emission lines parameters.

        :param regions_file_path: Path to a ds9 reg file giving the
          positions of the regions. Each region is considered as a
          different region.

        :param lines: Emission lines to fit (names, or wavenumbers in cm-1 if the
          cube is in wavenumber, wavelengths in nm otherwise).

        :param fmodel: (Optional) Line model (default 'sinc').

        :param nofilter: (Optional) If True, Filter model is not added
          and the fit is made with a single range set to the filter
          bandpass (default True).

        :param subtract_spectrum: (Optional) Spectrum to subtract. Has no effect,
          see :py:meth:`~orcs.core.SpectralCube.process_by_region` (default None).

        :param plot: (Optional) If True, plot each intergrated spectrum along
          with the its fit (default True).

        :param verbose: (Optional) If True print the fit results
          (default True).

        :param max_iter: (Optional) Maximum number of iterations
          (default None)

        :param kwargs: Keyword arguments of
          :py:meth:`orb.fft.Spectrum.prepare_fit` (e.g. pos_cov, sigma_def).

        :return: A list with one dict of parameters by region and by line: all the
          lines of the first region, then those of the second one etc. The dicts are
          empty if the fit failed.

        .. note:: The integrated spectra and the results of the fits are also
          written to the disk.
        """
        def _fit_lines(spectrum_bundle, inputparams, kwargs,
                       max_iter, debug):
            """Fit one integrated spectrum with the prepared parameters"""
            import orb.fft
            spectrum = orb.fft.RealSpectrum(spectrum_bundle)
            fit = spectrum.prepared_fit(inputparams, max_iter=max_iter, **kwargs)
            return fit


        if verbose:
            logging.info("Extracting integrated spectra")

        # Create parameters file
        paramsfile = list()

        # extract and fit regions
        integ_spectra = list()

        regions = self.get_mask_from_ds9_region_file(
            regions_file_path, integrate=False)

        preparation_spectrum = self.get_spectrum(self.dimx/2, self.dimy/2, 3)
        inputparams, kwargs = preparation_spectrum.prepare_fit(
            lines, fmodel=fmodel, nofilter=nofilter, **kwargs)

        all_fit = self.process_by_region(
            _fit_lines, regions, subtract_spectrum,
            args=(inputparams, kwargs, max_iter, self.debug),
            modules=())
        lines = inputparams['allparams']['pos_guess']

        # process results
        for iregion in range(len(regions)):
            ifit, ispectrum = all_fit[iregion]

            if ifit != []:

                all_fit_results = list()
                logging.info('Velocity of the first line (km/s): {}'.format(ifit['velocity_gvar'][0]))
                line_names = list()
                for iline in range(np.size(lines)):
                    line_name = orb.core.Lines().round_nm2ang(
                        orb.utils.spectrum.cm12nm(lines[iline]))

                    fit_params = ifit['lines_params']
                    err_params = ifit['lines_params_err']

                    fit_results = {
                        'reg_index': iregion,
                        'line_name': line_name,
                        'h': fit_params[iline, 0],
                        'a': fit_params[iline, 1],
                        'x': fit_params[iline, 2],
                        'v': ifit['velocity'][iline],
                        'fwhm': fit_params[iline, 3],
                        'sigma': fit_params[iline, 4],
                        'broadening': ifit['broadening'][iline],
                        'flux': ifit['flux'][iline],
                        'h_err': err_params[iline, 0],
                        'a_err': err_params[iline, 1],
                        'x_err': err_params[iline, 2],
                        'v_err': ifit['velocity_err'][iline],
                        'broadening_err': ifit['broadening_err'][iline],
                        'fwhm_err': err_params[iline, 3],
                        'sigma_err': err_params[iline, 4],
                        'flux_err': ifit['flux_err'][iline]}
                    all_fit_results.append(fit_results)


                fitted_vector = ifit['fitted_vector']
                fitted_models = ifit['fitted_models']
            else:
                all_fit_results = [dict() for _ in range(len(lines))]
                fitted_vector = np.zeros_like(ispectrum)
                fitted_models = list()

            linesmodel = 'Cm1LinesModel'

            ispectrum.writeto(self._get_integrated_spectrum_path(iregion))
            if isinstance(ifit, orb.fit.OutputParams):
                ifit.save(self._get_integrated_spectrum_fit_path(iregion))

            for fit_results in all_fit_results:
                paramsfile.append(fit_results)
                if verbose:
                    logging.info(
                        '================ Line: {} ============='.format(
                            fit_results['line_name']))
                    for ikey in fit_results:
                        logging.info('{}: {}'.format(
                            ikey, fit_results[ikey]))

            if plot and ifit != []:

                import pylab as pl
                axis = ispectrum.axis.data
                ispectrum_data = ispectrum.data.real
                ax1 = pl.subplot(211)
                ax1.plot(axis, ispectrum_data, c= '0.3',
                         ls='--', lw=1.5,
                         label='orig spectrum')

                for imod in range(len(fitted_models[linesmodel])):
                    ax1.plot(
                        axis,
                        fitted_models[linesmodel][imod]
                        + fitted_models['ContinuumModel'],
                        c= '0.5', ls='-', lw=1.5)

                ax1.plot(axis, fitted_vector, c= '0.',
                         ls='-', lw=1.5,
                         label='fit')
                ax1.grid()
                ax1.legend()
                ax2 = pl.subplot(212, sharex=ax1)
                ax2.plot(axis, ispectrum_data - fitted_vector, c= 'red',
                         ls='-', lw=1.5, label='residual')
                ax2.grid()
                ax2.legend()
                pl.show()

            integ_spectra.append(ispectrum)

        return paramsfile


    def _fit_wrapper(self, f, args, kwargs):
        """Extract a spectrum and fit it. General wrapper around get_spectrum*
        methods.

        :param f: Method used to extract the spectrum

        :param args: Tuple of the arguments of f, followed by the lines to fit

        :param kwargs: Dict of the keyword arguments of
          :py:meth:`orb.fft.Spectrum.fit`. The keywords subtract_spectrum and
          mean_flux are used for the extraction.

        :return: A tuple (axis, spectrum, fit results)
        """
        lines = args[-1]
        
        subtract_spectrum = None
        if 'subtract_spectrum' in kwargs:
            subtract_spectrum = kwargs.pop('subtract_spectrum')

        mean_flux = False
        if 'mean_flux' in kwargs:
            mean_flux = kwargs.pop('mean_flux')

        spectrum = f(*args[:-1], mean_flux=mean_flux)

        if subtract_spectrum is not None:
            if isinstance(subtract_spectrum, np.ndarray):
                if subtract_spectrum.shape == spectrum.shape:
                    spectrum.data -= subtract_spectrum
                else:
                    raise TypeError('subtract_spectrum must have shape: {}'.format(spectrum.shape))
            else:
                raise TypeError('subtract_spectrum must be a np.ndarray or an orb.core.Cm1Vector1d instance')

        fit_res = spectrum.fit(lines, **kwargs)
        return spectrum.axis.data, spectrum.data, fit_res
    
    
    def fit_lines_in_spectrum(self, *args, **kwargs):
        """Fit lines of a spectrum extracted from a circular region of a
        given radius.

        :param x: X position of the center

        :param y: Y position of the center

        :param r: Radius. If 0, only the central pixel is extracted.

        :param lines: Emission lines to fit (must be in cm-1 if the
          cube is in wavenumber. must be in nm otherwise).

        :param nofilter: (Optional) If True, Filter model is not added
          and the fit is made with a single range set to the filter
          bandpass.

        :param subtract_spectrum: (Optional) Remove the given spectrum
          from the extracted spectrum before fitting
          parameters. Useful to remove sky spectrum. Both spectra must
          have the same size.

        :param max_iter: (Optional) Maximum number of iterations
          (default None)

        :param mean_flux: (Optional) If True the flux of the spectrum
          is the mean flux of the extracted region (default False).

        :param kwargs: Keyword arguments of the function
          :py:meth:`orb.fft.Spectrum.fit`.

        :returns: a tuple (axis, spectrum, fit_dict). fit_dict is a
          dictionary containing the fit results (same output as
          :py:func:`orb.fit.fit_lines_in_spectrum`)
        """
        return self._fit_wrapper(self.get_spectrum, args, kwargs)

    def fit_lines_in_spectrum_bin(self, *args, **kwargs):
        """Fit lines of a spectrum extracted from a squared region of a
        given size.

        :param x: X position of the bottom-left pixel

        :param y: Y position of the bottom-left pixel

        :param b: Binning. If 0, only the central pixel is extracted.

        :param lines: Emission lines to fit (must be in cm-1 if the
          cube is in wavenumber. must be in nm otherwise).

        :param nofilter: (Optional) If True, Filter model is not added
          and the fit is made with a single range set to the filter
          bandpass.

        :param subtract_spectrum: (Optional) Remove the given spectrum
          from the extracted spectrum before fitting
          parameters. Useful to remove sky spectrum. Both spectra must
          have the same size.

        :param max_iter: (Optional) Maximum number of iterations
          (default None)

        :param mean_flux: (Optional) If True the flux of the spectrum
          is the mean flux of the extracted region (default False).

        :param kwargs: Keyword arguments of the function
          :py:func:`orb.fit.fit_lines_in_spectrum`.

        :returns: a tuple (axis, spectrum, fit_dict). fit_dict is a
          dictionary containing the fit results (same output as
          :py:func:`orb.fit.fit_lines_in_spectrum`)
        """
        return self._fit_wrapper(self.get_spectrum_bin, args, kwargs)

    def fit_lines_in_integrated_region(self, *args, **kwargs):
        """Fit lines of a spectrum integrated over a given region (can
        be a list of pixels as returned by the function
        :py:meth:`numpy.nonzero` or a ds9 region file).

        :param region: Region to integrate (can be a list of pixel
          coordinates as returned by the function
          :py:meth:`numpy.nonzero` or the path to a ds9 region
          file). If it is a ds9 region file, multiple regions can be
          defined and all will be integrated into one spectrum.

        :param lines: Emission lines to fit (must be in cm-1 if the
          cube is in wavenumber. must be in nm otherwise).

        :param nofilter: (Optional) If True, Filter model is not added
          and the fit is made with a single range set to the filter
          bandpass.

        :param subtract_spectrum: (Optional) Remove the given spectrum
          from the extracted spectrum before fitting
          parameters. Useful to remove sky spectrum. Both spectra must
          have the same size.

        :param max_iter: (Optional) Maximum number of iterations
          (default None)

        :param mean_flux: (Optional) If True the flux of the spectrum
          is the mean flux of the extracted region (default False).

        :param kwargs: Keyword arguments of the function
          :py:meth:`orb.fft.Spectrum.fit`.

        :returns: a tuple (axis, spectrum, fit_dict). fit_dict is a
          dictionary containing the fit results (same output as
          :py:meth:`orb.fft.Spectrum.fit`)
        """
        return self._fit_wrapper(self.get_spectrum_from_region, args, kwargs)

    def fit_lines_in_region(self, region, lines, fmodel='sinc', binning=1, nofilter=True,
                            subtract_spectrum=None, max_iter=None, force_positive_flux=True,
                            timeout=None, **kwargs):
        """Fit lines in a given region of the cube. All the pixels in
        the defined region are fitted one by one and a set of maps
        containing the fitted paramaters are written. Note that the
        pixels can be binned.

        :param region: Region to fit. Can be a path to a ds9 file, a
          string defining the region in ds9 format or a boolean map
          (i.e. a mask) of the same dimension as the cube field of
          view where 1s stand for pixels that should be fitted. If a
          ds9 file, multiple regions can be used to define the fitted
          region. They do not need to be contiguous.

        :param lines: Emission lines to fit (must be in cm-1 if the
          cube is in wavenumber. must be in nm otherwise).

        :param fmodel: (Optional) Line model: 'sinc', 'gaussian' or 'sincgauss'
          (default 'sinc').

        :param binning: Binning of the extracted spectra.

        :param nofilter: (Optional) If True, Filter model is not added
          and the fit is made with a single range set to the filter
          bandpass (default True).

        :param subtract_spectrum: (Optional) Remove the given spectrum
          from the extracted spectrum before fitting
          parameters. Useful to remove sky spectrum. Both spectra must
          have the same size. You can also pass a function f(x,y)
          which takes the x and y position as arguments and outputs
          the vector which must be subtracted as a numpy 1d array.

        :param max_iter: (Optional) Maximum number of iterations
          (default None)

        :param force_positive_flux: (Optional) If True, the flux of the lines is
          forced to be positive (default True).

        :param timeout: (Optional) max processing time per pixel in s. If a row
          takes more time than this it is abandoned (default None).

        :param kwargs: Keyword arguments of the function
          :py:meth:`orb.fft.Spectrum.prepare_fit` (e.g. pos_def, pos_cov,
          sigma_def, sigma_guess).

        .. note:: You can pass the fitting parameters (e.g. pos_cov,
          sigma_cov etc.) as maps (a 2d numpy.ndarray instance or a
          path to a map). But you have to append the suffix '_map' to
          the parameter you want to map. Nans will generate
          errors. This mode is best used once the velocity parameter
          has been estimated with estimate_parameters_in_region().

        :return: An :py:class:`orcs.core.LineMaps` instance. The maps are also
          written to the disk: one HDF5 file with all the maps, and one FITS
          file by parameter and by line.
        """
        def fit_lines_in_pixel(spectrum, spectrum_bundle, inputparams, 
                               calib_coeff_ij, calib_coeff_orig_ij,
                               flux_sdev_ij, debug, max_iter,
                               force_positive_flux,                               
                               subtract_spectrum,
                               binning, flambda, mapped_kwargs):
            """Fit one spectrum with the prepared parameters. Return a dict with the value
            of all the mapped parameters, which are None if the fit failed.
            """

            import orb.utils.spectrum
            import orb.fft
            import copy
            
            stime = time.time()
            if debug:
                import orb.utils.log
                orb.utils.log.setup_socket_logging()
            else:
                warnings.simplefilter('ignore', RuntimeWarning)


            # correct spectrum for nans
            spectrum[np.isnan(spectrum)] = 0.

            spectrum_bundle['data'] = spectrum * flambda
            spectrum_bundle['err'] = np.ones(spectrum.size, dtype=float) * flux_sdev_ij
            
            spectrum = orb.fft.RealSpectrum(spectrum_bundle)

            
            spectrum.params['calib_coeff'] = calib_coeff_ij
            spectrum.params['calib_coeff_orig'] = calib_coeff_orig_ij
                
            # subtract spectrum
            if subtract_spectrum is not None:
                subtract_spectrum[np.isnan(subtract_spectrum)] == 0.
                spectrum.data -= subtract_spectrum * binning ** 2.

            # add flux uncertainty to the spectrum
            if debug:
                logging.debug('passed mapped kwargs: {}'.format(mapped_kwargs))

            # # mapped parameters are named [parameter]_[index of the map]: they are
            # # regrouped in one list by parameter
            fmapped_kwargs = dict()
            while len(mapped_kwargs) > 0:
                if debug:
                    logging.debug('{}'.format(mapped_kwargs))
                for key in list(mapped_kwargs.keys()):
                    rkey = key[:-len(key.split('_')[-1])-1]
                    index = int(key.split('_')[-1])
                    if rkey not in fmapped_kwargs:
                        if index == 0:
                            fmapped_kwargs[rkey] = list([mapped_kwargs.pop(key)])
                    elif index == len(fmapped_kwargs[rkey]):
                        newentry = fmapped_kwargs[rkey]
                        newentry.append(mapped_kwargs.pop(key))
                        fmapped_kwargs[rkey] = newentry
            mapped_kwargs = fmapped_kwargs
            if debug:
                logging.debug('transformed mapped kwargs: {}'.format(mapped_kwargs))                 
                

            try:
                ifit = spectrum.prepared_fit(
                    inputparams, max_iter=max_iter,
                    force_positive_flux=force_positive_flux,
                    nogvar=True, **mapped_kwargs)
                
            except Exception as e:
                if debug:
                    logging.debug('Exception occured during fit: {}'.format(e))
                ifit = []
            
            if ifit != []:                
                if debug:
                    logging.debug('pure fit time: {} s'.format(ifit['fit_time']))
                    logging.debug('fit function time: {} s'.format(time.time() - stime))
                    logging.debug('velocity: {}'.format(gvar.gvar(ifit['velocity'], ifit['velocity_err'])))
                    logging.debug('broadening: {}'.format(gvar.gvar(ifit['broadening'], ifit['broadening_err'])))

                outdict = {
                    'height': ifit['lines_params'][:,0],
                    'amplitude': ifit['lines_params'][:,1],
                    'fwhm': ifit['lines_params'][:,3],
                    'velocity': ifit['velocity'],
                    'sigma': ifit['broadening'],
                    'flux': ifit['flux'],
                    'height-err': ifit['lines_params_err'][:,0],
                    'amplitude-err': ifit['lines_params_err'][:,1],
                    'fwhm-err': ifit['lines_params_err'][:,3],
                    'velocity-err': ifit['velocity_err'],
                    'sigma-err': ifit['broadening_err'],
                    'flux-err': ifit['flux_err'],
                    'chi2': ifit['chi2'],
                    'rchi2': ifit['rchi2'],
                    'logGBF': ifit['logGBF'],
                    'ks_pvalue': ifit['ks_pvalue']}

                outdict.update(ifit['fit_params'][1])                

            else:
                outdict = {
                    'height': None,
                    'amplitude': None,
                    'fwhm': None,
                    'velocity': None,
                    'sigma': None,
                    'flux': None,
                    'height-err': None,
                    'amplitude-err': None,
                    'fwhm-err': None,
                    'velocity-err': None,
                    'sigma-err': None,
                    'flux-err': None,
                    'chi2': None,
                    'rchi2': None,
                    'logGBF': None,
                    'ks_pvalue': None}

                for icont in range(inputparams['params'][1]['poly_order'] + 1):
                    outdict['cont_p{}'.format(icont)] = None
                    
            return outdict

        
        if isinstance(region, np.ndarray):
            if region.shape == (self.dimx, self.dimy):
                region = np.nonzero(region)
            else:
                raise TypeError('region shape should be ({}, {}) but is {}'.format(
                    self.dimx, self.dimy, region.shape))
        else:
            region = self.get_mask_from_ds9_region_file(region)

        # check maps in params
        mapped_kwargs = dict()
        for key in list(kwargs.keys()):
            if '_map' in key:
                rkey = key[:-len('_map')]
                if rkey in list(kwargs.keys()):
                    raise KeyError('a mapped value has already been defined with {}. Please remove {}.'.format(key, rkey))
                # # more than one map can be given if the parameter has one value by
                # # velocity component
                vmaps = kwargs.pop(key)
                if not isinstance(vmaps, tuple) and not isinstance(vmaps, list):
                    vmaps = list([vmaps])

                for i in range(len(vmaps)):
                    ivmap = vmaps[i]
                    if isinstance(ivmap, str):
                        ivmap = orb.utils.io.read_fits(ivmap)
                    elif not isinstance(ivmap, np.ndarray):
                        raise TypeError('parameter map {} must be a path to a fits file or a numpy.ndarray instance'.format(key))
                    if ivmap.ndim != 2:
                        raise TypeError('parameter map {} must have exactly two dimensions'.format(key))
                    if ivmap.shape != (self.dimx, self.dimy):
                        # try to detect binning
                        _bin = orb.utils.image.compute_binning(ivmap.shape, (self.dimx, self.dimy))
                        if _bin[0] == _bin[1]:
                            if self.debug:
                                logging.debug('parameter map binned {}x{}'.format(_bin[0], _bin[1]))
                            ivmap = orb.utils.image.unbin_image(ivmap, self.dimx, self.dimy)
                        else:
                            if self.debug:
                                logging.debug('parameter map not binned. Interpolating {} map from {} to ({}, {})'.format(key, ivmap.shape, self.dimx, self.dimy))
                            ivmap = orb.utils.image.interpolate_map(ivmap, self.dimx, self.dimy)
                        if self.debug:
                            logging.debug('final {} map shape: {}'.format(rkey, ivmap.shape))

                    # necessary to pass any default value for the
                    # mapped parameters to be used at fitting.
                    kwargs[rkey] = np.nanmedian(ivmap) 
                    
                    mapped_kwargs[rkey + '_{}'.format(i)] = ivmap


        ## init LineMaps object
        lines_to_map = list()
        for iline in lines:
            if isinstance(iline, str):
                lines_to_map.append(orb.core.Lines().get_line_cm1(iline))
            else:
                lines_to_map.append(iline)
                
        linemaps = LineMaps(
            self.dimx, self.dimy,
            lines_to_map,
            self.params.wavenumber,
            binning, self.config.DIV_NB,
            wcs_header=self.get_wcs_header(),
            instrument=self.instrument,
            data_prefix=self._data_prefix,
            config=self.config)

        # check subtract spectrum
        if subtract_spectrum is not None:
            if not callable(subtract_spectrum):
                orb.utils.validate.is_1darray(subtract_spectrum, object_name='subtract_spectrum')
                if np.all(subtract_spectrum == 0.): subtract_spectrum = None
            

        mask = np.zeros((self.dimx, self.dimy), dtype=float)
        mask[region] = 1

        mask_bin = orb.utils.image.nanbin_image(mask, binning) > 0

        total_fit_nb = np.nansum(mask_bin)
        logging.info('Number of spectra to fit: {}'.format(int(total_fit_nb)))

        calibration_coeff_map = orb.utils.image.nanbin_image(
            self.get_calibration_coeff_map(), binning)
        
        calibration_coeff_map_orig = orb.utils.image.nanbin_image(
            self.get_calibration_coeff_map_orig(), binning)

        flux_uncertainty = self.get_flux_uncertainty()
        if flux_uncertainty is not None:
            flux_uncertainty = orb.utils.image.nanbin_image(flux_uncertainty, binning)
        else:
            flux_uncertainty = orb.utils.image.nanbin_image(
                np.ones((self.dimx, self.dimy), dtype=float), binning) * binning**2.

        preparation_spectrum = self.get_spectrum(self.dimx/2, self.dimy/2, 3)
        # # the parameters of the fit are computed only once, on any spectrum of the
        # # cube. They are then sent to all the processes.
        inputparams, kwargs = preparation_spectrum.prepare_fit(
            lines, fmodel=fmodel, nofilter=nofilter, **kwargs)
        spectrum_bundle = preparation_spectrum.to_bundle()

        # get flambda
        if self.has_flux_calibration() and self.get_level() >= 3:
            flambda = self.params.flambda / self.dimz / self.params.exposure_time
        else:
            flambda = np.ones(self.dimz, dtype=float)

        # datetime object containing current date and time
        logging.info(f'fitting started at {datetime.now()}')
        out = self.process_by_pixel(fit_lines_in_pixel,
                                   args=[spectrum_bundle, inputparams,
                                         calibration_coeff_map, calibration_coeff_map_orig,
                                         flux_uncertainty, self.debug, max_iter,
                                         force_positive_flux,
                                         subtract_spectrum, binning, flambda],
                                   kwargs=mapped_kwargs,
                                   modules=['numpy as np', 'gvar', 'orcs.utils',
                                            'logging', 'warnings', 'time',
                                            'import orb.utils.spectrum',
                                            'import orb.utils.vector'],
                                   mask=mask,
                                   binning=binning,
                                   timeout=timeout)
        for key in out:
            linemaps.set_map(key, out[key],
                             x_range=[0, self.dimx],
                             y_range=[0, self.dimy])

        linemaps.save()
        linemaps.write_maps()
        return linemaps

    def fit_lines_in_region_from_estimate(self, ncomp, lines=None, folder=None, mask=None,
                                          fmodel='sinc', binning=1, nofilter=True,
                                          subtract_spectrum=None, max_iter=None,
                                          force_positive_flux=True,
                                          timeout=None, **kwargs):
        """Fit the lines in a region given the velocity estimates
        computed with :py:meth:`~SpectralCube.estimate_parameters_in_region`. All
        common fitting parameters are automatically set but they can also be
        set by the user using the same arguments as
        :py:meth:`~SpectralCube.fit_lines_in_region`.

        :param ncomp: Number of components to fit. The pixels where at least this
          number of components has been detected are fitted, with exactly ncomp
          components. If the velocity estimate was made with more than one
          component, the user must run this method for every number of
          detected components (see example in the documentation for a
          script which does the entire fit automatically for a large
          number of components).

        :param lines: (Optional) Set the lines to fit (for one velocity
          component). If None, common emission lines in the filter are
          automatically choosen (default None).

        :param folder: (Optional) Path to the folder containing the
          estimate_velocity maps if they are in a different folder
          than the default one (default None).

        :param mask: (Optional) Additional mask to apply on the fitted
          region. Useful to fit only on a small part of the cube if
          the estimate was done on a much larger area. Can be a path
          to a ds9 file, a string defining the region in ds9 format or
          a boolean map (i.e. a mask) of the same dimension as the
          cube field of view where 1s stand for pixels that should be
          fitted. If a ds9 file, multiple regions can be used to
          define the fitted region. They do not need to be contiguous (default
          None).

        :param fmodel: (Optional) Line model (default 'sinc').

        :param binning: (Optional) Binning of the fitted spectra. It must be the
          binning used for the estimate, because it is part of the path to the maps
          (default 1).

        :param nofilter: (Optional) If True, Filter model is not added
          (default True).

        :param subtract_spectrum: (Optional) Spectrum to subtract before the fit
          (default None).

        :param max_iter: (Optional) Maximum number of iterations (default None).

        :param force_positive_flux: (Optional) If True, the flux of the lines is
          forced to be positive (default True).

        :param timeout: (Optional) max processing time per pixel in s (default
          None).

        :param kwargs: Other parameters of
          :py:meth:`~SpectralCube.fit_lines_in_region`. They replace those which are
          automatically set.

        .. note:: Nothing is returned. The maps are written to the disk by
          :py:meth:`~SpectralCube.fit_lines_in_region`. As the maps are merged with
          the existing ones, the results obtained with a small number of
          components are replaced by the following fit if ncomp is increased.
        """

        if mask is None:
            mask = np.ones((self.dimx, self.dimy), dtype=bool)
        else:
            if isinstance(mask, np.ndarray):
                if mask.shape == (self.dimx, self.dimy):
                    mask = mask.astype(bool)
                else:
                    raise TypeError('mask shape should be ({}, {}) but is {}'.format(
                        self.dimx, self.dimy, mask.shape))
            else:
                ds9_mask = self.get_mask_from_ds9_region_file(mask)
                mask = np.zeros((self.dimx, self.dimy), dtype=bool)
                mask[ds9_mask] = True

            
        # get estimate velocity maps
        velocity_maps = list()
        maxcomp = 0
        while True:
            ipath = self._get_estimated_frame_path('velocity', binning, maxcomp)
            if folder is not None:
                ipath = folder + os.sep + os.path.split(ipath)[1]
            if not os.path.exists(ipath):
                break
            velocity_maps.append(orb.utils.io.read_fits(ipath))
            logging.info(f'component: {maxcomp + 1} - {ipath} loaded')
            maxcomp += 1
        logging.info('{} velocity components detected in folder'.format(maxcomp))
        if maxcomp == 0: raise Exception(f'{ipath} not found')

        velocity_maps = np.array(velocity_maps)
        
        ncomp_map = np.sum(~np.isnan(velocity_maps), axis=0)

        # write totle number of pixels for each components
        for icomp in range(maxcomp):
            logging.info(f'{icomp + 1} components: {np.sum(ncomp_map == icomp + 1)} pixels to fit')

        logging.info(f'================== starting fit for {ncomp} components ============================')


        # create mask
        imask = mask * (ncomp_map >= ncomp)
        logging.info(f'number of spectra to fit with {ncomp} components: {np.sum(imask)}')

        ivelmap = np.squeeze(velocity_maps[:ncomp])
        if ncomp > 1:
            ivelmap = list(ivelmap)

        # sanity check
        if ncomp == 1:
            if np.any(np.isnan(ivelmap)[imask]): raise Exception('badly formatted velocity maps')
        else:
            if np.any(np.isnan(ivelmap)[::,imask]): raise Exception('badly formatted velocity maps')


        # get lines
        # any spectrum will do to compute autofit parameters
        spec = self.get_spectrum(self.dimx // 2, self.dimy // 2)
        ilines, auto_params = spec.get_autofit_parameters(lines=lines, velocities=[0,] * (ncomp))

        logging.info(f'lines to fit: {ilines}')

        # loading defined parameters
        for iparam in kwargs:
            auto_params[iparam] = kwargs[iparam]

        auto_params['pos_cov_map'] = ivelmap
        del auto_params['pos_cov']

        logging.info('-------- fit parameters ----------')
        for iparam in auto_params:
            if iparam == 'pos_cov_map':
                if ncomp == 1:
                    logging.info(f'{iparam}: shape: {auto_params[iparam].shape}')
                else:
                    logging.info(f'{iparam}: len: {len(auto_params[iparam])}, shape: {auto_params[iparam][0].shape}')
            else:
                logging.info(f'{iparam}: {auto_params[iparam]}')
        logging.info('----------------------------------')

        self.fit_lines_in_region(
            imask,
            subtract_spectrum=subtract_spectrum, 
            fmodel=fmodel,
            binning=binning,
            nofilter=nofilter,
            max_iter=max_iter,
            force_positive_flux=force_positive_flux,
            timeout=timeout,
            **auto_params)
            
        

    def estimate_parameters_in_region(self, region, lines, vel_range,
                                      subtract_spectrum=None, binning=3,
                                      precision=10, max_comps=1, threshold=1,
                                      clean=False, prod=True):
        """Detect and estimate the most probable velocities and
        fluxes of a set of emission lines in an entire region of the
        cube. Multiple components (same set of emission lines,
        different velocities) can be detected

        :param region: Region to fit. Multiple regions can be used to
          define the fitted region. Can be a path to a ds9 file, a
          string defining the region in ds9 format or a map of booleans
          (i.e. a mask) of the same dimension as the cube field of
          view where True stands for pixels that should be fitted. If a
          ds9 file, multiple regions can be used to define the fitted
          region. They do not need to be contiguous.

        :param lines: Emission lines to fit (must be in cm-1 if the
          cube is in wavenumber. must be in nm otherwise).

        :param vel_range: A tuple (vel_min, vel_max) of the range of
          velocities to try.

        :param subtract_spectrum: (Optional) Spectrum to subtract, by pixel
          (numpy.ndarray or orb.fft.Spectrum instance). Can also be a function
          f(x,y) (default None).

        :param binning: (Optional) Binning of the spectra (default 3).

        :param precision: (Optional) Number of tested velocities by channel
          (default 10).

        :param max_comps: (Optional) Maximum number of components to detect. The
          number of detected components can be lower (default 1).

        :param threshold: (Optional) Detection threshold as a factor of the std
          of the calculated score. It is multiplied by 2 if prod is True (default 1).

        :param clean: (Optional) If True, when two components are closer than the
          resolution only the one with the highest score is kept (default False).

        :param prod: (Optional) If True the score of a velocity is the geometric mean
          of the scores of the lines, so that all the lines must be present. If
          False it is their mean (default True).

        :return: An array of shape (binned dimx, binned dimy, (number of lines + 2)
          * max_comps) which contains the velocities of the components, then their
          scores, then the flux of each line of the first component, of the second
          one etc. NaN stands for a component which is not detected.

        .. note:: The maps are also written to the disk, unbinned (each value is
          repeated), in a folder named Estimated_[binning]x[binning]. The velocity
          maps can be used as an input of
          :py:meth:`~SpectralCube.fit_lines_in_region_from_estimate`.

        .. seealso:: :py:func:`orb.utils.fit.estimate_velocity_prepared`,
          :py:func:`orb.utils.fit.estimate_flux`
        """
        def estimate_parameters_in_pixel(spectrum, axis, combs, vels,
                                         precision, filter_range_pix, lines_cm1,
                                         oversampling_ratio,
                                         subtract_spectrum, max_comps, threshold, binning, prod, clean,
                                         flambda, mapped_kwargs):
            """Estimate the parameters of one spectrum. Return a vector: velocities,
            scores and fluxes of all the components.
            """
        
            warnings.simplefilter('ignore', RuntimeWarning)
            out = np.full((len(lines_cm1) + 2) * max_comps, np.nan, dtype=float)
            spectrum = spectrum.real * flambda
            if subtract_spectrum is not None:
                spectrum -= subtract_spectrum.real * binning ** 2
            try:
                res = orb.utils.fit.estimate_velocity_prepared(
                    spectrum, vels, combs, precision, filter_range_pix, max_comps,
                    lines_cm1, axis, oversampling_ratio,
                    threshold=threshold, prod=prod, clean=clean, return_score=True)
                out[:max_comps], out[max_comps:max_comps*2] = res
                for icomp in range(max_comps):
                    res = orb.utils.fit.estimate_flux(spectrum, axis, lines_cm1, out[icomp], filter_range_pix, oversampling_ratio)
                    out[max_comps*2 + icomp * len(lines_cm1):
                        max_comps*2 + icomp * len(lines_cm1) + len(lines_cm1)] = res
                
            except Exception as e:
                pass
            
            
            return out

        region = self.get_mask_from_ds9_region_file(region)

        mask = np.zeros((self.dimx, self.dimy), dtype=float)
        mask[region] = 1

        mask_bin = orb.utils.image.nanbin_image(mask, binning)

        preparation_spectrum = self.get_spectrum_bin(self.dimx/2, self.dimy/2, binning)
        axis = preparation_spectrum.axis.data
        combs, vels, filter_range_pix, lines_cm1, oversampling_ratio, precision = preparation_spectrum.prepare_velocity_estimate(lines, vel_range, precision=precision)

        if (subtract_spectrum is not None) and (not callable(subtract_spectrum)):
            if isinstance(subtract_spectrum, np.ndarray):
                subtract_spectrum = np.copy(subtract_spectrum)
            
            elif isinstance(subtract_spectrum, orb.fft.Spectrum):
                subtract_spectrum = np.copy(subtract_spectrum.data)
            else: raise Exception('subtract_spectrum type should be an array or an orb.fft.Spectrum instance')

        # get flambda
        if self.has_flux_calibration() and self.get_level() >= 3:
            flambda = self.params.flambda / self.dimz / self.params.exposure_time
        else:
            flambda = np.ones(self.dimz, dtype=float)

        pmap = self.process_by_pixel(estimate_parameters_in_pixel,
                                    args=[axis, combs, vels, precision,
                                          filter_range_pix, lines_cm1,
                                          oversampling_ratio, subtract_spectrum, max_comps,
                                          threshold, binning, prod, clean, flambda],
                                    modules=['numpy as np', 'gvar', 'orcs.utils',
                                             'logging', 'warnings', 'time',
                                             'import orb.utils.spectrum',
                                             'import orb.utils.vector'],
                                    mask=mask,
                                    binning=binning,
                                    out=np.full((mask_bin.shape[0], mask_bin.shape[1],
                                                 (len(lines_cm1) + 2) * max_comps),
                                                np.nan, dtype=float))


        for icomp in range(max_comps):
            orb.utils.io.write_fits(
                self._get_estimated_frame_path('velocity', binning, icomp),
                orb.utils.image.nn_interpolate(pmap[:,:,icomp], (self.dimx, self.dimy)),
                overwrite=True)
            orb.utils.io.write_fits(
                self._get_estimated_frame_path('score', binning, icomp),
                orb.utils.image.nn_interpolate(pmap[:,:,max_comps+icomp], (self.dimx, self.dimy)),
                overwrite=True)

            for i in range(len(lines_cm1)):
                orb.utils.io.write_fits(
                    self._get_estimated_frame_path(lines[i], binning, icomp),
                    orb.utils.image.nn_interpolate(
                        pmap[:,:,max_comps*2 + (len(lines_cm1) * icomp) + i],
                        (self.dimx, self.dimy)),
                    overwrite=True)

        return pmap
                
    def get_amp_ratio_from_flux_ratio(self, line0, line1, flux_ratio):
        """Return the amplitude ratio (amp(line0) / amp(line1)) to define from the flux ratio
        (at constant fwhm and broadening).

        :param line0: Wavenumber of the line 0 (in cm-1).

        :param line1: Wavenumber of the line 1 (in cm-1).

        :param flux_ratio: Flux ratio: flux(line0) / flux(line1).
        """
        if isinstance(line0, str):
            line0 = orb.core.Lines().get_line_cm1(line0)
        if isinstance(line1, str):
            line1 = orb.core.Lines().get_line_cm1(line1)
        return orb.utils.spectrum.amp_ratio_from_flux_ratio(line0, line1, flux_ratio)

    
