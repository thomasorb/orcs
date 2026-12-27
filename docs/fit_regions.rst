Fitting a region of a cube
==========================

This page describes the recommended method to fit the emission lines in a whole region,
when the velocity is not known in advance or when several components are seen along the
line of sight:

1. extract the spectrum of the sky, to subtract it;
2. **estimate** the velocity of the components in each pixel, with
   :py:meth:`~orcs.fit.SpectralCube.estimate_parameters_in_region`;
3. **fit** the lines, with the estimate as the initial guess, with
   :py:meth:`~orcs.fit.SpectralCube.fit_lines_in_region_from_estimate`.

The estimate is described in `Martin et al. (2021)
<https://doi.org/10.1093/mnras/staa4046>`_. More complex examples are given in
:doc:`script_example_estimate_parameters` and :doc:`notebooks/multi fit`.

.. note:: The fits are made in parallel processes. In a script (not in a notebook), put
   the code in a block ``if __name__ == '__main__':``.

Open the cube and check one spectrum
------------------------------------

.. code-block:: python

   import numpy as np
   import orb.utils.io
   from orcs.process import SpectralCube

   cube = SpectralCube('cube.hdf5')

   lines = ['[NII]6548', 'Halpha', '[NII]6584', '[SII]6717', '[SII]6731']
   region = 'circle(12,10,5)'  # ds9 syntax, or path to a file .reg, or a mask

   # always check the options on one spectrum before fitting a region
   spectrum = cube.get_spectrum(12, 10, r=1)
   fit = spectrum.autofit(lines, vel_range=(-300, 300), max_comps=1, threshold=1)
   print(fit)

The spectrum of the sky is the mean spectrum of an empty region:

.. code-block:: python
   :class: needs-data

   sky = cube.get_spectrum(300, 1000, r=30, mean_flux=True, median=True)

Then add the option ``subtract_spectrum=sky.data`` to all the following methods.

Estimate the velocity
---------------------

.. code-block:: python

   estimate = cube.estimate_parameters_in_region(
       region, lines, vel_range=(-300, 300), max_comps=1, threshold=1, binning=3)
   print(estimate.shape)

The options are those of :py:meth:`orb.fft.Spectrum.autofit`:

* ``vel_range``: range of the tested velocities in km/s. A smaller range gives fewer
  false detections.
* ``max_comps``: maximum number of components. In each pixel, fewer components can be
  found.
* ``threshold``: detection threshold. If noise is detected, increase it.
* ``binning``: 3 by default. The estimate is then 9 times faster, and more sensitive if the
  velocity changes slowly.
* ``precision``: number of tested velocities by channel.
* ``prod``: if True (default), all the lines must be present. If some lines may be missing,
  use ``prod=False`` or make several estimates with different groups of lines.
* ``clean``: if True, when two components are closer than the resolution, only the strongest
  one is kept. Use it if the wings of strong lines are detected as other components.

The result is an array of shape ``(dimx / binning, dimy / binning, (number of lines + 2)
x max_comps)`` which contains the velocities of the components, then their scores, then
the flux of each line of the first component, of the second one, etc. A component which is
not detected is NaN.

The same data is written to the disk as FITS maps, in
:file:`[object]_[filter]/Estimated_[binning]x[binning]/`. These maps have the size of the cube:

.. code-block:: python

   import glob
   print(sorted(glob.glob('SIMU_SN3/Estimated_3x3/*')))

Fit from the estimate
---------------------

.. code-block:: python

   cube.fit_lines_in_region_from_estimate(1, lines=lines, binning=3)

This method reads the maps of the estimate, then calls
:py:meth:`~orcs.fit.SpectralCube.fit_lines_in_region` with all the usual options: the lines
of a component share the same velocity, and the ratios of the doublets [NII] and [OIII] are
fixed. Other options can be added, e.g. ``fmodel='sincgauss'``.

.. warning:: The binning must be the one of the estimate, because the maps are searched in
   the folder which corresponds to this binning. The default values are **different**: 3
   for the estimate and 1 for the fit. To fit with another binning, give the folder of the
   maps with the option ``folder``.

Several components
~~~~~~~~~~~~~~~~~~

The first argument, ``ncomp``, is the number of components of the model. The pixels where **at
least** ``ncomp`` components were detected are fitted, with exactly ``ncomp`` components. As a
new fit replaces the values of the previous one in the same maps, start with one component
and increase:

.. code-block:: python
   :class: needs-data

   cube.estimate_parameters_in_region(
       region, lines, vel_range=(-1000, 1000), max_comps=3, threshold=3, binning=1)

   for ncomp in (1, 2, 3):
       cube.fit_lines_in_region_from_estimate(ncomp, lines=lines)

At the end, each pixel has been fitted with the number of components detected in it.

Fit with your own options
~~~~~~~~~~~~~~~~~~~~~~~~~

:py:meth:`~orcs.fit.SpectralCube.fit_lines_in_region` gives a full control of the model (see
:doc:`introduction`). Any option can be given as a map, if ``_map`` is added to its name. The
maps have the size of the cube:

.. code-block:: python

   velocity_map = orb.utils.io.read_fits(
       glob.glob('SIMU_SN3/Estimated_3x3/*velocity.0.fits')[0])

   maps = cube.fit_lines_in_region(
       region, lines,
       binning=3,
       fmodel='sincgauss',
       pos_def=['1'] * 5,
       pos_cov_map=velocity_map,
       sigma_def=['1'] * 5,
       sigma_cov=[10.])

A pixel with a NaN in one of these maps cannot be fitted.

Read the results
----------------

:py:meth:`~orcs.fit.SpectralCube.fit_lines_in_region` returns an
:py:class:`orcs.core.LineMaps`. It also writes all the maps, in
:file:`[object]_[filter]/MAPS/`: one HDF5 file with everything, and one FITS file by line
and by parameter (see :ref:`output-maps`). The HDF5 file can be opened later:

.. code-block:: python

   from orcs.core import LineMaps

   maps = LineMaps.load('SIMU_SN3/MAPS/SIMU_SN3.LineMaps.maps.3x3.hdf5')
   print(maps.line_names)

   # maps of all the lines: array (x, y, line)
   velocity = np.array(maps.get_map('velocity'))
   velocity_err = np.array(maps.get_map('velocity-err'))
   print(velocity.shape, np.nanmedian(velocity_err))

   # spectrum of the model in one pixel (position in pixels of the cube)
   model = maps.get_spectrum(cube, 12, 10, fmodel='sincgauss')

.. warning:: New results are merged with the maps which are already in the folder. Delete or
   move the folder :file:`MAPS` to start again from empty maps, for instance when the lines or
   the model change.

Map of the emission
-------------------

:py:meth:`~orcs.process.SpectralCube.get_emission_map` separates quickly the emission lines
from the continuum, without any fit and without any hypothesis on the velocity. It is a good
way to choose the region to fit:

.. code-block:: python

   emission = cube.get_emission_map(region, binning=1)
   emission_map = emission[:, :, 0]
   continuum_map = emission[:, :, 1]

Both maps are the sum of the channels in the filter, and they are also written to the disk.
