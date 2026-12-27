Introduction
============

.. contents::
   
A few words on ORCS
-------------------

ORCS is a Python module which gives you the keys to the analysis of
your SITELLE data cube.

It is composed of calibration methods, extracting tools and a powerful
fitting engine specifically designed for interferometric data. When
fitting spectra, both a classical (frequentist) and a Bayesian
paradigm are available.


.. _output-maps:

Outputs
-------

ORCS generates a lot of different output maps when fitting entire regions of the cube
(see :doc:`fit_regions`). They are written in the folder
:file:`[ObjectName]_[Filter]/MAPS/`.

The file name of a map is:

:file:`[ObjectName]_[Filter].LineMaps.map.[Lambda].[Binning].[Parameter].fits`

``Lambda`` is the wavelength of the line in angstroms, rounded to an integer. If several
components are fitted, the suffixes ``_2``, ``_3``... are added for the second component, the
third one, etc. If all the lines have the same values (e.g. the velocity when it is shared),
only one map is written and ``Lambda`` is ``all``. ``Binning`` is e.g. ``1x1`` or ``3x3``.

Parameters are:

* ``amplitude``: Amplitude in erg/cm2/s/A
* ``flux``: Integrated flux in erg/cm2/s
* ``height``: Height of the continuum below in erg/cm2/s/A
* ``fwhm``: FWHM in cm-1 (must be first converted in Angstrom to compute flux in erg/cm2/s)
* ``velocity``: Doppler velocity in km/s
* ``sigma``: line broadening (with sincgauss model) in km/s (must first be converted in Angstrom to compute flux in erg/cm2/s)
* ``cont_p0``, ``cont_p1``...: coefficients of the polynomial which models the continuum
* ``chi2``, ``rchi2``, ``ks_pvalue``: quality of the fit

The uncertainty of a parameter has the suffix ``-err`` (e.g. ``velocity-err``).

The file :file:`[ObjectName]_[Filter].LineMaps.maps.[Binning].hdf5` contains all the maps. It can be
opened with :py:meth:`orcs.core.LineMaps.load`.

The estimates of the velocity and of the flux made by
:py:meth:`~orcs.fit.SpectralCube.estimate_parameters_in_region` are written in the folder
:file:`[ObjectName]_[Filter]/Estimated_[Binning]/`:

:file:`[ObjectName]_[Filter].SpectralCube.estimated_[velocity|score|LineName].[ComponentIndex].fits`

How flux is computed?
---------------------

For a line of amplitude a, width :math:`\Delta\sigma` , wavenumber :math:`\sigma`

* sinc model (``orb.utils.spectrum.sinc1d_flux``):

.. math::

   F = \frac{a \times \text{FWHM}}{1.20671}

* sincgauss model, where D is the Dawson integral
  (``orb.utils.spectrum.sincgauss1d_flux``):

.. math::

   B = \frac{\sigma}{\sqrt{2}\Delta\sigma}
   
   F = \frac{\pi a \sigma}{\sqrt{2}}\frac{e^{B^2}}{iD(iB)}





Useful conversions
------------------

* To convert the fwhm or width ( :math:`\Delta\lambda` ) to nm from cm-1
  (``orb.utils.spectrum.fwhm_cm12nm``):

.. math::
   \Delta\lambda [\text{nm}] = \frac{10^7 \Delta\sigma [\text{cm}^{-1}]}{\sigma^2}

* To convert from FWHM to width for a sincgauss:

.. math::
   \Delta\sigma = \frac{\text{FWHM}}{1.20671\pi}

* To convert broadening from km/s to a number of channels, use
  ``orb.utils.fit.vel2sigma``. Multiply it by the size of a channel to get a width in cm-1.

   

HDF5 Cubes formatting (levels)
------------------------------

As ORCS results of years of development, there are different levels of
HDF5 cube depending on the moment when the data was obtained and
reduced. Each one with a different internal formatting. Note that this
concerns you only if you want to access the raw internal data since it
should be transparent if you use orcs functions directly.

* ``level 1``: old internal hdf5 architecture, data stored as float, unit in
  erg/cm2/s/A, the deep frame is the mean of the interferogram cube

* ``level 2``: new internal hdf5 architecture, data stored as float, unit in
  erg/cm2/s/A, the deep frame is the sum of the interferogram cube

* ``level 3`` (last version): new hdf5 architecture, data is stored as
  complex (keeps all the information contained in the original data),
  unit is in counts, data can be calibrated via the flambda
  parameter: ``spectrum *= cube.params.flambda / cube.dimz /
  cube.exposure_time``, deep frame is the sum of the interferogram
  cube. Note that the calibration is done on the fly when using Orcs
  functions.

* ``level 2.5``: CFHT version, similar to level3 but the internal data is
  calibrated and hard written (thus not stored in counts but in
  erg/cm2/s/A). Used calibration vector is
  ``cube.params.flambda2``: ``spectrum = spectrum_counts *
  cube.params.flambda``. With the latest version of ORCS this format
  should be transparent also. In older versions this format was not
  recognized and thus subject to incoherencies.


The fitting engine
------------------

Models
~~~~~~

ORCS fitting engine has been built to accept any number of models (even
grid models). Up to now only three models are available (and used by
default). They all are implemented and documented in the orb.fit
module:

- :py:class:`orb.fit.Cm1LinesModel`: Emission/absorption
  lines (sinc convoluted with a Gaussian giving a certain broadening
  to the sinc)

.. image:: images/emission-line-params.png
   :width: 70%
   :align: center
  
- :py:class:`orb.fit.ContinuumModel`: Continuum emission (treated as a
  polynomial)
    
- :py:class:`orb.fit.FilterModel`: Filter

Models parameters
~~~~~~~~~~~~~~~~~
  
Emission lines and background model parameters are always defined via
keywords which are passed to the fitting functions (see
:ref:`examples`).

Each model is based on a given number of core parameters. In the case
of the lines model those parameters are, for each line, its amplitude
(``amp``), FWHM (``fwhm``), position (i.e. its wavenumber of
wavelength, ``pos``) and its broadening (``sigma``, only in the case
of a ``sincgauss`` line shape - this parameter does not apply for pure
``gaussian`` or ``sinc`` line shape).

In the worst case all the core parameters are free. But you can also
decide to fix some of them or make them covarying. By default all the
parameters are free but you can change the definition of each
parameter with the keywords: ``amp_def``, ``pos_def``, ``fwhm_def``
and ``sigma_def``. If the FWHM is fixed then you will pass the option
``fwhm_def='fixed'`` to the fitting method.

Let's start with classical free parameters. Once the behaviour of the
parameters is defined you may want to give it a good initial guess
value (especially for the wavenumber) and start fitting. The initial
guess value can be given with the keywords : ``amp_guess``,
``pos_guess``, ``fwhm_guess`` and ``sigma_guess``. Only the guess on
the wavenumber is necessary as the others have no real impact on the
result or, in the case of the fwhm, they are known a priori with a
good enough precision. The guess on the wavenumber is so important
that it is not an optional keyword and can be specified with the
``lines`` parameter of the fitting method.

The notion of covariation is a little more complex but is certainly
the most useful. two lines can share the same broadening. In this case
the broadening parameter of both lines must be replaced with one
single parameter. You can define the covarying parameter by tagging
them with the same symbol (a string or a number). let's say you have
three lines (line0, line1, line2), you can group the broadening of
line0 and line2 by passing to the fitting function the keyword
``sigma_def=('1','2','1')``. The real broadening of the lines used to
model the spectrum will be a function of the initial guess value of
the broadening of both lines (0 km/s by default) which will be fixed
during the fit and the covarying value which is a free parameter.

You can also group the lines with the same velocity. In this case, the
base parameter is the wavenumber of the lines and the covarying
parameter is a velocity. To group the lines having the same velocity
(e.g. line0 and line1 in the example) you must pass the keyword
``pos_def=('1','1','2')``. The real wavenumber of the lines used to
model the spectrum will be a function of the lines rest-frame
wavenumber (fixed and passed as an initial guess parameter) and their
group velocity. The velocity may be substantially different from 0 and
the value of the covarying parameter must thus be given to compute a
good enough first initial wavenumber of the lines. The value of the
covarying parameter can be passed with the keywords: ``amp_cov``,
``pos_cov``, ``fwhm_cov`` and ``sigma_cov``. If we want to set an
initial velocity of 1500 km/s to the first group of lines and an
initial velocity of 3000 km/s to the second group of lines (which
contains only ``line2``) we must give one velocity per group of
velocities in the order of their appearance in the definition
(here ``pos_def=('1','1','2')``), i.e. ``pos_cov=(1500, 3000)``

If the velocities are not known, they can be estimated automatically: see
:doc:`fit_regions`.

These examples are related to the definition of the fitting parameters:

.. toctree::
   :maxdepth: 1

   getting_started.ipynb
   script_example_velocity_parameter_precision.ipynb
   script_example_fit_region.ipynb
   

.. image:: images/sky-spectrum.png
   :width: 100%
   :align: center

Uncertainties
~~~~~~~~~~~~~
	   
The uncertainties on the returned parameters are based on the
assumption that noise distribution is Gaussian and that there are not
correlated. I have checked those assumptions by analyzing the
distribution of the posterior probability on each parameter with a
Monte-Carlo-Markov-Chain algorithm and found that they are very
reasonable. The uncertainties returned by the MCMC algorithm are also
very close to the one returned by our algorithm (less than a few
percents).




  
.. _list-lines:
	
List of available lines
-----------------------

The wavelengths are in nm, in the air. They are defined in :py:class:`orb.core.Lines`.
Some lines have two names, e.g. ``[NII]6583`` and ``[NII]6584``.

============ ================
    NAME       Air Wavelength
============ ================
H15          371.1977
H14          372.1945
[OII]3726    372.6032
[OII]3727    372.6032
[OII]3729    372.8815
H13          373.4375
H12          375.0158
H11          377.0637
H10          379.7904
H9           383.5391
[NeIII]3869  386.8760
H8           388.9056
Hepsilon     397.0079
H7           397.0079
Hdelta       410.1741
H6           410.1741
Hgamma       434.0471
H5           434.0471
[OIII]4363   436.3209
Hbeta        486.1333
H4           486.1333
[OIII]4959   495.8911
[OIII]5007   500.6843
[NII]5755    575.4590
HeI5876      587.5670
[FeVII]6087  608.7000
[OI]6300     630.0304
[SIII]6312   631.2060
[NII]6548    654.8050
Halpha       656.2819
H3           656.2819
[NII]6583    658.3450
[NII]6584    658.3450
HeI6678      667.8152
[SII]6716    671.6440
[SII]6717    671.6440
[SII]6731    673.0816
HeI7065      706.5215
[ArIII]7136  713.5790
[OII]7320    731.9920
[OII]7330    733.0190
[ArIII]7751  775.1110
============ ================
