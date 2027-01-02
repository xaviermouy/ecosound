HMD QA/QC tutorial
==================

This tutorial demonstrates how to run automated quality control on
Hybrid Millidecade (HMD) passive acoustic data using
:class:`~ecosound.soundscape.hmd_qaqc.HMDQualityChecker`.

Overview
--------

The QA/QC system runs configurable tests on HMD spectral data and
outputs the detected issues as ecosound
:class:`~ecosound.core.measurement.Measurement` objects with QARTOD-style
quality flags.

The tests are:

+------+-------------------+-------------------------------------------+--------+
| Tier | Name              | What it detects                           | Flag   |
+======+===================+===========================================+========+
| T0   | Gross range       | Broadband SPL exceeding clipping level    | 4 Fail |
+------+-------------------+-------------------------------------------+--------+
| T1   | Structural        | Data gaps, zero-effort, duty-cycle issues | 4 / 9  |
+------+-------------------+-------------------------------------------+--------+
| T2   | Statistical       | Rolling-MAD outliers, flat-line channels  | 4 Fail |
+------+-------------------+-------------------------------------------+--------+
| T3   | Spectral (PCA)    | Unusual spectral shapes                   | 3 Susp |
+------+-------------------+-------------------------------------------+--------+
| T4   | Tidal flow noise  | Low-frequency noise that follows the tide | 3 Susp |
+------+-------------------+-------------------------------------------+--------+
| T5   | Level shift       | Sustained calibration drift (PELT)        | 3 Susp |
+------+-------------------+-------------------------------------------+--------+
| T6   | Rolling variance  | Flat periods in single bands              | 4 Fail |
+------+-------------------+-------------------------------------------+--------+
| T7   | Electronic noise  | Raised noise floor at 10 Hz and 20 kHz    | 4 Fail |
+------+-------------------+-------------------------------------------+--------+

T5 and T6 are off by default.  T5 flags most of a typical deployment, because
natural changes in ambient level look like level shifts.

T4 and T7 need no tuning between sites: they compare each deployment with its
own quietest periods.  Some limits follow from that:

* Run one deployment at a time.
* Noise that is present during the whole deployment is not found.
* T7 misses electronic noise in recordings that are on for less than half of
  the time, such as 10 minutes every 30 minutes.
* T4 reports nothing unless at least 10 events reach 100 Hz and follow the
  12.4 h or 6.2 h tidal cycle, so it needs records of several days.

To also flag weaker tidal noise that stays below 100 Hz, lower
``tidal_min_reach_hz`` (``--tidal-min-reach`` on the command line).

The tests expect one spectrum per minute and the full frequency range.  With a
narrow ``freq_range``, T7 is skipped and the other tests are less reliable.


Loading HMD data
----------------

Start by loading data with the :class:`~ecosound.soundscape.hmd.HMD` class:

.. code-block:: python

   from ecosound.soundscape.hmd import HMD

   hmd = HMD(use_dask=False)
   hmd.load_nc_files(r"C:\data\deployment_01\nc")

Files can also be read from an S3 bucket.  Credentials come from the usual AWS
environment variables, files or role:

.. code-block:: python

   hmd.load_nc_files("s3://my-bucket/deployment_01/nc")

   # Public bucket, without credentials
   hmd.load_nc_files("s3://my-bucket/deployment_01/nc",
                     storage_options={"anon": True})

All data are loaded in memory for the tests.  Allow about four times the size
of the uncompressed spectra.


Basic QA/QC run
---------------

Create a checker, run all tests, and view the summary:

.. code-block:: python

   from ecosound.soundscape.hmd_qaqc import HMDQualityChecker

   qc = HMDQualityChecker(hmd, sensitivity=2)
   qc.run()
   qc.summary()

Sample output::

   ======================================================================
   QA/QC Summary
   ======================================================================

   Per-test detections: 3
   test_name
   electronic_noise    1
   pca_spectral        1
   zero_effort         1

   Merged events: 3

   By issue type:
   issue_type
   electronic_noise    1
   no_data             1
   spectral_anomaly    1

   By flag:
     3 (Suspect): 1
     4 (Fail): 2

   Time range: 2024-01-01 00:00:00 -> 2024-01-12 14:58:00
   Total flagged time: 4665 min (21.6% of record)


Exporting results
-----------------

Export as an ecosound Measurement (recommended):

.. code-block:: python

   # Cross-test merged events (default)
   meas = qc.to_measurement()

   # Save to NetCDF or CSV
   meas.to_netcdf("qc_events.nc")
   meas.to_csv("qc_events.csv")

   # Inspect the DataFrame
   print(meas.data[['time_min_date', 'time_max_date',
                     'label_class', 'label_subclass',
                     'comment', 'test_name', 'issue_type',
                     'severity']])

The Measurement object contains:

- **Standard Annotation columns**: ``time_min_date``, ``time_max_date``,
  ``frequency_min``, ``frequency_max``, ``label_class`` (``"QCEvent"``),
  ``label_subclass`` (QARTOD flag as string), ``comment`` (test names),
  ``confidence``.
- **QC-specific measurement columns**: ``test_name``, ``issue_type``,
  ``severity``, ``severity_unit``, ``description``.

To get the per-test (unmerged) detections instead:

.. code-block:: python

   per_test = qc.to_measurement(merged=False)

Or export a plain DataFrame / CSV:

.. code-block:: python

   df = qc.to_dataframe()
   qc.to_csv("qc_events.csv")


QC visualization
-----------------

Generate a three-panel overview figure:

.. code-block:: python

   qc.plot_overview(
       db_range=(30, 115),
       save_path="qc_overview.png",
   )

The figure shows:

1. **LTSA** with merged event boxes overlaid (orange = Suspect,
   red = Fail, gray = Missing).
2. **Decidecade band time series** (selection of 6 bands).
3. **Per-test event timeline** colored by flag.


Command line
------------

The same checks can be run without writing Python:

.. code-block:: bash

   ecosound qaqc run ./nc_files -o ./results
   ecosound qaqc run s3://my-bucket/deployment_01/nc -o ./results

   # Draw saved events, alone or on the spectrogram of the HMD files
   ecosound qaqc plot ./results/qc_merged.nc -o events.png
   ecosound qaqc plot ./results/qc_merged.nc --hmd ./nc_files -o events.png

Add ``--anon`` for a public bucket.  See ``ecosound qaqc run --help`` for all
options.


Tuning sensitivity
------------------

The ``sensitivity`` parameter controls the MAD threshold and flat-line
detection for T2 and T3:

+-------------+-------+---------------------+
| Sensitivity | MAD k | Min variance factor |
+=============+=======+=====================+
| 1           | 10.0  | 0.03 (permissive)   |
+-------------+-------+---------------------+
| 2           | 7.0   | 0.05 (balanced)     |
+-------------+-------+---------------------+
| 3           | 5.0   | 0.08 (strict)       |
+-------------+-------+---------------------+

The level-shift detector (T5) can be tuned independently:

+-------------------------------+--------------------+
| ``level_shift_sensitivity``   | Offset threshold   |
+===============================+====================+
| 1                             | 10.0 dB            |
+-------------------------------+--------------------+
| 2                             |  6.0 dB            |
+-------------------------------+--------------------+
| 3                             |  4.0 dB            |
+-------------------------------+--------------------+

Example -- add a permissive level-shift test:

.. code-block:: python

   qc = HMDQualityChecker(
       hmd,
       sensitivity=2,
       run_t5=True,
       level_shift_sensitivity=1,
   )
   qc.run()


Enabling / disabling tests
--------------------------

Each test can be toggled individually:

.. code-block:: python

   qc = HMDQualityChecker(
       hmd,
       run_t0=True,
       run_t1=True,
       run_t2=True,
       run_t3=False,              # skip PCA test
       detect_tidal_noise=False,  # skip tidal flow noise (T4)
       run_t5=True,               # add level shift (off by default)
       run_t7=True,               # electronic noise
   )
   qc.run()


Decidecade bands from HMD
--------------------------

The HMD class now has built-in decidecade band integration:

.. code-block:: python

   # Get decidecade band definitions
   bands = HMD.decidecade_bands(fmin=20, fmax=20000)
   print(f"{len(bands)} bands")
   print(f"First: {bands[0]}")   # (center, lower, upper)

   # Integrate loaded HMD data into decidecade bands
   dd = hmd.extract_decidecade_levels()
   print(dd)  # xarray.Dataset with one DataArray per band

   # Access a specific band
   ts_125 = dd['125Hz']


QARTOD flag reference
---------------------

+------+------------------+------------------------------+
| Flag | Meaning          | Used by                      |
+======+==================+==============================+
| 1    | Pass             | (unflagged data)             |
+------+------------------+------------------------------+
| 3    | Suspect          | T3, T4, T5                   |
+------+------------------+------------------------------+
| 4    | Fail             | T0, T1, T2, T6, T7           |
+------+------------------+------------------------------+
| 9    | Missing          | T1 (data gaps)               |
+------+------------------+------------------------------+


Complete QA/QC workflow
-----------------------

.. code-block:: python

   from ecosound.soundscape.hmd import HMD
   from ecosound.soundscape.hmd_qaqc import HMDQualityChecker

   # 1. Load data
   hmd = HMD(use_dask=False)
   hmd.load_nc_files(r"C:\data\deployment_01\nc")

   # 2. Run QA/QC
   qc = HMDQualityChecker(hmd)
   qc.run()

   # 3. Review results
   qc.summary()
   qc.plot_overview(save_path="qc_overview.png")

   # 4. Export as Measurement
   meas = qc.to_measurement()
   meas.to_netcdf("qc_events.nc")

   # 5. Export per-test detections
   per_test = qc.to_measurement(merged=False)
   per_test.to_csv("qc_per_test.csv")

   # 6. Reload later
   from ecosound.core.measurement import Measurement
   meas2 = Measurement()
   meas2.from_netcdf("qc_events.nc")
   print(meas2.data)
