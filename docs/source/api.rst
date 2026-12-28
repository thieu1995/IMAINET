API reference
=============

Import all public classes directly from ``imainet``. Parameters are
available through ``get_params`` and ``set_params``. Supply an explicit
encoder instance to tune nested options with ``encoder__max_nodes`` on
trainers that accept one. Dynamic SSNN takes its growth parameters directly.
Use ``max_nodes`` on Dynamic SSNN and ``regressor__alpha`` on a feedback
model wrapping an explicit ridge regressor.

.. automodule:: imainet
   :members:
   :imported-members:
   :inherited-members: BaseEstimator
   :exclude-members: get_metadata_routing, set_score_request, set_output, fit_transform, score
