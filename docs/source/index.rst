IMAINET 1.0.0
=============

An Immune Algorithm-Inspired Neural Network Framework for Machine Learning

IMAINET learns a variable set of hidden units and maps their responses to
class labels or continuous targets. Install a checkout with
``python -m pip install .`` on Python 3.8 or newer.

Research and implementation at a glance
---------------------------------------

Each guide includes the source paper, the design choices specific to this
library, a figure and runnable Python. These are research adaptations.
The examples use local or simulated data.

.. list-table::
   :header-rows: 1
   :widths: 23 34 43

   * - Guide
     - From the literature
     - IMAINET design
   * - :doc:`fuzzy`
     - Widyanto et al. (2006). Triangular sets and maximum intersection heights.
     - Grow on peaks, accept individual readings with assumed spread and reuse different trainers.
   * - :doc:`dynamic`
     - Hussain et al. (2018). Feed the previous hidden response into each unit.
     - Freeze input prototypes, learn context by batch averages and fit ridge.
   * - :doc:`pareto`
     - Deb et al. (2002). Nondominated sorting, crowding and elitist survival.
     - Search binary SONIA masks, retain a validation archive and select by node budget.

.. toctree::
   :maxdepth: 2

   research
   fuzzy
   dynamic
   pareto
   methods
   training
   benchmark
   examples
   api

Research lineage
----------------

* Widyanto et al., `SONIA (2005) <https://doi.org/10.1016/j.asoc.2004.10.008>`_
* Thieu Nguyen, `master's thesis implementation <https://github.com/thieu1995/code_master_thesis>`_
* Related packages `MetaPerceptron <https://github.com/thieu1995/MetaPerceptron>`_
  and `EvoRBF <https://github.com/thieu1995/EvoRBF>`_
