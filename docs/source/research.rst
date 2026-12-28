Research guide
==============

Where to find the adaptations
-----------------------------

* :doc:`fuzzy` traces the triangular similarity calculation to F-SONIA
  and explains how to work with measurements that lack repeated readings.
* :doc:`dynamic` traces hidden feedback to DSIA and specifies the
  context update used here. Compare output feedback in DSMIA below.
* :doc:`pareto` applies a separate optimization method, NSGA-II, to
  the choice of which SONIA nodes to use. The original NSGA-II paper
  predates SONIA and makes no claims about this architecture.

What came from the original SONIA?
----------------------------------

Widyanto, Nobuhara, Kawamoto, Hirota and Kusumoputro (2005),
`Improving recognition and generalization capability of back-propagation
NN using a self-organized network inspired by immune algorithm (SONIA)
<https://doi.org/10.1016/j.asoc.2004.10.008>`_, Applied Soft Computing
6(1), 72–84.

Start with the distinction between B-cell construction, which covers
observed patterns, and mutation, which inserts artificial units in gaps.
In the first example, inspect the center with zero training hits.
The authors discuss Kohonen's learning vector quantization and adaptive
resonance theory in their introduction. The available text does not
establish that SONIA uses a Kohonen lattice.

`Thieu Nguyen's thesis code
<https://github.com/thieu1995/code_master_thesis/tree/38eecb7c59888abed4fe0e54ec84d20e3232b966>`_
separates ImmuneInspiration and SomInspiration in
``utils/ClusterUtil/algorithm/immune.py``. Compare their winner updates
and the mutation pass in ``utils/ClusterUtil/root_cluster.py``.
The :doc:`methods` guide lists the adaptations in IMAINET.

Where does SOM enter?
---------------------

Kohonen (1982), `Self-organized formation of topologically correct feature
maps <https://doi.org/10.1007/BF00337288>`_, Biological Cybernetics 43,
59–69, introduces a topological ordering of units.
When two units are close in the input space, their prototypes are similar.
When they are close on a map, their grid coordinates are similar.
These properties need not agree initially.

In IMAINET, SomSsnnTransformer moves nearby prototypes during growth
based on their distances from the winner in input space.
GridSoniaTransformer is a new combination of SONIA and batch map learning.
It first grows and mutates the layer. The resulting width determines a
near-square grid in creation order, with a possibly incomplete final row.
Each epoch assigns training inputs to their nearest prototype, then updates
each prototype to the weighted mean of samples. A sample's weight depends
on grid distance from its winning cell. The Gaussian radius shrinks
geometrically. Width stays fixed during this phase. This is an experimental
extension, independent of the original paper's historical claims.

.. image:: sonia_map.png
   :alt: Adjacent grid cells connected before and after learning on two moons

Papers that cite SONIA directly
-------------------------------

* Al-Jumeily and Hussain (2015), `The performance of immune-based neural
  network with financial time series prediction
  <https://doi.org/10.1080/23311916.2014.985005>`_, Cogent Engineering.
  The `open paper
  <https://researchonline.ljmu.ac.uk/id/eprint/1869/1/Cogent%20engineering.pdf>`_
  attributes the hidden-layer design to Widyanto et al. See Figure 2 and
  the bibliography. The lagged example uses a synthetic periodic signal
  to teach chronological evaluation.
* Hussain, Al-Jumeily and Al-Askar (2015), `The Application of Dynamic
  Self-organised Multilayer network Inspired by the Immune Algorithm for
  Weather Signals Forecast
  <https://researchonline.ljmu.ac.uk/id/eprint/1766/1/211.pdf>`_.
  Section II reviews SONIA, reference 12 is the original article and
  section III describes Jordan-style output feedback in DSMIA.

FeedbackSsnnRegressor borrows the previous-output connection. It trains
the wrapped regressor on the current covariates and the previous observed
target, a technique called teacher forcing. At forecast time it starts
with the last observed training target and feeds each prediction back.
This differs from training a recurrent model end to end. Forecast errors
can accumulate. Use one ordered sequence per fit, future covariates known
at the forecast origin and a scorer that calls forecast. The examples
show expanding-window evaluation. Disable the wrapped model's internal
validation split to avoid validating on teacher-forced rows.

Fuzzy similarity
----------------

Widyanto et al. (2006), `A fuzzy-similarity-based self-organized network
inspired by immune algorithm for three-mixture-fragrance recognition
<https://doi.org/10.1109/TIE.2005.862212>`_, IEEE Transactions on
Industrial Electronics 53(1), 313–321. F-SONIA explores fuzzy similarity
for odor discrimination. See :doc:`fuzzy` for the intersection formula,
the input layout and the distinction between measured triangles and
assumed spread.
