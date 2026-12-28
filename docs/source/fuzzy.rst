Fuzzy SONIA
===========

**Use this when** the spread of repeated measurements matters. Pass a
``FuzzySoniaTransformer`` to an IMAINET trainer or a scikit-learn pipeline.
The transformer learns from the inputs alone. Labels enter the readout.

What comes from F-SONIA
-----------------------

Widyanto et al., `IEEE Transactions on Industrial Electronics 53(1),
313–321 (2006) <https://doi.org/10.1109/TIE.2005.862212>`_, section III,
equations (3), (5) and (6), describe the following operations.

* For each measurement event and each sensor, represent repeated readings
  by a triangular fuzzy number. The vertices are minimum, arithmetic mean
  and maximum. The middle vertex has membership one.
* Represent a unit's sensor by averaging each vertex over the events
  assigned to that unit.
* Measure the maximum of the pointwise minimum of the two membership
  functions. Average those intersection heights across sensors.

For triangles (a,b,c) and (l,p,r) with b < p, their facing slopes have
combined width w = (c-b) + (p-l). Their intersection height is
max(0, 1 - (p-b)/w). Exchange the triangles if p < b. Equal peaks give
one even for point supports. Unequal peaks with zero facing width give
zero. These conventions also handle constant sensor channels.

A query (2,3,4) and prototype (0,2,4) have similarity 2/3. Replacing
the query by (1,3,5) raises it to 3/4 even though its mean is unchanged.
This is the distinction that a distance between the two means misses.

.. image:: fuzzy_overlap.png
   :alt: Same measurement peak, wider support raises the intersection height from 0.667 to 0.750

What IMAINET chooses
--------------------

* Set ``input_format="triangular"`` for the measurement representation.
  Each row packs consecutive triples, one per sensor. Fit one min-max
  map per sensor across all its training vertices. Independently scaling
  each column of a triple could reverse its ordering. Use ``scaling=None``
  if all three coordinates already share an appropriate scale.
* For ordinary numeric tables the default ``input_format="crisp"``
  creates (x-spread, x, x+spread) in scaled units. This is assumed
  uncertainty. It does not recover the variability of repeated readings.
  Triangles can extend outside the observed range.
* Construction uses the existing SONIA algorithm on peaks with Euclidean
  distances. We form one final nearest-center partition and then average
  the assigned triangles. ``counts_`` describes that partition.
  ``centers_`` contains the averaged peaks. ``triangles_`` has shape
  (units, sensors, 3). Mutation is off by default. An empty unit gets
  symmetric support around its constructed center using ``spread``.
* Transform uses fuzzy matching with all units. Values lie in [0,1] and
  do not sum to one. The selected trainer standardizes these features and
  fits its own output. The example uses ridge on synthetic sensors.
  It does not reproduce the original fragrance dataset, logistic output
  training or reported accuracy.

Run the tutorial
----------------

Run ``python examples/fuzzy_sonia.py --plot overlap.png`` from the checkout. First verify
the two overlap values. Then vary the number of repeated readings and
inspect how the prototype supports change.

.. literalinclude:: ../../examples/fuzzy_sonia.py
   :language: python
