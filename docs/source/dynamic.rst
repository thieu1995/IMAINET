Dynamic SSNN
============

**Use this when** the response to the same input can differ depending
on what came before. Fit one ordered sequence at a time. Both
``DynamicSsnnRegressor`` and ``DynamicSsnnClassifier`` learn a hidden
state. Only the regressor offers the ``forecast`` alias.

Origin of the memory term
-------------------------

Hussain et al., `Big Data Research 14, 81–92 (2018)
<https://doi.org/10.1016/j.bdr.2018.04.002>`_, distinguish DSMIA
(output feedback) from DSIA (hidden feedback). Read page 21 of the
`accepted manuscript
<https://researchonline.ljmu.ac.uk/id/eprint/8557/1/DSIA_disable%20endnote.pdf#page=21>`_,
especially equations (15)–(20). DSIA combines a distance to the external
input with a distance to a previous hidden response. The smallest combined
distance determines the winning unit. For broader context, see Elman's
`Finding Structure in Time <https://doi.org/10.1207/s15516709cog1402_1>`_.

Use ``FeedbackSsnnRegressor`` for the earlier, output-based approach.
It uses observed targets during training and predicted targets during
rollout. Dynamic SSNN feeds back hidden responses only. It can therefore
build its state without previous labels.

IMAINET's learning rule
-----------------------

This is an adaptation. The accepted manuscript prints the same input
update twice in equations (19) and (20). The following explicit batch
rule is our design. We do not claim to reproduce those updates or the
published weather experiments.

1. Grow a SONIA layer on training inputs and freeze its centers. Its
   width adapts during fit. No new units are added while forecasting.
2. Initialize the context center of each unit to zero. Start each of
   ``context_epochs`` passes with a zero hidden state. For unit j, compute
   the Euclidean input distance to its center plus ``context_weight``
   times the absolute difference between its previous response and its
   context center. Apply the bipolar sigmoid ``tanh(distance / 2)``.
   We fix the external input coefficient at one and use no additional
   distance nonlinearity.
3. At each step collect the winning unit's *previous* response. At the end
   of a pass replace each context center by its collected mean. Units
   without wins keep their old centers. Inspect ``context_centers_``.
4. Replay the sequence with those fixed parameters. Standardize the
   resulting columns and fit ridge with penalty ``alpha``. Store the
   final response vector as ``last_state_``. The classifier fits one-hot
   labels and applies softmax. No backpropagation through time is used.

Setting ``context_weight=0`` removes dependence on history. High weights
can saturate the activation. Compare alternative values using validation
blocks of the intended horizon.

Which prediction method?
------------------------

.. list-table::
   :header-rows: 1

   * - Call
     - Interpretation
   * - ``predict(X)`` or classifier ``predict_proba(X)``
     - Independent next steps, all from the training tail.
   * - ``predict_sequence(X)``
     - One ordered continuation. The first row uses the training tail.
   * - ``predict_sequence(X, reset=True)``
     - One new sequence with zero initial context.
   * - ``predict_proba_sequence(X)``
     - Ordered classification probabilities in ``classes_`` order.

Each call leaves the fitted state unchanged. Pass an entire contiguous
trajectory in one call. Use known future covariates, or supply measurements
as they become available. Standard sklearn scores call ``predict``, so
the tutorial supplies a sequence scorer. Expanding folds keep time order.
With gaps, include the missing intermediate inputs in the rollout before
scoring. Do not concatenate unrelated trajectories.

Run the tutorial
----------------

Run ``python examples/dynamic_ssnn.py --plot context.png``. The synthetic system depends on
the previous control setting. Compare zero context with the nonzero
settings on the same folds before looking at the last 60 observations.

.. image:: dynamic_context.png
   :alt: Intermediate context weights improve validation MAE on the simulated process

In this simulated system the weight of 1 performed best among the four
values tried. The value 2 gave larger errors. Tune the context weight
for the actual process and sampling interval.

.. literalinclude:: ../../examples/dynamic_ssnn.py
   :language: python
