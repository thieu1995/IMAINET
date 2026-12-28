"""Self-Structure Neural Network variants from the master's thesis."""

from .features import SoniaTransformer


class ImmuneSsnnTransformer(SoniaTransformer):
    """Grow units by immune stimulation alone, without artificial boundary or gap units."""

    def __init__(
        self,
        stimulation_level=0.25,
        positive_number=0.15,
        max_nodes=50,
        activation="gaussian",
        scaling="minmax",
        random_state=None,
    ):
        super().__init__(
            stimulation_level=stimulation_level,
            positive_number=positive_number,
            max_nodes=max_nodes,
            activation=activation,
            scaling=scaling,
            mutation=None,
            random_state=random_state,
        )
