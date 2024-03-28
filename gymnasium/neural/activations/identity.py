from gymnasium.differentiable import Differentiable

class Identity(Differentiable):
    """
    An identity activation function
    - f(x) = x
    - f'(x) = 1
    """

    @classmethod
    def compute(cls, x):
        """
        Parameters
        ----------
        cls
        x: np.ndarray

        Returns
        -------
        np.ndarray
        """
        return x
    
    compute_vector = classmethod(compute)


Linear = Identity

