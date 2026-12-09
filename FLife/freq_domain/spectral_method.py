import numpy as np
from scipy.integrate import quad


class SpectralMethod(object):
    """Base class of the frequency-domain (spectral) fatigue-life methods.

    Every spectral method follows the same three steps [1, 2]:

    1. the load: the one-sided PSD :math:`G(f)` of a stationary Gaussian
       zero-mean process, given by a :class:`FLife.SpectralData` instance, with
       its spectral moments :math:`m_i = \\int f^i\\,G(f)\\,\\mathrm{d}f` and
       bandwidth parameters;
    2. the method: the probability density :math:`p(s)` of the cycle
       amplitudes :math:`s` and the rate of cycles :math:`\\nu`, which is where
       the methods differ;
    3. the material: the S-N curve :math:`N\\,s^k = C` and the Palmgren-Miner
       rule, which give the damage intensity

       .. math:: d = \\frac{\\nu}{C}\\int_0^\\infty s^k\\,p(s)\\,\\mathrm{d}s

       and the fatigue life :math:`T = 1/d`.

    A subclass implements :meth:`get_life` and, where the method defines one,
    :meth:`get_PDF`. Only methods that split the PSD into bands take a
    `PSD_splitting` argument; they store it with :meth:`_set_PSD_splitting`.

    References
    ----------
    [1] Janko Slavič, Matjaž Mršnik, Martin Česnik, Jaka Javh, Miha Boltežar.
        Vibration Fatigue by Spectral Methods, From Structural Dynamics to Fatigue
        Damage – Theory and Experiments, ISBN: 9780128221907, Elsevier, 2020.
    [2] Aleš Zorman and Janko Slavič and Miha Boltežar.
        Vibration fatigue by spectral methods—A review with open-source support,
        Mechanical Systems and Signal Processing, 2023,
        https://doi.org/10.1016/j.ymssp.2023.110149
    """
    def __init__(self, spectral_data):
        """Get needed values from reference object.

        :param spectral_data: Instance of class SpectralData
        """
        self.spectral_data = spectral_data

    def _set_PSD_splitting(self, PSD_splitting):
        """Store the PSD splitting of a method that splits the PSD into bands.

        :param PSD_splitting: tuple or None
            See the subclass; `None` uses the splitting of the
            :class:`FLife.SpectralData` instance.
        """
        self.PSD_splitting = PSD_splitting
        self.band_stop_indexes = self.spectral_data._get_band_stop_frequency(self.PSD_splitting)

    def get_PDF(self, s):
        """Returns cycle PDF (Probability Density Function) as a function of stress s.

        Not every method defines a cycle PDF; those that do not raise
        `NotImplementedError`.

        :param s: numpy.ndarray
            Stress vector.
        """
        raise NotImplementedError(f'Function <get_PDF> is not available for class {self.__class__.__name__:s}.')

    def get_life(self, C, k):
        """Calculate fatigue life with S-N curve parameters C, k.

        :param C: [int,float]
            S-N curve intercept [MPa**k].
        :param k: [int,float]
            S-N curve inverse slope [/].
        :return:
            Estimated fatigue life in seconds.
        :rtype: float
        """
        raise NotImplementedError(f'Function <get_life> is not implemented for class {self.__class__.__name__:s}.')

    def _damage_intensity_from_PDF(self, C, k, rate, pdf=None):
        """Damage intensity :math:`d = \\nu/C\\int_0^\\infty s^k p(s)\\,\\mathrm{d}s`.

        :param C: [int,float]
            S-N curve intercept [MPa**k].
        :param k: [int,float]
            S-N curve inverse slope [/].
        :param rate: float
            Rate of cycles :math:`\\nu` [Hz].
        :param pdf: callable, optional
            Cycle PDF :math:`p(s)`; defaults to :meth:`get_PDF`.
        :return: Damage intensity [1/s].
        :rtype: float
        """
        if pdf is None:
            pdf = self.get_PDF
        return rate / C * quad(lambda s: s**k * pdf(s), a=0, b=np.inf)[0]
