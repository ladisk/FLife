import inspect

import numpy as np
import pytest

import FLife
from FLife.freq_domain import SpectralMethod


F = np.arange(0, 512, 0.25)
# bimodal PSD, so that the band-splitting methods have two bands to work with
PSD = 30.**2 * (np.where((F >= 20) & (F <= 30), 1., 0.) + np.where((F >= 150) & (F <= 170), .5, 0.))

METHODS = sorted(
    (cls for name, cls in vars(FLife.freq_domain).items()
     if inspect.isclass(cls) and issubclass(cls, SpectralMethod) and cls is not SpectralMethod),
    key=lambda cls: cls.__name__)

NO_PDF = {'Alpha075', 'BandsMethod', 'FuCebon', 'GaoMoan', 'HuangMoan', 'JiaoMoan', 'Lotsberg',
          'Low', 'Low2014', 'ModifiedFuCebon', 'OrtizChen', 'SakaiOkamura', 'SingleMoment',
          'WirschingLight'}


def _sd(scale=1.):
    return FLife.SpectralData(input={'PSD': scale * PSD, 'f': F})


def test_every_frequency_domain_class_is_a_spectral_method():
    classes = [cls for cls in vars(FLife.freq_domain).values() if inspect.isclass(cls)]
    assert len(METHODS) == len(classes) - 1 == 20
    for cls in classes:
        assert issubclass(cls, SpectralMethod), cls.__name__
        assert getattr(FLife, cls.__name__) is cls


@pytest.mark.parametrize('cls', METHODS, ids=lambda cls: cls.__name__)
def test_methods_keep_the_spectral_data(cls):
    sd = _sd()
    assert cls(sd).spectral_data is sd


@pytest.mark.filterwarnings('ignore::UserWarning')
@pytest.mark.parametrize('cls', METHODS, ids=lambda cls: cls.__name__)
def test_life_scales_with_the_psd(cls):
    # Every method is homogeneous in the scale of the PSD: G -> K**2 G scales
    # each cycle amplitude by K, so under N s**k = C the life scales by K**-k.
    # A correction applied as a factor on the damage (e.g. a constant mean
    # stress) is therefore the same for every method.
    K, C, k = 1.25, 1e12, 3
    T = cls(_sd()).get_life(C, k)
    T_K = cls(_sd(K**2)).get_life(C, k)
    assert T_K == pytest.approx(T * K**-k, rel=1e-9)


@pytest.mark.parametrize('cls', [cls for cls in METHODS if cls.__name__ in NO_PDF],
                         ids=lambda cls: cls.__name__)
def test_methods_without_pdf_raise(cls):
    method = cls(_sd())
    with pytest.raises(NotImplementedError, match=cls.__name__):
        method.get_PDF(np.linspace(0, 100, 5))
    # NotImplementedError is an Exception: code that caught Exception still works.
    with pytest.raises(Exception):
        method.get_PDF(np.linspace(0, 100, 5))


@pytest.mark.parametrize('cls', [cls for cls in METHODS if cls.__name__ not in NO_PDF],
                         ids=lambda cls: cls.__name__)
def test_methods_with_pdf_return_one(cls):
    pdf = cls(_sd()).get_PDF(np.linspace(0, 100, 5))
    assert np.all(np.isfinite(pdf))


def test_base_class_requires_get_life():
    with pytest.raises(NotImplementedError):
        SpectralMethod(_sd()).get_life(1e12, 3)
