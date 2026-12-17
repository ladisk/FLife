import numpy as np
import pytest
import sys, os
my_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, my_path + '/../')
import FLife


def _history_with_mean(sigma_m, seed=7):
    """A stationary Gaussian zero-mean history plus a constant mean.

    Random-phase synthesis from a flat one-sided PSD on 20-30 Hz with unit
    variance (deterministic for a given seed), so both the time-domain and the
    frequency-domain estimate see exactly the same process.
    """
    fs = 1024.
    T = 128.
    N = int(T * fs)
    f = np.fft.rfftfreq(N, 1. / fs)
    df = f[1] - f[0]
    G = np.where((f >= 20.) & (f <= 30.), 1. / (30. - 20.), 0.)
    amps = np.sqrt(2. * G * df)
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0., 2. * np.pi, f.size)
    X = np.zeros(f.size, dtype=complex)
    mask = amps > 0
    X[mask] = (N / 2.) * amps[mask] * np.exp(1j * phases[mask])
    s = np.fft.irfft(X, n=N)
    return sigma_m + s, fs


def test_mean_stress_factor_formulas():
    # sigma_m = 0: no correction, for every method.
    for method in ('Goodman', 'Gerber', 'Morrow'):
        assert FLife.mean_stress_factor(0., correction=method, Su=1000., sigma_f=1200.) == 1.
    # Goodman: K = 1 / (1 - sigma_m / Su)
    assert FLife.mean_stress_factor(100., correction='Goodman', Su=1000.) == pytest.approx(1. / 0.9)
    # Gerber: K = 1 / (1 - (sigma_m / Su)**2)
    assert FLife.mean_stress_factor(100., correction='Gerber', Su=1000.) == pytest.approx(1. / 0.99)
    # Morrow: K = 1 / (1 - sigma_m / sigma_f)
    assert FLife.mean_stress_factor(100., correction='Morrow', sigma_f=1200.) == pytest.approx(1. / (1. - 100. / 1200.))
    # Gerber is gentler than Goodman for the same sigma_m > 0.
    assert (FLife.mean_stress_factor(100., correction='Gerber', Su=1000.)
            < FLife.mean_stress_factor(100., correction='Goodman', Su=1000.))


def test_mean_stress_factor_compressive_mean_is_clamped():
    # No benefit is taken from a compressive mean stress: K(sigma_m < 0) = 1.
    for method, kw in (('Goodman', {'Su': 1000.}), ('Gerber', {'Su': 1000.}), ('Morrow', {'sigma_f': 1200.})):
        assert FLife.mean_stress_factor(-100., correction=method, **kw) == 1.


def test_mean_stress_factor_validation():
    with pytest.raises(ValueError, match='Goodman'):
        FLife.mean_stress_factor(100., correction='Walker', Su=1000.)
    with pytest.raises(ValueError, match='Su'):
        FLife.mean_stress_factor(100., correction='Goodman')
    with pytest.raises(ValueError, match='Su'):
        FLife.mean_stress_factor(100., correction='Gerber')
    with pytest.raises(ValueError, match='sigma_f'):
        FLife.mean_stress_factor(100., correction='Morrow')
    with pytest.raises(ValueError, match='Su'):
        FLife.mean_stress_factor(100., correction='Goodman', Su=0.)
    with pytest.raises(ValueError, match='Su'):
        FLife.mean_stress_factor(100., correction='Goodman', Su=100.)
    with pytest.raises(ValueError, match='sigma_f'):
        FLife.mean_stress_factor(100., correction='Morrow', sigma_f=100.)


def test_spectral_data_mean_stress_validation():
    x, fs = _history_with_mean(100.)
    with pytest.raises(ValueError, match='mean_stress'):
        FLife.SpectralData(input={'time_history': x, 'dt': 1. / fs}, mean_stress_correction='Goodman', Su=1000.)
    with pytest.raises(ValueError, match='mean_stress'):
        FLife.SpectralData(input={'time_history': x, 'dt': 1. / fs}, mean_stress=100.)
    with pytest.raises(ValueError, match='Su'):
        FLife.SpectralData(input={'time_history': x, 'dt': 1. / fs}, mean_stress=100., mean_stress_correction='Goodman')


def test_moments_carry_the_correction_psd_does_not():
    sigma_m, Su = 100., 1000.
    x, fs = _history_with_mean(sigma_m)
    kwargs = {'time_history': x, 'dt': 1. / fs}
    sd_plain = FLife.SpectralData(input=kwargs)
    sd_corr = FLife.SpectralData(input=kwargs, mean_stress=sigma_m, mean_stress_correction='Goodman', Su=Su)
    K = FLife.mean_stress_factor(sigma_m, correction='Goodman', Su=Su)
    # psd, the generated time history and anything else that reads psd keep
    # seeing the zero-mean process.
    np.testing.assert_allclose(sd_corr.psd, sd_plain.psd)
    assert sd_corr.mean_stress == sigma_m
    assert sd_corr.mean_stress_correction == 'Goodman'
    # only the moments scale, by K**2 (G_T = K**2 G, moments are linear in G).
    np.testing.assert_allclose(sd_corr.moments, sd_plain.moments * K**2)
    # get_spectral_moments keeps returning the zero-mean moments.
    np.testing.assert_allclose(sd_corr.get_spectral_moments(), sd_plain.get_spectral_moments())


def test_life_scales_exactly_by_K_to_minus_k():
    # With every moment scaled by K**2 every amplitude scales by K, so under
    # the Basquin curve N * sigma_a**k = C the damage scales by K**k and the
    # life by K**-k, method by method.
    sigma_m, Su, k = 100., 1000., 3.
    x, fs = _history_with_mean(sigma_m)
    kwargs = {'time_history': x, 'dt': 1. / fs}
    sd_plain = FLife.SpectralData(input=kwargs)
    sd_corr = FLife.SpectralData(input=kwargs, mean_stress=sigma_m, mean_stress_correction='Goodman', Su=Su)
    K = FLife.mean_stress_factor(sigma_m, correction='Goodman', Su=Su)
    C = 1.0e12  # MPa**k
    for method in (FLife.Dirlik, FLife.Narrowband, FLife.TovoBenasciutti, FLife.WirschingLight):
        T_plain = method(sd_plain).get_life(C, k)
        T_corr = method(sd_corr).get_life(C, k)
        assert T_corr == pytest.approx(T_plain * K**(-k), rel=1e-6), method.__name__


def test_corrected_dirlik_agrees_with_rainflow_time_domain():
    # The maintainer's cross-check (#80): start from a time history with a
    # nonzero mean, then compare (a) the time domain - rainflow with a
    # cycle-by-cycle Goodman correction - against (b) the frequency domain -
    # Dirlik on the corrected moments. The two agree within the usual
    # statistical tolerance, and both mean-stress estimates shorten the life
    # against their uncorrected versions.
    sigma_m, Su = 100., 1000.
    C, k = 1.0e12, 3.  # MPa**k, Basquin
    x, fs = _history_with_mean(sigma_m)
    kwargs = {'time_history': x, 'dt': 1. / fs}
    sd_plain = FLife.SpectralData(input=kwargs)
    sd_corr = FLife.SpectralData(input=kwargs, mean_stress=sigma_m, mean_stress_correction='Goodman', Su=Su)

    T_rf_corr = FLife.Rainflow(sd_plain).get_life(C, k, Su=Su)
    T_rf_plain = FLife.Rainflow(sd_plain).get_life(C, k)
    T_dirlik_corr = FLife.Dirlik(sd_corr).get_life(C, k)
    T_dirlik_plain = FLife.Dirlik(sd_plain).get_life(C, k)

    # The correction shortens the life in both domains.
    assert T_rf_corr < T_rf_plain
    assert T_dirlik_corr < T_dirlik_plain
    # Frequency domain (corrected) vs time domain (cycle-by-cycle corrected).
    ratio = T_dirlik_corr / T_rf_corr
    print(f'Dirlik(corrected)/Rainflow(Goodman) = {ratio:.3f}')
    assert 0.7 < ratio < 1.4
