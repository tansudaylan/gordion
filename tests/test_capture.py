"""Regression tests for the Asteria-compatible capture-rate implementation."""

from decimal import Decimal, localcontext

import numpy as np
import pytest
import subprocess
import sys

from gordion.bodies import (
    EARTH_RADIUS_M,
    JUPITER_MASS_KG,
    JUPITER_RADIUS_M,
    two_layer_exoplanet,
)
from gordion import evolve_capture_annihilation
from gordion.capture import AsteriaCapture, CaptureModel, NuclearSpecies, _capture_probability


JUPITER_RADIUS_M = 7.0e7  # [m]
JUPITER_MASS_KG = 1.898e27  # [kg]
HALO_DENSITY_GEV_CM3 = 0.4  # [GeV/cm^3]
HALO_SPEED_M_S = 270000.0  # [m/s]


def test_capture_annihilation_evolution_matches_analytic_solution():
    capture_rate_per_second = 4.0  # [s^-1]
    annihilation_coefficient_per_second = 0.25  # [s^-1]
    age_s = 2.0  # [s]
    result = evolve_capture_annihilation(
        capture_rate_per_second, annihilation_coefficient_per_second, age_s
    )
    expected_fraction = np.tanh(age_s) ** 2

    assert result.captured_particles == pytest.approx(4.0 * np.tanh(age_s))
    assert result.equilibrium_fraction == pytest.approx(expected_fraction)
    assert result.annihilation_rate_per_second == pytest.approx(
        0.5 * capture_rate_per_second * expected_fraction
    )


def test_capture_annihilation_without_annihilation_has_linear_growth():
    capture_rate_per_second = 2.0  # [s^-1]
    age_s = 3.0  # [s]
    result = evolve_capture_annihilation(capture_rate_per_second, 0.0, age_s)

    assert result.captured_particles == pytest.approx(6.0)
    assert result.annihilation_rate_per_second == 0.0
    assert result.equilibrium_fraction == 0.0
    assert np.isinf(result.equilibration_timescale_s)


@pytest.mark.parametrize('optical_depth, scatters', [(1e-200, 1), (1e-100, 2), (0.01, 1), (0.01, 2), (0.01, 5)])
def test_scatter_probability_retains_small_optical_depth(optical_depth, scatters):
    from math import exp, factorial
    from scipy.integrate import quad
    from gordion.capture import _scatter_probability

    integral = quad(lambda radius: radius**(scatters + 1) * exp(-optical_depth * radius), 0.0, 1.0)[0]
    expected = 2.0 * optical_depth**scatters * integral / factorial(scatters)
    with np.errstate(all='raise'):
        actual = _scatter_probability(optical_depth, scatters)
    assert actual == pytest.approx(expected, rel=1e-12, abs=0.0)
    assert actual > 0.0


def test_scatter_probability_is_continuous_across_small_depth_branch():
    from scipy.integrate import quad
    from scipy.special import gamma
    from gordion.capture import _scatter_probability

    scatters = 1.5
    for optical_depth in (0.099999, 0.1, 0.100001):
        integral = quad(lambda radius: radius**(scatters + 1) * np.exp(-optical_depth * radius), 0.0, 1.0)[0]
        expected = 2.0 * optical_depth**scatters * integral / gamma(scatters + 1)
        assert _scatter_probability(optical_depth, scatters) == pytest.approx(expected, rel=1e-11)


@pytest.mark.parametrize('capture,age', [
    (np.int64(2**62), np.int64(4)),
    (np.uint64(2**63), np.uint64(4)),
])
def test_capture_annihilation_linear_growth_avoids_integer_wraparound(capture, age):
    expected = float(int(capture) * int(age))  # [particles]
    with np.errstate(all='raise'):
        result = evolve_capture_annihilation(capture, 0.0, age)
    assert result.captured_particles == expected
    assert result.annihilation_rate_per_second == 0.0


def test_capture_annihilation_linear_growth_returns_unrepresentable_limit():
    with np.errstate(all='raise'):
        result = evolve_capture_annihilation(np.float64(1e308), np.float64(0.0), np.float64(2.0))

    assert np.isposinf(result.captured_particles)
    assert result.annihilation_rate_per_second == 0.0
    assert result.equilibrium_fraction == 0.0
    assert np.isposinf(result.equilibration_timescale_s)


@pytest.mark.parametrize('capture,coefficient,age', [
    (1e200, 1e-200, 1.0),
    (1e-200, 1e-200, 1e200),
    (1e200, 1e200, 1e-200),
    (1e308, 2.5e-309, 1.99),
    (1e308, 2.5e-309, 2.0),
    (1e308, 2.5e-309, 2.1),
    (1e308, 2.5e-309, 3.0),
    (np.finfo(float).smallest_subnormal, np.finfo(float).smallest_subnormal, 1e308),
])
def test_capture_annihilation_retains_representable_extreme_results(capture, coefficient, age):
    with localcontext() as context:
        context.prec = 100
        capture_decimal = Decimal.from_float(capture)
        coefficient_decimal = Decimal.from_float(coefficient)
        age_decimal = Decimal.from_float(age)
        rate = (capture_decimal * coefficient_decimal).sqrt()
        exponential = (2 * age_decimal * rate).exp()
        factor = (exponential - 1) / (exponential + 1)
        expected_population = float((capture_decimal / coefficient_decimal).sqrt() * factor)
        expected_fraction = float(factor * factor)
        expected_rate = float(Decimal('0.5') * capture_decimal * factor * factor)
        expected_timescale = float(1 / rate)

    with np.errstate(all='raise'):
        result = evolve_capture_annihilation(capture, coefficient, age)

    assert result.captured_particles == pytest.approx(expected_population, rel=1e-14, abs=0.0)
    assert result.equilibrium_fraction == pytest.approx(expected_fraction, rel=1e-14, abs=0.0)
    assert result.annihilation_rate_per_second == pytest.approx(expected_rate, rel=1e-14, abs=0.0)
    assert result.equilibration_timescale_s == pytest.approx(expected_timescale, rel=1e-14, abs=0.0)


@pytest.mark.parametrize('age', [0.0, 1e-308])
def test_capture_annihilation_short_time_with_large_equilibrium_population(age):
    capture = 1e308  # [s^-1]
    coefficient = 1e-320  # [s^-1]
    with localcontext() as context:
        context.prec = 700
        capture_decimal = Decimal.from_float(capture)
        coefficient_decimal = Decimal.from_float(coefficient)
        rate = (capture_decimal * coefficient_decimal).sqrt()
        exponential = (2 * Decimal.from_float(age) * rate).exp()
        factor = (exponential - 1) / (exponential + 1)
        expected_population = float((capture_decimal / coefficient_decimal).sqrt() * factor)
        expected_rate = float(Decimal('0.5') * capture_decimal * factor * factor)
        expected_timescale = float(1 / rate)

    with np.errstate(all='raise'):
        result = evolve_capture_annihilation(capture, coefficient, age)

    assert result.captured_particles == pytest.approx(expected_population, rel=1e-14, abs=0.0)
    assert result.annihilation_rate_per_second == expected_rate
    assert result.equilibration_timescale_s == pytest.approx(expected_timescale, rel=1e-14)
    assert result.equilibrium_fraction == 0.0


@pytest.mark.parametrize('position', [0, 1, 2])
@pytest.mark.parametrize('value', [np.ma.array(4.0, mask=True), np.complex128(4.0), 4.0 + 0.2j])
def test_capture_annihilation_rejects_hidden_or_complex_inputs_before_math(monkeypatch, position, value):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values

    parameters = [4.0, 0.25, 2.0]  # [s^-1, s^-1, s]
    parameters[position] = value
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setitem(evolve_capture_annihilation.__globals__, 'has_masked_or_complex_values', shared)

    def unexpected_math(*args, **kwargs):
        pytest.fail('Invalid population inputs reached the evolution calculation')

    monkeypatch.setattr(np, 'sqrt', unexpected_math)
    with pytest.raises(ValueError, match='unmasked real'):
        evolve_capture_annihilation(*parameters)
    assert len(shared.call_args_list) == position + 1
    assert all(call.args[0] is argument for call, argument in zip(shared.call_args_list, parameters))


@pytest.mark.parametrize('container', [float, np.float64, np.asarray, np.ma.array])
@pytest.mark.parametrize('coefficient', [0.0, 0.25])
def test_capture_annihilation_preserves_real_scalar_containers(container, coefficient, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values

    parameters = [container(4.0), container(coefficient), container(2.0)]  # [s^-1, s^-1, s]
    original_data = [np.ma.getdata(value).copy() for value in parameters]
    original_masks = [np.ma.getmaskarray(value).copy() for value in parameters]
    expected = evolve_capture_annihilation(4.0, coefficient, 2.0)
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setitem(evolve_capture_annihilation.__globals__, 'has_masked_or_complex_values', shared)
    actual = evolve_capture_annihilation(*parameters)
    assert actual == expected
    assert len(shared.call_args_list) == len(parameters)
    assert all(call.args[0] is argument for call, argument in zip(shared.call_args_list, parameters))
    for value, data, mask in zip(parameters, original_data, original_masks):
        np.testing.assert_array_equal(np.ma.getdata(value), data)
        np.testing.assert_array_equal(np.ma.getmaskarray(value), mask)


def test_capture_annihilation_matches_original_formula_for_ordinary_inputs():
    generator = np.random.default_rng(42)
    for _ in range(100):
        capture = 10.0 ** generator.uniform(-10.0, 10.0)  # [s^-1]
        coefficient = 10.0 ** generator.uniform(-10.0, 10.0)  # [s^-1]
        age = 10.0 ** generator.uniform(-8.0, 8.0)  # [s]
        timescale = 1.0 / np.sqrt(capture * coefficient)  # [s]
        factor = np.tanh(age / timescale)
        population = np.sqrt(capture / coefficient) * factor
        expected_rate = 0.5 * coefficient * population**2  # [s^-1]

        result = evolve_capture_annihilation(capture, coefficient, age)

        assert result.captured_particles == pytest.approx(population, rel=1e-13, abs=0.0)
        assert result.annihilation_rate_per_second == pytest.approx(expected_rate, rel=1e-13, abs=0.0)
        assert result.equilibrium_fraction == pytest.approx(factor**2, rel=1e-13, abs=0.0)
        assert result.equilibration_timescale_s == pytest.approx(timescale, rel=1e-13, abs=0.0)


@pytest.mark.parametrize(
    "parameters",
    ((-1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, -1.0),
     (np.nan, 1.0, 1.0)),
)
def test_capture_annihilation_rejects_invalid_inputs(parameters):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        evolve_capture_annihilation(*parameters)


@pytest.fixture
def jupiter_capture():
    return CaptureModel(((0.75, 1.0), (0.25, 4.0)))


def test_capture_runs_without_asteria():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import builtins
original_import = builtins.__import__
def block_asteria(name, *args, **kwargs):
    if name.lower().startswith('asteria'):
        raise ImportError('Asteria is unavailable')
    return original_import(name, *args, **kwargs)
builtins.__import__ = block_asteria
from gordion import CaptureModel
model = CaptureModel(((0.75, 1.0), (0.25, 4.0)))
assert model.calculate(7e7, 1.898e27, 0.4, 270000, 10, 1e-34).rate_per_second > 0
""",
        ],
        check=True,
    )


def test_legacy_capture_name_remains_compatible():
    assert AsteriaCapture is CaptureModel


@pytest.mark.parametrize('dm_mass_gev', [3.0, 1000.0])
@pytest.mark.parametrize('optical_depth', [0.5, 1.3])
@pytest.mark.parametrize('scale_from_nucleon', [False, True])
def test_weak_capture_includes_earlier_capture_events(dm_mass_gev, optical_depth, scale_from_nucleon):
    from math import exp, factorial, log, pi, sqrt
    from scipy.integrate import quad
    from gordion.capture import escape_speed

    radius_m = 6.371e6  # [m]
    mass_kg = 5.9722e24  # [kg]
    target_mass_gev = 16.0  # [GeV]
    model = CaptureModel(((1.0, target_mass_gev),))
    reference_sigma = 1e-40  # [cm^2]
    reference_depth = model.optical_depth(radius_m, mass_kg, dm_mass_gev, reference_sigma,
                                           scale_from_nucleon=scale_from_nucleon)
    sigma = reference_sigma * optical_depth / reference_depth  # [cm^2]
    escape_m_s = escape_speed(radius_m, mass_kg)
    beta = 4.0 * dm_mass_gev * target_mass_gev / (dm_mass_gev + target_mass_gev)**2
    beta_log = log(1.0 / (1.0 - beta))
    velocity_scale = HALO_SPEED_M_S**2 / 3.0  # [m^2 s^-2]
    escape_scale = (escape_m_s**2 / 2.0) / velocity_scale
    coefficients = []
    for event in range(1, 11):
        factor = (beta_log / beta)**(event - 1)
        lower = escape_scale * (factor - 1.0)
        upper = escape_scale * (factor / (1.0 - beta) - 1.0)
        integrand = lambda value: ((value + escape_scale) * (1.0 - 1.0 / beta)
                                   + escape_scale * beta_log**(event - 1) / beta**event) * exp(-value)
        coefficients.append(quad(integrand, lower, upper, epsabs=1e-16, epsrel=1e-11)[0])
    total = 0.0
    for count in range(1, 11):
        probability = quad(lambda radius: 2.0 * radius * exp(-radius * optical_depth)
                           * (radius * optical_depth)**count / factorial(count), 0.0, 1.0)[0]
        total += probability * sum(coefficients[:count])
    number_density = HALO_DENSITY_GEV_CM3 * 1e6 / dm_mass_gev
    expected = pi * radius_m**2 * number_density * sqrt(8.0 / pi) * sqrt(velocity_scale) * total
    actual = model.calculate(radius_m, mass_kg, HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S,
                             dm_mass_gev, sigma, scale_from_nucleon=scale_from_nucleon)
    assert actual.regime == 'single-scatter'
    assert actual.rate_per_second == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    ("sigma_cm2", "expected_rate"),
    (
        (1e-38, 1.3084135912028517e21),
        (1e-34, 1.2154380534286965e26),
        (1e-30, 1.6743441908017205e26),
    ),
)
def test_capture_matches_asteria_v1_jupiter_reference(jupiter_capture, sigma_cm2, expected_rate):
    result = jupiter_capture.multicapture(
        JUPITER_RADIUS_M, JUPITER_MASS_KG, HALO_DENSITY_GEV_CM3,
        HALO_SPEED_M_S, 0.94, sigma_cm2, 10.0,
    )

    assert result == pytest.approx(expected_rate, rel=3e-3)


@pytest.mark.parametrize('scale_from_nucleon', [False, True])
@pytest.mark.parametrize(('optical_depth', 'regime'), [
    (0.1, 'single-scatter'), (1.49, 'single-scatter'),
    (1.51, 'multiscatter'), (3.0, 'multiscatter'), (30.0, 'multiscatter'),
])
def test_oxygen_toy_capture_against_asteria(monkeypatch, scale_from_nucleon, optical_depth, regime):
    asteria = pytest.importorskip('asteria')
    from examples.asteria_benchmark.run import _ReferenceNumpy

    monkeypatch.setattr(asteria, 'np', _ReferenceNumpy())
    monkeypatch.setattr(asteria, 'elements', None)
    composition = ((1., 16.),)
    asteria.set_elements(composition)
    model = CaptureModel(composition)
    radius_m = 6.371e6  # [m]
    mass_kg = 5.9722e24  # [kg]
    dm_mass_gev = 100.  # [GeV]
    reference_sigma = 1.e-40  # [cm^2]
    base_depth = model.optical_depth(radius_m, mass_kg, dm_mass_gev, reference_sigma,
                                     scale_from_nucleon=scale_from_nucleon)
    sigma = reference_sigma * optical_depth / base_depth  # [cm^2]
    result = model.calculate(radius_m, mass_kg, HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S,
                             dm_mass_gev, sigma, scale_from_nucleon=scale_from_nucleon)
    reference_function = asteria.multicapture if scale_from_nucleon else asteria.multicapture_noA
    reference = float(reference_function(radius_m, mass_kg, HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S,
                                         0.94, sigma, dm_mass_gev))
    reference_depth_function = asteria.taumulti if scale_from_nucleon else asteria.taumulti_noA
    reference_depth = reference_depth_function(radius_m, mass_kg, 0.94, dm_mass_gev, sigma)
    assert result.regime == regime
    assert result.optical_depth == pytest.approx(optical_depth, rel=1.e-12)
    assert reference_depth == pytest.approx(optical_depth, rel=3.e-3)
    assert (reference_depth < 1.5) == (regime == 'single-scatter')
    assert np.isfinite(reference) and reference > 0.
    assert result.rate_per_second == pytest.approx(reference, rel=3.e-3)


@pytest.mark.parametrize('scale_from_nucleon', [False, True])
@pytest.mark.parametrize(('optical_depth', 'regime'), [
    (0.1, 'single-scatter'), (3.0, 'multiscatter'),
])
def test_mixed_body_capture_against_asteria(monkeypatch, scale_from_nucleon, optical_depth, regime):
    asteria = pytest.importorskip('asteria')
    from examples.asteria_benchmark.run import _ReferenceNumpy

    monkeypatch.setattr(asteria, 'np', _ReferenceNumpy())
    monkeypatch.setattr(asteria, 'elements', None)
    composition = ((0.32, 56.), (0.30, 16.), (0.38, 28.))
    asteria.set_elements(composition)
    model = CaptureModel(composition)
    radius_m = 6.371e6
    mass_kg = 5.9722e24
    dm_mass_gev = 100.
    reference_sigma = 1.e-40
    base_depth = model.optical_depth(radius_m, mass_kg, dm_mass_gev, reference_sigma,
                                     scale_from_nucleon=scale_from_nucleon)
    sigma = reference_sigma * optical_depth / base_depth
    result = model.calculate(radius_m, mass_kg, HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S,
                             dm_mass_gev, sigma, scale_from_nucleon=scale_from_nucleon)
    depth_function = asteria.taumulti if scale_from_nucleon else asteria.taumulti_noA
    rate_function = asteria.multicapture if scale_from_nucleon else asteria.multicapture_noA
    reference_depth = depth_function(radius_m, mass_kg, 0.94, dm_mass_gev, sigma)
    reference_rate = rate_function(radius_m, mass_kg, HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S,
                                   0.94, sigma, dm_mass_gev)
    assert result.regime == regime
    assert result.optical_depth == pytest.approx(optical_depth, rel=1.e-12)
    assert reference_depth == pytest.approx(optical_depth, rel=3.e-3)
    assert np.isfinite(reference_rate) and reference_rate > 0.
    assert result.rate_per_second == pytest.approx(reference_rate, rel=5.e-3)


@pytest.mark.parametrize('scale_from_nucleon', [False, True])
def test_oxygen_toy_transition_uses_different_asteria_branch(monkeypatch, scale_from_nucleon):
    asteria = pytest.importorskip('asteria')
    from examples.asteria_benchmark.run import _ReferenceNumpy
    from gordion.capture import GEV_TO_KG

    monkeypatch.setattr(asteria, 'np', _ReferenceNumpy())
    monkeypatch.setattr(asteria, 'elements', None)
    asteria.set_elements(((1., 16.),))
    model = CaptureModel(((1., 16.),))
    radius_m = 6.371e6  # [m]
    mass_kg = 5.9722e24  # [kg]
    dm_mass_gev = 100.  # [GeV]
    reference_sigma = 1.e-40  # [cm^2]
    base_depth = model.optical_depth(radius_m, mass_kg, dm_mass_gev, reference_sigma,
                                     scale_from_nucleon=scale_from_nucleon)
    sigma = reference_sigma * 1.5001 / base_depth  # [cm^2]
    result = model.calculate(radius_m, mass_kg, HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S,
                             dm_mass_gev, sigma, scale_from_nucleon=scale_from_nucleon)
    depth_function = asteria.taumulti if scale_from_nucleon else asteria.taumulti_noA
    rate_function = asteria.multicapture if scale_from_nucleon else asteria.multicapture_noA
    reference_depth = depth_function(radius_m, mass_kg, 0.94, dm_mass_gev, sigma)
    reference_rate = rate_function(radius_m, mass_kg, HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S,
                                   0.94, sigma, dm_mass_gev)
    weak_function = asteria.weakcapture if scale_from_nucleon else asteria.weakcapture_noA
    weak_rate = weak_function(radius_m, mass_kg, HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S,
                              16., 0, 0.94, sigma, dm_mass_gev)
    assert result.regime == 'multiscatter'
    assert result.optical_depth == pytest.approx(1.5001, rel=1.e-12)
    assert reference_depth < 1.5
    assert reference_depth / result.optical_depth == pytest.approx(GEV_TO_KG / asteria.GEVtoKG)
    assert reference_rate == pytest.approx(weak_rate)
    assert np.isfinite(result.rate_per_second) and result.rate_per_second > 0.


def test_reference_nucleon_mass_preserves_public_api_defaults():
    from inspect import signature
    from gordion.capture import CaptureModel, reference_nucleon_mass_gev
    from gordion.phase_space import simulate_capture_trajectories

    value = reference_nucleon_mass_gev()  # [GeV]
    assert value == 0.94 and type(value) is float
    for function in (CaptureModel.optical_depth, CaptureModel.calculate, simulate_capture_trajectories):
        assert signature(function).parameters['nucleon_mass_gev'].default == value


def test_nucleon_scaling_and_nucleus_cross_section_differ(jupiter_capture):
    scaled = jupiter_capture.multicapture(
        JUPITER_RADIUS_M, JUPITER_MASS_KG, HALO_DENSITY_GEV_CM3,
        HALO_SPEED_M_S, 0.94, 1e-34, 10.0,
    )
    unscaled = jupiter_capture.multicapture_noA(
        JUPITER_RADIUS_M, JUPITER_MASS_KG, HALO_DENSITY_GEV_CM3,
        HALO_SPEED_M_S, 0.94, 1e-34, 10.0,
    )

    assert scaled > unscaled > 0.0


@pytest.mark.parametrize('first, second', [(56.0, 1e308), (1e308, 1e308), (1e-200, 1e-200), (0.94, 10.0)])
def test_reduced_mass_retains_finite_extreme_values(first, second):
    from gordion.capture import _reduced_mass

    with localcontext() as context:
        context.prec = 100
        first_decimal = Decimal.from_float(first)
        second_decimal = Decimal.from_float(second)
        expected = float(first_decimal * second_decimal / (first_decimal + second_decimal))
    with np.errstate(all='raise'):
        actual = _reduced_mass(first, second)
    assert actual == pytest.approx(expected, rel=1e-15, abs=0.0)
    assert _reduced_mass(second, first) == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_nucleus_scaled_optical_depth_stays_finite_for_heavy_dark_matter():
    model = CaptureModel(((1.0, 56.0),))
    ordinary = model.optical_depth(JUPITER_RADIUS_M, JUPITER_MASS_KG, 1e100, 1e-40)
    extreme = model.optical_depth(JUPITER_RADIUS_M, JUPITER_MASS_KG, 1e308, 1e-40)
    assert np.isfinite(extreme) and extreme > 0.0
    assert extreme == pytest.approx(ordinary, rel=1e-14)


@pytest.mark.parametrize('dm_mass', [1e150, 1e308])
def test_weak_capture_handles_heavy_dark_matter_without_ratio_overflow(dm_mass):
    from gordion.capture import _scatter_probability, escape_speed, geometric_capture_rate

    model = CaptureModel(((1.0, 56.0),))
    optical_depth = model.optical_depth(JUPITER_RADIUS_M, JUPITER_MASS_KG, dm_mass, 1e-40)
    geometric = geometric_capture_rate(JUPITER_RADIUS_M, JUPITER_MASS_KG,
                                       HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S, dm_mass)
    with localcontext() as context:
        context.prec = 100
        speed_ratio = Decimal.from_float(escape_speed(JUPITER_RADIUS_M, JUPITER_MASS_KG)) / Decimal.from_float(HALO_SPEED_M_S)
        mass_ratio = Decimal(56) / Decimal.from_float(dm_mass)
        k_value = (9 * speed_ratio**4 / (2 + 3 * speed_ratio**2)
                   * mass_ratio / (1 + mass_ratio)**2)
        weighted_scatter = sum(Decimal.from_float(_scatter_probability(optical_depth, number)) * number
                               for number in range(1, 10))
        expected = float(Decimal.from_float(geometric) * weighted_scatter * k_value)
    result = model.calculate(JUPITER_RADIUS_M, JUPITER_MASS_KG,
                             HALO_DENSITY_GEV_CM3, HALO_SPEED_M_S, dm_mass, 1e-40)
    assert result.regime == 'single-scatter'
    assert result.rate_per_second == pytest.approx(expected, rel=1e-13, abs=0.0)
    if dm_mass == 1e150:
        assert result.rate_per_second > 0.0


@pytest.mark.parametrize(
    ("sigma_cm2", "expected_rate"),
    (
        (1e-38, 1.805279673e19),
        (1e-32, 1.726779289e26),
        (1e-28, 1.748296812e26),
    ),
)
def test_no_scaling_matches_asteria_v1_jupiter_reference(
    jupiter_capture, sigma_cm2, expected_rate
):
    result = jupiter_capture.multicapture_noA(
        JUPITER_RADIUS_M, JUPITER_MASS_KG, HALO_DENSITY_GEV_CM3,
        HALO_SPEED_M_S, 0.94, sigma_cm2, 10.0,
    )

    assert result == pytest.approx(expected_rate, rel=2e-3)


def test_capture_result_exposes_regime_and_optical_depth(jupiter_capture):
    result = jupiter_capture.calculate(
        JUPITER_RADIUS_M, JUPITER_MASS_KG, HALO_DENSITY_GEV_CM3,
        HALO_SPEED_M_S, 10.0, 1e-34,
    )

    assert result.regime == "multiscatter"
    assert result.optical_depth > 1.5
    assert 0.0 <= result.reflection_fraction <= 1.0
    assert result.rate_per_second <= result.geometric_rate_per_second


@pytest.mark.parametrize('escape_m_s', [11200., 60000., 617600.])
@pytest.mark.parametrize('region', ['light', 'transition', 'middle', 'heavy_transition', 'heavy'])
def test_reflection_fraction_matches_published_piecewise_fit(escape_m_s, region):
    from gordion.capture import _reflection_fraction

    speed_m_s = 270000.
    log_speed = np.log(np.sqrt(1. + (speed_m_s / escape_m_s)**2))
    count_transition = 12. + 1.8 * log_speed
    velocity_ratio = escape_m_s**2 / (speed_m_s**2 + escape_m_s**2)
    root = velocity_ratio**(1. / count_transition)
    mass_transition = (np.sqrt(2. * root - 1.) - root) / (root - 1.)
    mass_heavy = 1.56 * (1. - 1. / (1. + 0.52 * log_speed))
    capture_heavy = 0.22 * (1. + 3.58 / (1. + 0.23 * log_speed))

    def light_fraction(mass_ratio):
        return np.sqrt(4. / np.pi * np.log(1. - 2. * mass_ratio / (1. + mass_ratio)**2)
                       / np.log(velocity_ratio))

    ratio = {'light': mass_transition / 2., 'transition': mass_transition,
             'middle': (mass_transition + mass_heavy) / 2.,
             'heavy_transition': mass_heavy, 'heavy': 2. * mass_heavy}[region]
    if region in ('light', 'transition'):
        expected = light_fraction(ratio)
    elif region in ('middle', 'heavy_transition'):
        low_value = light_fraction(mass_transition)
        expected = low_value + (ratio - mass_transition) * (capture_heavy - low_value) / (mass_heavy - mass_transition)
    else:
        expected = ratio / (ratio - mass_heavy + mass_heavy / capture_heavy)
    assert _reflection_fraction(speed_m_s, escape_m_s, ratio) == pytest.approx(expected, rel=1e-12)


def test_published_reflection_fit_limits_public_capture_rate():
    from gordion.capture import escape_speed

    model = CaptureModel(((1., 16.),))
    escape_m_s = escape_speed(JUPITER_RADIUS_M, JUPITER_MASS_KG)
    speed_m_s = 270000.
    log_speed = np.log(np.sqrt(1. + (speed_m_s / escape_m_s)**2))
    velocity_ratio = escape_m_s**2 / (speed_m_s**2 + escape_m_s**2)
    root = velocity_ratio**(1. / (12. + 1.8 * log_speed))
    mass_transition = (np.sqrt(2. * root - 1.) - root) / (root - 1.)
    mass_heavy = 1.56 * (1. - 1. / (1. + 0.52 * log_speed))
    capture_heavy = 0.22 * (1. + 3.58 / (1. + 0.23 * log_speed))
    light_transition = np.sqrt(4. / np.pi *
        np.log(1. - 2. * mass_transition / (1. + mass_transition)**2) / np.log(velocity_ratio))
    mass_ratio = 5. / 16.
    assert mass_transition < mass_ratio < mass_heavy
    expected = light_transition + (mass_ratio - mass_transition) * (capture_heavy - light_transition) / (mass_heavy - mass_transition)

    result = model.calculate(JUPITER_RADIUS_M, JUPITER_MASS_KG, 0.4, speed_m_s,
                             5., 1e-30, scale_from_nucleon=False)
    assert result.regime == 'asymptotic-multiscatter'
    assert result.reflection_fraction == pytest.approx(expected, rel=1e-12)
    assert result.rate_per_second / result.geometric_rate_per_second == pytest.approx(expected, rel=1e-12)


def test_heavy_asymptotic_capture_reaches_reflection_limited_rate():
    mass_jupiter = 0.00103  # [M_J]
    radius_jupiter = 0.067  # [R_J]
    mass_earth = mass_jupiter * 317.83  # [M_earth]
    radius_earth = radius_jupiter * JUPITER_RADIUS_M / EARTH_RADIUS_M  # [R_earth]
    bulk_density = mass_earth / radius_earth**3 * 5513.4  # [kg m^-3]
    core_density = max(11000.0, 1.05 * 0.33 * bulk_density)  # [kg m^-3]
    body = two_layer_exoplanet(
        "Rocky asymptotic-regime benchmark",
        mass_earth,
        radius_earth,
        0.33,
        core_density_kg_m3=core_density,
    )
    result = CaptureModel(body.composition).calculate(
        body.radius_m,
        body.mass_kg,
        HALO_DENSITY_GEV_CM3,
        HALO_SPEED_M_S,
        1000.0,
        1e-32,
    )

    assert result.regime == "asymptotic-multiscatter"
    assert result.optical_depth >= 1e6
    assert result.rate_per_second >= 0.9 * result.geometric_rate_per_second
    assert result.rate_per_second <= result.geometric_rate_per_second


def test_zero_cross_section_has_zero_capture(jupiter_capture):
    result = jupiter_capture.calculate(
        JUPITER_RADIUS_M, JUPITER_MASS_KG, HALO_DENSITY_GEV_CM3,
        HALO_SPEED_M_S, 10.0, 0.0,
    )
    assert result.rate_per_second == 0.0
    assert result.regime == "no-scattering"


@pytest.mark.parametrize("scale_from_nucleon", [True, False])
def test_zero_cross_section_has_zero_optical_depth(jupiter_capture, scale_from_nucleon):
    optical_depth = jupiter_capture.optical_depth(
        JUPITER_RADIUS_M, JUPITER_MASS_KG, 10.0, 0.0,
        scale_from_nucleon=scale_from_nucleon,
    )

    assert optical_depth == 0.0


@pytest.mark.parametrize("dm_mass_gev", [1e-12, 1e-6, 16.0, 1e6, 1e10, 1e14])
@pytest.mark.parametrize("escape_m_s", [1000.0, 10000.0, 60000.0])
def test_capture_probability_matches_high_precision_mass_and_speed_limits(dm_mass_gev, escape_m_s):
    speed_m_s = 270000.0  # [m/s]
    target_mass_gev = 16.0  # [GeV]
    scatters = 10.0
    with localcontext() as context:
        context.prec = 80
        speed, escape, particle, target, count = map(
            lambda value: Decimal(str(value)),
            (speed_m_s, escape_m_s, dm_mass_gev, target_mass_gev, scatters),
        )
        focusing = Decimal('1.5') * (escape / speed) ** 2
        mass_ratio = particle / target
        alpha = 1 - 2 * mass_ratio / (1 + mass_ratio) ** 2
        inverse = alpha ** (-count)
        expected = 1 - (-focusing * (inverse - 1)).exp() * (1 + focusing * inverse) / (1 + focusing)

    actual = _capture_probability(speed_m_s, escape_m_s, dm_mass_gev, target_mass_gev, scatters)

    assert actual > 0.0
    assert actual == pytest.approx(float(expected), rel=1e-12, abs=0.0)


def test_capture_probability_reaches_saturation_without_inverse_power_overflow():
    assert _capture_probability(270000.0, 10000.0, 16.0, 16.0, 2000.0) == 1.0


def test_composition_is_instance_scoped():
    hydrogen = CaptureModel((NuclearSpecies(1.0, 1.0, "H"),))
    iron = CaptureModel((NuclearSpecies(1.0, 56.0, "Fe"),))
    hydrogen_tau = hydrogen.optical_depth(JUPITER_RADIUS_M, JUPITER_MASS_KG, 10.0, 1e-36)
    iron_tau = iron.optical_depth(JUPITER_RADIUS_M, JUPITER_MASS_KG, 10.0, 1e-36)
    assert hydrogen_tau != iron_tau


def test_mixed_target_mass_is_optical_depth_weighted():
    composition = (NuclearSpecies(0.4, 16.0, "O"), NuclearSpecies(0.6, 56.0, "Fe"))
    model = CaptureModel(composition)
    optical_depths = np.array([
        species.mass_fraction * CaptureModel((NuclearSpecies(1.0, species.mass_number),))
        .optical_depth(JUPITER_RADIUS_M, JUPITER_MASS_KG, 10.0, 1e-36)
        for species in composition
    ])
    expected = sum(depth * species.mass_number
                   for depth, species in zip(optical_depths, composition)) / sum(optical_depths)

    target_mass = model._effective_target_mass(
        JUPITER_RADIUS_M, JUPITER_MASS_KG, 10.0, 1e-36, 0.94, True
    )

    assert target_mass == pytest.approx(expected)
