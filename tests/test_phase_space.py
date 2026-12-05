"""Tests for six-dimensional sampling and elastic scattering transport."""

import numpy as np
import pytest

from gordion.bodies import solar_system_bodies
from gordion.lagrange import (
    ROUTH_CRITICAL_MASS_FRACTION,
    BinarySystem,
    lagrange_points,
    sample_lagrange_phase_space,
    simulate_lagrange_retention,
    triangular_points_stable,
)
from gordion.phase_space import (
    HaloModel,
    PhaseSpaceEnsemble,
    _sample_halo_velocity,
    sample_surface_inflow,
    sample_unbound_phase_space,
    simulate_capture_trajectories,
)


@pytest.mark.parametrize('field', ['position_m', 'velocity_m_s', 'weight'])
@pytest.mark.parametrize('invalid_kind', ['masked', 'complex'])
def test_phase_space_rejects_hidden_or_complex_physical_values(field, invalid_kind, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values

    values = {'position_m': np.array([[1., 2., 3.]]),
              'velocity_m_s': np.array([[4., 5., 6.]]), 'weight': np.ones(1)}
    if invalid_kind == 'masked':
        values[field] = np.ma.array(values[field], mask=True)
    else:
        values[field] = values[field].astype(complex) + 1j
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setitem(PhaseSpaceEnsemble.__post_init__.__globals__, 'has_masked_or_complex_values', shared)
    with pytest.raises(ValueError, match='unmasked real'):
        PhaseSpaceEnsemble(**values)
    checked = list(values.values())[:list(values).index(field) + 1]
    assert len(shared.call_args_list) == len(checked)
    assert all(call.args[0] is value for call, value in zip(shared.call_args_list, checked))


@pytest.mark.parametrize('container', [np.asarray, np.ma.asarray, list])
def test_phase_space_preserves_valid_real_coordinates_and_weights(container, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import has_masked_or_complex_values

    position = np.array([[1., 2., 3.], [4., 5., 6.]])  # [m]
    velocity = np.array([[7., 8., 9.], [10., 11., 12.]])  # [m/s]
    weight = np.array([0., 2.])
    supplied = [container(values) for values in (position, velocity, weight)]
    snapshots = [np.asanyarray(values).copy() for values in supplied]
    shared = Mock(wraps=has_masked_or_complex_values)
    monkeypatch.setitem(PhaseSpaceEnsemble.__post_init__.__globals__, 'has_masked_or_complex_values', shared)
    ensemble = PhaseSpaceEnsemble(*supplied)
    assert len(shared.call_args_list) == len(supplied)
    assert all(call.args[0] is value for call, value in zip(shared.call_args_list, supplied))
    np.testing.assert_array_equal(ensemble.coordinates, np.column_stack((position, velocity)))
    np.testing.assert_array_equal(ensemble.weight, weight)
    for values, snapshot in zip(supplied, snapshots):
        np.testing.assert_array_equal(values, snapshot)


@pytest.mark.parametrize('number', [1, 64])
@pytest.mark.parametrize('body_velocity', [(0., 0., 0.), (232000., -35000., 0.)])
def test_halo_velocity_reuses_maxwellian_dispersion(number, body_velocity, monkeypatch):
    from unittest.mock import Mock
    import gordion.phase_space as phase_space
    from tdpy.statistics import maxwellian_component_dispersion

    halo = HaloModel(body_velocity_m_s=body_velocity)
    monkeypatch.setattr(phase_space, 'maxwellian_component_dispersion', lambda speed: speed / np.sqrt(2.0))
    expected_rng = np.random.default_rng(42)
    expected = phase_space._sample_halo_velocity(halo, number, expected_rng)
    expected_next = expected_rng.random()
    shared = Mock(wraps=maxwellian_component_dispersion)
    monkeypatch.setattr(phase_space, 'maxwellian_component_dispersion', shared)
    actual_rng = np.random.default_rng(42)
    actual = phase_space._sample_halo_velocity(halo, number, actual_rng)

    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    assert actual_rng.random() == expected_next
    shared.assert_called_once_with(halo.speed_scale_m_s)


def test_unbound_samples_are_finite_six_dimensional_and_focused():
    earth = solar_system_bodies()["Earth"]
    halo = HaloModel()
    samples = sample_unbound_phase_space(earth, 256, halo, seed=11)
    radius = np.linalg.norm(samples.position_m, axis=1)
    speed = np.linalg.norm(samples.velocity_m_s, axis=1)
    assert samples.coordinates.shape == (256, 6)
    assert np.isfinite(samples.coordinates).all()
    assert np.all(radius <= earth.radius_m)
    assert np.all(speed >= earth.escape_speed_m_s(radius))
    assert np.all(samples.weight >= 1.0)


@pytest.mark.parametrize('body_velocity', [(0., 0., 0.), (232000., -35000., 0.)])
def test_unbound_samples_share_quadrature_without_changing_seeded_results(monkeypatch, body_velocity):
    from unittest.mock import Mock
    import gordion.phase_space as phase_space
    from tdpy.numerics import quadrature_pair
    from tdpy.statistics import sum_of_squares

    earth = solar_system_bodies()['Earth']
    halo = HaloModel(body_velocity_m_s=body_velocity)
    assert phase_space.quadrature_pair is quadrature_pair
    assert phase_space.sum_of_squares is sum_of_squares
    monkeypatch.setattr(phase_space, 'quadrature_pair',
                        lambda first, second: np.sqrt(first**2 + second**2))
    monkeypatch.setattr(phase_space, 'sum_of_squares', lambda values, *, axis: np.sum(values**2, axis=axis))
    expected = sample_unbound_phase_space(earth, 128, halo, seed=11, sanity_checks=True)
    shared = Mock(wraps=quadrature_pair)
    shared_squares = Mock(wraps=sum_of_squares)
    monkeypatch.setattr(phase_space, 'quadrature_pair', shared)
    monkeypatch.setattr(phase_space, 'sum_of_squares', shared_squares)
    actual = sample_unbound_phase_space(earth, 128, halo, seed=11, sanity_checks=True)
    np.testing.assert_array_equal(actual.position_m, expected.position_m)
    np.testing.assert_array_equal(actual.velocity_m_s, expected.velocity_m_s)
    np.testing.assert_array_equal(actual.weight, expected.weight)
    shared.assert_called_once()
    shared_squares.assert_called_once()
    np.testing.assert_array_equal(shared_squares.call_args.args[0], actual.velocity_m_s)
    assert shared_squares.call_args.kwargs == {'axis': 1}


@pytest.mark.parametrize('body_velocity', [(0., 0., 0.), (232000., -35000., 0.)])
def test_surface_inflow_shares_quadrature_without_changing_seeded_results(monkeypatch, body_velocity):
    from unittest.mock import Mock
    import gordion.phase_space as phase_space
    from tdpy.numerics import quadrature_pair

    earth = solar_system_bodies()['Earth']
    halo = HaloModel(body_velocity_m_s=body_velocity)
    assert phase_space.quadrature_pair is quadrature_pair
    monkeypatch.setattr(phase_space, 'quadrature_pair',
                        lambda first, second: np.sqrt(first**2 + second**2))
    expected, expected_flux = sample_surface_inflow(earth, 128, halo, seed=13)
    shared = Mock(wraps=quadrature_pair)
    monkeypatch.setattr(phase_space, 'quadrature_pair', shared)
    actual, actual_flux = sample_surface_inflow(earth, 128, halo, seed=13)
    np.testing.assert_array_equal(actual.position_m, expected.position_m)
    np.testing.assert_array_equal(actual.velocity_m_s, expected.velocity_m_s)
    np.testing.assert_array_equal(actual.weight, expected.weight)
    np.testing.assert_array_equal(actual_flux, expected_flux)
    shared.assert_called_once()


@pytest.mark.parametrize('body_velocity', [(0., 0., 0.), (232000., -35000., 0.)])
def test_surface_inflow_reuses_unit_circle_without_changing_samples(monkeypatch, body_velocity):
    from unittest.mock import Mock
    import gordion.phase_space as phase_space
    from tdpy.angles import unit_circle_ordinate

    earth = solar_system_bodies()['Earth']
    halo = HaloModel(body_velocity_m_s=body_velocity)
    assert phase_space.unit_circle_ordinate is unit_circle_ordinate
    monkeypatch.setattr(phase_space, 'unit_circle_ordinate', lambda value: np.sqrt(1.0 - value**2))
    expected, expected_flux = sample_surface_inflow(earth, 128, halo, seed=13)
    shared = Mock(wraps=unit_circle_ordinate)
    monkeypatch.setattr(phase_space, 'unit_circle_ordinate', shared)
    actual, actual_flux = sample_surface_inflow(earth, 128, halo, seed=13)
    np.testing.assert_array_equal(actual.position_m, expected.position_m)
    np.testing.assert_array_equal(actual.velocity_m_s, expected.velocity_m_s)
    np.testing.assert_array_equal(actual.weight, expected.weight)
    np.testing.assert_array_equal(actual_flux, expected_flux)
    assert shared.call_count == 128
    assert all(type(call.args[0]) is np.float64 and 0 <= call.args[0] <= 1
               for call in shared.call_args_list)


def test_shifted_halo_velocity_is_truncated_in_the_galactic_frame():
    halo = HaloModel(body_velocity_m_s=(232000.0, -35000.0, 0.0))  # [m s^-1]
    relative_velocity = _sample_halo_velocity(
        halo, 4096, np.random.default_rng(13)
    )
    galactic_velocity = relative_velocity + np.asarray(halo.body_velocity_m_s)

    assert np.all(
        np.linalg.norm(galactic_velocity, axis=1)
        < halo.galactic_escape_speed_m_s
    )
    np.testing.assert_allclose(
        relative_velocity.mean(axis=0),
        -np.asarray(halo.body_velocity_m_s),
        atol=15000.0,  # [m s^-1]
    )


def test_transport_returns_capture_phase_points_and_passes_scatter_sanity():
    earth = solar_system_bodies()["Earth"]
    result = simulate_capture_trajectories(
        earth, 32, 10.0, 1e-30, HaloModel(), step_fraction=0.05,
        max_steps=1000, sample_stride=5, seed=4, sanity_checks=True,
    )
    assert result.trajectory_samples.coordinates.shape[1] == 6
    assert result.capture_phase_space.coordinates.shape[1] == 6
    assert set(np.unique(result.particle_status)).issubset(
        {"captured", "escaped", "bound", "step_limit"}
    )
    captured = result.particle_status == "captured"
    assert np.all(result.scatter_count[captured] > 0)
    assert np.isfinite(result.capture_rate_per_second)
    assert result.capture_rate_per_second >= 0.0


def test_transport_midpoint_preserves_seeded_trajectories(monkeypatch):
    from unittest.mock import Mock
    import gordion.phase_space as phase_space
    from tdpy.numerics import arithmetic_midpoint
    from tdpy.statistics import normalize_by_sum

    earth = solar_system_bodies()['Earth']
    arguments = (earth, 8, 10.0, 1e-30, HaloModel())
    options = dict(step_fraction=.05, max_steps=1000, sample_stride=5, seed=17, sanity_checks=True)
    assert phase_space.arithmetic_midpoint is arithmetic_midpoint
    assert phase_space.normalize_by_sum is normalize_by_sum
    monkeypatch.setattr(phase_space, 'arithmetic_midpoint', lambda first, second: .5 * (first + second))
    monkeypatch.setattr(phase_space, 'normalize_by_sum', lambda values: values / values.sum())
    expected = simulate_capture_trajectories(*arguments, **options)
    shared = Mock(wraps=arithmetic_midpoint)
    shared_normalization = Mock(wraps=normalize_by_sum)
    monkeypatch.setattr(phase_space, 'arithmetic_midpoint', shared)
    monkeypatch.setattr(phase_space, 'normalize_by_sum', shared_normalization)
    actual = simulate_capture_trajectories(*arguments, **options)
    np.testing.assert_array_equal(actual.particle_status, expected.particle_status)
    np.testing.assert_array_equal(actual.scatter_count, expected.scatter_count)
    np.testing.assert_array_equal(actual.sample_particle_index, expected.sample_particle_index)
    for observed, reference in ((actual.trajectory_samples, expected.trajectory_samples),
                                (actual.capture_phase_space, expected.capture_phase_space)):
        np.testing.assert_array_equal(observed.position_m, reference.position_m)
        np.testing.assert_array_equal(observed.velocity_m_s, reference.velocity_m_s)
        np.testing.assert_array_equal(observed.weight, reference.weight)
    assert actual.capture_rate_per_second == expected.capture_rate_per_second
    assert shared.call_count > 0
    assert np.sum(actual.scatter_count) > 0
    assert shared_normalization.call_count == np.sum(actual.scatter_count)


def test_transport_midpoint_uses_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.arithmetic_midpoint)
import gordion.phase_space as phase_space
from gordion.bodies import solar_system_bodies
earth = solar_system_bodies()['Earth']
args = (earth, 2, 10., 1e-30)
options = dict(step_fraction=.05, max_steps=50, sample_stride=5, seed=17)
fallback = phase_space.arithmetic_midpoint
phase_space.arithmetic_midpoint = lambda first, second: .5 * (first + second)
expected = phase_space.simulate_capture_trajectories(*args, **options)
phase_space.arithmetic_midpoint = fallback
actual = phase_space.simulate_capture_trajectories(*args, **options)
np.testing.assert_array_equal(actual.particle_status, expected.particle_status)
np.testing.assert_array_equal(actual.scatter_count, expected.scatter_count)
np.testing.assert_array_equal(actual.trajectory_samples.coordinates, expected.trajectory_samples.coordinates)
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_transport_is_reproducible_with_independent_random_streams():
    earth = solar_system_bodies()["Earth"]
    arguments = (earth, 8, 10.0, 1e-30, HaloModel())
    options = {
        "step_fraction": 0.05,
        "max_steps": 1000,
        "sample_stride": 5,
        "seed": 17,
    }

    first = simulate_capture_trajectories(*arguments, **options)
    second = simulate_capture_trajectories(*arguments, **options)
    explicit = simulate_capture_trajectories(*arguments, nucleon_mass_gev=0.94, **options)

    np.testing.assert_array_equal(first.particle_status, second.particle_status)
    np.testing.assert_array_equal(
        first.trajectory_samples.coordinates,
        second.trajectory_samples.coordinates,
    )
    np.testing.assert_array_equal(
        first.capture_phase_space.coordinates,
        second.capture_phase_space.coordinates,
    )
    np.testing.assert_array_equal(first.particle_status, explicit.particle_status)
    np.testing.assert_array_equal(first.scatter_count, explicit.scatter_count)
    np.testing.assert_array_equal(first.trajectory_samples.coordinates, explicit.trajectory_samples.coordinates)
    np.testing.assert_array_equal(first.capture_phase_space.coordinates, explicit.capture_phase_space.coordinates)
    assert first.capture_rate_per_second == explicit.capture_rate_per_second


def test_lagrange_points_are_equilibria_and_samples_have_six_coordinates():
    system = BinarySystem(1.9885e30, 5.9722e24, 1.495978707e11)
    points = lagrange_points(system)
    mu = system.mass_fraction

    def residual(position_m):
        x, y, z = position_m / system.separation_m
        r1 = np.sqrt((x + mu) ** 2 + y**2 + z**2)
        r2 = np.sqrt((x - 1.0 + mu) ** 2 + y**2 + z**2)
        return np.array([
            x - (1.0 - mu) * (x + mu) / r1**3 - mu * (x - 1.0 + mu) / r2**3,
            y - (1.0 - mu) * y / r1**3 - mu * y / r2**3,
            -(1.0 - mu) * z / r1**3 - mu * z / r2**3,
        ])

    assert set(points) == {"L1", "L2", "L3", "L4", "L5"}
    assert max(np.linalg.norm(residual(point)) for point in points.values()) < 1e-10
    samples = sample_lagrange_phase_space(system, 24, seed=5)
    assert all(value.coordinates.shape == (24, 6) for value in samples.values())
    assert all(np.isfinite(value.coordinates).all() for value in samples.values())


@pytest.mark.parametrize(
    ("secondary_fraction", "expected"),
    ((0.01, True),
     (ROUTH_CRITICAL_MASS_FRACTION, False),
     (0.04, False)),
)
def test_triangular_point_stability_uses_routh_limit(secondary_fraction, expected):
    primary_mass_kg = 1.0 - secondary_fraction  # [kg, scaled test system]
    secondary_mass_kg = secondary_fraction  # [kg, scaled test system]
    separation_m = 1.0  # [m, scaled test system]
    system = BinarySystem(primary_mass_kg, secondary_mass_kg, separation_m)
    assert triangular_points_stable(system) is expected


def test_lagrange_retention_keeps_an_exact_equilibrium_stationary():
    primary_mass_kg = 0.99  # [kg, scaled test system]
    secondary_mass_kg = 0.01  # [kg, scaled test system]
    separation_m = 1.0  # [m, scaled test system]
    system = BinarySystem(primary_mass_kg, secondary_mass_kg, separation_m)
    result = simulate_lagrange_retention(
        system,
        "L4",
        8,
        periods=4.0,
        cloud_width_fraction=0.0,
        velocity_dispersion_fraction=0.0,
        seed=12,
    )

    assert result.retained_count == 8
    assert result.retained_fraction == 1.0
    assert result.median_max_distance_fraction < 1e-8
    assert result.p84_max_distance_fraction < 1e-8


def test_lagrange_retention_requires_a_stable_triangular_point():
    primary_mass_kg = 0.96  # [kg, scaled test system]
    secondary_mass_kg = 0.04  # [kg, scaled test system]
    separation_m = 1.0  # [m, scaled test system]
    system = BinarySystem(primary_mass_kg, secondary_mass_kg, separation_m)

    with pytest.raises(ValueError, match="linearly stable L4 or L5"):
        simulate_lagrange_retention(system, "L4", 8, seed=12)


def test_lagrange_retention_summary_is_reproducible():
    primary_mass_kg = 0.99  # [kg, scaled test system]
    secondary_mass_kg = 0.01  # [kg, scaled test system]
    separation_m = 1.0  # [m, scaled test system]
    system = BinarySystem(primary_mass_kg, secondary_mass_kg, separation_m)
    options = {
        "periods": 5.0,
        "cloud_width_fraction": 1e-3,
        "velocity_dispersion_fraction": 1e-4,
        "retention_radius_fraction": 0.1,
        "seed": 4,
    }
    first = simulate_lagrange_retention(system, "L4", 32, **options)
    second = simulate_lagrange_retention(system, "L4", 32, **options)

    assert first == second
    assert 0.0 <= first.retained_fraction <= 1.0
    assert 0.0 <= first.median_max_distance_fraction
    assert first.p84_max_distance_fraction >= first.median_max_distance_fraction