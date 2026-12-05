"""Physical checks for Gordion's spherical body profiles."""

import numpy as np
import pytest

from gordion.bodies import (
    BodyLayer,
    CelestialBody,
    EARTH_MASS_KG,
    EARTH_RADIUS_M,
    G,
    solar_system_bodies,
    two_layer_exoplanet,
)
from gordion.capture import NuclearSpecies


@pytest.mark.parametrize('jupiter_radius_m', [6.9911e7, 7.0e7])
def test_earth_radii_per_jupiter_preserves_radius_conventions(jupiter_radius_m):
    from astropy import units as u
    from gordion.bodies import earth_radii_per_jupiter

    expected = jupiter_radius_m / EARTH_RADIUS_M
    actual = earth_radii_per_jupiter(jupiter_radius_m, EARTH_RADIUS_M)
    assert actual == expected and type(actual) is type(expected)
    quantity = earth_radii_per_jupiter(jupiter_radius_m * u.m, EARTH_RADIUS_M * u.m)
    assert quantity.value == expected and quantity.unit == u.dimensionless_unscaled


@pytest.mark.parametrize('outer_radii', [[.5, 1.], [.5, .5, 1.], [.8, .3, 1.], [.5, .9]])
def test_body_layers_reuse_nonpositive_step_check(outer_radii, monkeypatch):
    from unittest.mock import Mock
    from gordion import bodies
    from tdpy.statistics import has_nonpositive_adjacent_difference

    composition = (NuclearSpecies(1., 28., 'Si'),)
    layers = tuple(BodyLayer(radius, 1. / len(outer_radii), composition) for radius in outer_radii)
    assert bodies.has_nonpositive_adjacent_difference is has_nonpositive_adjacent_difference
    monkeypatch.setattr(bodies, 'has_nonpositive_adjacent_difference',
                        lambda values: np.any(np.diff(values) <= 0.0))
    try:
        expected = CelestialBody('test', EARTH_MASS_KG, EARTH_RADIUS_M, layers)
        expected_error = None
    except ValueError as error:
        expected_error = str(error)
    shared = Mock(wraps=has_nonpositive_adjacent_difference)
    monkeypatch.setattr(bodies, 'has_nonpositive_adjacent_difference', shared)
    if expected_error is None:
        actual = CelestialBody('test', EARTH_MASS_KG, EARTH_RADIUS_M, layers)
        for result, reference in zip(actual._shell_geometry, expected._shell_geometry):
            np.testing.assert_array_equal(result, reference)
    else:
        with pytest.raises(ValueError) as actual_error:
            CelestialBody('test', EARTH_MASS_KG, EARTH_RADIUS_M, layers)
        assert str(actual_error.value) == expected_error
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], outer_radii)


def test_jupiter_radius_uses_shared_mean_value():
    from gordion import bodies
    from tdpy.physical_constants import mean_jupiter_radius_m

    assert bodies._mean_jupiter_radius_m is mean_jupiter_radius_m
    assert bodies.JUPITER_RADIUS_M == mean_jupiter_radius_m() == 6.9911e7  # [m]
    assert type(bodies.JUPITER_RADIUS_M) is float
    assert bodies.asteria_jupiter_radius_m() == 7.0e7  # [m]


def test_earth_mass_uses_shared_reference_value():
    from gordion import bodies
    from tdpy.astro import earth_mass_kg

    assert bodies._earth_mass_kg is earth_mass_kg
    assert bodies.EARTH_MASS_KG == earth_mass_kg() == 5.9722e24  # [kg]
    assert type(bodies.EARTH_MASS_KG) is float
    assert solar_system_bodies()['Earth'].mass_kg == 5.9722e24  # [kg]


def test_earth_mass_uses_tdpy():
    import subprocess
    import sys

    code = '''
import tdpy.astro
assert callable(tdpy.astro.earth_mass_kg)
from gordion.bodies import EARTH_MASS_KG
assert EARTH_MASS_KG == 5.9722e24 and type(EARTH_MASS_KG) is float
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_earth_radius_uses_shared_mean_value():
    from gordion import bodies
    from tdpy.astro import mean_earth_radius_m

    assert bodies._mean_earth_radius_m is mean_earth_radius_m
    assert bodies.EARTH_RADIUS_M == mean_earth_radius_m() == 6.371e6  # [m]
    assert type(bodies.EARTH_RADIUS_M) is float
    assert solar_system_bodies()['Earth'].radius_m == 6.371e6  # [m]


def test_solar_radius_uses_nominal_shared_value():
    from astropy.constants import R_sun
    from gordion import bodies
    from tdpy.astro import nominal_solar_radius_m

    assert bodies._nominal_solar_radius_m is nominal_solar_radius_m
    assert bodies.SUN_RADIUS_M == nominal_solar_radius_m() == R_sun.si.value == 6.957e8  # [m]
    assert type(bodies.SUN_RADIUS_M) is float


def test_solar_radius_uses_tdpy():
    import subprocess
    import sys

    code = '''
from unittest.mock import Mock
import tdpy.astro
assert callable(tdpy.astro.nominal_solar_radius_m)
assert callable(tdpy.astro.mean_earth_radius_m)
mass = Mock(wraps=tdpy.astro.solar_mass_kg)
tdpy.astro.solar_mass_kg = mass
from gordion.bodies import EARTH_RADIUS_M, SUN_MASS_KG, SUN_RADIUS_M
assert SUN_RADIUS_M == 6.957e8 and type(SUN_RADIUS_M) is float
assert EARTH_RADIUS_M == 6.371e6 and type(EARTH_RADIUS_M) is float
assert SUN_MASS_KG == 1.9885e30 and type(SUN_MASS_KG) is float
mass.assert_called_once_with()
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_jupiter_reference_orbit_retains_original_value_and_type():
    from gordion.bodies import jupiter_reference_orbit_au

    distance = jupiter_reference_orbit_au()  # [AU]
    assert distance == 5.2044
    assert type(distance) is float


def test_solar_system_profiles_close_mass_and_have_finite_potentials():
    for body in solar_system_bodies().values():
        assert body.enclosed_mass_kg(body.radius_m) == pytest.approx(body.mass_kg)
        assert np.isfinite(body.potential_j_kg(np.array([0.0, body.radius_m / 2.0,
                                                       body.radius_m]))).all()
        assert body.escape_speed_m_s(body.radius_m) == pytest.approx(
            np.sqrt(2.0 * G * body.mass_kg / body.radius_m)
        )


def test_uniform_sphere_potential_matches_analytic_solution():
    body = CelestialBody("uniform", EARTH_MASS_KG, EARTH_RADIUS_M, (
        BodyLayer(1.0, 1.0, (NuclearSpecies(1.0, 28.0, "Si"),)),
    ))
    radius = np.array([0.0, 0.5, 1.0]) * EARTH_RADIUS_M
    expected = -G * EARTH_MASS_KG / (2.0 * EARTH_RADIUS_M) * (
        3.0 - (radius / EARTH_RADIUS_M) ** 2
    )
    assert body.potential_j_kg(radius) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('outer_radius', [0.99, 0.999995, np.nextafter(1.0, 0.0)])
@pytest.mark.parametrize('multiple_layers', [False, True])
def test_body_rejects_outer_layer_short_of_surface(outer_radius, multiple_layers):
    composition = (NuclearSpecies(1.0, 28.0, 'Si'),)
    layers = ((BodyLayer(0.5, 0.5, composition), BodyLayer(outer_radius, 0.5, composition))
              if multiple_layers else (BodyLayer(outer_radius, 1.0, composition),))
    with pytest.raises(ValueError, match='end at one body radius'):
        CelestialBody('incomplete', EARTH_MASS_KG, EARTH_RADIUS_M, layers)


def test_uniform_sphere_potential_is_continuous_across_surface():
    body = CelestialBody('uniform', EARTH_MASS_KG, EARTH_RADIUS_M, (
        BodyLayer(1.0, 1.0, (NuclearSpecies(1.0, 28.0, 'Si'),)),
    ))
    radii = np.array([np.nextafter(body.radius_m, 0.0), body.radius_m,
                      np.nextafter(body.radius_m, np.inf)])
    inside = -G * body.mass_kg / (2.0 * body.radius_m) * (3.0 - (radii / body.radius_m)**2)
    outside = -G * body.mass_kg / radii
    expected = np.where(radii <= body.radius_m, inside, outside)

    np.testing.assert_allclose(body.potential_j_kg(radii), expected, rtol=1e-14)
    np.testing.assert_allclose(body.enclosed_mass_kg(radii), body.mass_kg, rtol=1e-14)


@pytest.mark.parametrize('method', ['density_kg_m3', 'enclosed_mass_kg', 'potential_j_kg', 'escape_speed_m_s'])
@pytest.mark.parametrize('mask', [[False, True], [True, True]])
def test_body_profiles_reject_masked_radii(method, mask):
    body = solar_system_bodies()['Earth']
    radii = np.ma.array([0.0, body.radius_m], mask=mask)
    original_data = radii.data.copy()
    original_mask = radii.mask.copy()

    with pytest.raises(ValueError, match='masked'):
        getattr(body, method)(radii)

    np.testing.assert_array_equal(radii.data, original_data)
    np.testing.assert_array_equal(radii.mask, original_mask)


@pytest.mark.parametrize('method', ['density_kg_m3', 'enclosed_mass_kg', 'potential_j_kg', 'escape_speed_m_s'])
def test_body_profiles_preserve_unmasked_radii(method):
    body = solar_system_bodies()['Earth']
    radii = np.array([0.0, body.radius_m / 2.0, body.radius_m, 2.0 * body.radius_m])
    expected = getattr(body, method)(radii)
    actual = getattr(body, method)(np.ma.array(radii, mask=False))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('method', ['density_kg_m3', 'enclosed_mass_kg', 'potential_j_kg', 'escape_speed_m_s'])
@pytest.mark.parametrize('imaginary_part', [0.0, 1.0])
def test_body_profiles_reject_complex_radii(method, imaginary_part):
    body = solar_system_bodies()['Earth']
    radii = np.array([0.0, body.radius_m + imaginary_part * 1j], dtype=complex)
    with pytest.raises(ValueError, match='real'):
        getattr(body, method)(radii)


@pytest.mark.parametrize('method', ['layer_index', 'composition_at'])
@pytest.mark.parametrize('radius', [np.ma.array(1.0, mask=True), np.complex128(1.0 + 1.0j)])
def test_body_layer_methods_reject_masked_or_complex_radius(method, radius):
    body = solar_system_bodies()['Earth']
    with pytest.raises(ValueError):
        getattr(body, method)(radius)


@pytest.mark.parametrize('method', ['layer_index', 'composition_at'])
def test_body_layer_methods_accept_unmasked_scalar(method):
    body = solar_system_bodies()['Earth']
    radius = body.radius_m / 2.0
    assert getattr(body, method)(np.ma.array(radius, mask=False)) == getattr(body, method)(radius)


def test_cmf_changes_density_profile_but_preserves_mass_radius():
    low_cmf = two_layer_exoplanet("low CMF", 5.0, 1.5, 0.1)
    high_cmf = two_layer_exoplanet("high CMF", 5.0, 1.5, 0.7)
    assert low_cmf.enclosed_mass_kg(low_cmf.radius_m) == pytest.approx(low_cmf.mass_kg)
    assert high_cmf.enclosed_mass_kg(high_cmf.radius_m) == pytest.approx(high_cmf.mass_kg)
    assert low_cmf.density_kg_m3(0.6 * low_cmf.radius_m) != pytest.approx(
        high_cmf.density_kg_m3(0.6 * high_cmf.radius_m)
    )
    assert low_cmf.escape_speed_m_s(low_cmf.radius_m) == pytest.approx(
        high_cmf.escape_speed_m_s(high_cmf.radius_m)
    )