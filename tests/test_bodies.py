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