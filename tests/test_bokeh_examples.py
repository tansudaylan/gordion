import importlib.util
from pathlib import Path

import numpy as np
import pytest
from tdpy.verbosity import print


pytest.importorskip("bokeh")
SCRIPT = Path(__file__).parents[1] / "examples" / "planetary_phase_space" / "run.py"
SPEC = importlib.util.spec_from_file_location("gordion_phase_space_example", SCRIPT)
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


def test_phase_space_reuses_adopted_radius_ratio():
    from gordion.bodies import EARTH_RADIUS_M, JUPITER_RADIUS_M, earth_radii_per_jupiter

    assert example.earth_radii_per_jupiter is earth_radii_per_jupiter
    assert example.EARTH_RADII_PER_JUPITER == JUPITER_RADIUS_M / EARTH_RADIUS_M
    assert type(example.EARTH_RADII_PER_JUPITER) is float


def test_phase_space_initializes_radius_ratio_with_shared_function(monkeypatch):
    import runpy
    from unittest.mock import Mock
    import gordion.bodies as bodies

    shared = Mock(wraps=bodies.earth_radii_per_jupiter)
    monkeypatch.setattr(bodies, 'earth_radii_per_jupiter', shared)
    namespace = runpy.run_path(str(SCRIPT))
    shared.assert_called_once_with(bodies.JUPITER_RADIUS_M, bodies.EARTH_RADIUS_M)
    assert namespace['EARTH_RADII_PER_JUPITER'] == bodies.JUPITER_RADIUS_M / bodies.EARTH_RADIUS_M


def test_phase_space_run_tag_uses_shared_utc_timestamp(monkeypatch):
    from unittest.mock import Mock
    from tdpy.paths import utc_microsecond_timestamp

    assert example.utc_microsecond_timestamp is utc_microsecond_timestamp
    shared_time = Mock(return_value="20261124_120102_000003")
    monkeypatch.setattr(example, "utc_microsecond_timestamp", shared_time)
    assert example._run_tag() == "20261124_120102_000003"
    shared_time.assert_called_once_with()


@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
@pytest.mark.parametrize('inherit', [False, True])
def test_exoplanet_phase_space_bokeh_view_writes_html(tmp_path, monkeypatch, typeplotback, inherit):
    from bokeh.models import Axis, Plot
    import tdpy.plotting as plotting

    rows = [
        {
            "planet": "Planet b",
            "host": "Host A",
            "mass_earth": 4.0,
            "surface_escape_speed_km_s": 8.0,
            "mean_interior_dm_speed_km_s": 120.0,
            "mass_provenance": "measured",
        },
        {
            "planet": "Planet c",
            "host": "Host B",
            "mass_earth": 9.0,
            "surface_escape_speed_km_s": 12.0,
            "mean_interior_dm_speed_km_s": 150.0,
            "mass_provenance": "estimated",
        },
    ]

    save = plotting.save_bokeh_html
    captured = []

    def capture_and_save(figure, *args, **kwargs):
        result = save(figure, *args, **kwargs)
        background, foreground = plotting.plot_background_colors(typeplotback)
        for plot in figure.select({'type': Plot}):
            assert plot.background_fill_color == background
            assert plot.border_fill_color == background
        for axis in figure.select({'type': Axis}):
            assert axis.axis_line_color == foreground
            assert axis.major_label_text_color == foreground
        captured.append(figure)
        return result

    monkeypatch.setattr(plotting, 'save_bokeh_html', capture_and_save)
    options = {} if inherit else {'typeplotback': typeplotback}
    outer_theme = typeplotback if inherit else ('dark' if typeplotback == 'white' else 'white')
    with plotting.plot_style(outer_theme):
        output_path = example._plot_bokeh_exoplanet_summary(
            rows, np.array([100.0, 120.0, 150.0]), tmp_path / "catalog.html", **options,
        )

    html = output_path.read_text(encoding="utf-8")
    assert output_path.is_file()
    assert "Planet b" in html
    assert "Mean DM speed" in html
    assert "Core mass fraction" in html
    assert "Inner density" in html
    assert len(captured) == 1


@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
def test_phase_space_cli_applies_requested_theme(monkeypatch, typeplotback):
    import sys
    from tdpy.plotting import plot_background_colors, plot_style

    calls = []

    def capture_grid(seed, tag):
        assert plot_background_colors() == (('black', 'white') if typeplotback == 'dark' else ('white', 'black'))
        calls.append((seed, tag))

    monkeypatch.setattr(example, '_plot_cmf_grid', capture_grid)
    monkeypatch.setattr(sys, 'argv', ['run.py', '--mode', 'cmf', '--typeplotback', typeplotback])
    with plot_style('white'):
        original = dict(example.plt.rcParams)
        assert example.main() == 0
        assert dict(example.plt.rcParams) == original
        assert len(calls) == 1


def test_catalog_phase_space_covers_each_planet_and_cmf(tmp_path, monkeypatch):
    import csv
    from unittest.mock import Mock
    from gordion.catalog import ExoplanetRecord

    records = [
        ExoplanetRecord('Earth analog', 'Host A', 1.0 / example.EARTH_MASSES_PER_JUPITER,
                        1.0 / example.EARTH_RADII_PER_JUPITER, 'measured', None, None),
        ExoplanetRecord('Super-Earth', 'Host B', 5.0 / example.EARTH_MASSES_PER_JUPITER,
                        1.5 / example.EARTH_RADII_PER_JUPITER, 'estimated', 10.0, 1.0),
    ]
    separation = Mock(wraps=example._orbital_separation_m)
    monkeypatch.setattr(example, '_orbital_separation_m', separation)
    monkeypatch.setattr(example, '_visual_directory', lambda: tmp_path)
    monkeypatch.setattr(example, '_data_directory', lambda: tmp_path)
    assert example._plot_exoplanets(records, 12, 17, 'grid', core_mass_fractions=[0.1, 0.33, 0.7]) == 6
    assert separation.call_count == 3
    with (tmp_path / 'exoplanet_phase_space_summary_grid.csv').open(newline='') as stream:
        summaries = list(csv.DictReader(stream))
    with (tmp_path / 'exoplanet_phase_space_samples_grid.csv').open(newline='') as stream:
        samples = list(csv.DictReader(stream))
    assert len(summaries) == 6 and len(samples) == 72
    expected = {(record.name, fraction) for record in records for fraction in (0.1, 0.33, 0.7)}
    assert {(row['planet'], float(row['assumed_cmf'])) for row in summaries} == expected
    assert {(row['planet'], float(row['assumed_cmf'])) for row in samples} == expected
    assert all(float(row['inner_density_kg_m3']) > float(row['outer_density_kg_m3']) for row in summaries)
    assert example._plot_exoplanets(records, 12, 17, 'default') == 2
    with (tmp_path / 'exoplanet_phase_space_samples_default.csv').open(newline='') as stream:
        original = list(csv.DictReader(stream))
    assert [row for row in samples if float(row['assumed_cmf']) == 0.33] == original


@pytest.mark.parametrize('with_orbit', [False, True])
def test_catalog_phase_space_reuses_scalar_percentiles(tmp_path, monkeypatch, with_orbit):
    import csv
    from unittest.mock import Mock
    from PIL import Image
    from gordion.catalog import ExoplanetRecord
    from tdpy.dynamics import circular_orbital_speed
    from tdpy.statistics import scalar_percentiles

    record = ExoplanetRecord('Earth analog', 'Host A', 1.0 / example.EARTH_MASSES_PER_JUPITER,
                            1.0 / example.EARTH_RADII_PER_JUPITER, 'measured',
                            10. if with_orbit else None, 1. if with_orbit else None)
    outputs = [tmp_path / 'old', tmp_path / 'new']
    for output in outputs:
        output.mkdir()
    current = [outputs[0]]
    monkeypatch.setattr(example, '_visual_directory', lambda: current[0])
    monkeypatch.setattr(example, '_data_directory', lambda: current[0])
    monkeypatch.setattr(example, 'scalar_percentiles',
                        lambda values, percentiles: tuple(np.percentile(values, item) for item in percentiles))
    monkeypatch.setattr(example, 'circular_orbital_speed', lambda parameter, radius: np.sqrt(parameter / radius))
    assert example._plot_exoplanets([record], 12, 17, 'test', core_mass_fractions=[.33]) == 1
    current[0] = outputs[1]
    shared = Mock(wraps=scalar_percentiles)
    speed = Mock(wraps=circular_orbital_speed)
    monkeypatch.setattr(example, 'scalar_percentiles', shared)
    monkeypatch.setattr(example, 'circular_orbital_speed', speed)
    assert example._plot_exoplanets([record], 12, 17, 'test', core_mass_fractions=[.33]) == 1
    assert speed.call_count == int(with_orbit)
    if with_orbit:
        body = example._catalog_body(record, .33)
        star_mass = record.host_mass_solar * example.SUN_MASS_KG
        assert speed.call_args.args == (example.G * (star_mass + body.mass_kg),
                                       example._orbital_separation_m(record.period_days, star_mass + body.mass_kg))
    for name in ('exoplanet_phase_space_summary_test.csv', 'exoplanet_phase_space_samples_test.csv'):
        for output in outputs:
            print(f'Reading from {output / name}...')
        assert (outputs[0] / name).read_bytes() == (outputs[1] / name).read_bytes()
    image_name = 'all_exoplanet_velocity_distribution_test.png'
    for output in outputs:
        print(f'Reading from {output / image_name}...')
    with Image.open(outputs[0] / image_name) as first, Image.open(outputs[1] / image_name) as second:
        np.testing.assert_array_equal(np.asarray(first), np.asarray(second))
    print(f'Reading from {outputs[1] / "exoplanet_phase_space_samples_test.csv"}...')
    with (outputs[1] / 'exoplanet_phase_space_samples_test.csv').open(newline='') as stream:
        samples = list(csv.DictReader(stream))
    velocities = np.array([[float(row[name]) for name in ('vx_m_s', 'vy_m_s', 'vz_m_s')]
                           for row in samples])
    speeds = np.linalg.norm(velocities, axis=1)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], speeds)
    assert shared.call_args.args[1] == (16, 84)


@pytest.mark.parametrize(('period_days', 'total_mass_kg'), [(1.0, 1.0e30), (365.25, 2.0e30)])
def test_orbital_separation_preserves_keplerian_formula(period_days, total_mass_kg, monkeypatch):
    from unittest.mock import Mock
    from tdpy.exoplanet import semimajor_axis_from_gravitational_parameter

    assert example._semimajor_axis_kernel is semimajor_axis_from_gravitational_parameter
    shared = Mock(wraps=example._semimajor_axis_kernel)
    monkeypatch.setattr(example, '_semimajor_axis_kernel', shared)
    expected = (example.G * total_mass_kg * (period_days * 86400.0)**2
                / (4.0 * np.pi**2)) ** (1.0 / 3.0)
    assert example._orbital_separation_m(period_days, total_mass_kg) == expected
    shared.assert_called_once_with(example.G * total_mass_kg, period_days * 86400.0)


def test_planetary_example_kepler_kernel_uses_tdpy():
    import subprocess
    import sys

    source = Path(__file__).resolve().parents[1] / 'examples/planetary_phase_space/run.py'
    code = '''
import numpy as np
import runpy, sys
import tdpy.exoplanet
assert callable(tdpy.exoplanet.semimajor_axis_from_gravitational_parameter)
example = runpy.run_path(sys.argv[1])
expected = (example['G'] * 1e30 * (2. * 86400.)**2 / (4.0 * np.pi**2)) ** (1.0 / 3.0)
assert example['_orbital_separation_m'](2., 1e30) == expected
'''
    result = subprocess.run([sys.executable, '-c', code, str(source)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_lagrange_example_retains_earth_and_jupiter_separations(monkeypatch):
    from unittest.mock import Mock
    from tdpy.astro import astronomical_unit_m

    class CapturedSystems(Exception):
        pass

    construct = Mock(wraps=example.BinarySystem)
    reference = Mock(wraps=example.jupiter_reference_orbit_au)
    assert example.astronomical_unit_m is astronomical_unit_m
    unit = Mock(wraps=astronomical_unit_m)
    monkeypatch.setattr(example, 'BinarySystem', construct)
    monkeypatch.setattr(example, 'jupiter_reference_orbit_au', reference)
    monkeypatch.setattr(example, 'astronomical_unit_m', unit)
    monkeypatch.setattr(example, '_catalog_lagrange_systems', Mock(side_effect=CapturedSystems))
    with pytest.raises(CapturedSystems):
        example._plot_lagrange_points([], 1, 0, 'test')
    assert construct.call_args_list[0].args[2] == 1.495978707e11  # [m]
    assert construct.call_args_list[1].args[2] == 5.2044 * 1.495978707e11  # [m]
    reference.assert_called_once_with()
    unit.assert_called_once_with()


def test_planetary_example_astronomical_unit_uses_tdpy():
    import subprocess
    import sys

    source = Path(__file__).resolve().parents[1] / 'examples/planetary_phase_space/run.py'
    code = '''
import runpy, sys
import tdpy.astro
import tdpy.util
assert callable(tdpy.astro.astronomical_unit_m)
example = runpy.run_path(sys.argv[1])
assert example['astronomical_unit_m']() == 1.495978707e11
assert type(example['astronomical_unit_m']()) is float
'''
    result = subprocess.run([sys.executable, '-c', code, str(source)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_planetary_example_uses_reference_nucleon_mass():
    from gordion.capture import reference_nucleon_mass_gev

    assert example.reference_nucleon_mass_gev is reference_nucleon_mass_gev
    assert example.NUCLEON_MASS_GEV == reference_nucleon_mass_gev() == 0.94  # [GeV]


def test_asteria_benchmark_uses_reference_jupiter_values():
    import ast
    from unittest.mock import Mock
    from gordion.bodies import asteria_jupiter_mass_kg, asteria_jupiter_radius_m
    from tdpy.verbosity import print

    source = Path(__file__).resolve().parents[1] / 'examples/asteria_benchmark/run.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'gordion.bodies')
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id in {'radius_m', 'mass_kg'}
                           for target in node.targets)]
    namespace = {}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['asteria_jupiter_mass_kg'] is asteria_jupiter_mass_kg
    assert namespace['asteria_jupiter_radius_m'] is asteria_jupiter_radius_m
    mass = Mock(wraps=asteria_jupiter_mass_kg)
    radius = Mock(wraps=asteria_jupiter_radius_m)
    namespace.update(asteria_jupiter_mass_kg=mass, asteria_jupiter_radius_m=radius)
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['mass_kg'] == 1.898e27  # [kg]
    assert namespace['radius_m'] == 7.0e7  # [m]
    mass.assert_called_once_with()
    radius.assert_called_once_with()


def test_asteria_benchmark_passes_shared_jupiter_values(monkeypatch):
    import importlib.util
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tdpy.verbosity import print

    source = Path(__file__).resolve().parents[1] / 'examples/asteria_benchmark/run.py'
    print(f'Reading from {source}...')
    specification = importlib.util.spec_from_file_location('gordion_asteria_benchmark_test', source)
    benchmark = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(benchmark)
    reference = SimpleNamespace(set_elements=Mock(), multicapture=Mock(return_value=1.0),
                                multicapture_noA=Mock(return_value=1.0))
    model = SimpleNamespace(calculate=Mock(return_value=SimpleNamespace(rate_per_second=1.0, regime='test')))
    monkeypatch.setattr(benchmark.importlib, 'import_module', lambda name: reference)
    monkeypatch.setattr(benchmark, 'CaptureModel', lambda composition: model)
    mass = Mock(wraps=benchmark.asteria_jupiter_mass_kg)
    radius = Mock(wraps=benchmark.asteria_jupiter_radius_m)
    monkeypatch.setattr(benchmark, 'asteria_jupiter_mass_kg', mass)
    monkeypatch.setattr(benchmark, 'asteria_jupiter_radius_m', radius)

    benchmark.main()

    mass.assert_called_once_with()
    radius.assert_called_once_with()
    assert model.calculate.call_count == 6
    for call in model.calculate.call_args_list:
        assert call.args[:2] == (7.0e7, 1.898e27)  # [m], [kg]
    for call in reference.multicapture.call_args_list + reference.multicapture_noA.call_args_list:
        assert call.args[:2] == (7.0e7, 1.898e27)  # [m], [kg]


def test_asteria_benchmark_uses_reference_nucleon_mass():
    import ast
    from unittest.mock import Mock
    from gordion.capture import reference_nucleon_mass_gev
    from tdpy.verbosity import print

    source = Path(__file__).resolve().parents[1] / 'examples/asteria_benchmark/run.py'
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    imports = next(node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'gordion.capture')
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == 'nucleon_mass_gev' for target in node.targets))
    namespace = {}
    exec(compile(ast.Module(body=[imports], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['reference_nucleon_mass_gev'] is reference_nucleon_mass_gev
    shared = Mock(wraps=reference_nucleon_mass_gev)
    namespace['reference_nucleon_mass_gev'] = shared
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['nucleon_mass_gev'] == 0.94  # [GeV]
    shared.assert_called_once_with()


def test_lagrange_system_reuses_keplerian_separation(monkeypatch):
    from unittest.mock import Mock
    from gordion.catalog import ExoplanetRecord

    record = ExoplanetRecord('Planet b', 'HD 108236', 1.0, 1.0, 'measured', 10.0, 1.0)
    separation = Mock(wraps=example._orbital_separation_m)
    monkeypatch.setattr(example, '_orbital_separation_m', separation)
    systems = example._catalog_lagrange_systems([record])
    total_mass = example.SUN_MASS_KG + example.JUPITER_MASS_KG
    separation.assert_called_once_with(10.0, total_mass)
    assert len(systems) == 1
    assert systems[0].separation_m == (example.G * total_mass * (10.0 * 86400.0)**2
                                      / (4.0 * np.pi**2)) ** (1.0 / 3.0)


@pytest.mark.parametrize('fractions', [[], [-0.1], [1.1], [np.nan], [np.inf], [0.3, 0.3]])
def test_catalog_cmf_grid_rejects_invalid_values(fractions):
    with pytest.raises(ValueError, match='Core mass fractions'):
        example._plot_exoplanets([], 12, 17, 'invalid', core_mass_fractions=fractions)


def test_cmf_grid_themes_leave_seeded_numerical_results_unchanged(tmp_path, monkeypatch):
    import csv
    from PIL import Image
    from tdpy.plotting import plot_style

    monkeypatch.setattr(example, '_visual_directory', lambda: tmp_path)
    monkeypatch.setattr(example, '_data_directory', lambda: tmp_path)
    tables = []
    with plot_style('white'):
        for typeplotback in ('white', 'dark'):
            assert example._plot_cmf_grid(17, typeplotback, typeplotback=typeplotback) == 15
            path = tmp_path / f'cmf_profile_summary_{typeplotback}.csv'
            print(f'Reading from {path}...')
            with path.open(newline='') as stream:
                tables.append(list(csv.DictReader(stream)))
            image_path = tmp_path / f'exoplanet_cmf_density_profiles_{typeplotback}.png'
            with Image.open(image_path) as image:
                expected = (0, 0, 0) if typeplotback == 'dark' else (255, 255, 255)
                assert image.convert('RGB').getpixel((0, 0)) == expected
    assert tables[0] == tables[1]