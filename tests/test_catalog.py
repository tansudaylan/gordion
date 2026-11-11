"""Tests for the retained NASA Exoplanet Archive CSV reader."""

import csv
import io

import pytest
from tdpy.verbosity import print

from gordion.catalog import fetch_confirmed_exoplanets


@pytest.mark.parametrize('response', [
    b'<html>temporary server error</html>',
    b'pl_name,pl_bmassj\nPlanet b,0.1\n',
    b'pl_name,hostname,pl_bmassj,pl_radj,pl_bmassprov,pl_orbper,st_mass\nPlanet b,Host,,0.1,Mass,8,1\n',
])
def test_invalid_refresh_preserves_existing_catalog(tmp_path, monkeypatch, response):
    import gordion.catalog as catalog

    path = tmp_path / 'planetary_systems.csv'
    original = (b'pl_name,hostname,pl_bmassj,pl_radj,pl_bmassprov,pl_orbper,st_mass\n'
                b'Existing b,Host,0.05,0.12,Mass,8,0.9\n')
    print(f'Writing to {path}...')
    path.write_bytes(original)
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(response))

    with pytest.raises(ValueError):
        fetch_confirmed_exoplanets(refresh=True, cache_path=path)

    print(f'Reading from {path}...')
    assert path.read_bytes() == original
    assert [record.name for record in fetch_confirmed_exoplanets(cache_path=path)] == ['Existing b']


@pytest.mark.parametrize('response', [
    b'hostname,pl_bmassj,pl_radj,pl_orbper,st_mass\nHost,0.1,0.2,8,1\n',
    b'pl_name,hostname,pl_bmassj,pl_radj,pl_orbper,st_mass\n,Host,0.1,0.2,8,1\n',
    b'pl_name,hostname,pl_bmassj,pl_radj,pl_orbper,st_mass\n   ,Host,0.1,0.2,8,1\n',
    b'pl_name,hostname,pl_bmassj,pl_radj,pl_orbper,st_mass\nPlanet b,Host,0.1,0.2,8,1\nPlanet b,Host,0.2,0.3,9,1\n',
    b'pl_name,hostname,pl_bmassj,pl_radj,pl_orbper,st_mass\nPlanet b,Host,0.1,0.2,8,1\n Planet b  ,Host,0.2,0.3,9,1\n',
])
def test_invalid_planet_identifiers_do_not_replace_cache(tmp_path, monkeypatch, response):
    import gordion.catalog as catalog

    path = tmp_path / 'planetary_systems.csv'
    original = (b'pl_name,hostname,pl_bmassj,pl_radj,pl_bmassprov,pl_orbper,st_mass\n'
                b'Existing b,Host,0.05,0.12,Mass,8,0.9\n')
    print(f'Writing to {path}...')
    path.write_bytes(original)
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(response))

    with pytest.raises(ValueError, match='planet name'):
        fetch_confirmed_exoplanets(refresh=True, cache_path=path)

    print(f'Reading from {path}...')
    assert path.read_bytes() == original


@pytest.mark.parametrize('second_name', ['Planet b', ' Planet b', 'Planet b  ', '\tPlanet b\t'])
def test_cached_catalog_rejects_duplicate_planet_names_without_changes(tmp_path, second_name):
    path = tmp_path / 'planetary_systems.csv'
    original = (b'pl_name,pl_bmassj,pl_radj,pl_orbper,st_mass\n'
                b'Planet b,0.1,0.2,8,1\n'
                + f'{second_name},0.2,0.3,9,1\n'.encode('utf-8'))
    print(f'Writing to {path}...')
    path.write_bytes(original)
    with pytest.raises(ValueError, match='Duplicate planet name'):
        fetch_confirmed_exoplanets(cache_path=path)
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


def test_catalog_preserves_valid_names_and_skips_rows_without_mass(tmp_path):
    path = tmp_path / 'planetary_systems.csv'
    original = (b'pl_name,pl_bmassj,pl_radj,pl_orbper,st_mass\n'
                b'  Planet b  ,0.1,0.2,8,1\n, ,0.2,8,1\nPlanet c,0.2,0.3,9,1\n')
    print(f'Writing to {path}...')
    path.write_bytes(original)
    records = fetch_confirmed_exoplanets(cache_path=path)
    assert [record.name for record in records] == ['  Planet b  ', 'Planet c']
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


def test_catalog_keeps_distinct_case_sensitive_names(tmp_path):
    path = tmp_path / 'planetary_systems.csv'
    original = (b'pl_name,pl_bmassj,pl_radj,pl_orbper,st_mass\n'
                b'  Planet b  ,0.1,0.2,8,1\nPlanet B,0.2,0.3,9,1\n')
    print(f'Writing to {path}...')
    path.write_bytes(original)
    records = fetch_confirmed_exoplanets(cache_path=path)
    assert [record.name for record in records] == ['  Planet b  ', 'Planet B']
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


@pytest.mark.parametrize('malformed_row', [
    b'New b,Host,0.1,0.2,Mass,8\n',
    b'New b,Host,0.1,0.2,Mass,8,1,unexpected\n',
    b'New b,Host,0.1,0.2,Mass,8,1,\n',
])
def test_malformed_csv_row_width_does_not_replace_cache(tmp_path, monkeypatch, malformed_row):
    import gordion.catalog as catalog

    path = tmp_path / 'planetary_systems.csv'
    header = b'pl_name,hostname,pl_bmassj,pl_radj,pl_bmassprov,pl_orbper,st_mass\n'
    original = header + b'Existing b,Host,0.05,0.12,Mass,8,0.9\n'
    print(f'Writing to {path}...')
    path.write_bytes(original)
    response = header + b'Valid b,Host,0.1,0.2,Mass,8,1\n' + malformed_row
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(response))
    with pytest.raises(ValueError, match='columns|fields'):
        fetch_confirmed_exoplanets(refresh=True, cache_path=path)
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


def test_unterminated_csv_quote_does_not_replace_cache(tmp_path, monkeypatch):
    import gordion.catalog as catalog

    path = tmp_path / 'planetary_systems.csv'
    header = b'pl_name,hostname,pl_bmassj,pl_radj,pl_bmassprov,pl_orbper,st_mass\n'
    original = header + b'Existing b,Host,0.05,0.12,Mass,8,0.9\n'
    print(f'Writing to {path}...')
    path.write_bytes(original)
    response = header + b'New b,Host,0.1,0.2,Mass,8,"1\n'
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(response))
    with pytest.raises(csv.Error, match='unexpected end of data'):
        fetch_confirmed_exoplanets(refresh=True, cache_path=path)
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


def test_catalog_accepts_correctly_quoted_names_and_blank_optional_fields(tmp_path):
    path = tmp_path / 'planetary_systems.csv'
    content = io.StringIO()
    writer = csv.writer(content)
    writer.writerow(['pl_name', 'hostname', 'pl_bmassj', 'pl_radj', 'pl_bmassprov', 'pl_orbper', 'st_mass'])
    writer.writerow(['Planet "b", example', 'Host, example', 0.1, 0.2, 'Msin(i)', '', ''])
    original = content.getvalue().encode('utf-8')
    print(f'Writing to {path}...')
    path.write_bytes(original)
    records = fetch_confirmed_exoplanets(cache_path=path)
    assert len(records) == 1
    assert records[0].name == 'Planet "b", example'
    assert records[0].host_name == 'Host, example'
    assert records[0].mass_provenance == 'Msin(i)'
    assert records[0].period_days is None
    assert records[0].host_mass_solar is None
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


@pytest.mark.parametrize('limit_column', ['pl_bmassjlim', 'pl_radjlim'])
@pytest.mark.parametrize('limit_flag', [-1, 1])
def test_catalog_does_not_use_explicit_mass_or_radius_limits_as_values(tmp_path, limit_column, limit_flag):
    path = tmp_path / 'planetary_systems.csv'
    fields = ['pl_name', 'hostname', 'pl_bmassj', 'pl_radj', 'pl_bmassprov',
              'pl_orbper', 'st_mass', 'pl_bmassjlim', 'pl_radjlim']
    control = dict(zip(fields, ['Control b', 'Host', 0.1, 0.2, 'Mass', 8.0, 1.0, 0, 0]))
    bounded = dict(control, pl_name='Bound b')
    bounded[limit_column] = limit_flag
    content = io.StringIO()
    writer = csv.DictWriter(content, fieldnames=fields)
    writer.writeheader()
    writer.writerows([control, bounded])
    original = content.getvalue().encode('utf-8')
    print(f'Writing to {path}...')
    path.write_bytes(original)
    records = fetch_confirmed_exoplanets(cache_path=path)
    assert [record.name for record in records] == ['Control b']
    assert records[0].mass_limit_flag == 0
    assert records[0].radius_limit_flag == 0
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


@pytest.mark.parametrize('flags', [('', ''), ('0', ''), ('', '0'), (' ', ' ')])
def test_catalog_preserves_unknown_limit_metadata(tmp_path, flags):
    path = tmp_path / 'planetary_systems.csv'
    content = ('pl_name,pl_bmassj,pl_radj,pl_orbper,st_mass,pl_bmassjlim,pl_radjlim\n'
               f'Planet b,0.1,0.2,8,1,{flags[0]},{flags[1]}\n')
    print(f'Writing to {path}...')
    path.write_text(content)
    records = fetch_confirmed_exoplanets(cache_path=path)
    assert records[0].mass_limit_flag == (0 if flags[0] == '0' else None)
    assert records[0].radius_limit_flag == (0 if flags[1] == '0' else None)


@pytest.mark.parametrize('column', ['pl_bmassjlim', 'pl_radjlim', 'pl_orbperlim', 'st_masslim'])
@pytest.mark.parametrize('value', ['2', '0.5', 'nan', 'invalid'])
def test_invalid_limit_flags_do_not_replace_cache(tmp_path, monkeypatch, column, value):
    import gordion.catalog as catalog

    path = tmp_path / 'planetary_systems.csv'
    original = b'pl_name,pl_bmassj,pl_radj,pl_orbper,st_mass\nExisting b,0.1,0.2,8,1\n'
    print(f'Writing to {path}...')
    path.write_bytes(original)
    fields = ['pl_name', 'pl_bmassj', 'pl_radj', 'pl_orbper', 'st_mass', 'pl_bmassjlim',
              'pl_radjlim', 'pl_orbperlim', 'st_masslim']
    row = dict(zip(fields, ['Planet b', 0.1, 0.2, 8, 1, 0, 0, 0, 0]))
    row[column] = value
    content = io.StringIO()
    writer = csv.DictWriter(content, fieldnames=fields)
    writer.writeheader()
    writer.writerow(row)
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(content.getvalue().encode('utf-8')))
    with pytest.raises(ValueError, match=column):
        fetch_confirmed_exoplanets(refresh=True, cache_path=path)
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


def test_catalog_containing_only_limits_does_not_replace_cache(tmp_path, monkeypatch):
    import gordion.catalog as catalog

    path = tmp_path / 'planetary_systems.csv'
    original = b'pl_name,pl_bmassj,pl_radj,pl_orbper,st_mass\nExisting b,0.1,0.2,8,1\n'
    print(f'Writing to {path}...')
    path.write_bytes(original)
    response = b'pl_name,pl_bmassj,pl_radj,pl_orbper,st_mass,pl_bmassjlim,pl_radjlim\nBound b,0.1,0.2,8,1,1,0\n'
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(response))
    with pytest.raises(ValueError):
        fetch_confirmed_exoplanets(refresh=True, cache_path=path)
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


@pytest.mark.parametrize('column,attribute', [
    ('pl_orbperlim', 'period_days'), ('st_masslim', 'host_mass_solar'),
])
@pytest.mark.parametrize('flag', [-1, 1])
def test_catalog_does_not_use_optional_orbital_limits_as_exact_values(tmp_path, column, attribute, flag):
    path = tmp_path / 'planetary_systems.csv'
    fields = ['pl_name', 'pl_bmassj', 'pl_radj', 'pl_orbper', 'st_mass', 'pl_orbperlim', 'st_masslim']
    control = dict(zip(fields, ['Planet b', 0.1, 0.2, 8, 1, 0, 0]))
    control[column] = flag
    content = io.StringIO()
    writer = csv.DictWriter(content, fieldnames=fields)
    writer.writeheader()
    writer.writerow(control)
    original = content.getvalue().encode('utf-8')
    print(f'Writing to {path}...')
    path.write_bytes(original)
    records = fetch_confirmed_exoplanets(cache_path=path)
    assert len(records) == 1
    assert getattr(records[0], attribute) is None
    flag_attribute = 'period_limit_flag' if attribute == 'period_days' else 'host_mass_limit_flag'
    assert getattr(records[0], flag_attribute) == flag
    other = 'host_mass_solar' if attribute == 'period_days' else 'period_days'
    assert getattr(records[0], other) == (1.0 if other == 'host_mass_solar' else 8.0)
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


def test_catalog_refresh_requests_limit_metadata(tmp_path, monkeypatch):
    from urllib.parse import parse_qs, urlsplit
    import gordion.catalog as catalog

    requests = []
    response = b'pl_name,pl_bmassj,pl_radj,pl_orbper,st_mass,pl_bmassjlim,pl_radjlim,pl_orbperlim,st_masslim\nPlanet b,0.1,0.2,8,1,0,0,0,0\n'

    def download(request, **kwargs):
        requests.append(request.full_url)
        return io.BytesIO(response)

    monkeypatch.setattr(catalog, 'urlopen', download)
    records = fetch_confirmed_exoplanets(cache_path=tmp_path / 'planetary_systems.csv')
    query = parse_qs(urlsplit(requests[0]).query)['query'][0]
    assert 'pl_bmassjlim' in query and 'pl_radjlim' in query
    assert 'pl_orbperlim' in query and 'st_masslim' in query
    assert records[0].mass_limit_flag == records[0].radius_limit_flag == 0
    assert records[0].period_limit_flag == records[0].host_mass_limit_flag == 0


def test_duplicate_csv_columns_do_not_replace_cache(tmp_path, monkeypatch):
    import gordion.catalog as catalog

    path = tmp_path / 'planetary_systems.csv'
    original = b'previous cache\n'
    print(f'Writing to {path}...')
    path.write_bytes(original)
    response = (b'pl_name,pl_bmassj,pl_radj,pl_orbper,st_mass,pl_bmassj\n'
                b'Planet b,0.1,0.2,8,1,100\n')
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(response))

    with pytest.raises(ValueError, match='duplicate columns'):
        fetch_confirmed_exoplanets(refresh=True, cache_path=path)
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


@pytest.mark.parametrize('symlinked', [False, True])
def test_valid_refresh_replaces_cache_and_preserves_permissions(tmp_path, monkeypatch, symlinked):
    import gordion.catalog as catalog

    target = tmp_path / 'actual.csv'
    print(f'Writing to {target}...')
    target.write_bytes(b'old cache\n')
    target.chmod(0o640)
    path = tmp_path / 'linked.csv' if symlinked else target
    if symlinked:
        path.symlink_to(target.name)
    response = (b'pl_name,hostname,pl_bmassj,pl_radj,pl_bmassprov,pl_orbper,st_mass\n'
                b'New b,Host,0.1,0.2,Mass,8,1\n')
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(response))

    records = fetch_confirmed_exoplanets(refresh=True, cache_path=path)

    assert [record.name for record in records] == ['New b']
    print(f'Reading from {target}...')
    assert target.read_bytes() == response
    assert target.stat().st_mode & 0o777 == 0o640
    assert path.is_symlink() == symlinked
    assert not list(tmp_path.glob('.actual.csv.*'))


def test_failed_refresh_replacement_preserves_cache(tmp_path, monkeypatch):
    import gordion.catalog as catalog

    path = tmp_path / 'planetary_systems.csv'
    original = b'original cache\n'
    print(f'Writing to {path}...')
    path.write_bytes(original)
    response = (b'pl_name,hostname,pl_bmassj,pl_radj,pl_bmassprov,pl_orbper,st_mass\n'
                b'New b,Host,0.1,0.2,Mass,8,1\n')
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(response))

    def fail_replace(source, destination):
        raise OSError('replacement failed')

    monkeypatch.setattr(catalog.os, 'replace', fail_replace)
    with pytest.raises(OSError, match='replacement failed'):
        fetch_confirmed_exoplanets(refresh=True, cache_path=path)
    print(f'Reading from {path}...')
    assert path.read_bytes() == original
    assert not list(tmp_path.glob('.planetary_systems.csv.*'))


def test_network_failure_preserves_existing_cache(tmp_path, monkeypatch):
    import gordion.catalog as catalog

    path = tmp_path / 'planetary_systems.csv'
    original = b'previous cache\n'
    print(f'Writing to {path}...')
    path.write_bytes(original)

    def fail_download(*args, **kwargs):
        raise OSError('download failed')

    monkeypatch.setattr(catalog, 'urlopen', fail_download)
    with pytest.raises(OSError, match='download failed'):
        fetch_confirmed_exoplanets(refresh=True, cache_path=path)
    print(f'Reading from {path}...')
    assert path.read_bytes() == original


def test_invalid_first_download_does_not_create_cache(tmp_path, monkeypatch):
    import gordion.catalog as catalog

    path = tmp_path / 'new' / 'planetary_systems.csv'
    monkeypatch.setattr(catalog, 'urlopen', lambda *args, **kwargs: io.BytesIO(b'<html>error</html>'))
    with pytest.raises(ValueError):
        fetch_confirmed_exoplanets(cache_path=path)
    assert not path.exists()


def test_catalog_keeps_mass_provenance_and_optional_orbital_data(tmp_path):
    path = tmp_path / "planetary_systems.csv"
    print(f"Writing to {path}...")
    path.write_text(
        "pl_name,hostname,pl_bmassj,pl_radj,pl_bmassprov,pl_orbper,st_mass\n"
        "Planet b,Host A,0.05,0.12,Mass,8.0,0.9\n"
        "Planet c,Host B,0.02,0.10,Msin(i),,\n"
        "Planet d,Host C,,0.20,Mass,4.0,1.0\n",
        encoding="utf-8",
    )

    records = fetch_confirmed_exoplanets(cache_path=path)

    assert [record.name for record in records] == ["Planet b", "Planet c"]
    assert records[0].period_days == 8.0
    assert records[0].host_mass_solar == 0.9
    assert records[1].mass_provenance == "Msin(i)"
    assert all(record.mass_limit_flag is None and record.radius_limit_flag is None for record in records)
    assert all(record.period_limit_flag is None and record.host_mass_limit_flag is None for record in records)
    assert records[1].period_days is None
    assert records[1].host_mass_solar is None


@pytest.mark.parametrize('field', ['pl_bmassj', 'pl_radj', 'pl_orbper', 'st_mass'])
@pytest.mark.parametrize('invalid', ['nan', 'inf', '-inf'])
def test_catalog_does_not_promote_nonfinite_measurements(field, invalid, tmp_path):
    path = tmp_path / 'nonfinite_catalog.csv'
    control = {
        'pl_name': 'Finite planet', 'hostname': 'Host',
        'pl_bmassj': '0.05', 'pl_radj': '0.12', 'pl_bmassprov': 'Msin(i)',
        'pl_orbper': '8.0', 'st_mass': '0.9',
    }
    candidate = dict(control, pl_name='Nonfinite planet')
    candidate[field] = invalid
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(control))
        writer.writeheader()
        writer.writerows([candidate, control])
    original = path.read_bytes()

    records = fetch_confirmed_exoplanets(cache_path=path)

    if field in {'pl_bmassj', 'pl_radj'}:
        assert [record.name for record in records] == ['Finite planet']
    else:
        assert [record.name for record in records] == ['Nonfinite planet', 'Finite planet']
        assert getattr(records[0], 'period_days' if field == 'pl_orbper' else 'host_mass_solar') is None
    assert records[-1].mass_jupiter == 0.05
    assert records[-1].radius_jupiter == 0.12
    assert records[-1].period_days == 8.0
    assert records[-1].host_mass_solar == 0.9
    assert records[-1].mass_provenance == 'Msin(i)'
    assert path.read_bytes() == original
    if field in {'pl_bmassj', 'pl_radj'}:
        with path.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(control))
            writer.writeheader()
            writer.writerow(candidate)
        invalid_only = path.read_bytes()
        with pytest.raises(ValueError, match='finite positive mass and radius'):
            fetch_confirmed_exoplanets(cache_path=path)
        assert path.read_bytes() == invalid_only