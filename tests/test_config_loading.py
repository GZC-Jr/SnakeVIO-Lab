"""Configuration reuse must preserve values and stay within the code checkout."""
import hashlib
import pytest

from snake_vio.common import io


def test_nested_overrides_replace_lists_and_do_not_leak(tmp_path, monkeypatch):
    monkeypatch.setattr(io, 'CODE', tmp_path)
    (tmp_path / 'base.yaml').write_text('gait:\n  amplitude: 0.25\n  joints: [1, 2]\n  steer: 0\n')
    child = tmp_path / 'child.yaml'
    child.write_text('extends: base.yaml\ngait:\n  joints: [3]\n  steer: -0.05\n')
    resolved = io.load_config(child)
    assert resolved == {'gait': {'amplitude': 0.25, 'joints': [3], 'steer': -0.05}}
    resolved['gait']['amplitude'] = 99
    assert io.load_config(child)['gait']['amplitude'] == 0.25
    assert io.load_config(tmp_path / 'base.yaml')['gait']['joints'] == [1, 2]
    assert io.load_yaml(child)['extends'] == 'base.yaml'  # archived YAML stays literal


def test_inheritance_cycle_and_escape_are_rejected(tmp_path, monkeypatch):
    root = tmp_path / 'code'
    root.mkdir()
    monkeypatch.setattr(io, 'CODE', root)
    a, b = root / 'a.yaml', root / 'b.yaml'
    a.write_text('extends: b.yaml\n')
    b.write_text('extends: a.yaml\n')
    with pytest.raises(ValueError, match='cycle'):
        io.load_config(a)
    (tmp_path / 'outside.yaml').write_text('value: 1\n')
    a.write_text('extends: ../outside.yaml\n')
    with pytest.raises(ValueError, match='escapes'):
        io.load_config(a)
    b.unlink()
    b.symlink_to(tmp_path / 'outside.yaml')
    a.write_text('extends: b.yaml\n')
    with pytest.raises(ValueError, match='escapes'):
        io.load_config(a)


@pytest.mark.parametrize('content', ['[]', 'extends: []', 'extends: null'])
def test_malformed_config_is_rejected(tmp_path, monkeypatch, content):
    monkeypatch.setattr(io, 'CODE', tmp_path)
    path = tmp_path / 'invalid.yaml'
    path.write_text(content)
    with pytest.raises(ValueError):
        io.load_config(path)


@pytest.mark.parametrize('recipe', ['S01_formal', 'S01_newton_formal', 'S02_newton_formal', 'S03_newton_formal',
                                   'pitch_advance', 'pitch_turn_left', 'pitch_turn_right'])
def test_formal_recipes_bind_the_correct_source_model(recipe):
    config = io.load_sequence(io.CODE / 'configs/sequences' / f'{recipe}.yaml')
    expected = ('6b80e8349add8e6624b5f5cfe773757df8d095cfdf8b4a553dd0836f52a6e76d'
                if recipe.startswith('pitch_') else
                '27854537c4f72c44169a38d67e7fb1fc3c434e96183d52e9fa78f49db8763f33')
    assert hashlib.sha256((io.CODE / config['robot']['asset']).read_bytes()).hexdigest() == expected
