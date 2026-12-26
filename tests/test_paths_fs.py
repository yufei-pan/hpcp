import os
import pytest


def test_get_free_space_bytes_positive(tmp_path, hpcp_mod, reset_hpcp_globals):
	free = hpcp_mod.get_free_space_bytes(str(tmp_path))
	assert isinstance(free, int)
	assert free > 0


def test_get_last_existing_parent_and_is_device(tmp_tree, hpcp_mod, reset_hpcp_globals):
	path = tmp_tree.add_file('a.txt', 'x')
	assert hpcp_mod.is_device(path) is False
	missing = str(tmp_tree.root / 'no' / 'such' / 'dir')
	parent = hpcp_mod.get_last_existing_parent(missing)
	assert os.path.isdir(parent)


def test_src_to_dest_map_trailing_sep(tmp_tree, hpcp_mod, reset_hpcp_globals):
	# Public-ish helper used by remove_extra; documents dest layout contract
	src = str(tmp_tree.src) + os.sep
	dst = str(tmp_tree.dst) + os.sep
	mapping = hpcp_mod._src_to_dest_map([src], [dst])
	assert len(mapping) == 1
	src_abs, dests = mapping[0]
	assert os.path.abspath(str(tmp_tree.dst)) in [os.path.abspath(d) for d in dests]


@pytest.mark.parametrize('has_valid_source', [True, False])
def test_source_validation_removes_all_missing_entries(tmp_path, hpcp_mod, reset_hpcp_globals, has_valid_source):
	paths = [str(tmp_path / 'missing1'), str(tmp_path / 'missing2')]
	valid = tmp_path / 'valid'
	valid.write_text('valid')
	if has_valid_source:
		paths.append(str(valid))
		hpcp_mod.verify_src_path(paths)
		assert paths == [str(valid)]
	else:
		with pytest.raises(RuntimeError, match='No source paths:'):
			hpcp_mod.verify_src_path(paths)
		assert paths == []
	assert len(hpcp_mod.ERRORS) == 2


def test_a_destination_is_one_path_whatever_it_holds(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""-d '/mnt/disk*' is the directory of that name (from 10.06; a pattern before), and never one destination a character."""
	for name in ('disk1', 'disk2', 'other'):
		(tmp_path / name).mkdir()
	monkeypatch.chdir(tmp_path / 'other')
	src = [str(tmp_path / 'src') + os.sep]
	(tmp_path / 'src').mkdir()
	dests, _, _ = hpcp_mod.get_dests([str(tmp_path / 'disk*') + os.sep], None, [], [], list(src), list(src))
	assert dests == [str(tmp_path / 'disk*') + os.sep]
