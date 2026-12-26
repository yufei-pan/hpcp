"""9.74: plain -rm and -rme remove by directory descriptors, never through a symlink swapped into the tree."""
import os
import shutil
import sys

import pytest


def _swap_for_a_symlink(directory, target):
	"""Replace directory (and what it holds) with a symlink to target, as another user writing the tree could."""
	shutil.rmtree(str(directory))
	os.symlink(str(target), str(directory))


def _victim(tmp_path):
	victim = tmp_path / 'victim'
	(victim / 'sub').mkdir(parents=True)
	(victim / 'f.txt').write_text('not yours')
	(victim / 'sub' / 'g.txt').write_text('not yours')
	(victim / 'empty').mkdir()
	return victim


def _victim_intact(victim):
	return ((victim / 'f.txt').read_text() == 'not yours' and (victim / 'sub' / 'g.txt').read_text() == 'not yours'
		and (victim / 'empty').is_dir())


def _tree(root):
	(root / 'sub').mkdir(parents=True)
	(root / 'f.txt').write_text('remove')
	(root / 'sub' / 'g.txt').write_text('remove')
	(root / 'empty').mkdir()


MODES = [
	pytest.param(dict(single_thread=True), True, id='serial'),
	pytest.param(dict(single_thread=False, max_workers=2, parallel_file_listing=True), True, id='parallel-listing'),
	pytest.param(dict(single_thread=False, max_workers=2), False, id='rwloff'),
]


@pytest.mark.parametrize('opts, remove_while_listing', MODES)
def test_plain_remove_never_follows_a_root_replaced_while_asking(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, opts, remove_while_listing):
	"""`hpcp -rm /scratch/u/tree` as root: while the y/n prompt waits, the user renames tree away and leaves a symlink to
	/etc. 9.73 removed that symlink and said nothing. The root is pinned before the prompt: a replaced root is reported
	and nothing is removed through it."""
	src = tmp_path / 'src'
	_tree(src)
	victim = _victim(tmp_path)
	monkeypatch.setattr(hpcp_mod, 'REMOVE_FILES_WHILE_LISTING', remove_while_listing)
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	def answer():
		os.rename(str(src), str(tmp_path / 'moved-away'))
		os.symlink(str(victim), str(src))
		return 'y'
	monkeypatch.setattr('builtins.input', answer)
	hpcp_mod.process_remove([str(src)], remove_force=False, **opts)
	assert _victim_intact(victim)
	assert (tmp_path / 'moved-away' / 'f.txt').read_text() == 'remove'
	assert any(error.startswith('Remove process exception') for error in hpcp_mod.ERRORS)


def test_serial_remove_never_enters_a_directory_swapped_after_its_parent_was_read(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""The walk lists src, then src/sub is swapped for a symlink before the walk enters it: O_NOFOLLOW stops it."""
	src = tmp_path / 'src'
	_tree(src)
	victim = _victim(tmp_path)
	real = hpcp_mod._dir_entries
	calls = []
	def dir_entries(fd, *frame):
		entries = real(fd, *frame)
		calls.append(fd)
		if len(calls) == 1:
			_swap_for_a_symlink(src / 'sub', victim)
		return entries
	monkeypatch.setattr(hpcp_mod, '_dir_entries', dir_entries)
	hpcp_mod.process_remove([str(src)], single_thread=True, remove_force=True)
	assert _victim_intact(victim)


def test_parallel_remove_refuses_a_directory_whose_path_now_leads_elsewhere(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""-pfl: a worker opens its directory by path; one reached through a swapped symlink has another identity."""
	src = tmp_path / 'src'
	_tree(src)
	victim = _victim(tmp_path)
	sub_id = hpcp_mod._path_identity(str(src / 'sub'))
	_swap_for_a_symlink(src / 'sub', victim / 'sub')
	removed, subdirectories = hpcp_mod._remove_directory_entries(str(src / 'sub'), sub_id)
	assert (removed, subdirectories) == (0, [])
	assert _victim_intact(victim)
	assert any(error.startswith('Remove process exception') for error in hpcp_mod.ERRORS)


def test_rwloff_remove_never_follows_a_directory_swapped_after_the_listing(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	src = tmp_path / 'src'
	_tree(src)
	victim = _victim(tmp_path)
	real = hpcp_mod.get_file_list
	def get_file_list(*args, **kwargs):
		result = real(*args, **kwargs)
		_swap_for_a_symlink(src / 'sub', victim / 'sub')
		return result
	monkeypatch.setattr(hpcp_mod, 'get_file_list', get_file_list)
	monkeypatch.setattr(hpcp_mod, 'REMOVE_FILES_WHILE_LISTING', False)
	hpcp_mod.process_remove([str(src)], single_thread=False, max_workers=2, remove_force=True)
	assert _victim_intact(victim)


@pytest.mark.parametrize('single_thread', [True, False])
def test_remove_extra_files_never_follows_a_directory_swapped_while_asking(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, single_thread):
	"""-rme lists the destination, asks y/n, then deletes: a destination directory swapped for a symlink meanwhile
	led the deletion outside the destination (by path, os.remove / shutil.rmtree)."""
	src, dst = tmp_path / 'src', tmp_path / 'dst'
	src.mkdir()
	(dst / 'sub').mkdir(parents=True)
	(dst / 'sub' / 'g.txt').write_text('extra')
	victim = _victim(tmp_path)
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	def answer():
		_swap_for_a_symlink(dst / 'sub', victim / 'sub')
		return 'y'
	monkeypatch.setattr('builtins.input', answer)
	hpcp_mod.remove_extra_files([], [str(dst) + os.sep], 2, False, 1, single_thread=single_thread, src_paths=[str(src) + os.sep])
	assert _victim_intact(victim)


def test_remove_extra_dirs_never_follows_a_directory_swapped_after_the_walk(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	src, dst = tmp_path / 'src', tmp_path / 'dst'
	src.mkdir()
	(dst / 'extra' / 'empty').mkdir(parents=True)
	victim = _victim(tmp_path)
	real_walk = hpcp_mod._walk
	def walk(*args, **kwargs):
		yield from real_walk(*args, **kwargs)
		_swap_for_a_symlink(dst / 'extra', victim)
	monkeypatch.setattr(hpcp_mod, '_walk', walk)
	hpcp_mod.remove_extra_dirs([str(src) + os.sep], [str(dst) + os.sep])
	# The swap did happen (the hook ran): dst/extra is the symlink now, and nothing was removed through it.
	assert os.path.islink(dst / 'extra')
	assert _victim_intact(victim)


@pytest.mark.parametrize('scan_mode', ['fd', 'proc'], indirect=True)
def test_plain_remove_opens_each_directory_once(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, scan_mode):
	"""No slower than 9.73: one open per directory and no stat per file (a server round trip each on Lustre), on
	Python 3.6 too (/proc/self/fd/N: 9.74 stat'ed each entry there)."""
	src = tmp_path / 'src'
	directories = 0
	for top in range(3):
		path = src / ('t%d' % top)
		for level in range(4):
			path = path / ('l%d' % level)
			path.mkdir(parents=True)
			directories += 1
			for index in range(5):
				(path / ('f%d' % index)).write_text('x')
	directories += 3 + 1
	opens, stats = [], []
	real_open, real_stat = os.open, os.stat
	monkeypatch.setattr(hpcp_mod.os, 'open', lambda *a, **k: opens.append(a[0]) or real_open(*a, **k))
	monkeypatch.setattr(hpcp_mod.os, 'stat', lambda *a, **k: stats.append(a[0]) or real_stat(*a, **k))
	hpcp_mod.process_remove([str(src)], single_thread=True, remove_force=True)
	assert not src.exists()
	# And the root's pin, opened (_directory_identity: a filesystem mounted on entering it is mounted).
	assert len(opens) <= directories + 3
	# A few checks of the root itself (exists, isdir, its identity); none per file (60 here).
	assert len(stats) <= 6


@pytest.mark.parametrize('opts, remove_while_listing', MODES)
def test_plain_remove_counts_what_it_removed(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, opts, remove_while_listing):
	src = tmp_path / 'src'
	_tree(src)
	os.symlink('f.txt', str(src / 'ln'))
	monkeypatch.setattr(hpcp_mod, 'REMOVE_FILES_WHILE_LISTING', remove_while_listing)
	hpcp_mod.process_remove([str(src)], remove_force=True, **opts)
	assert not src.exists()
	assert 'Removed 3 files and links' in capsys.readouterr().out
	# The final walk would remove what a crashed pool job left: no failure may be recorded.
	assert [error for error in hpcp_mod.ERRORS if hpcp_mod._is_failure(error)] == []


def test_plain_remove_of_a_symlink_root_removes_the_link_only(tmp_path, hpcp_mod, reset_hpcp_globals):
	real = tmp_path / 'real'
	_tree(real)
	os.symlink(str(real), str(tmp_path / 'ln'))
	hpcp_mod.process_remove([str(tmp_path / 'ln') + os.sep], single_thread=True, remove_force=True)
	assert not os.path.lexists(tmp_path / 'ln')
	assert (real / 'f.txt').read_text() == 'remove'


def test_plain_remove_after_a_cached_listing_still_removes_everything(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	src = tmp_path / 'src'
	_tree(src)
	hpcp_mod.get_file_list(str(src), parallel_file_listing=False)
	(src / 'late.txt').write_text('after the cached listing')
	monkeypatch.setattr(hpcp_mod, 'REMOVE_FILES_WHILE_LISTING', False)
	hpcp_mod.process_remove([str(src)], single_thread=True, remove_force=True)
	assert not src.exists()


@pytest.mark.parametrize('root', ['/', '//', '/.', '/usr/..'])  # (not /tmp/..: on macOS /tmp is a link, and its .. is no root)
def test_plain_remove_refuses_the_filesystem_root(hpcp_mod, reset_hpcp_globals, monkeypatch, root):
	"""As rm's --preserve-root: `hpcp -rm /` is refused (9.73 hung in a loop on it). Every removal is stubbed to fail
	the test first, so a missing guard cannot remove anything here."""
	def refuse(*args, **kwargs):
		raise AssertionError('a removal ran for the filesystem root')
	for name in ('_remove_tree_fd', '_remove_one_listed', '_remove_trees_parallel', 'delete_file_list_parallel', '_remove_listed_files'):
		monkeypatch.setattr(hpcp_mod, name, refuse)
	with pytest.raises(RuntimeError, match='^Invalid arguments'):
		hpcp_mod.process_remove([root], single_thread=True, remove_force=True)


def test_plain_remove_of_a_symlink_to_the_root_removes_the_link(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	def refuse(*args, **kwargs):
		raise AssertionError('a tree removal ran for a link to /')
	for name in ('_remove_tree_fd', '_remove_trees_parallel', 'delete_file_list_parallel'):
		monkeypatch.setattr(hpcp_mod, name, refuse)
	os.symlink(os.sep, str(tmp_path / 'to-root'))
	hpcp_mod.process_remove([str(tmp_path / 'to-root')], single_thread=True, remove_force=True)
	assert not os.path.lexists(tmp_path / 'to-root')


# ---- 9.74: review of main..HEAD ----

def _answer_yes(monkeypatch):
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	monkeypatch.setattr('builtins.input', lambda: 'y')


def test_remove_extra_into_a_symlinked_destination_removes_the_extras(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""`hpcp src/ /scratch/link/ -rme`, link -> a directory: the destination as given is trusted (9.73 removed there)."""
	src, real = tmp_path / 'src', tmp_path / 'real'
	src.mkdir()
	(real / 'extra-dir').mkdir(parents=True)
	(real / 'extra.txt').write_text('extra')
	os.symlink(str(real), str(tmp_path / 'link'))
	_answer_yes(monkeypatch)
	dest = str(tmp_path / 'link') + os.sep
	hpcp_mod.remove_extra_files([], [dest], 2, False, 1, single_thread=True, src_paths=[str(src) + os.sep])
	hpcp_mod.remove_extra_dirs([str(src) + os.sep], [dest])
	assert not (real / 'extra.txt').exists() and not (real / 'extra-dir').exists()
	assert [error for error in hpcp_mod.ERRORS if hpcp_mod._is_failure(error)] == []


def _stored_names(hpcp_mod, dest):
	"""The names a stored list made of dest as it is now would hold (what -fl STORED compares with)."""
	files, links, _, _ = hpcp_mod.get_file_list(dest, max_workers=1, parallel_file_listing=False)
	return hpcp_mod.trim_paths(files, dest) | hpcp_mod.trim_paths(links, dest)


def test_legacy_remove_extra_with_a_relative_destination_removes_the_extras(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""-fl list -rme data/ (no src_paths): the extras are built relative to the CWD; they were dropped silently."""
	(tmp_path / 'data').mkdir()
	(tmp_path / 'data' / 'keep').write_text('keep')
	monkeypatch.chdir(tmp_path)
	known = _stored_names(hpcp_mod, 'data/')
	(tmp_path / 'data' / 'extra').write_text('extra')
	_answer_yes(monkeypatch)
	hpcp_mod.remove_extra_files(known, ['data/'], 2, False, 1, single_thread=True)
	assert not (tmp_path / 'data' / 'extra').exists() and (tmp_path / 'data' / 'keep').exists()


def test_parallel_remove_of_a_tree_deeper_than_path_max_records_no_error(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""-pfl jobs open their directory by path; one too deep for that is left to the descriptor walk, which reaches it
	relative to its parent: removed, and no false error (9.73 recorded none)."""
	root = tmp_path / 'deep'
	root.mkdir()
	monkeypatch.chdir(root)
	for _ in range(30):
		os.mkdir('d' * 200)
		os.chdir('d' * 200)
	with open('bottom.txt', 'w') as f:
		f.write('x')
	os.chdir(str(tmp_path))
	hpcp_mod.process_remove([str(root)], single_thread=False, max_workers=2, parallel_file_listing=True, remove_force=True)
	assert not root.exists()
	assert [error for error in hpcp_mod.ERRORS if hpcp_mod._is_failure(error)] == []


def test_serial_plain_remove_honours_the_file_rate_limit(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	src = tmp_path / 'src'
	_tree(src)
	calls = []
	monkeypatch.setattr(hpcp_mod, 'FILES_RATE_LIMIT', 1000)
	monkeypatch.setattr(hpcp_mod, '_file_list_rate_limit', lambda state, increment=1: calls.append(increment))
	hpcp_mod.process_remove([str(src)], single_thread=True, remove_force=True)
	assert not src.exists()
	assert len(calls) == 2


def test_parallel_plain_remove_honours_the_file_rate_limit(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""-pfl -F 50: 60 files in 6 directories of 10. Jobs are queued only while under the limit, up to 4 at a time (as
	9.73's paced listing): 40 go at once, the last 20 only at 40 / 50 = 0.8 s."""
	import time
	src = tmp_path / 'src'
	for index in range(6):
		(src / ('d%d' % index)).mkdir(parents=True)
		for number in range(10):
			(src / ('d%d' % index) / ('f%d' % number)).write_text('x')
	monkeypatch.setattr(hpcp_mod, 'FILES_RATE_LIMIT', 50)
	start = time.monotonic()
	hpcp_mod.process_remove([str(src)], single_thread=False, max_workers=2, parallel_file_listing=True, remove_force=True)
	assert not src.exists()
	assert time.monotonic() - start >= 0.7


def test_fallback_walk_removes_a_symlink_to_a_directory(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Without descriptor support os.walk lists a link to a directory among the directories: it is a link, removed."""
	src, other = tmp_path / 'src', tmp_path / 'other'
	(src / 'sub').mkdir(parents=True)
	other.mkdir()
	(other / 'keep.txt').write_text('keep')
	os.symlink('../../other', str(src / 'sub' / 'ln'))
	monkeypatch.setattr(hpcp_mod, '_DIR_FD_WALK', False)
	hpcp_mod.process_remove([str(src)], single_thread=True, remove_force=True)
	assert not src.exists()
	assert (other / 'keep.txt').read_text() == 'keep'


def test_serial_walk_removes_an_entry_that_became_a_directory(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Read as a file, a directory (with a file) by the time it is unlinked: removed as a directory, no error."""
	src = tmp_path / 'src'
	(src / 'x').mkdir(parents=True)
	(src / 'x' / 'inside.txt').write_text('x')
	real = hpcp_mod._dir_entries
	def dir_entries(fd, *frame):
		return [(name, False if name == 'x' else is_dir) for name, is_dir in real(fd, *frame)]
	monkeypatch.setattr(hpcp_mod, '_dir_entries', dir_entries)
	hpcp_mod.process_remove([str(src)], single_thread=True, remove_force=True)
	assert not src.exists()
	assert [error for error in hpcp_mod.ERRORS if hpcp_mod._is_failure(error)] == []


@pytest.mark.parametrize('remove_while_listing', [True, False])
def test_plain_remove_leaves_no_cached_listing_of_what_it_removed(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, remove_while_listing):
	src = tmp_path / 'src'
	_tree(src)
	monkeypatch.setattr(hpcp_mod, 'REMOVE_FILES_WHILE_LISTING', remove_while_listing)
	hpcp_mod.process_remove([str(src)], single_thread=False, max_workers=2, remove_force=True)
	assert not any(str(src) in str(key) for key in hpcp_mod._get_file_list_cache)


def test_remove_extra_leaves_no_cached_listing_of_the_destination(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	src, dst = tmp_path / 'src', tmp_path / 'dst'
	src.mkdir()
	dst.mkdir()
	(dst / 'extra.txt').write_text('extra')
	_answer_yes(monkeypatch)
	hpcp_mod.remove_extra_files([], [str(dst) + os.sep], 2, False, 1, single_thread=True, src_paths=[str(src) + os.sep])
	assert not (dst / 'extra.txt').exists()
	assert not any(str(dst) in str(key) for key in hpcp_mod._get_file_list_cache)


@pytest.mark.parametrize('legacy', [True, False])
def test_remove_extra_never_unlinks_the_target_of_a_destination_that_is_a_symlink(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, legacy):
	"""Security review: `-rme src dst` where dst was replaced by a symlink to /etc/shadow (here: victim.txt). Listed
	plainly, dst is the link, and an extra; resolving the destination would unlink its target. The link goes, as in
	9.73 (os.remove(dest)), never what it points to. A stored list that names nothing of the tree (legacy, here an empty
	one) is nothing known, so there the link stays: the target is untouched either way."""
	src = tmp_path / 'src'
	src.mkdir()
	(tmp_path / 'victim.txt').write_text('not yours')
	dst = tmp_path / 'dst'
	os.symlink(str(tmp_path / 'victim.txt'), str(dst))
	_answer_yes(monkeypatch)
	if legacy:
		hpcp_mod.remove_extra_files(set(), [str(dst)], 2, False, 1, single_thread=True)
	else:
		hpcp_mod.remove_extra_files([], [str(dst)], 2, False, 1, single_thread=True, src_paths=[str(src) + os.sep])
	assert (tmp_path / 'victim.txt').read_text() == 'not yours'
	assert os.path.lexists(dst) == legacy


# ---- 9.74: re-review of 418ca7e..HEAD ----

@pytest.mark.parametrize('dest', ['data', '.'])
def test_legacy_remove_extra_with_a_bare_relative_destination_removes_the_extras(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, dest):
	"""`hpcp data -fl list -rme`: dirname('data') is '', and the fallback to '/' put every extra under / (9.73 removed
	'/data/extra'; 9.74 refused them all). The fallback is the CWD."""
	work = tmp_path / 'work'
	(work / 'data').mkdir(parents=True)
	(work / 'data' / 'keep').write_text('keep')
	monkeypatch.chdir(work if dest == 'data' else work / 'data')
	known = _stored_names(hpcp_mod, dest)
	(work / 'data' / 'extra').write_text('extra')
	_answer_yes(monkeypatch)
	hpcp_mod.remove_extra_files(known, [dest], 2, False, 1, single_thread=True)
	assert not (work / 'data' / 'extra').exists() and (work / 'data' / 'keep').exists()
	assert [error for error in hpcp_mod.ERRORS if hpcp_mod._is_failure(error)] == []


def test_remove_extra_refuses_a_destination_replaced_after_the_copy(tmp_path, hpcp_mod, reset_hpcp_globals, require_linux, monkeypatch):
	"""Re-review: destinations were pinned when -rme started, after the copy. dst renamed away and replaced by a symlink
	to the victim's home in between: -rme listed the victim and removed what the source lacks. Pinned before the copy,
	a destination that now leads elsewhere is not cleaned."""
	src, dst = tmp_path / 'src', tmp_path / 'dst'
	src.mkdir()
	(src / 'a.txt').write_text('a')
	dst.mkdir()
	(dst / 'stale.txt').write_text('stale')
	victim = _victim(tmp_path)
	real = hpcp_mod.create_sym_links
	def create_sym_links(*args, **kwargs):
		os.rename(str(dst), str(tmp_path / 'moved-away'))
		os.symlink(str(victim), str(dst))
		return real(*args, **kwargs)
	monkeypatch.setattr(hpcp_mod, 'create_sym_links', create_sym_links)
	_answer_yes(monkeypatch)
	rc = hpcp_mod.hpcp([str(src) + os.sep], dest_paths=[str(dst) + os.sep], remove_extra=True, single_thread=True, batch=True)
	assert _victim_intact(victim)
	assert rc != 0
	assert (tmp_path / 'moved-away' / 'a.txt').read_text() == 'a'


def test_parallel_remove_paces_a_wide_directory(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Re-review: -pfl gated only the queueing of jobs, so one directory of many files went at full speed. The jobs
	share one counter: 100 files at -F 100 take about a second."""
	import time
	src = tmp_path / 'src'
	(src / 'wide').mkdir(parents=True)
	for number in range(100):
		(src / 'wide' / ('f%d' % number)).write_text('x')
	monkeypatch.setattr(hpcp_mod, 'FILES_RATE_LIMIT', 100)
	start = time.monotonic()
	hpcp_mod.process_remove([str(src)], single_thread=False, max_workers=2, parallel_file_listing=True, remove_force=True)
	assert not src.exists()
	assert time.monotonic() - start >= 0.8


def test_serial_remove_extra_and_move_honour_the_file_rate_limit(tmp_path, hpcp_mod, reset_hpcp_globals, require_linux, monkeypatch):
	calls = []
	monkeypatch.setattr(hpcp_mod, 'FILES_RATE_LIMIT', 1000)
	monkeypatch.setattr(hpcp_mod, '_file_list_rate_limit', lambda state, increment=1: calls.append(state is not None))
	src, dst = tmp_path / 'src', tmp_path / 'dst'
	src.mkdir()
	(dst / 'sub').mkdir(parents=True)
	for name in ('x1', 'x2', 'sub/x3'):
		(dst / name).write_text('extra')
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	# The listing is paced too (as in 9.73): count from the prompt on, the removal only.
	monkeypatch.setattr('builtins.input', lambda: calls.clear() or 'y')
	hpcp_mod.remove_extra_files([], [str(dst) + os.sep], 2, False, 1, single_thread=True, src_paths=[str(src) + os.sep])
	assert calls == [True] * 3
	calls.clear()
	moved = tmp_path / 'moved'
	(moved / 'sub').mkdir(parents=True)
	files = [str(moved / 'a'), str(moved / 'sub' / 'b')]
	for path in files:
		open(path, 'w').close()
	hpcp_mod.remove_moved_sources([str(moved)], files, {}, single_thread=True, remove_force=True,
		root_ids=hpcp_mod._source_identities([str(moved)]))
	assert calls == [True] * 2


def test_rwloff_walk_is_paced_from_when_it_starts(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""The walk after -rwloff's listing must not inherit the listing's time as credit: 10 entries left for the walk
	at -F 10 take about a second even after a slow listing."""
	import time
	src = tmp_path / 'src'
	src.mkdir()
	real = hpcp_mod.get_file_list
	def slow_listing(*args, **kwargs):
		result = real(*args, **kwargs)
		time.sleep(1.2)
		for number in range(10):
			(src / ('late%d' % number)).write_text('x')
		return result
	monkeypatch.setattr(hpcp_mod, 'get_file_list', slow_listing)
	monkeypatch.setattr(hpcp_mod, 'REMOVE_FILES_WHILE_LISTING', False)
	monkeypatch.setattr(hpcp_mod, 'FILES_RATE_LIMIT', 10)
	start = time.monotonic()
	hpcp_mod.process_remove([str(src)], single_thread=False, max_workers=2, remove_force=True)
	assert not src.exists()
	# 1.2 s of listing, then about 0.9 s for the 10 paced unlinks (with the listing's time as credit: none).
	assert time.monotonic() - start >= 1.2 + 0.7


def test_move_second_pass_enters_a_directory_whose_type_check_failed(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Re-review: an entry whose lstat failed (no d_type) was taken as a file: in a move's second pass a directory left
	in place and named as unlisted. It is tried as a directory first."""
	root = tmp_path / 'src'
	(root / 'sub' / 'empty').mkdir(parents=True)
	real = hpcp_mod._dir_entries
	monkeypatch.setattr(hpcp_mod, '_dir_entries', lambda fd, *frame: [(name, None if name == 'sub' else is_dir) for name, is_dir in real(fd, *frame)])
	_, left, errors = hpcp_mod._remove_tree_fd(str(root), hpcp_mod._path_identity(str(root)))
	assert (left, errors) == ([], [])
	assert not root.exists()


def test_walk_unlinks_a_file_whose_type_check_failed(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	root = tmp_path / 'src'
	root.mkdir()
	(root / 'f.txt').write_text('x')
	real = hpcp_mod._dir_entries
	monkeypatch.setattr(hpcp_mod, '_dir_entries', lambda fd, *frame: [(name, None) for name, _ in real(fd, *frame)])
	removed, left, errors = hpcp_mod._remove_tree_fd(str(root), hpcp_mod._path_identity(str(root)), remove_files=True)
	assert (removed, left, errors) == (1, [], [])
	assert not root.exists()
