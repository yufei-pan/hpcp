'''hpcp 10.02: process_remove(..., count_bytes=True) returns the disk space its unlinks freed, counted in the same walk (a
program that removes a tree and records the bytes it freed: 9.6x's listing gave them, 9.74 to 10.01's descriptor walk reads
no file's size). Each test of the count fails on 10.01 (no count_bytes there); the tests that say they guard what 10.01
already does pass there too. The count is checked against one made apart from hpcp, before the removal, by its rule: each
entry that is no directory, once per file, its allocated bytes (st_blocks * 512, what du counts), where every name it has
is removed.'''
import os
import re
import shutil
import sys

import pytest

import hpcp

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX: st_blocks, FIFOs, hard links')

# A sparse file of this length with one byte written at its end: its allocated size is a block or two, its length 8 MiB.
SPARSE_LENGTH = 8 * 1024 * 1024
# A symbolic link target this long takes a block of its own on most filesystems (ext4 keeps up to 59 bytes in the inode).
LONG_TARGET = 't' * 1000

# (options, mode): the routes a removal takes. serial: the descriptor walk (_remove_tree_fd); no-descriptors: the walk by path
# (a platform without dir_fd); unknown-type: entries with no d_type, each tried as a directory first (ENOTDIR) and then
# unlinked; pfl: pool jobs empty the directories (_remove_directory_entries), the walk after removes them; rwloff: the trees
# listed first, the listed files removed in pool jobs (_remove_listed_files), the walk after.
SERIAL = dict(single_thread=True)
POOLED = dict(single_thread=False, max_workers=2)
MODES = [
	pytest.param(SERIAL, 'serial', id='serial'),
	pytest.param(SERIAL, 'no-descriptors', id='serial-no-descriptors'),
	pytest.param(SERIAL, 'unknown-type', id='serial-unknown-type'),
	pytest.param(dict(POOLED, parallel_file_listing=True), 'pfl', id='pfl'),
	pytest.param(POOLED, 'rwloff', id='rwloff'),
]


def _freed_by_rule(*paths):
	'''The count, made apart from hpcp: each entry below paths (or named) that is no directory, once per file, its st_blocks
	* 512, where all of its names are among them (a name elsewhere keeps the data).'''
	entries = []
	for path in map(str, paths):
		if os.path.isdir(path) and not os.path.islink(path):
			for dirpath, dirnames, filenames in os.walk(path):
				entries += [os.path.join(dirpath, name) for name in filenames]
				entries += [os.path.join(dirpath, name) for name in dirnames if os.path.islink(os.path.join(dirpath, name))]
		else:
			entries.append(path)
	names, stats = {}, {}
	for entry in entries:
		st = os.lstat(entry)
		key = (st.st_dev, st.st_ino)
		names[key] = names.get(key, 0) + 1
		stats[key] = st
	return sum(st.st_blocks * 512 for key, st in stats.items() if names[key] == st.st_nlink)


def _every_name(root, field):
	'''The sums a wrong rule would give: field (st_size, or st_blocks in bytes) of every name, as 9.6x's listing added them.'''
	total = 0
	for dirpath, dirnames, filenames in os.walk(str(root)):
		for name in filenames + [name for name in dirnames if os.path.islink(os.path.join(dirpath, name))]:
			st = os.lstat(os.path.join(dirpath, name))
			total += st.st_size if field == 'size' else st.st_blocks * 512
	return total


def _tree(tmp_path):
	'''A tree with every shape the rule tells apart, and a file outside it that shares a name with one inside.'''
	root, outside = tmp_path / 'tree', tmp_path / 'outside'
	outside.mkdir(parents=True)
	(root / 'plain').mkdir(parents=True)
	(root / 'plain' / 'small').write_bytes(b'x' * 5000)
	(root / 'plain' / 'zero').write_bytes(b'')
	(root / 'plain' / 'big').write_bytes(b'y' * 70000)
	(root / 'sparse').mkdir()
	with open(str(root / 'sparse' / 's'), 'wb') as handle:
		handle.seek(SPARSE_LENGTH)
		handle.write(b'z')
	(root / 'links').mkdir()
	os.symlink('small', str(root / 'links' / 'short'))
	os.symlink(LONG_TARGET, str(root / 'links' / 'long'))
	os.symlink('../plain', str(root / 'links' / 'to-a-directory'))
	# Two names inside, in two directories: freed once. A name outside: frees nothing.
	(root / 'hard-a').mkdir()
	(root / 'hard-b').mkdir()
	(root / 'hard-a' / 'both').write_bytes(b'h' * 9000)
	os.link(str(root / 'hard-a' / 'both'), str(root / 'hard-b' / 'both'))
	(outside / 'kept').write_bytes(b'k' * 9000)
	os.link(str(outside / 'kept'), str(root / 'hard-a' / 'other'))
	(root / 'empty').mkdir()
	os.mkfifo(str(root / 'fifo'))
	(root / 'deep' / 'er' / 'est').mkdir(parents=True)
	(root / 'deep' / 'er' / 'est' / 'f').write_bytes(b'd' * 3000)
	return root, outside


def _route(monkeypatch, mode):
	if mode == 'no-descriptors':
		monkeypatch.setattr(hpcp, '_DIR_FD_WALK', False)
	elif mode == 'unknown-type':
		real_dir_entries = hpcp._dir_entries
		def dir_entries(*args, **kwargs):
			return [(name, None) for name, _ in real_dir_entries(*args, **kwargs)]
		monkeypatch.setattr(hpcp, '_dir_entries', dir_entries)
	elif mode == 'rwloff':
		monkeypatch.setattr(hpcp, 'REMOVE_FILES_WHILE_LISTING', False)


@pytest.mark.parametrize('options, mode', MODES)
def test_1002_the_count_is_what_a_separate_count_of_the_tree_gives(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''Regular files, an empty one, a sparse one (its blocks, not its length), symbolic links (short, long, to a directory: a
	link, not entered), a file with two names inside (once) and one with a name outside (nothing), an empty directory and a
	FIFO, serially and pooled.'''
	_route(monkeypatch, mode)
	root, outside = _tree(tmp_path)
	want = _freed_by_rule(root)
	# The tree tells the rules apart: a count of lengths, or of every name's blocks, is another number.
	assert want not in (_every_name(root, 'size'), _every_name(root, 'blocks'))
	freed = hpcp.process_remove([str(root)], remove_force=True, count_bytes=True, **options)
	assert not os.path.lexists(str(root))
	assert freed == want
	assert not hpcp.ERRORS
	# The name outside keeps its data.
	assert (outside / 'kept').read_bytes() == b'k' * 9000 and os.lstat(str(outside / 'kept')).st_nlink == 1


@pytest.mark.parametrize('options, mode', MODES)
def test_1002_several_trees_and_files_named_as_arguments_are_counted_together(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''-rm a b/* : the named files and links go one by one (not a walk's entries), the trees by the walk; a file with a name in
	each is counted once, at its last name.'''
	_route(monkeypatch, mode)
	root, outside = _tree(tmp_path)
	other = tmp_path / 'other'
	other.mkdir()
	(other / 'one').write_bytes(b'o' * 6000)
	os.link(str(root / 'plain' / 'big'), str(other / 'big-again'))
	os.symlink(LONG_TARGET, str(other / 'long'))
	named = [str(other / name) for name in sorted(os.listdir(str(other)))]
	want = _freed_by_rule(root, *named)
	freed = hpcp.process_remove([str(root)] + named, remove_force=True, count_bytes=True, **options)
	assert not os.path.lexists(str(root)) and os.listdir(str(other)) == []
	assert freed == want


@pytest.mark.parametrize('options, mode', MODES)
def test_1002_named_files_alone_are_counted(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''Only files and links named (no tree): each counted by the lstat the removal makes anyway, a file with both of its names
	named once.'''
	_route(monkeypatch, mode)
	(tmp_path / 'a').write_bytes(b'a' * 7000)
	os.link(str(tmp_path / 'a'), str(tmp_path / 'b'))
	(tmp_path / 'c').write_bytes(b'c' * 70000)
	os.symlink(LONG_TARGET, str(tmp_path / 'd'))
	named = [str(tmp_path / name) for name in 'abcd']
	want = _freed_by_rule(*named)
	assert want == sum(os.lstat(path).st_blocks * 512 for path in named[1:])
	assert hpcp.process_remove(named, remove_force=True, count_bytes=True, **options) == want
	assert not any(os.path.lexists(path) for path in named)


@pytest.mark.parametrize('options, mode', MODES)
def test_1002_a_source_that_is_gone_counts_nothing_and_is_no_error(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''A tree that vanished before the removal is skipped, as 10.01 skips it (a get_file_list() first records "Source path type
	error" for it): the count is the rest's.'''
	_route(monkeypatch, mode)
	root, _ = _tree(tmp_path)
	want = _freed_by_rule(root)
	freed = hpcp.process_remove([str(tmp_path / 'gone'), str(root)], remove_force=True, count_bytes=True, **options)
	assert freed == want
	assert not hpcp.ERRORS


def _vanish_after_the_first_look(monkeypatch, mode, root, sub):
	'''Remove sub (as another program would) right after the removal first looked at root, before it reached sub: after the
	root's listing (serial; by path, its first directory), the root's job (-pfl), or the listing (-rwloff). Each hook is in this
	process, so it holds whatever starts the pool's workers.'''
	if mode == 'pfl':
		name, real = '_task_result', hpcp._task_result
	elif mode == 'rwloff':
		name, real = 'get_file_list', hpcp.get_file_list
	elif mode == 'no-descriptors':
		real_walk = hpcp._walk
		def walk(*args, **kwargs):
			for index, item in enumerate(real_walk(*args, **kwargs)):
				yield item
				if index == 0:
					shutil.rmtree(str(sub))
		monkeypatch.setattr(hpcp, '_walk', walk)
		return
	else:
		name, real = '_dir_entries', hpcp._dir_entries
	calls = []
	def hook(*args, **kwargs):
		result = real(*args, **kwargs)
		if not calls:
			shutil.rmtree(str(sub))
		calls.append(1)
		return result
	monkeypatch.setattr(hpcp, name, hook)


@pytest.mark.parametrize('options, mode', MODES)
def test_1002_a_directory_that_vanishes_mid_walk_counts_nothing(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''A subtree removed by someone else after the walk saw it and before it got there: the removal skips it (no error, as in
	10.01), and its files, freed by the other program, are not counted.'''
	root, _ = _tree(tmp_path)
	sub = root / 'vanishing'
	(sub / 'below').mkdir(parents=True)
	(sub / 'f').write_bytes(b'v' * 20000)
	(sub / 'below' / 'g').write_bytes(b'w' * 40000)
	want = _freed_by_rule(root) - _freed_by_rule(sub)
	assert _freed_by_rule(sub) > 0
	_route(monkeypatch, mode)
	_vanish_after_the_first_look(monkeypatch, mode, root, sub)
	freed = hpcp.process_remove([str(root)], remove_force=True, count_bytes=True, **options)
	assert not os.path.lexists(str(root))
	assert freed == want
	assert not hpcp.ERRORS


@pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='root may unlink in a directory without write permission')
@pytest.mark.parametrize('options, mode', MODES)
def test_1002_a_file_that_cannot_be_removed_counts_nothing(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''A file in a directory the runner may not write: its unlink fails and is reported, as in 10.01; it stays, with its
	directory, and its bytes are not counted (an lstat before the unlink saw it).'''
	_route(monkeypatch, mode)
	root, _ = _tree(tmp_path)
	locked = root / 'locked'
	locked.mkdir()
	(locked / 'stays').write_bytes(b's' * 30000)
	want = _freed_by_rule(root) - _freed_by_rule(locked)
	assert _freed_by_rule(locked) > 0
	os.chmod(str(locked), 0o555)
	try:
		freed = hpcp.process_remove([str(root)], remove_force=True, count_bytes=True, **options)
		assert (locked / 'stays').read_bytes() == b's' * 30000
	finally:
		os.chmod(str(locked), 0o755)
	assert freed == want
	assert any('stays' in error for error in hpcp.ERRORS), hpcp.ERRORS


def _stats_of_entries(monkeypatch, names):
	'''The calls to os.stat naming one of names (an lstat of a tree entry, relative to a directory descriptor or by path).'''
	seen = []
	real_stat = os.stat
	def counting_stat(path, *args, **kwargs):
		if isinstance(path, str) and os.path.basename(path) in names:
			seen.append(path)
		return real_stat(path, *args, **kwargs)
	monkeypatch.setattr(os, 'stat', counting_stat)
	return seen


@pytest.mark.parametrize('count', [False, True], ids=['without', 'with'])
def test_1002_the_serial_walk_reads_a_file_only_when_asked_to_count(tmp_path, monkeypatch, reset_hpcp_globals, count):
	'''Without count_bytes the walk stats no file and returns None, as 10.01 does (it guards that); with it, one lstat each
	file or link it unlinks. (The pooled routes' calls are counted with strace, in both versions, outside the suite.)'''
	root, _ = _tree(tmp_path)
	# os.walk lists the links to files among the files, and the link to a directory among the directories.
	names = {name for _, _, files in os.walk(str(root)) for name in files} | {'to-a-directory'}
	unlinked = sum(len(files) for _, _, files in os.walk(str(root))) + 1
	seen = _stats_of_entries(monkeypatch, names)
	extra = {'count_bytes': True} if count else {}
	freed = hpcp.process_remove([str(root)], remove_force=True, single_thread=True, **extra)
	monkeypatch.undo()
	assert not os.path.lexists(str(root))
	if count:
		assert freed > 0 and len(seen) == unlinked, seen
	else:
		assert freed is None and seen == []


def _masked(text, run):
	'''text's whole lines with the run's own directory and the times taken out; progress frames (a carriage return, the pool's
	Deleted bar and its summary) and timings come as the machine runs, and go.'''
	lines = []
	for line in text.replace(run, 'run').split('\n'):
		if '\r' in line or 'iteration:' in line or '/s' in line or line.startswith('Time taken'):
			continue
		lines.append(re.sub(r'in [0-9.]+ seconds', 'in N seconds', line))
	return lines


@pytest.mark.parametrize('options, mode', MODES)
def test_1002_what_the_removal_prints_is_the_same_with_the_count(tmp_path, monkeypatch, capsys, reset_hpcp_globals, options, mode):
	'''The count changes nothing the removal prints or records: two like trees, one removed with count_bytes and one without,
	print the same lines (the time aside) and record the same errors (none).'''
	_route(monkeypatch, mode)
	printed = []
	for count in (False, True):
		root, _ = _tree(tmp_path / ('run-%d' % count))
		capsys.readouterr()
		result = hpcp.process_remove([str(root)], remove_force=True, count_bytes=count, **options)
		out, err = capsys.readouterr()
		printed.append((_masked(out, 'run-%d' % count), _masked(err, 'run-%d' % count), list(hpcp.ERRORS)))
		assert (result is None) != count
	assert printed[0] == printed[1]
