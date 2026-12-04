'''hpcp 10.02: process_remove(..., count_bytes=True) returns the bytes its unlinks freed, counted in the same walk (a program
that removes a tree and records the space it freed: in 9.6x a get_file_list() first gave a size, and 9.74 to 10.01's
descriptor walk reads no file's size). Each case with count_bytes fails on 10.01 (no count_bytes there); each case without
it guards what 10.01 already does and passes there too. The count is checked against one made apart from hpcp, before the
removal, by its rule: each entry that is no directory, once per file, its allocated bytes (st_blocks * 512, what du counts),
where every name it has is removed.'''
import contextlib
import multiprocessing
import os
import re
import shutil
import sys
import threading

import pytest

import hpcp

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX: st_blocks, FIFOs, hard links')

# A sparse file of this length with one byte written at its end: its allocated size is a block or two, its length 8 MiB.
SPARSE_LENGTH = 8 * 1024 * 1024
# A symbolic link target this long takes a block of its own on most filesystems (ext4 keeps up to 59 bytes in the inode).
LONG_TARGET = 't' * 1000
# The second of two pool jobs reaches the barrier within milliseconds of the first (a free worker takes the next job, of a
# few entries); this only ends a test whose jobs never meet, far above a loaded host's scheduling delay.
BARRIER_SECONDS = 30

# (options, mode): the routes a removal takes. serial: the descriptor walk (_remove_tree_fd); no-descriptors: the walk by path
# (a platform without dir_fd); unknown-type: entries with no d_type, each tried as a directory first (ENOTDIR) and then
# unlinked; pfl: pool jobs empty the directories (_remove_directory_entries), the walk after removes them; rwloff: the trees
# listed first, the listed files removed in pool jobs (_remove_listed_files), the walk after.
SERIAL = dict(single_thread=True)
POOLED = dict(single_thread=False, max_workers=2)
PFL = pytest.param(dict(POOLED, parallel_file_listing=True), 'pfl', id='pfl')
RWLOFF = pytest.param(POOLED, 'rwloff', id='rwloff')
MODES = [
	pytest.param(SERIAL, 'serial', id='serial'),
	pytest.param(SERIAL, 'no-descriptors', id='serial-no-descriptors'),
	pytest.param(SERIAL, 'unknown-type', id='serial-unknown-type'),
	PFL,
	RWLOFF,
]
# -rwloff's jobs by path (a platform without dir_fd), for the test of two jobs: its workers fork, so they see the patch.
RWLOFF_BY_PATH = pytest.param(POOLED, 'rwloff-no-descriptors', id='rwloff-no-descriptors')
POOLED_MODES = ('pfl', 'rwloff', 'rwloff-no-descriptors')


def _entries(*paths):
	'''Every entry below paths (or named) that is no directory: files, links (to a directory too), FIFOs.'''
	entries = []
	for path in map(str, paths):
		if os.path.isdir(path) and not os.path.islink(path):
			for dirpath, dirnames, filenames in os.walk(path):
				entries += [os.path.join(dirpath, name) for name in filenames]
				entries += [os.path.join(dirpath, name) for name in dirnames if os.path.islink(os.path.join(dirpath, name))]
		else:
			entries.append(path)
	return entries


def _freed_by_rule(*paths):
	'''The count, made apart from hpcp: each entry below paths (or named) that is no directory, once per file, its st_blocks
	* 512, where all of its names are among them (a name elsewhere keeps the data).'''
	names, stats = {}, {}
	for entry in _entries(*paths):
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
	'''A tree with every shape the rule tells apart, and a file outside it that has a second name inside it.'''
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
	'''Set the removal's route up. Returns a list that the unknown-type route fills, while the removal runs, with the entries it
	hands the walk (it stays empty on the other routes).'''
	ran = []
	if mode in ('no-descriptors', 'rwloff-no-descriptors'):
		monkeypatch.setattr(hpcp, '_DIR_FD_WALK', False)
	if mode == 'unknown-type':
		real_dir_entries = hpcp._dir_entries
		def dir_entries(*args, **kwargs):
			entries = [(name, None) for name, _ in real_dir_entries(*args, **kwargs)]
			ran.extend(entries)
			return entries
		monkeypatch.setattr(hpcp, '_dir_entries', dir_entries)
	if mode in ('rwloff', 'rwloff-no-descriptors'):
		monkeypatch.setattr(hpcp, 'REMOVE_FILES_WHILE_LISTING', False)
	return ran


@contextlib.contextmanager
def _workers_see_patches(mode):
	'''A pooled route's workers forked from this process (Python 3.14 starts them by forkserver), so what the test patches
	reaches them; skipped on macOS, where fork can crash a child. A serial route starts no pool.'''
	if mode not in POOLED_MODES:
		yield
		return
	if sys.platform == 'darwin':
		pytest.skip('forks the pool; macOS starts workers with spawn (fork there can crash a child)')
	method = multiprocessing.get_start_method()
	multiprocessing.set_start_method('fork', force=True)
	try:
		yield
	finally:
		multiprocessing.set_start_method(method, force=True)


@pytest.mark.parametrize('options, mode', MODES)
def test_1002_the_count_is_what_a_separate_count_of_the_tree_gives(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''Regular files, an empty one, a sparse one (its blocks, not its length), symbolic links (short, long, to a directory: a
	link, not entered), a file with two names inside (once) and one with a name outside (nothing), an empty directory and a
	FIFO, serially and pooled.'''
	ran = _route(monkeypatch, mode)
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
	if mode == 'unknown-type':
		# The walk read the entries with no type.
		assert {'small', 'both', 'fifo', 'to-a-directory'} <= {name for name, is_dir in ran if is_dir is None}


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
def test_1002_named_files_are_counted_from_the_lstat_the_removal_makes_anyway(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''Files and links named as arguments go one by one, before the trees, each counted from the lstat the removal makes
	anyway: a file with both of its names named once, and a named file whose other name is in a tree once, where the tree's
	walk or job unlinks that name.'''
	_route(monkeypatch, mode)
	(tmp_path / 'a').write_bytes(b'a' * 7000)
	os.link(str(tmp_path / 'a'), str(tmp_path / 'b'))
	(tmp_path / 'c').write_bytes(b'c' * 70000)
	os.symlink(LONG_TARGET, str(tmp_path / 'd'))
	tree = tmp_path / 'tree'
	(tree / 'sub').mkdir(parents=True)
	os.link(str(tmp_path / 'c'), str(tree / 'sub' / 'c-again'))
	(tree / 'sub' / 'e').write_bytes(b'e' * 3000)
	named = [str(tmp_path / name) for name in 'abcd']
	want = _freed_by_rule(tree, *named)
	assert want == sum(os.lstat(path).st_blocks * 512 for path in named[1:] + [str(tree / 'sub' / 'e')])
	assert hpcp.process_remove(named + [str(tree)], remove_force=True, count_bytes=True, **options) == want
	assert not any(os.path.lexists(path) for path in named + [str(tree)])


@pytest.mark.parametrize('options, mode', MODES)
def test_1002_excluded_paths_stay_and_count_nothing(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''An excluded file and an excluded directory stay, with the directories that hold them, and count nothing.'''
	_route(monkeypatch, mode)
	root, _ = _tree(tmp_path)
	kept = [root / 'plain' / 'big', root / 'deep' / 'er']
	want = _freed_by_rule(root) - _freed_by_rule(*kept)
	assert _freed_by_rule(*kept) > 0
	freed = hpcp.process_remove([str(root)], remove_force=True, count_bytes=True, exclude=['*/plain/big', '*/deep/er'], **options)
	assert freed == want
	assert sorted(os.listdir(str(root))) == ['deep', 'plain'] and os.listdir(str(root / 'plain')) == ['big']
	assert (root / 'deep' / 'er' / 'est' / 'f').read_bytes() == b'd' * 3000
	assert not hpcp.ERRORS


@pytest.mark.parametrize('count', [False, True], ids=['without', 'with'])
@pytest.mark.parametrize('options, mode', MODES)
def test_1002_a_source_that_is_gone_counts_nothing_and_is_no_error(tmp_path, monkeypatch, reset_hpcp_globals, options, mode, count):
	'''A tree that vanished before the removal is skipped, as 10.01 skips it: the count is the rest's.'''
	_route(monkeypatch, mode)
	root, _ = _tree(tmp_path)
	want = _freed_by_rule(root) if count else None
	extra = {'count_bytes': True} if count else {}
	freed = hpcp.process_remove([str(tmp_path / 'gone'), str(root)], remove_force=True, **options, **extra)
	assert not os.path.lexists(str(root))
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


@pytest.mark.parametrize('count', [False, True], ids=['without', 'with'])
@pytest.mark.parametrize('options, mode', MODES)
def test_1002_a_directory_that_vanishes_mid_walk_counts_nothing(tmp_path, monkeypatch, reset_hpcp_globals, options, mode, count):
	'''A subtree removed by someone else after the walk saw it and before it got there: the removal skips it (no error, as in
	10.01), and its files, freed by the other program, are not counted.'''
	root, _ = _tree(tmp_path)
	sub = root / 'vanishing'
	(sub / 'below').mkdir(parents=True)
	(sub / 'f').write_bytes(b'v' * 20000)
	(sub / 'below' / 'g').write_bytes(b'w' * 40000)
	want = _freed_by_rule(root) - _freed_by_rule(sub) if count else None
	assert _freed_by_rule(sub) > 0
	_route(monkeypatch, mode)
	_vanish_after_the_first_look(monkeypatch, mode, root, sub)
	extra = {'count_bytes': True} if count else {}
	freed = hpcp.process_remove([str(root)], remove_force=True, **options, **extra)
	assert not os.path.lexists(str(root))
	assert freed == want
	assert not hpcp.ERRORS


@pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='root may unlink in a directory without write permission')
@pytest.mark.parametrize('count', [False, True], ids=['without', 'with'])
@pytest.mark.parametrize('options, mode', MODES)
def test_1002_a_file_that_cannot_be_removed_counts_nothing(tmp_path, monkeypatch, reset_hpcp_globals, options, mode, count):
	'''A file in a directory the runner may not write: its unlink fails and is reported, as in 10.01; it stays, with its
	directory, and its bytes are not counted (an lstat before the unlink saw it).'''
	_route(monkeypatch, mode)
	root, _ = _tree(tmp_path)
	locked = root / 'locked'
	locked.mkdir()
	(locked / 'stays').write_bytes(b's' * 30000)
	want = _freed_by_rule(root) - _freed_by_rule(locked) if count else None
	assert _freed_by_rule(locked) > 0
	extra = {'count_bytes': True} if count else {}
	os.chmod(str(locked), 0o555)
	try:
		freed = hpcp.process_remove([str(root)], remove_force=True, **options, **extra)
		assert (locked / 'stays').read_bytes() == b's' * 30000
	finally:
		os.chmod(str(locked), 0o755)
	assert freed == want
	assert any('stays' in error for error in hpcp.ERRORS), hpcp.ERRORS


@pytest.mark.parametrize('options, mode', [PFL, RWLOFF, RWLOFF_BY_PATH])
def test_1002_two_jobs_that_read_a_file_s_two_names_at_once_count_it_once(tmp_path, monkeypatch, reset_hpcp_globals, options, mode):
	'''hard-a/both and hard-b/both, one file, go in two pool jobs that both read their name before either unlinks it (held
	there by a barrier): what jobs on two hard-linked snapshots do by chance (two snapshots of 6,000 to 9,000 files in small
	directories on a local disk: up to 0.2% of the files; with a 0.3 ms delay on each call standing in for a network
	filesystem's round trip, up to 69%). 10.02's first build had each job unlink
	its name, and neither counted the file; 10.02 left a file with more than one name to the walk after the jobs, which counted
	it once; 10.03's jobs unlink both names and the calling process counts the file once both have gone (test_1003).'''
	_route(monkeypatch, mode)
	root, _ = _tree(tmp_path)
	want = _freed_by_rule(root)
	both = os.lstat(str(root / 'hard-a' / 'both'))
	with _workers_see_patches(mode):
		barrier = multiprocessing.Barrier(2, timeout=BARRIER_SECONDS)
		met = multiprocessing.Value('i', 0)
		parent = os.getpid()
		def then_wait(real):
			# A worker's first two reads of the file, by any name or descriptor, wait for each other.
			def call(*args, **kwargs):
				result = real(*args, **kwargs)
				if (result.st_dev, result.st_ino) == (both.st_dev, both.st_ino) and os.getpid() != parent:
					with met.get_lock():
						met.value += 1
						first_two = met.value <= 2
					if first_two:
						with contextlib.suppress(threading.BrokenBarrierError):
							barrier.wait()
				return result
			return call
		for name in ('stat', 'lstat', 'fstat'):
			monkeypatch.setattr(os, name, then_wait(getattr(os, name)))
		freed = hpcp.process_remove([str(root)], remove_force=True, count_bytes=True, **options)
	monkeypatch.undo()
	# Both jobs read their name before either went on.
	assert met.value == 2 and not barrier.broken
	assert not os.path.lexists(str(root))
	assert freed == want
	assert not hpcp.ERRORS


@pytest.mark.parametrize('count', [False, True], ids=['without', 'with'])
@pytest.mark.parametrize('options, mode', [PFL])
def test_1002_under_F_each_name_removed_takes_one_slot(tmp_path, monkeypatch, reset_hpcp_globals, options, mode, count):
	'''-F paces each name once: a -pfl job takes a slot of the shared count for each name it unlinks, and the walk after the
	jobs for each it unlinks. 10.02's first fix took one in the job for a name it left to the walk as well, and a counted
	removal of hard-linked snapshots took twice as long under -F (8.0 s against 4.0 s, 4,000 names at -F 1000).'''
	_route(monkeypatch, mode)
	# Paced, with no wait to speak of: a slot every microsecond.
	monkeypatch.setattr(hpcp, 'FILES_RATE_LIMIT', 1000000)
	limiters = []
	real_new = hpcp._new_rate_limiter
	def new_rate_limiter():
		limiters.append(real_new())
		return limiters[-1]
	monkeypatch.setattr(hpcp, '_new_rate_limiter', new_rate_limiter)
	root, _ = _tree(tmp_path)
	names = len(_entries(root))
	extra = {'count_bytes': True} if count else {}
	hpcp.process_remove([str(root)], remove_force=True, **options, **extra)
	assert not os.path.lexists(str(root))
	# One pace, its count carried from the jobs' shared count into the walk after.
	assert [limiter['count'] for limiter in limiters] == [names]


def _record_reads(monkeypatch, entries, log, paused):
	'''Write one line to the file log (from this process and from the pool workers it forks) for each os.stat, os.lstat and
	os.fstat call that answers about one of entries' files: by device and inode, so a read by any name or descriptor counts.
	Nothing is written while paused holds something.'''
	files = {(st.st_dev, st.st_ino) for st in map(os.lstat, entries)}
	def recording(real):
		def call(*args, **kwargs):
			result = real(*args, **kwargs)
			if not paused and (result.st_dev, result.st_ino) in files:
				fd = os.open(log, os.O_WRONLY | os.O_APPEND)
				try:
					os.write(fd, ('%r\n' % (args[0],)).encode())
				finally:
					os.close(fd)
			return result
		return call
	for name in ('stat', 'lstat', 'fstat'):
		monkeypatch.setattr(os, name, recording(getattr(os, name)))


@pytest.mark.parametrize('count', [False, True], ids=['without', 'with'])
@pytest.mark.parametrize('options, mode', MODES)
def test_1002_a_removal_reads_a_file_only_when_asked_to_count(tmp_path, monkeypatch, reset_hpcp_globals, options, mode, count):
	'''Without count_bytes a removal reads no more of the tree's files than 10.01 does (an os.stat, os.lstat or os.fstat that
	answers about one, by any name or descriptor), and returns None; it guards that, and passes on 10.01: none on the
	descriptor routes (-rwloff's listing aside, which reads each file in 10.01 too), and on the walk by path the lstat it makes
	before each unlink, and one of the link to a directory. With it: one lstat for each name unlinked on every route here, none
	more on the walk by path (it counts from its own). Not run here: a -pfl job reads an entry with no file type twice with
	the count (the look that tells a directory, then the count's lstat). (10.02's pool jobs read each name of a file with
	several names and left it to the walk after them, which read it again: one more each.)'''
	_route(monkeypatch, mode)
	root, _ = _tree(tmp_path)
	entries = _entries(root)
	want = _freed_by_rule(root)
	log = str(tmp_path / 'reads')
	open(log, 'w').close()
	paused = []
	if mode == 'rwloff':
		real_listing = hpcp.get_file_list
		def listing(*args, **kwargs):
			paused.append(1)
			try:
				return real_listing(*args, **kwargs)
			finally:
				paused.pop()
		monkeypatch.setattr(hpcp, 'get_file_list', listing)
	_record_reads(monkeypatch, entries, log, paused)
	extra = {'count_bytes': True} if count else {}
	with _workers_see_patches(mode):
		freed = hpcp.process_remove([str(root)], remove_force=True, **options, **extra)
	monkeypatch.undo()
	with open(log) as handle:
		reads = handle.read().splitlines()
	assert not os.path.lexists(str(root))
	by_path = len(entries) + 1 if mode == 'no-descriptors' else 0
	if not count:
		assert freed is None and len(reads) == by_path, reads
	else:
		assert freed == want
		assert len(reads) == (by_path or len(entries)), reads


def _masked(text, run):
	'''text's lines with the run's own directory, and the times and rates, put the same; progress frames (a carriage return:
	the removal's line, the pool's Deleted bar) come as the machine runs, and go.'''
	lines = []
	for line in text.replace(run, 'run').split('\n'):
		if '\r' in line:
			continue
		line = re.sub(r'[0-9.]+ seconds', 'N seconds', line)
		lines.append(re.sub(r'[0-9.]+ \w*/s\b', 'N/s', line))
	return lines


@pytest.mark.parametrize('options, mode', MODES)
def test_1002_what_the_removal_prints_is_the_same_with_the_count(tmp_path, monkeypatch, capsys, reset_hpcp_globals, options, mode):
	'''The count changes nothing the removal prints or records: two like trees, one removed with count_bytes and one without,
	print the same lines (the time aside), its count of what it removed among them, and record the same errors (none).'''
	_route(monkeypatch, mode)
	printed = []
	for count in (False, True):
		root, _ = _tree(tmp_path / ('run-%d' % count))
		removed = 'Removed %d files and links from' % len(_entries(root))
		capsys.readouterr()
		result = hpcp.process_remove([str(root)], remove_force=True, count_bytes=count, **options)
		out, err = capsys.readouterr()
		assert removed in out
		printed.append((_masked(out, 'run-%d' % count), _masked(err, 'run-%d' % count), list(hpcp.ERRORS)))
		assert (result is None) != count
	assert printed[0] == printed[1]


def test_1002_delete_file_list_parallel_returns_three_values_without_a_counting_remover(tmp_path, reset_hpcp_globals):
	'''Its three values (paths handled, bytes, what the jobs removed) are public; a fourth comes only from a remover that
	gives one (test_1003). It guards that, and passes on 10.01.'''
	paths = []
	for number in range(4):
		(tmp_path / ('f%d' % number)).write_bytes(b'x' * 100)
		paths.append(str(tmp_path / ('f%d' % number)))
	result = hpcp.delete_file_list_parallel(paths, 2)
	assert len(result) == 3 and result[0] == 4 and result[2] == 4
	assert not any(os.path.lexists(path) for path in paths)
