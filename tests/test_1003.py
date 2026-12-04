'''hpcp 10.03: a counted pooled removal (process_remove's count_bytes with -pfl or -rwloff) counts a file with several names
in the calling process: its pool jobs unlink every name, as they do uncounted, and report each name of such a file, and the
caller counts the file once as many of its names have gone as the most any job's look saw (10.02's jobs left such a file to the
serial walk after them: serial speed on hard-linked trees, and -rwloff paced each such name twice under -F). And a size that
cannot be read before an unlink is reported (10.02 left the file out of the count without a word). Each test fails on 10.02
unless it says it guards what 10.02 already does.'''
import contextlib
import errno
import itertools
import multiprocessing
import os
import threading
import types

import pytest

import hpcp
from test_1002 import (BARRIER_SECONDS, PFL, POOLED, RWLOFF, RWLOFF_BY_PATH, SERIAL, _entries, _freed_by_rule, _route, _tree,
	_workers_see_patches)

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX: st_blocks, hard links')

# The allocated size the model's file has: any number; a wrong rule gives 0 or a multiple of it.
SIZE = 8192
# Files of up to this many names in the model of the tally (10.03's design check ran the same model on 1 to 6 names).
MOST_NAMES = 6


def _job_outcomes(names, jobs):
	'''Every (bytes the jobs counted themselves, the link counts of their records, sorted) that jobs pool jobs give, each
	looking at (lstat) and then unlinking one name of a file of names names, in any interleaving of their steps. A look that
	sees one name counts the file in its job; any other look makes a record. Jobs are alike, so a state is (jobs that have not
	looked, jobs that looked and have not unlinked, names left): each path through those states is one class of interleavings,
	and every interleaving is in one.'''
	found = set()

	def step(unlooked, looked, links, direct, records):
		if not unlooked and not looked:
			found.add((direct, tuple(sorted(records))))
			return
		if unlooked:
			if links == 1:
				step(unlooked - 1, looked + 1, links, direct + SIZE, records)
			else:
				step(unlooked - 1, looked + 1, links, direct, records + [links])
		if looked:
			step(unlooked, looked - 1, links - 1, direct, records)
	step(jobs, 0, names, 0, [])
	return found


def test_1003_the_tally_counts_a_file_once_whatever_the_order():
	'''_tally_shared, for a file of 1 to 6 names: some go in pool jobs (every interleaving of their looks and unlinks, every
	order in which their records reach the parent, one record a call), some in the serial walk after the jobs (its last name,
	if it sees one name, counts the file), the rest stay outside the removal. The file counts once where every name goes, and
	not at all where one stays.'''
	# The model's paths lose no outcome: for 6 jobs on a file of 6 names they give the 132 that 10.03's design check found
	# going through all 7,484,400 interleavings of the 12 steps, one by one.
	assert len(_job_outcomes(MOST_NAMES, MOST_NAMES)) == 132
	checked = without_walk = 0
	for names in range(1, MOST_NAMES + 1):
		for jobs in range(1, names + 1):
			for walked in range(names - jobs + 1):
				kept = names - jobs - walked
				for direct, records in _job_outcomes(names, jobs):
					# The walk, after every job: its names one by one, the last seeing one name where none is kept.
					walk = SIZE if walked and not kept else 0
					for arrival in set(itertools.permutations(records)):
						freed = [direct, {}]
						for links in arrival:
							hpcp._tally_shared(freed, [(12345, links, SIZE)])
						assert freed[0] + walk == (0 if kept else SIZE), (names, jobs, walked, direct, arrival)
						checked += 1
						without_walk += not walked
	# 10.03's design check went through the same 12,824 arrival orders without the walk; the walk adds more.
	assert without_walk == 12824 and checked > without_walk


def test_1003_records_of_several_files_in_one_call_are_counted_apart():
	'''One job's records hold names of several files, in any mix: each file is kept apart by its key (its device and inode:
	the test below), and an entry goes once its file is counted.'''
	freed = [0, {}]
	hpcp._tally_shared(freed, [(1, 2, 100), (2, 3, 1000), (1, 2, 100), (2, 3, 1000), (3, 2, 10)])
	assert freed[0] == 100 and set(freed[1]) == {2, 3}
	hpcp._tally_shared(freed, [(2, 2, 1000), (3, 2, 10)])
	assert freed[0] == 1110 and freed[1] == {}


def test_1003_two_files_of_one_inode_number_on_two_devices_are_counted_apart():
	'''A job's record names a file by its device and inode (_count_unlinked): two files of two names each that share an inode
	number on two filesystems (a removal across a mount) are two files to the tally. Keyed by the inode alone, the first names
	of the two would meet as both names of one file: one file counted early while its other name is still there, and so twice,
	and the other not at all.'''
	first = types.SimpleNamespace(st_dev=1, st_ino=77, st_nlink=2, st_blocks=16)
	second = types.SimpleNamespace(st_dev=2, st_ino=77, st_nlink=2, st_blocks=48)
	sizes = hpcp._allocated_size(first), hpcp._allocated_size(second)
	# A job unlinks one name of each, both seen with their two names.
	job, records = [0], []
	hpcp._count_unlinked(first, job, records)
	hpcp._count_unlinked(second, job, records)
	assert job == [0] and len(records) == 2
	freed = [0, {}]
	hpcp._tally_shared(freed, records)
	# Neither file has lost all of its names.
	assert freed[0] == 0 and len(freed[1]) == 2
	# The first file's other name, looked at before its first went (two names seen), in another job: it counts once, here.
	records = []
	hpcp._count_unlinked(first, job, records)
	hpcp._tally_shared(freed, records)
	assert freed[0] == sizes[0] and len(freed[1]) == 1
	# The second file's last name, seen alone, in a third job: counted there, with no record.
	job, records = [0], []
	hpcp._count_unlinked(types.SimpleNamespace(st_dev=2, st_ino=77, st_nlink=1, st_blocks=48), job, records)
	assert job == [sizes[1]] and records == []
	assert freed[0] + job[0] == sum(sizes)


def _shared_tree(tmp_path, names, kept):
	'''root/d0/f to root/d<names-1>/f: one file (its names first in path order, each in a directory of its own, so each goes in
	a pool job of its own on -pfl and -rwloff), plus root/plain/a and b of one name each; with kept, one more name of the file
	outside the root. No FIFO: -rwloff's listing leaves one to the walk.'''
	root, outside = tmp_path / 'tree', tmp_path / 'outside'
	outside.mkdir(parents=True)
	for number in range(names):
		(root / ('d%d' % number)).mkdir(parents=True)
	(root / 'd0' / 'f').write_bytes(b'f' * 20000)
	for number in range(1, names):
		os.link(str(root / 'd0' / 'f'), str(root / ('d%d' % number) / 'f'))
	if kept:
		os.link(str(root / 'd0' / 'f'), str(outside / 'kept'))
	(root / 'plain').mkdir()
	(root / 'plain' / 'a').write_bytes(b'a' * 5000)
	(root / 'plain' / 'b').write_bytes(b'b' * 7000)
	return root, outside


@pytest.mark.parametrize('names, kept', [(2, False), (3, False), (2, True)], ids=['two-names', 'three-names', 'one-name-kept-outside'])
@pytest.mark.parametrize('options, mode', [PFL, RWLOFF, RWLOFF_BY_PATH])
def test_1003_jobs_that_read_a_file_s_names_at_once_unlink_them_all_and_the_count_is_exact(tmp_path, monkeypatch,
		reset_hpcp_globals, options, mode, names, kept):
	'''A file's names in pool jobs that all read their name before any unlinks it (held there by a barrier, one job a name): the
	jobs unlink every name, the walk after them unlinks nothing, and the file counts once, or with a name kept outside not at
	all. 10.02's jobs left every such name to the walk.'''
	_route(monkeypatch, mode)
	root, outside = _shared_tree(tmp_path, names, kept)
	want = _freed_by_rule(root)
	# With a name kept outside, the file counts nothing: the rest is what is counted.
	assert (want == _freed_by_rule(root / 'plain')) == kept
	shared = os.lstat(str(root / 'd0' / 'f'))
	parent = os.getpid()
	options = dict(options, max_workers=names)
	unlinked_here = []
	with _workers_see_patches(mode):
		barrier = multiprocessing.Barrier(names, timeout=BARRIER_SECONDS)
		met = multiprocessing.Value('i', 0)

		def then_wait(real):
			# A worker's first reads of the file, one a name, by any name or descriptor, wait for each other.
			def call(*args, **kwargs):
				result = real(*args, **kwargs)
				if (result.st_dev, result.st_ino) == (shared.st_dev, shared.st_ino) and os.getpid() != parent:
					with met.get_lock():
						met.value += 1
						first = met.value <= names
					if first:
						with contextlib.suppress(threading.BrokenBarrierError):
							barrier.wait()
				return result
			return call
		for name in ('stat', 'lstat', 'fstat'):
			monkeypatch.setattr(os, name, then_wait(getattr(os, name)))
		real_unlink = os.unlink

		def unlink(path, *args, **kwargs):
			if os.getpid() == parent:
				unlinked_here.append(path)
			return real_unlink(path, *args, **kwargs)
		monkeypatch.setattr(os, 'unlink', unlink)
		freed = hpcp.process_remove([str(root)], remove_force=True, count_bytes=True, **options)
	monkeypatch.undo()
	# Every name was read before any went, and once each.
	assert met.value == names and not barrier.broken
	assert unlinked_here == []
	assert not os.path.lexists(str(root))
	assert freed == want
	assert not hpcp.ERRORS
	if kept:
		assert (outside / 'kept').read_bytes() == b'f' * 20000 and os.lstat(str(outside / 'kept')).st_nlink == 1


@pytest.mark.parametrize('count', [False, True], ids=['without', 'with'])
def test_1003_under_F_each_name_removed_takes_one_slot_with_rwloff(tmp_path, monkeypatch, reset_hpcp_globals, count):
	'''-F paces each name once on -rwloff too: its jobs are paced as they are handed their paths, and the walk after them paces
	what it unlinks (the FIFO, which the listing leaves to it). 10.02's counting jobs left a file with several names to the
	walk, which paced it a second time (12.1 s against 8.1 s, 4,000 hard-linked names at -F 1000). Without the count it guards
	what 10.02 does.'''
	_route(monkeypatch, 'rwloff')
	# Paced, with no wait to speak of: a slot every microsecond.
	monkeypatch.setattr(hpcp, 'FILES_RATE_LIMIT', 1000000)
	limiters, handed = [], []
	real_new, real_jobs = hpcp._new_rate_limiter, hpcp.delete_file_list_parallel

	def new_rate_limiter():
		limiters.append(real_new())
		return limiters[-1]

	def jobs(*args, **kwargs):
		result = real_jobs(*args, **kwargs)
		# Its first value: the paths handed to the jobs, the count -F paces them by.
		handed.append(result[0])
		return result
	monkeypatch.setattr(hpcp, '_new_rate_limiter', new_rate_limiter)
	monkeypatch.setattr(hpcp, 'delete_file_list_parallel', jobs)
	root, _ = _tree(tmp_path)
	names = len(_entries(root))
	extra = {'count_bytes': True} if count else {}
	hpcp.process_remove([str(root)], remove_force=True, **POOLED, **extra)
	assert not os.path.lexists(str(root))
	assert sum(handed) + sum(limiter['count'] for limiter in limiters) == names


def test_1003_under_F_a_pfl_job_takes_its_slot_before_it_looks(tmp_path, monkeypatch, reset_hpcp_globals):
	'''A counting -pfl job takes each name's -F slot, then looks at it (lstat), then unlinks it: the look the count is made from
	comes right before the unlink. 10.02 looked first and waited for the slot after, up to the workers over the rate in
	seconds.'''
	_route(monkeypatch, 'pfl')
	monkeypatch.setattr(hpcp, 'FILES_RATE_LIMIT', 1000000)
	root, _ = _tree(tmp_path)
	entries = _entries(root)
	files = {(st.st_dev, st.st_ino) for st in map(os.lstat, entries)}
	want = _freed_by_rule(root)
	log = str(tmp_path / 'steps')
	open(log, 'w').close()
	parent = os.getpid()

	def note(step):
		if os.getpid() != parent:
			fd = os.open(log, os.O_WRONLY | os.O_APPEND)
			try:
				os.write(fd, ('%d %s\n' % (os.getpid(), step)).encode())
			finally:
				os.close(fd)
	real_wait, real_stat, real_unlink = hpcp._shared_rate_wait, os.stat, os.unlink

	def rate_wait():
		note('slot')
		return real_wait()

	def look(*args, **kwargs):
		result = real_stat(*args, **kwargs)
		if (result.st_dev, result.st_ino) in files:
			note('look')
		return result

	def unlink(*args, **kwargs):
		note('unlink')
		return real_unlink(*args, **kwargs)
	with _workers_see_patches('pfl'):
		monkeypatch.setattr(hpcp, '_shared_rate_wait', rate_wait)
		monkeypatch.setattr(os, 'stat', look)
		monkeypatch.setattr(os, 'unlink', unlink)
		freed = hpcp.process_remove([str(root)], remove_force=True, count_bytes=True, **PFL.values[0])
	monkeypatch.undo()
	assert not os.path.lexists(str(root))
	assert freed == want
	steps = {}
	with open(log) as handle:
		for line in handle:
			pid, step = line.split()
			steps.setdefault(pid, []).append(step)
	# Each worker: slot, look, unlink, for each name it removed; the jobs removed every name.
	assert sum(len(worker) for worker in steps.values()) == 3 * len(entries)
	for worker in steps.values():
		assert worker == ['slot', 'look', 'unlink'] * (len(worker) // 3), worker


FAILED_LOOKS = [
	pytest.param(SERIAL, 'serial', 'always', id='serial'),
	pytest.param(SERIAL, 'unknown-type', 'always', id='serial-unknown-type'),
	pytest.param(PFL.values[0], 'pfl', 'jobs', id='pfl-in-jobs'),
	pytest.param(PFL.values[0], 'pfl', 'always', id='pfl-everywhere'),
	pytest.param(POOLED, 'rwloff', 'jobs', id='rwloff-in-jobs'),
	pytest.param(POOLED, 'rwloff', 'always', id='rwloff-everywhere'),
]


@pytest.mark.parametrize('options, mode, where', FAILED_LOOKS)
def test_1003_a_size_that_cannot_be_read_before_the_unlink_is_reported(tmp_path, monkeypatch, reset_hpcp_globals, options, mode,
		where):
	'''The look just before an unlink fails (EIO, forced on the removal's lstat of plain/bad by its directory's descriptor): in
	the pool's workers only (in-jobs), or in every process. A pool job leaves the entry and the walk after the jobs looks again:
	where that look works the count is exact and nothing is reported; where it fails too, and on the serial walk, the file is
	removed uncounted and ERRORS names it once. 10.02 removed it uncounted and said nothing.'''
	_route(monkeypatch, mode)
	root, _ = _tree(tmp_path)
	bad = root / 'plain' / 'bad'
	bad.write_bytes(b'b' * 6000)
	want = _freed_by_rule(root) - (0 if where == 'jobs' else _freed_by_rule(bad))
	assert _freed_by_rule(bad) > 0
	parent = os.getpid()
	real_stat = os.stat

	def failing(path, *args, **kwargs):
		if path == 'bad' and kwargs.get('dir_fd') is not None and (where == 'always' or os.getpid() != parent):
			raise OSError(errno.EIO, os.strerror(errno.EIO), path)
		return real_stat(path, *args, **kwargs)
	with _workers_see_patches(mode):
		monkeypatch.setattr(os, 'stat', failing)
		freed = hpcp.process_remove([str(root)], remove_force=True, count_bytes=True, **options)
	monkeypatch.undo()
	assert not os.path.lexists(str(root))
	assert freed == want
	if where == 'jobs':
		assert not hpcp.ERRORS
	else:
		assert len(hpcp.ERRORS) == 1 and str(bad) in hpcp.ERRORS[0], hpcp.ERRORS
		assert hpcp.ERRORS[0].startswith('Remove process exception:')


def _four_values(paths):
	'''A remover of a program's own that gives a fourth value, as 10.02's counting -rwloff jobs did: 7 for each path.'''
	return hpcp.delete_file_bulk(paths) + (7 * len(paths),)


def _files(tmp_path, count):
	paths = []
	for number in range(count):
		(tmp_path / ('f%d' % number)).write_bytes(b'x' * 100)
		paths.append(str(tmp_path / ('f%d' % number)))
	return paths


def test_1003_delete_file_list_parallel_still_sums_a_remover_s_fourth_value(tmp_path, reset_hpcp_globals):
	'''10.02's form stays: without collect, a remover that gives a fourth value gets back the sum of the jobs' fourths as the
	fourth. It guards what 10.02 does.'''
	paths = _files(tmp_path, 6)
	# Forked workers find this module's remover.
	with _workers_see_patches('pfl'):
		result = hpcp.delete_file_list_parallel(paths, 2, remover=_four_values)
	assert result[0] == 6 and result[2] == 6 and result[3:] == (42,)
	assert not any(os.path.lexists(path) for path in paths)


def test_1003_delete_file_list_parallel_hands_collect_what_each_job_gave_past_three(tmp_path, monkeypatch, reset_hpcp_globals):
	'''collect is called with what each job's remover gave past its third value, as the job comes back, and the return is then
	the three values.'''
	paths = _files(tmp_path, 6)
	collected, jobs = [], []
	real_submit = hpcp._submit_task

	def submit(executor, func, delete_files, *args, **kwargs):
		# The paths of each job it hands out (it grows its jobs as they come back fast).
		jobs.append(len(delete_files))
		return real_submit(executor, func, delete_files, *args, **kwargs)
	monkeypatch.setattr(hpcp, '_submit_task', submit)
	with _workers_see_patches('pfl'):
		result = hpcp.delete_file_list_parallel(paths, 2, remover=_four_values, collect=lambda *extra: collected.append(extra))
	assert len(result) == 3 and result[0] == 6 and result[2] == 6
	# One call a job, each with that job's paths' worth.
	assert sum(jobs) == 6
	assert all(len(extra) == 1 for extra in collected), collected
	assert sorted(extra[0] for extra in collected) == sorted(7 * paths_of_job for paths_of_job in jobs), (collected, jobs)
