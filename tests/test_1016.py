'''hpcp 10.16: links, reruns and the last look, with few calls for each.'''
import collections
import contextlib
import errno
import io
import os
import stat
import subprocess
import sys
import types

import pytest

import hpcp
from test_998 import _FrozenClock
from test_landings import HPCP, run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')
by_descriptors = pytest.mark.skipif(not hpcp._PATH_FDS, reason='Linux with /proc: elsewhere each is done as before')

_CALLS = ('open', 'close', 'dup', 'stat', 'lstat', 'fstat', 'readlink', 'symlink', 'getxattr', 'listxattr', 'utime', 'chown', 'chmod', 'fchmod', 'pread', 'scandir', 'listdir')


@contextlib.contextmanager
def _counted(monkeypatch):
	'''{name: how often it was called} of os's calls, here: what costs a round trip each on a file server.'''
	calls = collections.Counter()
	with monkeypatch.context() as patch:
		for name in _CALLS:
			if hasattr(os, name):
				def counted(*args, _real=getattr(os, name), _name=name, **how):
					calls[_name] += 1
					return _real(*args, **how)
				patch.setattr(os, name, counted)
		yield calls


def _quiet(function, *args, **how):
	out = io.StringIO()
	with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
		return function(*args, **how), out.getvalue()


def _links(top, folders='ab', number=40):
	for folder in folders:
		write(top / 'src' / folder / 'to')
		for n in range(number):
			os.symlink('to', str(top / 'src' / folder / ('l%02d' % n)))


def _jobs(top, folders='ab', number=40):
	'''create_sym_links' argument for them, each folder there at the destination.'''
	for folder in folders:
		(top / 'out' / folder).mkdir(parents=True, exist_ok=True)
	return {str(top / 'src' / folder / ('l%02d' % n)): [str(top / 'out' / folder / ('l%02d' % n))] for folder in folders for n in range(number)}


@pytest.fixture
def a_run(tmp_path, monkeypatch, reset_hpcp_globals):
	'''A run's settings for library calls: out/ named (-d).'''
	(tmp_path / 'out').mkdir()
	monkeypatch.setattr(hpcp, 'NAMED_DESTS', frozenset([str(tmp_path / 'out')]))
	monkeypatch.setattr(hpcp, 'RUN_ID', str(tmp_path))
	yield tmp_path
	hpcp._close_cursors()


# ---- Links

@pytest.mark.parametrize('tracking', [False, True], ids=['plain', 'lt'])
def test_the_links_bar_is_drawn_by_the_clock_and_not_for_each(a_run, monkeypatch, tracking):
	_links(a_run)
	monkeypatch.setattr(hpcp, 'time', _FrozenClock())
	frames = []
	monkeypatch.setattr(hpcp.multiCMD, 'print_progress_bar', lambda *args, **how: frames.append(args[:2]))
	_quiet(hpcp.create_sym_links, _jobs(a_run), link_tracking=tracking)
	assert len(frames) <= 2 and frames[-1] == (80, 80), frames
	assert not hpcp.ERRORS and not hpcp._BAR_DRAWN


@by_descriptors
def test_a_link_costs_few_calls(a_run, monkeypatch):
	# (10.15 made 12 for each.)
	_links(a_run)
	jobs = _jobs(a_run)
	for most in (8, 7):
		with _counted(monkeypatch) as calls:
			_quiet(hpcp.create_sym_links, jobs)
		assert sum(calls.values()) - calls['getxattr'] <= most * len(jobs) + 40, calls  # (but an SELinux label, asked for at both ends of each link)
	for link, (place,) in jobs.items():
		assert os.readlink(place) == 'to' and os.lstat(place).st_mtime_ns == os.lstat(link).st_mtime_ns


@by_descriptors
def test_a_link_whose_time_cannot_be_set_is_done(a_run, monkeypatch):
	# (Another user's link, or a filesystem that takes no time for a link: the full way says nothing of it either. It was made again in vain and gone through twice more, 21 calls for 10.15's 12.)
	_links(a_run)
	jobs = _jobs(a_run)
	_quiet(hpcp.create_sym_links, jobs)
	for place, in jobs.values():
		os.utime(place, ns=(1, 1), follow_symlinks=False)
	def refused(*args, **how):
		raise PermissionError(errno.EPERM, 'not yours')
	monkeypatch.setattr(os, 'utime', refused)
	with _counted(monkeypatch) as calls:
		_quiet(hpcp.create_sym_links, jobs)
	assert sum(calls.values()) - calls['getxattr'] <= 8 * len(jobs) + 40 and not calls['symlink'] and not hpcp.ERRORS, calls


@by_descriptors
@pytest.mark.parametrize('step, expected', [(0.0001, 2), (0.05, 48)], ids=['little-work', 'much-work'])
def test_the_links_pool_has_a_worker_for_each_bit_of_work_not_every_one_asked_for(a_run, monkeypatch, step, expected):
	# (-j 200 over a little work started 48 workers, 25 ms each at the most. One for each 25 ms of the work estimated; the clock is made to run by steps.)
	_links(a_run, 'abcd', 200)
	jobs = sorted(_jobs(a_run, 'abcd', 200).items())
	now, asked = [0.0], []
	def monotonic():
		now[0] += step
		return now[0]
	class Enough(Exception):
		pass
	def pool(workers):
		asked.append(workers)
		raise Enough
	monkeypatch.setattr(hpcp, '_POOL_PAYS', 0)
	monkeypatch.setattr(hpcp, '_pool', pool)
	monkeypatch.setattr(hpcp, 'time', types.SimpleNamespace(monotonic=monotonic))
	with pytest.raises(Enough):
		hpcp._links_at_once(jobs, None, 200, lambda done: None)
	assert asked == [expected]


@pytest.mark.parametrize('workers', [1, 4], ids=['one', 'pool'])
def test_links_made_many_at_a_time_are_those_made_one_by_one(a_run, monkeypatch, workers):
	# (What is not simply to be made goes one by one, after the others: another link there, a file, a folder, a missing folder, a folder that takes nothing.)
	monkeypatch.setattr(hpcp, '_POOL_PAYS', 0)
	_links(a_run, 'abcd')
	jobs, there = _jobs(a_run, 'abcd'), a_run / 'out'
	os.symlink('to', str(there / 'a/l00'))
	os.symlink('else', str(there / 'a/l01'))
	write(there / 'a/l02', 'mine')
	(there / 'a/l39').mkdir()
	(there / 'c').rmdir()
	(there / 'd').chmod(0o555)
	first, moved = os.lstat(str(there / 'a/l00')).st_ino, set()
	_quiet(hpcp.create_sym_links, jobs, link_dirs=moved, max_workers=workers)
	(there / 'd').chmod(0o755)
	kept = {str(there / 'a/l02'), str(there / 'a/l39')} | ({place for place, in jobs.values() if '/out/d/' in place} if os.geteuid() else set())
	assert {place for place, in jobs.values() if not (os.path.islink(place) and os.readlink(place) == 'to')} == kept
	assert os.lstat(str(there / 'a/l00')).st_ino == first and (there / 'a/l02').read_bytes() == b'mine'
	assert len(hpcp.ERRORS) == len(kept) and all('Failed to create symbolic link' in error for error in hpcp.ERRORS), hpcp.ERRORS[:3]
	assert moved == {str(there / folder) for folder in ('abc' if os.geteuid() else 'abcd')}


def test_a_link_to_what_an_exclude_leaves_out_is_still_told(a_run):
	# (-rme keeps what it leads to: that a link is made many at a time must not lose the word of it.)
	_links(a_run)
	os.symlink('../cache/x', str(a_run / 'src/a/m'))
	jobs = dict(_jobs(a_run), **{str(a_run / 'src/a/m'): [str(a_run / 'out/a/m')]})
	told, _ = _quiet(hpcp.create_sym_links, jobs, exclude=hpcp.format_exclude(['cache']))
	assert told == {(str(a_run / 'out/cache/x'), str(a_run / 'src/cache/x'), str(a_run / 'out/a/m'))}
	assert all(os.path.islink(place) for place, in jobs.values())


@by_descriptors
def test_a_name_left_out_that_a_folder_above_the_source_has_sends_no_link_the_slow_way(a_run):
	# (`-e skip` of a source below a folder `skip`: the full way asks up to what the link and its target share, not above.)
	_links(a_run / 'skip')
	for folder in 'ab':
		(a_run / 'out' / folder).mkdir()
	jobs = [(str(a_run / 'skip/src' / folder / ('l%02d' % n)), [str(a_run / 'out' / folder / ('l%02d' % n))]) for folder in 'ab' for n in range(40)]
	assert hpcp._make_links(jobs, hpcp.format_exclude(['skip'])) == []
	assert all(os.path.islink(place) for _, (place,) in jobs)


@pytest.mark.parametrize('order', [('a', 'b'), ('b', 'a')], ids=['ab', 'ba'])
@pytest.mark.parametrize('how, expected', [([], 162), (['-rme', '-rf'], 212), (['-rm', '-rf'], 212)], ids=['copy', 'rme', 'rm'])
def test_a_link_where_another_source_has_a_folder_of_links_is_told(tmp_path, order, how, expected):
	# (-nds makes no folder first: the link of b, made at once with the others, was replaced by the folder that a's link needs, with a Note and exit code 0, after which -rme cleans and -rm removes a.)
	for folder in ('a/d', 'b', 'out'):
		(tmp_path / folder).mkdir(parents=True)
	os.symlink('x', str(tmp_path / 'a/d/l'))
	os.symlink('y', str(tmp_path / 'b/d'))
	rc, output = run([name + '/' for name in order] + ['-d', 'out/', '-nds'] + how, tmp_path)
	assert rc == expected and os.path.islink(str(tmp_path / 'out/d/l')) and os.path.islink(str(tmp_path / 'a/d/l')) and os.path.islink(str(tmp_path / 'b/d')), output


# A destination that folds case, stood in for: every name below ./out is taken in lower case (a path, and a name below a folder held there).
_FOLDS_OUT = r'''
OUT = os.path.realpath('out')
def fold(path, dir_fd):
	if dir_fd is not None:
		return path.lower() if (os.readlink('/proc/self/fd/%d' % dir_fd) + os.sep).startswith(OUT + os.sep) else path
	full = os.path.abspath(path)
	return OUT + full[len(OUT):].lower() if full.startswith(OUT + os.sep) else path
for name in ('open', 'stat', 'lstat', 'mkdir', 'rmdir', 'symlink', 'readlink', 'remove', 'unlink', 'utime'):
	def call(*args, _real=getattr(os, name), _at=int(name == 'symlink'), **how):
		args = list(args)
		if not isinstance(args[_at], int):
			args[_at] = fold(os.fsdecode(args[_at]), how.get('dir_fd'))
		return _real(*args, **how)
	setattr(os, name, call)
'''


@by_descriptors
@pytest.mark.parametrize('how, expected', [([], 162), (['-rme', '-rf'], 212)], ids=['copy', 'rme'])
def test_under_nds_a_volume_that_folds_case_keeps_the_links_in_their_order(tmp_path, how, expected):
	# (src/D/l needs the folder out/D, src/d is a link at out/d: one name there. Made many at a time, d was made first and then replaced by the folder, exit code 0, and -rme removed what was extra.)
	(tmp_path / 'src/D').mkdir(parents=True)
	os.symlink('x', str(tmp_path / 'src/D/l'))
	os.symlink('y', str(tmp_path / 'src/d'))
	write(tmp_path / 'out/spare')
	code = 'import os, sys\nsys.path.insert(0, %r)\nimport hpcp\n' % os.path.dirname(HPCP) + _FOLDS_OUT + 'sys.argv[0] = "hpcp"\nhpcp.main()\n'
	done = subprocess.run([sys.executable, '-c', code, 'src/', '-d', 'out/', '-nds', '-s'] + how, cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
	assert done.returncode == expected and b'is a directory in the destination' in done.stdout and (tmp_path / 'out/spare').exists(), done.stdout[-2000:]


# ---- The last look

def _entries(top, folders='ab', number=20):
	for folder in folders:
		for n in range(number):
			for root in ('src', 'out'):
				write(top / root / folder / ('f%02d' % n))
	return [str(top / 'src' / folder / ('f%02d' % n)) for folder in folders for n in range(number)]


def _last_look(top, entries):
	return hpcp._not_held(entries, [str(top / 'src') + os.sep], [str(top / 'out') + os.sep], move=False)


def test_the_last_look_lists_each_folder_and_looks_at_no_file(tmp_path, monkeypatch):
	entries = _entries(tmp_path)
	monkeypatch.setattr(hpcp, '_visible_mount_points', lambda: {os.sep})  # (a Mac has no table to ask: see below)
	with _counted(monkeypatch) as way:
		os.path.realpath(str(tmp_path / 'out'))  # (an lstat a component: the more, the deeper the test's own folder lies)
	with _counted(monkeypatch) as calls:
		assert _last_look(tmp_path, entries) == {}
	assert calls['stat'] + calls['lstat'] - way['stat'] - way['lstat'] < len(entries) / 2, calls
	# (A mount below the destination can show one file under two names: each is looked at. So where the mounts cannot be asked, as in a chroot without /proc, where 10.15 said 213 and this 0.)
	for mounts in ({os.sep, os.path.realpath(str(tmp_path / 'out/a/f03'))}, set()):
		monkeypatch.setattr(hpcp, '_visible_mount_points', lambda: mounts)
		with _counted(monkeypatch) as calls:
			assert _last_look(tmp_path, entries) == {}
		assert calls['lstat'] >= len(entries), (mounts, calls)


def test_a_stop_is_not_waited_out_in_a_folder_of_very_many_names(tmp_path, monkeypatch):
	entries = _entries(tmp_path, 'a', 100)
	real, listed = os.scandir, []
	@contextlib.contextmanager
	def stopped_at_the_third(path):
		with real(path) as there:
			def names():
				for entry in there:
					listed.append(entry.name)
					if len(listed) == 3:
						monkeypatch.setattr(hpcp, '_STOPPED_PID', os.getpid())  # (what the handler of a Ctrl-C records)
					yield entry
			yield names()
	monkeypatch.setattr(os, 'scandir', stopped_at_the_third)
	monkeypatch.setattr(hpcp, '_visible_mount_points', lambda: {os.sep})
	monkeypatch.setattr(hpcp, '_MAIN_PID', os.getpid())  # (main() sets it: a stop is raised by that process alone)
	monkeypatch.setattr(hpcp, '_STOPPED_PID', None)
	monkeypatch.setattr(hpcp, '_STOP_ACTED', False)
	with pytest.raises(KeyboardInterrupt):
		_last_look(tmp_path, entries)
	assert len(listed) == 3, len(listed)


def test_the_last_look_names_what_is_lost_and_what_is_one_file(tmp_path):
	# (Each file is looked at then, as in 10.15.)
	entries = _entries(tmp_path)
	(tmp_path / 'out/a/f07').unlink()
	(tmp_path / 'out/a').joinpath('F07').write_bytes(b'x')
	lost = _last_look(tmp_path, entries)
	if not (tmp_path / 'out/a/f07').exists():  # (a Mac's folder finds it by the other name)
		assert list(lost) == [entries[7]] and 'at none of its landings' in lost[entries[7]]
	# Two folders that are one: each of the files in it is another source's too.
	for n in range(20):
		(tmp_path / 'out/b' / ('f%02d' % n)).unlink()
	(tmp_path / 'out/b').rmdir()
	write(tmp_path / 'out/a/f07')
	os.symlink('a', str(tmp_path / 'out/b'))
	assert sorted(_last_look(tmp_path, entries)) == entries


# ---- A rerun

_CHANGES = {
	'nothing': lambda src, out: None,
	'content': lambda src, out: _write_as_it_was(src, b'y'),
	'the-copys-content': lambda src, out: _write_as_it_was(out, b'z'),
	'longer': lambda src, out: _write_as_it_was(src, b'x' * 70000),
	'time': lambda src, out: os.utime(out, (1, 1)),
	'mode': lambda src, out: os.chmod(src, 0o640),
	'the-copys-mode': lambda src, out: os.chmod(out, 0o600),
	'the-end-of-a-long-one': lambda src, out: [_write_as_it_was(src, b'x' * 70000), _write_as_it_was(out, b'x' * 69999 + b'z')],
	'xattr': lambda src, out: _xattr(src),
	'the-copys-xattr': lambda src, out: _xattr(out),
	'xattr-values': lambda src, out: (_xattr(src), os.setxattr(out, 'user.note', b'2')),
	'gone': lambda src, out: os.unlink(out),
	'a-link': lambda src, out: (os.unlink(out), os.symlink('f00', out)),
	'unreadable': lambda src, out: (os.chmod(src, 0), os.chmod(out, 0)),
}

def _write_as_it_was(path, content):
	st = os.stat(path)
	write(path, content)
	os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))

def _xattr(path):
	try:
		os.setxattr(path, 'user.note', b'1')
	except (AttributeError, OSError):
		pytest.skip('no xattrs here')

@pytest.mark.parametrize('workers', [['-s'], ['-j', '3']], ids=['serial', 'pool'])
@pytest.mark.parametrize('change', sorted(_CHANGES))
def test_a_rerun_mends_what_differs_and_leaves_the_rest(tmp_path, change, workers):
	for folder in 'ab':
		for n in range(12):
			write(tmp_path / 'src' / folder / ('f%02d' % n), 'x')
	assert run(['src/', '-d', 'out/'], tmp_path)[0] == 0
	copy_of = lambda path: str(tmp_path / 'out') + path[len(str(tmp_path / 'src')):]  # (a folder of the run's own can be named src too)
	changed = [str(tmp_path / 'src/b/f03'), str(tmp_path / 'src/b/f04'), str(tmp_path / 'src/b/f09')]
	for path in changed:
		_CHANGES[change](path, copy_of(path))
	before = {path: os.lstat(copy_of(path)) for path in _files(tmp_path / 'src') if path not in changed or change == 'nothing'}
	rc, output = run(['src/', '-d', 'out/'] + workers, tmp_path)
	assert rc == 0 or change == 'unreadable', output[-2000:]
	for path in _files(tmp_path / 'src'):
		copy = copy_of(path)
		st, there = os.lstat(path), os.lstat(copy)
		assert (st.st_mode, st.st_size, st.st_mtime_ns) == (there.st_mode, there.st_size, there.st_mtime_ns), (path, output[-2000:])
		if change != 'unreadable':
			with open(path, 'rb') as one, open(copy, 'rb') as other:
				assert one.read() == other.read(), path
		if hasattr(os, 'listxattr'):
			notes, theirs = [{name: os.getxattr(each, name) for name in os.listxattr(each) if name.startswith('user.')} for each in (path, copy)]
			assert notes == theirs, path
	for path, st in before.items():
		now = os.lstat(copy_of(path))
		assert (now.st_ino, now.st_ctime_ns) == (st.st_ino, st.st_ctime_ns), path

@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason='root reads any file')
def test_an_empty_file_that_cannot_be_read_is_still_told(tmp_path):
	# (An open by O_PATH asks no right to read: where the full way opens a file to read, the quick one does too, an empty one as well.)
	for n in range(12):
		write(tmp_path / 'src/a' / ('f%02d' % n), '')
	assert run(['src/', '-d', 'out/'], tmp_path)[0] == 0
	for top in ('src', 'out'):
		os.chmod(str(tmp_path / top / 'a/f03'), 0)
	rc, output = run(['src/', '-d', 'out/', '-s'], tmp_path)
	assert rc and b'f03' in output, output[-2000:]

def _files(top):
	return [os.path.join(folder, name) for folder, _, names in os.walk(str(top)) for name in names]


def _the_quick_look_at(src, out):
	'''_SameAlready's answer for the file src, of the folder listed as its own, and its copy out.'''
	return hpcp._SameAlready(False, 100)(str(src), [str(out)], hpcp._place_of(os.path.dirname(str(src))) + (os.path.basename(str(src)),))


def _as(out, src):
	'''out with src's mode and times: what a copy that is there and right has.'''
	st = os.stat(str(src))
	os.chmod(str(out), stat.S_IMODE(st.st_mode))
	os.utime(str(out), ns=(st.st_atime_ns, st.st_mtime_ns))


@by_descriptors
def test_a_short_read_is_not_taken_for_the_end_of_a_file(a_run, monkeypatch):
	# (Some FUSE mounts give less than was asked for: two equal pieces say nothing of what follows them.)
	write(a_run / 'src/f', 'a' * 8192)
	write(a_run / 'out/f', 'a' * 4096 + 'b' * 4096)
	_as(a_run / 'out/f', a_run / 'src/f')
	assert not _the_quick_look_at(a_run / 'src/f', a_run / 'out/f')
	real = os.pread
	monkeypatch.setattr(os, 'pread', lambda fd, number, at: real(fd, min(number, 4096), at))
	assert not _the_quick_look_at(a_run / 'src/f', a_run / 'out/f')


@by_descriptors
def test_a_file_that_says_no_size_and_has_content_is_not_taken_for_an_empty_one(a_run):
	# (A file of /proc: 0 bytes by its stat, and a page of text. The empty copy of its mode and time was taken for right, where 10.15 reads it and copies.)
	src = '/proc/%d/limits' % os.getpid()
	write(a_run / 'out/limits', '')
	_as(a_run / 'out/limits', src)
	assert os.stat(src).st_size == 0 and not _the_quick_look_at(src, a_run / 'out/limits')
	write(a_run / 'src/none', '')
	write(a_run / 'out/none', '')
	_as(a_run / 'out/none', a_run / 'src/none')
	assert _the_quick_look_at(a_run / 'src/none', a_run / 'out/none')


@by_descriptors
@pytest.mark.parametrize('hash_size', [65536, 0])
def test_a_file_that_is_right_costs_a_rerun_few_calls(tmp_path, monkeypatch, reset_hpcp_globals, hash_size):
	# (Two looks, two files opened, read, asked for their xattrs and closed. With -hs 0 neither is opened to be read: a file server is asked for each such open.)
	monkeypatch.setattr(hpcp, 'HASH_SIZE', hash_size)
	for n in range(200):
		write(tmp_path / 'src/a' / ('f%03d' % n), 'x' * 100)
	words = [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep]
	_quiet(hpcp.hpcp, *words, single_thread=True)
	asked, read = [], []
	real, opened = hpcp.copy_file, os.open
	def opening(path, flags, *args, **how):
		if not flags & os.O_PATH and os.path.basename(str(path)).startswith('f'):
			read.append(path)
		return opened(path, flags, *args, **how)
	monkeypatch.setattr(hpcp, 'copy_file', lambda path, *args, **how: asked.append(path) or real(path, *args, **how))
	monkeypatch.setattr(os, 'open', opening)
	with _counted(monkeypatch) as calls:
		rc, _ = _quiet(hpcp.hpcp, *words, single_thread=True)
	assert rc == 0 and not asked and len(read) == (400 if hash_size else 0), read[:4]
	assert sum(calls.values()) - calls['getxattr'] <= 11 * 200 + 300, calls  # (one more: its size, as it is listed; an SELinux label is asked for at both ends of each)


def _swap(top, how):
	'''The folder src/a, renamed away: left so, or with a folder of other files of the same names, sizes and times in its place, or with a link to one.'''
	src = top / 'src'
	(src / 'a').rename(top / 'old')
	if how == 'away':
		return
	new = top / 'else' if how == 'link' else src / 'a'
	for n in range(12):
		write(new / ('f%02d' % n), ('newer%02d' if how == 'grown' else 'new%02d') % n)
		os.utime(str(new / ('f%02d' % n)), ns=(1, 1))
	if how == 'link':
		os.symlink(str(new), str(src / 'a'))


@by_descriptors
@pytest.mark.parametrize('how', ['away', 'rotated', 'link', 'grown'])
def test_a_folder_swapped_while_its_files_are_asked_is_judged_by_what_is_there_now(tmp_path, monkeypatch, reset_hpcp_globals, how):
	# (A checkpoint rotation in the middle of a rerun. At the fifth file, each file after it is looked at by its path, as the full way takes it: 190 where it is not there or another's, else brought.
	# 'grown', under -hs 0 where nothing is read: longer files, told by the size alone.)
	if how == 'grown':
		monkeypatch.setattr(hpcp, 'HASH_SIZE', 0)
	for n in range(12):
		write(tmp_path / 'src/a' / ('f%02d' % n), 'old%02d' % n)
		os.utime(str(tmp_path / 'src/a' / ('f%02d' % n)), ns=(1, 1))
	words = [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep]
	_quiet(hpcp.hpcp, *words, single_thread=True)
	real, seen = hpcp._SameAlready.looks_same, []
	def swapping(self, *args):
		seen.append(args)
		if len(seen) == 5:
			_swap(tmp_path, how)
		return real(self, *args)
	monkeypatch.setattr(hpcp._SameAlready, 'looks_same', swapping)
	rc, said = _quiet(hpcp.hpcp, *words, single_thread=True)
	now = [(tmp_path / 'out/a' / ('f%02d' % n)).read_text() for n in range(12)]
	if how in ('rotated', 'grown'):
		assert rc == 0 and now[4:] == [('newer%02d' if how == 'grown' else 'new%02d') % n for n in range(4, 12)], (rc, now, said[-500:])
	else:
		assert rc and all('Copy failed: cannot copy %s' % (tmp_path / 'src/a' / ('f%02d' % n)) in said for n in range(4, 12)), (rc, said[-500:])


@by_descriptors
@pytest.mark.parametrize('to', [('a', 'b'), ('both', 'both')], ids=['own-places', 'one-place'])
def test_each_folder_is_asked_whether_it_is_where_it_was_listed(a_run, monkeypatch, to):
	# (Asked of its first file alone. src/b is a link by now, to what was listed: 190, as the full way says, also where its files go to the folder that src/a's went to.)
	monkeypatch.setattr(hpcp, '_QUICK_FROM', 1)
	jobs = []
	for folder, place in zip('ab', to):
		src, out = a_run / 'src' / folder, a_run / 'out' / place
		for path in (src / folder, out / folder):
			write(path)
			os.utime(str(path), (1, 1))
		jobs.append((str(src), [str(out)], str(src / folder), hpcp._place_of(str(src))))
	(a_run / 'src/b').rename(a_run / 'src/c')
	os.symlink('c', str(a_run / 'src/b'))
	_quiet(hpcp.copy_files_bulk_batch, jobs)
	assert len(hpcp.ERRORS) == 1 and str(a_run / 'src/b/b') in hpcp.ERRORS[0] and 'was replaced since it was listed' in hpcp.ERRORS[0], hpcp.ERRORS


@by_descriptors
@pytest.mark.parametrize('now', ['gone', 'a-folder', 'moved'])
def test_a_link_in_the_copy_s_place_stays_where_its_source_is_not_as_listed(a_run, monkeypatch, now):
	# (The door makes a folder of a link on the way to a copy: an empty one here. So asked after the source.)
	monkeypatch.setattr(hpcp, '_QUICK_FROM', 1)
	for folder in ('src/a', 'keep'):
		write(a_run / folder / 'f')
		os.utime(str(a_run / folder / 'f'), (1, 1))
	os.symlink('../keep', str(a_run / 'out/a'))
	src, place = str(a_run / 'src'), hpcp._place_of(str(a_run / 'src'))
	(a_run / 'src/a').rename(a_run / 'old')
	if now == 'a-folder':
		(a_run / 'src/a/f').mkdir(parents=True)
	elif now == 'moved':  # (a link to where its folder is now: the file is found, in another folder than it was listed in)
		os.symlink('../old', str(a_run / 'src/a'))
	_quiet(hpcp.copy_files_bulk_batch, [(src, [str(a_run / 'out')], src + '/a/f', place)])
	assert len(hpcp.ERRORS) == 1 and os.path.islink(str(a_run / 'out/a')), hpcp.ERRORS


@by_descriptors
def test_a_path_over_the_limit_is_left_to_the_full_way_whichever_file_of_its_folder_it_is(a_run):
	# (10.15 ends 213 for it: asked of a folder's first file alone, a longer one after it was taken for right. The copy's path alone is over: a source's over it cannot be stat'ed at all.)
	depth = 3400 - len(str(a_run / 'src/'))
	deep = os.sep.join(['d' * 200] * (depth // 201) + ['d' * (depth % 201 or 1)])
	long, far = 'g' * 250, 'out/' + 'o' * 250 + os.sep + 'p' * 250
	for root in ('src', far):
		os.makedirs(str(a_run / root / deep))
		folder = os.open(str(a_run / root / deep), os.O_RDONLY)
		for name in ('f', long):
			os.close(os.open(name, os.O_CREAT | os.O_WRONLY, 0o644, dir_fd=folder))
			os.utime(name, ns=(1, 1), dir_fd=folder)
		os.close(folder)
	src, out, place = str(a_run / 'src' / deep), str(a_run / far / deep), hpcp._place_of(str(a_run / 'src'))
	same = hpcp._SameAlready(False, 100)
	assert same(src + '/f', [out + '/f'], place + (deep + '/f',)) and len(out + '/f') <= 4096
	assert len(src + '/' + long) <= 4096 < len(out + '/' + long) and not same(src + '/' + long, [out + '/' + long], place + (deep + '/' + long,))


@by_descriptors
@pytest.mark.parametrize('side', ['src', 'out'])
def test_an_xattr_that_a_file_server_makes_does_not_slow_a_rerun(tmp_path, monkeypatch, reset_hpcp_globals, side):
	# (NFSv4 gives each of its files a system.nfs4_acl, Lustre a lustre.lov, and the other side has no place for it: nothing to mend, at no rerun. A name that a program set is no such one.)
	for n in range(20):
		write(tmp_path / 'src/a' / ('f%02d' % n))
	words = [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep]
	_quiet(hpcp.hpcp, *words, single_thread=True)
	names, value, real, asked, made = os.listxattr, os.getxattr, hpcp.copy_file, [], ['system.nfs4_acl']
	def on_the_server(path):
		return '/%s/a/f' % side in os.readlink('/proc/self/fd/%d' % path if isinstance(path, int) else path)
	def listed(path, **how):
		return names(path, **how) + (made if on_the_server(path) else [])
	def got(path, name, **how):
		if name in made and not on_the_server(path):
			raise OSError(errno.ENOTSUP, 'no place for it')
		return b'its own' if name in made else value(path, name, **how)
	monkeypatch.setattr(os, 'listxattr', listed)
	monkeypatch.setattr(os, 'getxattr', got)
	monkeypatch.setattr(hpcp, 'copy_file', lambda path, *args, **how: asked.append(path) or real(path, *args, **how))
	assert _quiet(hpcp.hpcp, *words, single_thread=True)[0] == 0 and not asked, asked[:3]
	if side == 'out':
		made[:] = ['user.note']
		assert _quiet(hpcp.hpcp, *words, single_thread=True)[0] == 0 and asked


@pytest.mark.parametrize('between', [False, True], ids=['next', 'one-between'])
def test_one_folder_that_goes_to_two_places_is_asked_at_each(a_run, monkeypatch, between):
	# (`src src/a -d out/`: src/a goes to out/src/a and to out/a. What holds in the one says nothing of the other. between: a file of its own takes the door to the other one meanwhile.)
	monkeypatch.setattr(hpcp, '_QUICK_FROM', 1)
	for folder in ('src/a', 'out/b'):
		for n in range(4):
			write(a_run / folder / ('f%d' % n))
			os.utime(str(a_run / folder / ('f%d' % n)), (1, 1))
	write(a_run / 'out/a/f0')
	os.utime(str(a_run / 'out/a/f0'), (1, 1))
	write(a_run / 'one')
	inner, place = str(a_run / 'src/a'), hpcp._place_of(str(a_run / 'src/a'))
	def job(n, to):
		return inner, [str(a_run / 'out' / to)], inner + '/f%d' % n, place
	jobs = [job(0, 'a'), (str(a_run / 'one'), [str(a_run / 'out/b/one')], str(a_run / 'one'), None), job(1, 'a')] if between else [job(0, 'b'), job(1, 'a')]
	_quiet(hpcp.copy_files_bulk_batch, jobs)
	assert (a_run / 'out/a/f1').is_file() and not hpcp.ERRORS, hpcp.ERRORS


@by_descriptors
def test_a_first_copy_looks_at_next_to_nothing_twice(a_run, monkeypatch):
	# (What is not there is not asked for before each file: a few of a thousand.)
	asked = []
	same = hpcp._SameAlready(False, 1000)
	monkeypatch.setattr(same, 'looks_same', lambda *args: asked.append(args) or False)
	assert not any([same('src/f', ['out/f'], ('src', None, 'f')) for _ in range(1000)])
	assert len(asked) <= 11, len(asked)


@by_descriptors
@pytest.mark.parametrize('what', ['owner', 'group', 'elsewhere', '-co', 'a move', '-fh'])
def test_what_the_quick_look_leaves_to_the_full_one(a_run, monkeypatch, what):
	# (The other tests of a rerun have fewer files than _QUICK_FROM.)
	for top in ('src', 'out'):
		write(a_run / top / 'f')
		os.utime(str(a_run / top / 'f'), (1, 1))
	place = hpcp._place_of(str(a_run / 'src'))
	def right():
		return hpcp._SameAlready(what == '-fh' and changed, 1000)(str(a_run / 'src/f'), [str(a_run / 'out/f')], place + ('f',))
	changed = False
	assert right()
	changed = True
	if what == 'elsewhere':  # (a link now stands where the folder was listed)
		os.rename(str(a_run / 'src'), str(a_run / 'other'))
		os.symlink('other', str(a_run / 'src'))
	elif what in ('owner', 'group'):  # (the copy, looked at below its folder, as another's)
		real, field = os.stat, 'st_uid' if what == 'owner' else 'st_gid'
		def of_another(path, **how):
			st = real(path, **how)
			if 'dir_fd' not in how:
				return st
			return types.SimpleNamespace(**dict({name: getattr(st, name) for name in dir(st) if name.startswith('st_')}, **{field: getattr(st, field) + 1}))
		monkeypatch.setattr(os, 'stat', of_another)
	elif what != '-fh':
		monkeypatch.setattr(hpcp, 'CONTENT_ONLY' if what == '-co' else 'SYNC_COPIES', True)
	assert not right()


@by_descriptors
def test_a_refusal_is_said_where_the_quick_look_meets_it_first(a_run, monkeypatch):
	# (The door says a refusal once a process: the destination here is another folder than the one that the run began with.)
	monkeypatch.setattr(hpcp, '_QUICK_FROM', 1)
	monkeypatch.setattr(hpcp, 'NAMED_IDS', {str(a_run / 'out'): (0, 0)})
	write(a_run / 'src/f')
	src = str(a_run / 'src')
	_, said = _quiet(hpcp.copy_files_bulk_batch, [(src, [str(a_run / 'out')], src + '/f', hpcp._place_of(src))])
	assert 'now leads to another directory' in said and len(hpcp.ERRORS) == 1, (said, hpcp.ERRORS)


# ---- A hardware error: the run fails as 10.15's did, though a second try would go through

def _once(monkeypatch, name, code, fits=lambda args: True):
	'''os.<name> raises OSError(code) at the first call that fits, and works after.'''
	real, left = getattr(os, name), [code]
	def failing(*args, **how):
		if left and fits(args):
			number = left.pop()
			raise OSError(number, os.strerror(number))
		return real(*args, **how)
	monkeypatch.setattr(os, name, failing)
	return left


@by_descriptors
@pytest.mark.parametrize('code, failed', [(errno.EIO, True), (errno.ESTALE, False)], ids=['eio', 'estale'])
def test_a_hardware_error_as_a_rerun_reads_a_file_fails_it_and_stops_the_clean(tmp_path, monkeypatch, reset_hpcp_globals, code, failed):
	# (The user's words: "report the error if there is some hardware error". 10.15 read once: 'Copy process crashed', 212 with -rme. Other errors are the long way's to say, where they stay.)
	for n in range(12):
		write(tmp_path / 'src/a' / ('f%02d' % n), 'abc')
	words = [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep]
	_quiet(hpcp.hpcp, *words, single_thread=True)
	write(tmp_path / 'out/spare')
	left = _once(monkeypatch, 'pread', code)
	rc, said = _quiet(hpcp.hpcp, *words, single_thread=True, remove_extra=True, remove_force=True)
	told = 'Copy process crashed: Fatal Error copying %s to' % (tmp_path / 'src/a/f00') in said
	assert not left and (rc, told, (tmp_path / 'out/spare').exists()) == ((212, True, True) if failed else (0, False, False)), (rc, said[-1500:])


@by_descriptors
@pytest.mark.parametrize('name, fits, there, told', [
	('symlink', lambda args: True, False, 'Failed to create symbolic link: All destinations failed'),
	('readlink', lambda args: args[0] == '', True, 'Create symlink os error'),
	('readlink', lambda args: str(args[0]).endswith('l03'), False, 'Create symlink os error'),
	('readlink', lambda args: args[0] == '', 'but-one', 'Create symlink os error'),
], ids=['made', 'there', 'source', 'there-after-a-missing-one'])
def test_a_hardware_error_at_a_link_fails_it_and_a_move_keeps_its_source(tmp_path, monkeypatch, reset_hpcp_globals, name, fits, there, told):
	for root in ('src', 'out')[:1 + bool(there)]:
		(tmp_path / root).mkdir()
		for n in range(12):
			os.symlink('x%d' % n, str(tmp_path / root / ('l%02d' % n)))
	if there == 'but-one':  # (the next one is then made first, and asked once its symlink says that it is there)
		os.unlink(str(tmp_path / 'out/l00'))
	left = _once(monkeypatch, name, errno.EIO, fits)
	rc, said = _quiet(hpcp.hpcp, [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep], single_thread=True, remove=True, remove_force=True)
	assert not left and rc == 212 and told in said and len(os.listdir(str(tmp_path / 'src'))) == 12, (rc, said[-1500:])
