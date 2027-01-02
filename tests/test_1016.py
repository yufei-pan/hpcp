'''hpcp 10.16: links, reruns and the last look, with few calls for each.'''
import collections
import contextlib
import errno
import io
import os
import signal
import stat
import subprocess
import sys
import time
import types

import pytest

import hpcp
from test_998 import _FrozenClock
from test_directories import _log_fsyncs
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


@pytest.mark.parametrize('tail', [[], ['-rme', '-rf'], ['-rm', '-rf']], ids=['copy', 'rme', 'rm'])
def test_a_link_put_by_this_run_is_not_replaced_by_another_source_s_folder_of_links(tmp_path, tail):
	# (The source with the link sorts first here: 10.16 put out/d, made it a folder for b/d/l, with a Note and exit code 0, and -rm removed both sources.)
	for folder in ('a', 'b/d', 'out'):
		(tmp_path / folder).mkdir(parents=True)
	os.symlink('y', str(tmp_path / 'a/d'))
	os.symlink('x', str(tmp_path / 'b/d/l'))
	write(tmp_path / 'out/spare')
	for _ in range(2):  # (and not by the next run)
		rc, output = run(['a/', 'b/', '-d', 'out/', '-nds'] + tail, tmp_path)
		assert rc == 213 and b'that this run has put there' in output and os.readlink(str(tmp_path / 'out/d')) == 'y', output
		assert (tmp_path / 'out/spare').exists() and os.path.islink(str(tmp_path / 'a/d')) and os.path.islink(str(tmp_path / 'b/d/l'))


def test_a_link_that_an_older_run_left_gives_way_to_a_folder_under_nds(tmp_path):
	(tmp_path / 'b/d').mkdir(parents=True)
	(tmp_path / 'out').mkdir()
	os.symlink('x', str(tmp_path / 'b/d/l'))
	os.symlink('y', str(tmp_path / 'out/d'))
	rc, output = run(['b/', '-d', 'out/', '-nds'], tmp_path)
	assert rc == 0 and os.readlink(str(tmp_path / 'out/d/l')) == 'x', output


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
@pytest.mark.parametrize('folder, link, expected, told', [('D', 'd', 162, b'is a directory in the destination'), ('d', 'D', 213, b'that this run has put there')], ids=['folder-first', 'link-first'])
@pytest.mark.parametrize('how', [[], ['-rme', '-rf']], ids=['copy', 'rme'])
def test_under_nds_a_volume_that_folds_case_keeps_the_links_in_their_order(tmp_path, how, folder, link, expected, told):
	# (src/D/l needs the folder out/D, src/d is a link at out/d: one name there. Made many at a time, d was made first and then replaced by the folder, exit code 0, and -rme removed what was extra.)
	(tmp_path / 'src' / folder).mkdir(parents=True)
	os.symlink('x', str(tmp_path / 'src' / folder / 'l'))
	os.symlink('y', str(tmp_path / 'src' / link))
	write(tmp_path / 'out/spare')
	code = 'import os, sys\nsys.path.insert(0, %r)\nimport hpcp\n' % os.path.dirname(HPCP) + _FOLDS_OUT + 'sys.argv[0] = "hpcp"\nhpcp.main()\n'
	done = subprocess.run([sys.executable, '-c', code, 'src/', '-d', 'out/', '-nds', '-s'] + how, cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
	assert done.returncode == (212 if how and folder == 'D' else expected) and told in done.stdout and (tmp_path / 'out/spare').exists(), done.stdout[-2000:]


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
	# (An open by O_PATH asks no right to read: so a file is opened to be read, an empty one as well.)
	for n in range(12):
		write(tmp_path / 'src/a' / ('f%02d' % n), '')
	assert run(['src/', '-d', 'out/'], tmp_path)[0] == 0
	for top in ('src', 'out'):
		os.chmod(str(tmp_path / top / 'a/f03'), 0)
	rc, output = run(['src/', '-d', 'out/', '-s'], tmp_path)
	assert rc and b'f03' in output, output[-2000:]

def _files(top):
	return [os.path.join(folder, name) for folder, _, names in os.walk(str(top)) for name in names]


def _left_alone(src, out):
	'''Whether a rerun over the file src, of the folder listed as its own, leaves its copy out untouched.'''
	was = os.stat(str(out))
	time.sleep(0.02)  # (a kernel before 6.13 steps file times by a jiffy, 10 ms at the most: a copy rewritten at once would read as left alone)
	said = _quiet(hpcp.copy_file, str(src), [str(out)], listed=hpcp._place_of(os.path.dirname(str(src))) + (os.path.basename(str(src)),))
	assert not hpcp.ERRORS, said
	now = os.stat(str(out))
	return (was.st_ino, was.st_ctime_ns) == (now.st_ino, now.st_ctime_ns)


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
	class Short(io.FileIO):
		def read(self, number=-1):
			return super().read(min(number, 4096) if number > 0 else number)
		def readinto(self, into):
			return super().readinto(memoryview(into)[:4096])
	monkeypatch.setattr(io, 'FileIO', Short)
	assert not _left_alone(a_run / 'src/f', a_run / 'out/f') and (a_run / 'out/f').read_text() == 'a' * 8192
	assert _left_alone(a_run / 'src/f', a_run / 'out/f')


@by_descriptors
def test_a_file_that_says_no_size_and_has_content_is_not_taken_for_an_empty_one(a_run):
	# (A file of /proc: 0 bytes by its stat, and a page of text. The empty copy of its mode and time was taken for right, where 10.15 reads it and copies.)
	src = '/proc/%d/limits' % os.getpid()
	write(a_run / 'out/limits', '')
	_as(a_run / 'out/limits', src)
	assert os.stat(src).st_size == 0 and not _left_alone(src, a_run / 'out/limits') and 'Max open files' in (a_run / 'out/limits').read_text()
	write(a_run / 'src/none', '')
	write(a_run / 'out/none', '')
	_as(a_run / 'out/none', a_run / 'src/none')
	assert _left_alone(a_run / 'src/none', a_run / 'out/none')


@pytest.mark.parametrize('at, hash_size, full, copys_time, same', [
	(4000, 1000, False, 1, False),
	(3999, 1000, False, 1, True),
	((1 << 20) + 3, 1 << 24, False, 1, False),
	((1 << 20) + 3, 1000, True, 1, False),
	(0, 0, True, 1, True),
	(0, 1000, False, 315532800, False),
], ids=['first-of-the-end', 'before-the-end', 'behind-a-mib', 'behind-a-mib-fh', 'fh-hs-0', 'a-time-that-vfat-cannot-keep'])
def test_what_of_a_file_a_rerun_compares(tmp_path, monkeypatch, at, hash_size, full, copys_time, same):
	# (One byte differs, at: in the last -hs bytes it is seen, before them with -fh alone, and with -hs 0 never. A copy whose time says nothing is read whole.)
	size = 5000 if at < 5000 else at + 2000
	for top in ('src', 'out'):
		write(tmp_path / top, b'a' * size if top == 'src' else b'a' * at + b'b' + b'a' * (size - at - 1))
		os.utime(str(tmp_path / top), (1, 1 if top == 'src' else copys_time))
	monkeypatch.setattr(hpcp, 'HASH_SIZE', hash_size)
	assert hpcp.is_file_identical(str(tmp_path / 'src'), str(tmp_path / 'out'), size, full_hash=full) is same


@pytest.mark.parametrize('how, told', [
	([], 'Comparing the last 64.00 KiB of both files'), (['-fh'], 'Comparing all of both files'), (['-co'], 'Comparing all of both files'), (['-co', '-hs', '0'], 'Using file attributes only'),
], ids=['plain', 'fh', 'co', 'co-hs-0'])
def test_a_run_says_what_it_compares(tmp_path, how, told):
	write(tmp_path / 'src/f')
	rc, output = run(['src/', '-d', 'out/', '-s'] + how, tmp_path)
	assert rc == 0 and told + ' for skipping' in output.decode(), output


@by_descriptors
@pytest.mark.parametrize('hash_size', [65536, 0])
def test_a_file_that_is_right_costs_few_calls(tmp_path, monkeypatch, reset_hpcp_globals, hash_size):
	# (With -hs 0 no file is opened to be read: a file server is asked for each such open. Else the copy is, here, and its source, by a file object.)
	monkeypatch.setattr(hpcp, 'HASH_SIZE', hash_size)
	for n in range(200):
		write(tmp_path / 'src/a' / ('f%03d' % n), 'x' * 100)
	words = [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep]
	_quiet(hpcp.hpcp, *words, single_thread=True)
	read, opened = [], os.open
	def opening(path, flags, *args, **how):
		if not flags & os.O_PATH and os.path.basename(str(path)).startswith('f'):
			read.append(path)
		return opened(path, flags, *args, **how)
	monkeypatch.setattr(os, 'open', opening)
	with _counted(monkeypatch) as calls:
		rc, _ = _quiet(hpcp.hpcp, *words, single_thread=True)
	assert rc == 0 and len(read) == (200 if hash_size else 0), read[:4]
	assert sum(calls.values()) - calls['getxattr'] <= 10 * 200 + 300, calls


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
	# (A checkpoint rotation in the middle of a rerun. At the fifth file, each file after it is looked at by its path: 190 where it is not there or another's, else brought.
	# 'grown', under -hs 0 where nothing is read: longer files, told by the size alone.)
	if how == 'grown':
		monkeypatch.setattr(hpcp, 'HASH_SIZE', 0)
	for n in range(12):
		write(tmp_path / 'src/a' / ('f%02d' % n), 'old%02d' % n)
		os.utime(str(tmp_path / 'src/a' / ('f%02d' % n)), ns=(1, 1))
	words = [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep]
	_quiet(hpcp.hpcp, *words, single_thread=True)
	real, seen = hpcp.copy_file, []
	def swapping(*args, **given):
		seen.append(args)
		if len(seen) == 5:
			_swap(tmp_path, how)
		return real(*args, **given)
	monkeypatch.setattr(hpcp, 'copy_file', swapping)
	rc, said = _quiet(hpcp.hpcp, *words, single_thread=True)
	now = [(tmp_path / 'out/a' / ('f%02d' % n)).read_text() for n in range(12)]
	if how in ('rotated', 'grown'):
		assert rc == 0 and now[4:] == [('newer%02d' if how == 'grown' else 'new%02d') % n for n in range(4, 12)], (rc, now, said[-500:])
	else:
		assert rc and all('Copy failed: cannot copy %s' % (tmp_path / 'src/a' / ('f%02d' % n)) in said for n in range(4, 12)), (rc, said[-500:])


@by_descriptors
@pytest.mark.parametrize('to', [('a', 'b'), ('both', 'both')], ids=['own-places', 'one-place'])
def test_each_folder_is_asked_whether_it_is_where_it_was_listed(a_run, monkeypatch, to):
	# (src/b is a link by now, to what was listed: 190, as 10.15 said, also where its files go to the folder that src/a's went to.)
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
@pytest.mark.parametrize('side', ['src', 'out'])
def test_an_xattr_that_a_file_server_makes_does_not_slow_a_rerun(tmp_path, monkeypatch, reset_hpcp_globals, side):
	# (NFSv4 gives each of its files a system.nfs4_acl, Lustre a lustre.lov, and the other side has no place for it: nothing to mend, and its value is not asked of the server at each rerun.)
	for n in range(20):
		write(tmp_path / 'src/a' / ('f%02d' % n))
	words = [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep]
	_quiet(hpcp.hpcp, *words, single_thread=True)
	names, value, asked, given = os.listxattr, os.getxattr, [], []
	record = lambda path, name, *args, **how: given.append(name)
	def on_the_server(path):
		return '/%s/a/f' % side in (os.readlink('/proc/self/fd/%d' % path) if isinstance(path, int) else os.path.realpath(path))
	def listed(path, **how):
		return names(path, **how) + (['system.nfs4_acl'] if on_the_server(path) else [])
	def got(path, name, **how):
		if name != 'system.nfs4_acl':
			return value(path, name, **how)
		if not on_the_server(path):
			raise OSError(errno.ENOTSUP, 'no place for it')
		asked.append(path)
		return b'its own'
	monkeypatch.setattr(hpcp, '_XATTRS', (listed, got, record, record))  # (set, removed: neither)
	assert _quiet(hpcp.hpcp, *words, single_thread=True)[0] == 0 and not asked and not given, (asked[:3], given[:3])



@by_descriptors
def test_a_refusal_is_said(a_run, monkeypatch):
	# (The destination here is another folder than the one that the run began with.)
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
	# (The user's words: "report the error if there is some hardware error". 10.15 read once: 'Copy process crashed', 212 with -rme. Another error leaves the file to be copied anew, which says it if it stays.)
	for n in range(12):
		write(tmp_path / 'src/a' / ('f%02d' % n), 'abc')
	words = [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep]
	_quiet(hpcp.hpcp, *words, single_thread=True)
	write(tmp_path / 'out/spare')
	left, _FileIO = [code], io.FileIO
	def failing(name):
		def call(self, *args):
			if left:
				raise OSError(left[0], os.strerror(left.pop()))
			return getattr(_FileIO, name)(self, *args)
		return call
	Failing = type('Failing', (_FileIO,), {name: failing(name) for name in ('read', 'readinto')})
	monkeypatch.setattr(io, 'FileIO', Failing)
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

@pytest.mark.skipif(os.name != "posix" or not hasattr(os, "setxattr") or os.geteuid() == 0, reason="root reads any file")
def test_an_xattr_is_given_to_a_copy_that_may_not_be_read(tmp_path):
	# (-hs 0 reads neither file: the copy is asked for the name first, and may not be.)
	write(tmp_path / "src/f", "x")
	assert run(["src/", "-d", "out/"], tmp_path)[0] == 0
	_xattr(str(tmp_path / "src/f"))
	os.chmod(str(tmp_path / "out/f"), 0o200)
	rc, output = run(["src/", "-d", "out/", "-hs", "0", "-s"], tmp_path)
	assert rc == 0, output[-2000:]
	assert os.getxattr(str(tmp_path / "out/f"), "user.note") == b"1"


# ---- 10.17: folders

def _folders(top, number):
	for n in range(number):
		(top / 'src' / ('a%d' % (n // 100)) / ('d%d' % n)).mkdir(parents=True)
	(top / 'out').mkdir(exist_ok=True)
	return [(str(top / 'src') + os.sep, [str(top / 'out') + os.sep])]


@pytest.mark.parametrize('number, each, workers, expected', [(20000, 0.0001, 32, 20), (20000, 0.0001, 8, 8), (1000, 0.0001, 128, 32), (1000, 0.01, 128, 45), (20, 0.0001, 8, 2), (30, 0.002, 128, 4)])
def test_folders_get_as_many_workers_as_their_work_pays_for(tmp_path, monkeypatch, reset_hpcp_globals, number, each, workers, expected):
	# (Always a quarter of -j up to 10.16, where 20,000 folders with -j 8 waited for two. It is the least now: the first folders can be there already, and the new ones behind them slow.
	# But never more workers than jobs, of 8 folders or more each: 30 folders with -j 128 had 32 started for them.)
	class Asked(Exception):
		pass
	def pool(max_workers):
		raise Asked(max_workers)
	def alone(folders, last):
		next(folders)
		return 1, each, {}, [], []
	monkeypatch.setattr(hpcp, '_copy_pool', pool)
	monkeypatch.setattr(hpcp, 'sync_directory_metadata_bulk_batch', alone)
	with pytest.raises(Asked) as asked:
		_quiet(hpcp._sync_folders, [('src', 'src/d%d' % n, ['out']) for n in range(number + 1)], False, workers, 64, False, {}, [])
	assert asked.value.args == (expected,)


def test_each_source_s_own_folder_is_made_before_anything_below_one(tmp_path, monkeypatch, reset_hpcp_globals):
	# (A worker that makes one on the way to what is below it gives it the umask's mode until its own turn: a 0700 one was open to others, for good after a kill.)
	for name in ('a/x', 'b/x', 'out'):
		(tmp_path / name).mkdir(parents=True)
	made, real = [], hpcp._sync_directory
	monkeypatch.setattr(hpcp, '_sync_directory', lambda src, *args: made.append(src) or real(src, *args))
	_quiet(hpcp.sync_directories_parallel_batch, [(str(tmp_path / name), [str(tmp_path / 'out' / name)]) for name in 'ab'], 1)
	assert made == [str(tmp_path / name) for name in ('a', 'b', 'a/x', 'b/x')] and not hpcp.ERRORS


def _jobs_of(monkeypatch):
	jobs, real = [], hpcp._submit_task
	monkeypatch.setattr(hpcp, '_submit_task', lambda executor, job, folders, last: jobs.append([folder for _, folder, _ in folders]) or real(executor, job, folders, last))
	return jobs


def test_the_last_folder_jobs_are_small(tmp_path, monkeypatch, reset_hpcp_globals):
	jobs = _jobs_of(monkeypatch)
	monkeypatch.setattr(hpcp, '_FOLDERS_ALONE', 0)
	_quiet(hpcp.sync_directories_parallel_batch, _folders(tmp_path, 2100), 8, folder_per_job=1000)
	sizes = [len(job) for job in jobs]
	assert sum(sizes) == 2122 and max(sizes) <= 2122 // 4 and max(sizes[-2:]) <= 64 and not hpcp.ERRORS, sizes  # (the 21 above and the source's own too; two workers)
	assert sum(len(folders) for _, folders, _ in os.walk(str(tmp_path / 'out'))) == 2121


def test_a_job_is_not_cut_within_a_chain_of_folders(tmp_path, monkeypatch, reset_hpcp_globals):
	# (The next worker would make the chain's first part too, on its way: where a mkdir takes a round trip, 60 chains of 33 took twice as long.)
	for n in range(20):
		(tmp_path / ('src/c%02d' % n) / 'd/d/d/d/d').mkdir(parents=True)
	(tmp_path / 'out').mkdir()
	jobs = _jobs_of(monkeypatch)
	monkeypatch.setattr(hpcp, '_FOLDERS_ALONE', 0)
	_quiet(hpcp.sync_directories_parallel_batch, [(str(tmp_path / 'src') + os.sep, [str(tmp_path / 'out') + os.sep])], 8)
	assert len(jobs) > 4 and all(job[-1].endswith('/d/d/d/d/d') for job in jobs) and not hpcp.ERRORS, jobs


@pytest.mark.parametrize('method, spent, done, left, pays', [('fork', 0.005, 1, 10**6, False), ('fork', 0.011, 100, 150, False), ('fork', 0.011, 100, 250, True), ('forkserver', 0.011, 100, 250, False),
	('spawn', 0.011, 100, 4000, True), ('fork', 0.021, 2, 4, True)])
def test_a_pool_is_started_where_the_rest_takes_longer_than_its_start(monkeypatch, method, spent, done, left, pays):
	# (Python 3.14's workers come from a fork server and import hpcp first: 0.35 s, in which the first process makes some 10,000 folders in memory.)
	monkeypatch.setattr(hpcp.multiprocessing, 'get_start_method', lambda: method)
	monkeypatch.setattr(hpcp, 'time', _FrozenClock())
	assert hpcp._pool_pays(hpcp.time.monotonic() - spent, done, left) is pays


def test_a_small_tree_of_folders_starts_no_worker_and_a_slow_one_does(tmp_path, monkeypatch, reset_hpcp_globals):
	jobs = _jobs_of(monkeypatch)
	for n in range(30):
		(tmp_path / ('src/d%d' % n)).mkdir(parents=True)
	for name in ('out', 'slow'):
		(tmp_path / name).mkdir()
	monkeypatch.setattr(hpcp, '_FOLDERS_ALONE', 60)  # (however slow the machine is)
	_quiet(hpcp.sync_directories_parallel_batch, [(str(tmp_path / 'src') + os.sep, [str(tmp_path / 'out') + os.sep])], 8)
	assert not jobs and len(list((tmp_path / 'out').iterdir())) == 30 and not hpcp.ERRORS
	monkeypatch.undo()
	jobs = _jobs_of(monkeypatch)
	first, real = os.getpid(), os.mkdir
	def mkdir(*args, **how):
		if os.getpid() == first:  # (a forked worker is not slowed)
			time.sleep(0.02)
		return real(*args, **how)
	monkeypatch.setattr(os, 'mkdir', mkdir)
	_quiet(hpcp.sync_directories_parallel_batch, [(str(tmp_path / 'src') + os.sep, [str(tmp_path / 'slow') + os.sep])], 8)
	assert sum(map(len, jobs)) >= 25 and len(list((tmp_path / 'slow').iterdir())) == 30 and not hpcp.ERRORS, jobs


@by_descriptors
def test_a_source_folder_is_looked_at_once(tmp_path, monkeypatch, reset_hpcp_globals):
	(source, dests), = _folders(tmp_path, 50)
	folders = [(source, source + 'a0/d%d' % n, dests) for n in range(50)]
	real, looks = {name: getattr(os, name) for name in ('stat', 'lstat')}, []
	for name in real:
		monkeypatch.setattr(os, name, lambda path, *args, _real=real[name], **how: looks.append(path) or _real(path, *args, **how))
	_, out = _quiet(hpcp.sync_directory_metadata_bulk_batch, folders)
	assert len([path for path in looks if str(path).startswith(source)]) == 50 and not hpcp.ERRORS, looks


def test_a_copy_of_no_files_does_not_wait_for_them(tmp_path, monkeypatch, reset_hpcp_globals):
	# (The loop that hands them out slept once, 0.1 s, before it saw that there are none: a tree of links or folders alone.)
	hpcp._held_route()  # (asked once a process, by a cp that multiCMD waits for with a sleep)
	monkeypatch.setattr(time, 'sleep', lambda seconds: pytest.fail('slept'))
	(tmp_path / 'src').mkdir()
	(tmp_path / 'out').mkdir()
	done, _ = _quiet(hpcp.copy_file_list_parallel_batch, [(str(tmp_path / 'src'), [str(tmp_path / 'out')], set())], 4)
	assert done == (0, 0, {})


@pytest.mark.skipif(os.name == 'nt' or os.geteuid() == 0, reason='a user may not write in a read-only folder; root may')
@pytest.mark.parametrize('there', [None, 'link'])
def test_what_a_read_only_folder_refuses_is_made_in_the_second_round(tmp_path, monkeypatch, reset_hpcp_globals, there):
	# (A worker could come to d/new before another had opened a copy of a read-only d to its owner again: Permission denied, 193, in a rerun by a user, now and then; 213 for a link there.)
	(tmp_path / 'src/d/new/in').mkdir(parents=True)
	(tmp_path / 'out/d').mkdir(parents=True)
	if there:
		os.symlink('..', str(tmp_path / 'out/d/new'))
	source, out = str(tmp_path / 'src'), str(tmp_path / 'out')
	monkeypatch.setattr(hpcp, 'NAMED_DESTS', {out})
	try:
		for folder in ('src/d', 'out/d'):
			os.chmod(str(tmp_path / folder), 0o555)
		left, records = [(source, source + name, [out]) for name in ('/d/new', '/d/new/in', '/d')], []
		refused, _ = _quiet(hpcp._sync_folders, left, False, 1, 64, False, {}, records)
		assert [job[1] for job in refused] == [source + '/d/new', source + '/d/new/in'] and not hpcp.ERRORS and len(records) == 1
		assert _quiet(hpcp._sync_folders, refused, True, 1, 64, False, {}, records)[0] == []
		assert (tmp_path / 'out/d/new/in').is_dir() and not (tmp_path / 'out/d/new').is_symlink() and not hpcp.ERRORS and len(records) == 3
	finally:
		for folder in ('src/d', 'out/d'):
			os.chmod(str(tmp_path / folder), 0o755)


@pytest.mark.skipif(os.name == 'nt' or os.geteuid() == 0, reason='a user may not write in a read-only folder; root may')
def test_the_folder_step_has_a_second_round(tmp_path, monkeypatch, reset_hpcp_globals):
	# (The order two workers can come to them in, made certain: what is below first.)
	(tmp_path / 'src/d/new').mkdir(parents=True)
	(tmp_path / 'out/d').mkdir(parents=True)
	source, out = str(tmp_path / 'src') + os.sep, str(tmp_path / 'out')
	real = hpcp._folder_syncs
	monkeypatch.setattr(hpcp, '_folder_syncs', lambda *args: real(*args)[::-1])
	monkeypatch.setattr(hpcp, 'NAMED_DESTS', {out})
	try:
		for folder in ('src/d', 'out/d'):
			os.chmod(str(tmp_path / folder), 0o555)
		_quiet(hpcp.sync_directories_parallel_batch, [(source, [out])], 1)
		assert (tmp_path / 'out/d/new').is_dir() and not hpcp.ERRORS
	finally:
		for folder in ('src/d', 'out/d'):
			os.chmod(str(tmp_path / folder), 0o755)


@pytest.mark.skipif(os.name == 'nt' or os.geteuid() == 0, reason='a user may not write in a read-only folder; root may')
@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['one', 'pool'])
@pytest.mark.parametrize('sources, new, read_only, made', [(['a/', 'b/'], 'a/d/new', 'b/d', 'd/new'), (['new', 'b/'], 'new/x', 'b', 'new/x')], ids=['below', 'beside'])
def test_what_a_source_brings_into_a_read_only_folder_of_another_is_made(tmp_path, how, sources, new, read_only, made):
	# (The folder was opened to its owner by its own sync, which came after what goes into it: Permission denied, 193, in every rerun by a user; with -s in 10.17's first build, and for a folder given by its name in every way.)
	(tmp_path / read_only).mkdir(parents=True)
	(tmp_path / 'out').mkdir()
	os.chmod(str(tmp_path / read_only), 0o555)
	try:
		assert run(['b/', '-d', 'out/'] + how, tmp_path)[0] == 0
		(tmp_path / new).mkdir(parents=True)
		rc, output = run(sources + ['-d', 'out/'] + how, tmp_path)
		assert rc == 0 and (tmp_path / 'out' / made).is_dir(), output[-2000:]
	finally:
		for folder in (read_only, 'out', 'out/d'):
			if (tmp_path / folder).is_dir():
				os.chmod(str(tmp_path / folder), 0o755)


@pytest.mark.skipif(os.name == 'nt' or os.geteuid() == 0, reason='root goes through a folder without search permission')
@pytest.mark.parametrize('workers', [1, 4])
def test_a_folder_that_shuts_its_owner_out_gets_its_mode_after_what_is_in_it(tmp_path, monkeypatch, reset_hpcp_globals, workers):
	# (The last pass goes in path order, none waiting for another, but for these. And two source folders can have one place, one -d in another: the later
	# one's mode, set once, and not "Permission denied" for the second since the first shut it.)
	monkeypatch.setattr(hpcp, '_FOLDERS_ALONE', 0)
	modes = {'a': 0o070, 'a/b': 0o755, 'a/b/c': 0o000, 'a/b/c/d': 0o300, 'e': 0o711}
	for name in modes:
		(tmp_path / name).mkdir()
	records = [('src/' + name, str(tmp_path / name), mode, 10**18, 10**18 + n, None) for n, (name, mode) in enumerate(modes.items())]
	try:
		_quiet(hpcp.finish_directories, [('two/e', str(tmp_path / 'e'), 0o300, 1, 1, None)] + records, workers)
		found = {}
		for name in modes:
			st = os.lstat(str(tmp_path / name))
			found[name] = stat.S_IMODE(st.st_mode), st.st_mtime_ns
			os.chmod(str(tmp_path / name), 0o755)
		assert found == {record[0][4:]: (record[2], record[4]) for record in records} and not hpcp.ERRORS
	finally:
		for name in modes:
			os.chmod(str(tmp_path / name), 0o755)


@pytest.mark.skipif(os.name == 'nt' or os.geteuid() == 0, reason='root may look into every folder')
def test_the_shut_folders_go_deepest_first_also_where_one_d_is_a_link_into_another(a_run, monkeypatch):
	# (By path the link zz came after a/b, and its mode, which is a's, went on first: nothing below a could be reached, and a/b kept the mode it had, 193.)
	(a_run / 'out/a/b').mkdir(parents=True)
	os.symlink('a', str(a_run / 'out/zz'))
	monkeypatch.setattr(hpcp, 'NAMED_DESTS', frozenset([str(a_run / 'out'), str(a_run / 'out/zz')]))
	try:
		_quiet(hpcp.finish_directories, [('s', str(a_run / 'out' / name), 0o600, 10 ** 18, 10 ** 18, None) for name in ('a', 'a/b', 'zz')], 1)
		# (zz is a itself: the one of the two that comes second finds it shut, as in 10.16.)
		assert not any(str(a_run / 'out/a/b') in error for error in hpcp.ERRORS), hpcp.ERRORS
		os.chmod(str(a_run / 'out/a'), 0o700)
		assert stat.S_IMODE(os.stat(str(a_run / 'out/a/b')).st_mode) == 0o600
	finally:
		os.chmod(str(a_run / 'out/a'), 0o700)
		os.chmod(str(a_run / 'out/a/b'), 0o700)


@by_descriptors
@pytest.mark.skipif(os.name == 'nt' or os.geteuid() == 0, reason="a root move's folders are all opened again later")
@pytest.mark.parametrize('earlier, later, fsyncs', [(0o311, 0o755, 1), (0o755, 0o311, 1), (0o600, 0o755, 1), (0o755, 0o600, 2)],
	ids=['the earlier has no read', 'the later has no read', 'the earlier has no search', 'the later has no search'])
def test_a_move_goes_by_the_later_of_two_source_folders_with_one_place(tmp_path, monkeypatch, reset_hpcp_globals, earlier, later, fsyncs):
	# (One -d in another. The last pass finished the later record alone, but a move's fsyncs and its late modes went by every record: not fsynced where the
	# earlier one had no read right for its owner, and the earlier one's mode, set after the removal, where it had no search right.)
	out = tmp_path / 'out'
	(out / 'd').mkdir(parents=True)
	events = []
	_log_fsyncs(monkeypatch, events, tmp_path / 'src')
	monkeypatch.setattr(hpcp, 'SYNC_COPIES', True)
	records = [(name, str(out / 'd'), mode, 10**18, 10**18, None) for name, mode in (('one/d', earlier), ('two/d', later))]
	try:
		_quiet(hpcp.finish_directories, records, 1, True)
		_quiet(hpcp._sync_moved_directories, [], set(), [str(tmp_path / 'src') + os.sep], [str(out) + os.sep], False, records, 1)
		_quiet(hpcp._finish_late, records)
		assert events.count(('fsync', str(out / 'd'))) == fsyncs and stat.S_IMODE(os.lstat(str(out / 'd')).st_mode) == later and not hpcp.ERRORS, events
	finally:
		os.chmod(str(out / 'd'), 0o755)


def test_a_stop_is_acted_on_while_a_rate_limit_waits(tmp_path):
	# (With -F 4 the folder step of this tree takes some 27 s, nearly all of it the parent's wait for the rate before its last job, with no job running: a stop is only recorded there, and is looked at each time round.)
	_folders(tmp_path, 80)
	for n in range(30):
		(tmp_path / 'src/a0' / ('d%d' % n) / 'in').mkdir()
	done = subprocess.Popen([sys.executable, HPCP, 'src/', '-d', 'out/', '-F', '4', '-j', '8'], cwd=str(tmp_path), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
	try:
		began = time.monotonic()
		while not (tmp_path / 'out/a0/d0/in').is_dir() and time.monotonic() - began < 60:
			time.sleep(0.05)
		done.send_signal(signal.SIGINT)
		assert done.wait(timeout=10) == 130
	finally:
		done.kill()
		done.wait()


@by_descriptors
def test_a_folder_step_looks_at_no_place_that_the_door_looks_at(a_run, monkeypatch):
	# (Three looks at a folder's place before its door's: a link there that another worker replaced between two of them was "No such file or directory", 193, and two of the
	# five calls that a file server answered for each folder were these.)
	(a_run / 'src/d').mkdir(parents=True, exist_ok=True)
	(a_run / 'src/f').mkdir()
	(a_run / 'out/f').write_text('in the way')
	os.symlink('x', str(a_run / 'out/d'))
	looks, real = [], os.lstat
	monkeypatch.setattr(os, 'lstat', lambda path, *args, **how: looks.append(path) or real(path, *args, **how))
	_quiet(hpcp._sync_directory, str(a_run / 'src/d'), [str(a_run / 'out/d')])
	assert (a_run / 'out/d').is_dir() and not (a_run / 'out/d').is_symlink() and str(a_run / 'out/d') not in looks and not hpcp.ERRORS, looks
	_quiet(hpcp._sync_directory, str(a_run / 'src/f'), [str(a_run / 'out/f')])
	assert (a_run / 'out/f').read_text() == 'in the way' and [error.partition(':')[0] for error in hpcp.ERRORS] == ['Destination clash']


@by_descriptors
def test_a_link_that_another_worker_has_made_a_folder_by_now_is_looked_at_again(a_run, monkeypatch):
	# (Under -nds the workers make the folders on the way as they meet them: one that had seen the link asked what it says, "Invalid argument", and its file failed.)
	os.symlink('x', str(a_run / 'out/d'))
	real = os.readlink
	def readlink(path, *args, **how):
		if path == 'd' and os.path.islink(str(a_run / 'out/d')):
			os.unlink(str(a_run / 'out/d'))
			os.mkdir(str(a_run / 'out/d'))
		return real(path, *args, **how)
	monkeypatch.setattr(os, 'readlink', readlink)
	assert hpcp._dest_directory(str(a_run / 'out/d')).__class__ is int and not hpcp.ERRORS


@pytest.mark.skipif(os.name == 'nt' or os.geteuid() == 0, reason='root may open every folder')
@pytest.mark.parametrize('workers', [1, 4])
def test_a_folder_that_its_owner_may_not_read_gets_its_mode_after_it_was_opened_by_its_other_spelling(a_run, monkeypatch, workers):
	# (A -d that is a link into another's tree gives one folder two records. By path the link A came first, its mode without owner read went on, and the
	# other record could not open the folder: 193 where 10.16, deepest first, ended 0.)
	monkeypatch.setattr(hpcp, '_FOLDERS_ALONE', 0)
	(a_run / 'out/a/b').mkdir(parents=True)
	os.symlink('a/b', str(a_run / 'out/A'))
	monkeypatch.setattr(hpcp, 'NAMED_DESTS', frozenset([str(a_run / 'out'), str(a_run / 'out/A')]))
	try:
		_quiet(hpcp.finish_directories, [('s', str(a_run / 'out' / name), mode, 10 ** 18, 10 ** 18, None) for name, mode in (('A', 0o300), ('a', 0o755), ('a/b', 0o755))], workers)
		assert not hpcp.ERRORS, hpcp.ERRORS
		assert stat.S_IMODE(os.stat(str(a_run / 'out/a/b')).st_mode) == 0o300
	finally:
		os.chmod(str(a_run / 'out/a/b'), 0o755)
