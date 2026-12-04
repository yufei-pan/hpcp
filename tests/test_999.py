'''hpcp 9.99: the three entries 9.98 deferred (docs/limitations.md): a non-blocking stdout that is full for a moment, a pooled
read of entries' states that meets a crash, and a macOS -co rerun of a file whose names of the content alone changed. Each
test fails on 9.98 unless it says it guards what 9.98 already gets right.'''
import concurrent.futures
import errno
import io
import os
import select
import stat
import subprocess
import sys
import threading
import time

import pytest

import hpcp
from test_998_co import FINDER, FORK, QUARANTINE, TAGS, _copy, _names, _setx, fresh, mac, read, root, write  # noqa: F401 (fixtures)

posix_only = pytest.mark.skipif(os.name != 'posix', reason='POSIX: a non-blocking pipe')
forks = pytest.mark.skipif(sys.platform == 'darwin' or os.name != 'posix',
	reason='forks the pool; macOS starts workers with spawn (fork there can crash a child)')
HPCP = os.path.abspath(hpcp.__file__)


def _write(path, text='x'):
	path = str(path)
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, 'w') as handle:
		handle.write(text)


# ---- A non-blocking stdout that is full for a moment ----

def _read_once_full(r, w, running=lambda: True, made=None):
	'''Start a thread that reads the pipe (r) to its end, but only once the pipe has been full (its write end, w, not writable)
	for a moment, so that the writer meets EAGAIN: 0.3 s; with made (a count of what the writer has done since, the files a
	copy made), until it has done 100 more things while the pipe was full (each file is a line of the log, more than a
	buffer's 8 KiB of them) or has stopped for a second (blocked on the pipe), or ended. (thread, chunks read, [whether the
	pipe was full]).'''
	chunks, full = [], []
	def writable():
		return bool(select.select([], [w], [], 0)[1])
	def read():
		deadline = time.monotonic() + 120
		# Full only once it stays full. A macOS pipe's buffer grows as it is written (16 KiB, then 64 KiB), and select calls it
		# full for a moment at the 16 KiB step, until the writer's next write grows it (45 to 97 us, median 51, in 100 of 100
		# runs on macOS 26, 2026-12-04): a look in that moment is not a full pipe. 20 ms is 200 times that moment; the writer
		# writes without a pause. Once the writer has ended, nothing grows the buffer, so one look is enough.
		while running() and time.monotonic() < deadline:
			if not writable():
				time.sleep(0.02)
				if not writable():
					full.append(True)
					break
			else:
				time.sleep(0.01)
		if not full and not writable():
			full.append(True)
		if made is None:
			time.sleep(0.3)  # the writer goes on meeting the full pipe
		else:
			start = last = made()
			still = time.monotonic()
			while running() and last < start + 100 and time.monotonic() - still < 1 and time.monotonic() < deadline:
				time.sleep(0.02)
				now = made()
				if now != last:
					last, still = now, time.monotonic()
		with io.FileIO(r, 'r') as source:
			for chunk in iter(lambda: source.read(1 << 16), b''):
				chunks.append(chunk)
	thread = threading.Thread(target=read)
	thread.start()
	return thread, chunks, full


@posix_only
@pytest.mark.parametrize('lines', [False, True], ids=['pipe', 'terminal-line-flush'])
def test_999_a_non_blocking_stdout_that_is_full_waits_for_room(lines):
	# A stdout whose open file is non-blocking (O_NONBLOCK, set by a program that shares it) and whose reader is late: the
	# write that finds the pipe full fails with EAGAIN, and 9.98 took that for a log that cannot be written and dropped the
	# output from there. Now the descriptor is made blocking and the write goes on where the buffer stopped taking it: every
	# line once, none torn. [terminal-line-flush]: a terminal's flush at each line end, whose EAGAIN comes after the buffer took
	# the whole line (a retry of the whole line would write it twice).
	r, w = os.pipe()
	os.set_blocking(w, False)
	out = hpcp._Stdout(io.BufferedWriter(io.FileIO(w, 'w', closefd=False)), 'line' if lines else None, encoding='utf-8',
		errors='backslashreplace')
	reader, chunks, full = _read_once_full(r, w)
	want = ''.join('line %d of the log ▂\n' % number for number in range(20000))
	try:
		for number in range(20000):
			out.write('line %d of the log ▂\n' % number)
		out.flush()
	finally:
		# The reader reads to the end of the pipe: w closed whatever close() raises (the failure this test catches), or a failing
		# run waits for it for good.
		try:
			out.close()
		finally:
			os.close(w)
			reader.join(120)
	assert full, 'the pipe never filled: the test did not reach EAGAIN'
	got = b''.join(chunks).decode('utf-8')
	assert got == want, (len(got), len(want), got[-200:])


@posix_only
def test_999_a_terminal_stdout_writes_at_each_line_end_and_each_frame():
	# A terminal's flush at each line end is made by _Stdout (9.98: by Python's wrapper, line_buffering): a partial line stays
	# in the buffer, and a line end ('\n') or a frame's ('\r') writes what is held at once, with no flush called. Without
	# the flush, lines reach a terminal 8 KiB at a time. (A blocking pipe: nothing here meets EAGAIN.)
	r, w = os.pipe()
	os.set_blocking(r, False)
	def read():
		try:
			return os.read(r, 1 << 16)
		except BlockingIOError:
			return b''  # nothing written yet
	out = hpcp._Stdout(io.BufferedWriter(io.FileIO(w, 'w', closefd=False)), 'line', encoding='utf-8', errors='backslashreplace')
	try:
		out.write('partial')
		assert read() == b'', 'a line not ended is written before its end'
		out.write(' line\n')
		assert read() == b'partial line\n', 'a line is not written at its end'
		out.write('a frame ▂\r')
		assert read() == 'a frame ▂\r'.encode('utf-8'), 'a frame is not written at its end'
		out.write('the next')
		assert read() == b''
	finally:
		out.close()
		os.close(w)
		os.close(r)


@posix_only
@pytest.mark.parametrize('unbuffered', [False, True], ids=['buffered', 'PYTHONUNBUFFERED'])
def test_999_a_copy_whose_non_blocking_stdout_fills_writes_its_whole_log(tmp_path, unbuffered):
	# The run of 9.98's final review: -v into a pipe set non-blocking, whose reader starts late. 9.98 copied every file but
	# dropped the log part way, with 'hpcp: cannot write to stdout (write could not complete without blocking)' on stderr.
	# [PYTHONUNBUFFERED] (python -u, as many container images set): stdout is a raw file, whose short count or None for a full
	# pipe Python's text layer ignores, and 9.98 lost lines without a word (2 to 15 % in the runs).
	root = os.path.realpath(str(tmp_path))  # as hpcp names it (macOS: /var is a link to /private/var)
	files = ['%s/src/d%d/f%04d' % (root, number % 20, number) for number in range(1000)]
	for path in files:
		_write(path)
	r, w = os.pipe()
	os.set_blocking(w, False)
	env = dict(os.environ, PYTHONUNBUFFERED='1') if unbuffered else {k: v for k, v in os.environ.items() if k != 'PYTHONUNBUFFERED'}
	proc = subprocess.Popen([sys.executable, HPCP, 'src/', '-d', 'dst/', '-s', '-v'], cwd=root, stdout=w,
		stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, env=env)
	made = lambda: sum(len(names) for _, _, names in os.walk(root + '/dst'))
	reader, chunks, full = _read_once_full(r, w, lambda: proc.poll() is None, made)
	try:
		err = proc.stderr.read().decode('utf-8', 'replace')
		proc.wait(300)
	finally:
		os.close(w)
		reader.join(120)
	assert full, 'the pipe never filled: the test did not reach EAGAIN'
	out = b''.join(chunks).decode('utf-8', 'replace')
	assert proc.returncode == 0, err[-3000:]
	assert 'cannot write to stdout' not in err, err[-3000:]
	assert out.endswith('Done.\n'), out[-500:]
	missing = [path for path in files if out.count('\nCopied %s to %s\n' % (path, path.replace(root + '/src/', root + '/dst/', 1))) != 1]
	assert not missing, (len(missing), missing[:3], out[-500:])


@posix_only
def test_999_an_unbuffered_stdout_still_writes_each_write_at_once(monkeypatch):
	# python -u (PYTHONUNBUFFERED): stdout's text layer writes to a raw file, which hpcp now puts a buffer in front of (the
	# raw file's short counts are lost by the text layer); that buffer is flushed after every write, so what is printed is
	# written at once, as -u promises. Guards what 9.98 gets right.
	r, w = os.pipe()
	try:
		raw = io.FileIO(w, 'w', closefd=False)
		monkeypatch.setattr(sys, 'stdout', io.TextIOWrapper(raw, encoding='utf-8', write_through=True))
		monkeypatch.setattr(hpcp, '_STRICT_STDOUT', None)
		hpcp._escape_unencodable_stdout()
		assert type(sys.stdout) is hpcp._Stdout
		sys.stdout.write('a frame without a line end')
		os.set_blocking(r, False)
		assert os.read(r, 1 << 16) == b'a frame without a line end'
	finally:
		monkeypatch.undo()
		os.close(r)
		os.close(w)


# ---- A pooled read of entries' states that meets a crash ----

@pytest.fixture
def forked_workers():
	'''Pool workers forked from this process, as before Python 3.14 (what a test patches reaches them).'''
	import multiprocessing
	method = multiprocessing.get_start_method()
	multiprocessing.set_start_method('fork', force=True)
	try:
		yield
	finally:
		multiprocessing.set_start_method(method, force=True)


@forks
def test_999_a_pooled_read_of_states_that_meets_a_crash_prints_the_lines_of_the_jobs_it_got_with_it(tmp_path, capsys, monkeypatch, forked_workers, reset_hpcp_globals):
	# A patch build, check or apply, or a file-list compare, reads entries' states in pool jobs: a job that crashed made the
	# loop raise at once, and the other jobs its wait had handed it were read by no one, so their lines were lost ('Entry
	# state error: cannot read ...' of another chunk; 9.98). The loop reads every job of the batch, then raises the crash. Here
	# every job is done before the wait returns, and the crashed one comes first.
	monkeypatch.setattr(hpcp, '_ABANDONED', False)
	monkeypatch.setattr(hpcp, '_LEFT', [])
	paths = [str(tmp_path / ('f%03d' % number)) for number in range(256)]
	for path in paths:
		_write(path)
	crash, unreadable = paths[0], paths[-1]  # in the first chunk and the last
	real = hpcp.get_entry_state
	def get_entry_state(path, *args, **kwargs):
		if path == crash:
			raise RuntimeError('a job that crashed')
		if path == unreadable:
			hpcp.eprint(f'Entry state error: cannot read {path}: [Errno 5] Input/output error')
			return '?'
		return real(path, *args, **kwargs)
	monkeypatch.setattr(hpcp, 'get_entry_state', get_entry_state)
	real_wait = hpcp._wait
	def wait(futures, pool, timeout=1):
		concurrent.futures.wait(futures, timeout=120)  # every job done: one batch
		return sorted(real_wait(futures, pool, timeout), key=lambda future: future.result()[2] is None)  # the crash first
	monkeypatch.setattr(hpcp, '_wait', wait)
	with pytest.raises(RuntimeError, match="the entries' states could not be read: RuntimeError: a job that crashed"):
		hpcp._states_for_paths(paths, max_workers=2)
	err = capsys.readouterr().err
	assert err.count(f'Entry state error: cannot read {unreadable}: [Errno 5] Input/output error\n') == 1, err[-2000:]


# ---- macOS: a -co rerun of a file whose names of the content alone changed ----



def _rerun(monkeypatch, src, dest, **options):
	'''A -co copy_file of src onto dest, a landing that holds src's data: (its errors, whether a cp ran, the bytes it copied).'''
	cps, results, real = [], [], hpcp.run_command_in_multicmd_with_path_check
	def counting(command, *args, **kwargs):
		if os.path.basename(command[0]) == 'cp':
			cps.append(command)
		return real(command, *args, **kwargs)
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', counting)
	errors = _copy(monkeypatch, src, dest, results=results, **options)
	return errors, bool(cps), results[0][0]


@mac
@pytest.mark.parametrize('case', ['fork-gained', 'quarantine-changed', 'finder-info-gone', 'read-only'])
def test_999_co_a_rerun_gives_an_identical_file_the_source_s_names_of_the_content(root, fresh, monkeypatch, case):
	# The skip check compares the data only: a source whose resource fork, quarantine mark or FinderInfo alone changed was
	# skipped, and the landing kept the names of the content it had (9.98). They are the source's now, as a copy of the data
	# gives them, in place (no cp, no bytes copied, the inode kept), and the file's own names (a Finder tag) stay. [read-only]
	# the runner's own 0444 landing (a read-only source's copy): macOS sets an xattr only with write permission, given for
	# the step and taken back.
	src = write(os.path.join(root, 'x'), 'NEW', 0o644)
	dest = write(os.path.join(root, 'out', 'x'), 'NEW', 0o640)
	_setx(dest, TAGS, b'OLD-TAG')
	source, landing = {}, {}
	if case in ('fork-gained', 'read-only'):
		source[FORK] = b'SOURCE-FORK'
	elif case == 'quarantine-changed':
		source[QUARANTINE], landing[QUARANTINE] = b'0083;6565a000;Safari;NEW', b'0083;11110000;Mail;OLD'
	else:
		landing[FINDER] = bytes.fromhex('4f4c44204f4c4420' + '00' * 24)
	for path, names in ((src, source), (dest, landing)):
		for name, value in names.items():
			_setx(path, name, value)
		if case == 'read-only':
			os.chmod(path, 0o444)
	inode = os.lstat(dest).st_ino
	try:
		errors, copied, size = _rerun(monkeypatch, src, dest)
		mode = stat.S_IMODE(os.lstat(dest).st_mode)  # after the rerun: the mode the step gave back
	finally:
		os.chmod(dest, 0o644)
	assert not errors, errors
	assert not copied and size == 0 and os.lstat(dest).st_ino == inode and read(dest) == 'NEW'
	assert _names(dest) == dict(source, **{TAGS: b'OLD-TAG'})
	assert mode == (0o444 if case == 'read-only' else 0o640)


@mac
@pytest.mark.parametrize('case', ['same-fork', 'no-xattrs-filesystem'])
def test_999_co_a_rerun_whose_names_of_the_content_agree_opens_nothing_more(root, fresh, monkeypatch, case):
	# The names are compared by path first: where they agree, as for nearly every file, the landing is not opened again
	# (an open and close is about 10 us on APFS; the two listings about 3). Guards the cost: 9.98 opened nothing either.
	# [no-xattrs-filesystem] every listing answers ENOTSUP (forced: the test Mac has no such filesystem): no names either side.
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(root, 'out', 'x'), 'NEW')
	for path in (src, dest):
		_setx(path, FORK, b'THE-SAME-FORK' if case == 'same-fork' else b'FORK-OF-' + path.encode())
	_setx(dest, TAGS, b'OLD-TAG')
	if case == 'no-xattrs-filesystem':
		def no_xattrs(target, follow_symlinks=True):
			raise OSError(errno.ENOTSUP, 'Operation not supported')
		monkeypatch.setattr(hpcp, '_mac_listxattr', no_xattrs)
	given = []
	monkeypatch.setattr(hpcp, '_mac_content_xattrs', lambda *args: given.append(args))
	errors, copied, _ = _rerun(monkeypatch, src, dest)
	assert not errors and not copied and not given, (errors, given)


@mac
@pytest.mark.parametrize('put', ['link', 'other-file', 'one-name'])
def test_999_co_a_rerun_looks_again_where_the_landing_changed_before_its_names_are_given(root, fresh, monkeypatch, put):
	# Between the skip check's look and the open that gives the names, a user who can write the directory puts a link to
	# another file, or another file, at the landing's name. The open goes by the door's directory without following a link,
	# and is checked against the look: the landing is looked at and judged again, and the file a link leads to keeps its
	# names. Without the check, the other file would have been given the source's names and taken for the source's copy.
	# [other-file] a file with another name: also copied beside for that, whatever the check against the look says; [one-name]
	# a file of its own, which only that check keeps from the source's names.
	src = write(os.path.join(root, 'x'), 'NEW')
	_setx(src, FORK, b'SOURCE-FORK')
	dest = write(os.path.join(root, 'out', 'x'), 'NEW')
	other = write(os.path.join(root, 'other'), 'OTHER')
	_setx(other, 'org.example.tag', b'theirs')
	real = hpcp._mac_listxattr
	swapped = []
	def swap_after_the_landing_s_listing(target, follow_symlinks=True):
		names = real(target, follow_symlinks)
		if target == dest and not swapped:
			swapped.append(put)
			if put == 'link':
				os.symlink(other, dest + '.new')
			elif put == 'other-file':
				os.link(other, dest + '.new')
			else:
				write(dest + '.new', 'OTHER')
				_setx(dest + '.new', 'org.example.tag', b'theirs')
			os.rename(dest + '.new', dest)
		return names
	monkeypatch.setattr(hpcp, '_mac_listxattr', swap_after_the_landing_s_listing)
	errors, copied, _ = _rerun(monkeypatch, src, dest)
	monkeypatch.undo()
	assert swapped and not errors, (swapped, errors)
	assert copied and not os.path.islink(dest) and read(dest) == 'NEW'
	# A link is replaced, nothing of what it leads to carried; the other file, a file with other names, gets a new file beside
	# that keeps its own names (9.98's rule for the file at the landing), and its other name keeps its content and names.
	assert _names(dest) == dict({FORK: b'SOURCE-FORK'}, **({} if put == 'link' else {'org.example.tag': b'theirs'}))
	assert read(other) == 'OTHER' and _names(other) == {'org.example.tag': b'theirs'}


@mac
def test_999_co_a_rerun_replaces_a_landing_with_other_names_instead_of_writing_through_it(root, fresh, monkeypatch):
	# -co's help: "A destination file with other hard links is replaced, not written through". A snapshot tree that holds the
	# landing's other name must keep that name's fork: the rerun that finds the data the same but the source's fork changed
	# gives the landing a new file beside (a data change does), the landing's own names carried, and writes nothing into the
	# inode both names share. Without that, its other name lost its old fork too.
	src = write(os.path.join(root, 'x'), 'NEW')
	_setx(src, FORK, b'FORK-2')
	dest = write(os.path.join(root, 'out', 'x'), 'NEW')
	_setx(dest, FORK, b'FORK-1')
	_setx(dest, TAGS, b'OLD-TAG')
	snap = os.path.join(root, 'snap', 'x')
	os.makedirs(os.path.dirname(snap))
	os.link(dest, snap)
	inode = os.lstat(snap).st_ino
	errors, copied, _ = _rerun(monkeypatch, src, dest)
	assert not errors, errors
	assert copied, 'a landing with other names is copied beside, not settled in place'
	assert read(dest) == 'NEW' and _names(dest) == {FORK: b'FORK-2', TAGS: b'OLD-TAG'}
	assert os.lstat(dest).st_ino != inode and os.lstat(dest).st_nlink == 1
	assert os.lstat(snap).st_ino == inode and read(snap) == 'NEW' and _names(snap) == {FORK: b'FORK-1', TAGS: b'OLD-TAG'}


@mac
def test_999_co_a_rerun_fails_a_file_whose_name_of_the_content_cannot_be_given(root, fresh, monkeypatch):
	# As a copy of the data fails where a name of the content cannot be given (an SMB share without named streams answers
	# EINVAL to a resource fork, 9.98), so does a rerun that finds the data the same: a failed copy that names the landing,
	# which is left as it is. 9.98 skipped it, without the fork.
	src = write(os.path.join(root, 'x'), 'NEW')
	_setx(src, FORK, b'SOURCE-FORK')
	dest = write(os.path.join(root, 'out', 'x'), 'NEW')
	real = hpcp._mac_setxattr
	def refuse_a_fork(target, name, value, follow_symlinks=True):
		if name == FORK:
			raise OSError(errno.EINVAL, 'Invalid argument')
		return real(target, name, value, follow_symlinks)
	monkeypatch.setattr(hpcp, '_mac_setxattr', refuse_a_fork)
	errors, copied, _ = _rerun(monkeypatch, src, dest)
	assert not copied and read(dest) == 'NEW' and _names(dest) == {}
	assert any(error.startswith('Copy failed') and dest in error and 'cannot be given to it (Invalid argument)' in error
		for error in errors), errors
