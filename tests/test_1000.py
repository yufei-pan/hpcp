'''hpcp 10.00: the entry 9.99 deferred (docs/limitations.md): a non-blocking stderr that is full for a moment, and the entry its
build found: a stderr that cannot be written (a reader gone, a full disk). Each test fails on 9.99 unless it says it guards what
9.99 already gets right.'''
import contextlib
import io
import os
import subprocess
import sys

import pytest

import hpcp
from test_999 import _read_once_full

posix_only = pytest.mark.skipif(os.name != 'posix', reason='POSIX: a non-blocking pipe')
not_root = pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='root reads a mode 0 file')
HPCP = os.path.abspath(hpcp.__file__)


def _full_pipe():
	'''(r, w) of a pipe whose write end is non-blocking and full: no room left for a byte.'''
	r, w = os.pipe()
	os.set_blocking(w, False)
	for size in (4096, 1):
		with contextlib.suppress(BlockingIOError):
			while True:
				os.write(w, b'.' * size)
	return r, w


def _on_a_full_stderr(do):
	'''do() while descriptor 2 is a pipe whose write end is non-blocking and full, and whose reader is late (_read_once_full);
	what the pipe held after the dots that filled it. pytest's own descriptor 2 is put back before the reader is joined.'''
	r, w = _full_pipe()
	reader, chunks, full = _read_once_full(r, w)
	saved = os.dup(2)
	try:
		os.dup2(w, 2)
		try:
			do()
		finally:
			os.dup2(saved, 2)
	finally:
		os.close(saved)
		os.close(w)
		reader.join(120)
	assert full, 'the pipe never filled: the test did not reach EAGAIN'
	return b''.join(chunks).lstrip(b'.')


# ---- The stream ----

@posix_only
@pytest.mark.parametrize('flush', [None, 'line'], ids=['buffered', 'line-flush'])
def test_1000_a_non_blocking_stderr_that_is_full_waits_for_room(flush):
	# A stderr whose open file is non-blocking (O_NONBLOCK, set by a program that shares it) and whose reader is late: 9.99
	# took the write's EAGAIN for a stderr that cannot be written (Python's own wrapper raised it). Now the descriptor is made
	# blocking and the write goes on where the buffer stopped taking it, as stdout's since 9.99: every line once, none torn.
	# [line-flush]: Python 3.9+'s stderr, flushed at each line end; [buffered]: a redirected stderr before 3.9.
	r, w = os.pipe()
	os.set_blocking(w, False)
	err = hpcp._Stderr(io.BufferedWriter(io.FileIO(w, 'w', closefd=False)), flush, encoding='utf-8', errors='backslashreplace')
	reader, chunks, full = _read_once_full(r, w)
	want = ''.join('Copy failed: cannot open f%05d ▂\n' % number for number in range(20000))
	try:
		for number in range(20000):
			err.write('Copy failed: cannot open f%05d ▂\n' % number)
		err.flush()
	finally:
		# The reader reads to the end of the pipe: w closed whatever close() raises (the failure this test catches), or a failing
		# run waits for it for good.
		try:
			err.close()
		finally:
			os.close(w)
			reader.join(120)
	assert full, 'the pipe never filled: the test did not reach EAGAIN'
	got = b''.join(chunks).decode('utf-8')
	assert got == want, (len(got), len(want), got[-200:])


NOTE = 'hpcp: cannot write to stderr (Broken pipe): its lines go to stdout from here on\n'


def _stdout_file(path):
	'''hpcp's stdout over a new file, as a redirected stdout is.'''
	return hpcp._Stdout(io.BufferedWriter(io.FileIO(str(path), 'w')), 'line', encoding='utf-8', errors='backslashreplace')


@posix_only
def test_1000_a_stderr_that_cannot_be_written_goes_on_at_stdout_s_file(tmp_path, monkeypatch):
	# A stderr whose reader has left (EPIPE): 9.99 and 10.00's first build raised, and _error_line put each line on stdout
	# behind 'Error: Cannot print to stderr', while the stream's buffer kept the line (the run's last flush then failed: exit
	# 120; a warning's print raised, ending the run before its copy). Now one note on stdout, descriptor 2 pointed at stdout's
	# file, and the line written again there; the next lines follow. The note starts a line of its own where a progress frame
	# is open on stdout, and _line_start (cached once per process, for two files) is asked again: it is one file now.
	r, w = os.pipe()
	os.close(r)
	err = hpcp._Stderr(io.BufferedWriter(io.FileIO(w, 'w', closefd=False)), 'line', encoding='utf-8', errors='backslashreplace')
	out = _stdout_file(tmp_path / 'stdout.log')
	monkeypatch.setattr(hpcp, '_BAR_DRAWN', True)
	monkeypatch.setattr(hpcp, '_LINE_START', [os.getpid(), '', False])
	monkeypatch.setattr(sys, 'stderr', err)
	monkeypatch.setattr(sys, 'stdout', out)
	try:
		out.write('1.00 F Copied |')
		hpcp._error_line('Copy failed: cannot open f1\n')
		hpcp._error_line('Copy failed: cannot open f2\n')
		line_start = hpcp._line_start()
		one_file = (os.fstat(w).st_dev, os.fstat(w).st_ino) == (os.fstat(out.fileno()).st_dev, os.fstat(out.fileno()).st_ino)
		out.flush()
		got = (tmp_path / 'stdout.log').read_text()
	finally:
		monkeypatch.undo()
		try:
			err.close()
		finally:
			os.close(w)
			out.close()
	assert got == '1.00 F Copied |\n' + NOTE + 'Copy failed: cannot open f1\nCopy failed: cannot open f2\n', got
	assert one_file, 'descriptor 2 is not pointed at stdout'
	assert line_start == '\n', line_start  # two files: ''; one file: a line end


@posix_only
def test_1000_a_stderr_that_cannot_be_written_beside_a_stdout_that_cannot_be_written_goes_where_stdout_goes(monkeypatch):
	# The note meets stdout's rule where stdout cannot be written either (its reader left too, and nothing written to it since
	# has failed yet): stdout's descriptor goes to os.devnull, stderr's follows it, and the run goes on (the line is dropped).
	r, w = os.pipe()
	os.close(r)
	r2, w2 = os.pipe()
	os.close(r2)
	err = hpcp._Stderr(io.BufferedWriter(io.FileIO(w, 'w', closefd=False)), 'line', encoding='utf-8', errors='backslashreplace')
	out = hpcp._Stdout(io.BufferedWriter(io.FileIO(w2, 'w', closefd=False)), 'line', encoding='utf-8', errors='backslashreplace')
	monkeypatch.setattr(hpcp, '_BAR_DRAWN', False)
	monkeypatch.setattr(sys, 'stderr', err)
	monkeypatch.setattr(sys, 'stdout', out)
	try:
		hpcp._error_line('Copy failed: cannot open f1\n')
		devnull = os.stat(os.devnull).st_rdev
		where = [os.fstat(fd).st_rdev for fd in (w, w2)]
	finally:
		monkeypatch.undo()
		for stream in (err, out):
			with contextlib.suppress(OSError):
				stream.close()
		os.close(w)
		os.close(w2)
	assert where == [devnull, devnull], where


@posix_only
def test_1000_a_stderr_that_cannot_be_written_with_no_stdout_descriptor_leaves_the_line_to_error_line(monkeypatch):
	# A stdout with no descriptor (a stand-in) leaves nothing to point descriptor 2 at, and is no reason to drop the line (os.devnull
	# would): the failure is raised, and _error_line puts the line on stdout behind 'Error: Cannot print to stderr', as 9.99 did.
	# Guards what 9.99 gets right.
	r, w = os.pipe()
	os.close(r)
	err = hpcp._Stderr(io.BufferedWriter(io.FileIO(w, 'w', closefd=False)), 'line', encoding='utf-8', errors='backslashreplace')
	out = io.StringIO()
	monkeypatch.setattr(hpcp, '_BAR_DRAWN', False)
	monkeypatch.setattr(sys, 'stderr', err)
	monkeypatch.setattr(sys, 'stdout', out)
	try:
		hpcp._error_line('Copy failed: cannot open f1\n')
	finally:
		monkeypatch.undo()
		with contextlib.suppress(OSError):
			err.close()
		os.close(w)
	assert out.getvalue().startswith('Error: Cannot print to stderr: ') and out.getvalue().endswith(
		'\nCopy failed: cannot open f1\n'), out.getvalue()


@posix_only
@pytest.mark.parametrize('how', ['write', 'flush'])
def test_1000_a_stderr_whose_reader_leaves_while_it_waits_for_room_goes_on_at_stdout_s_file(tmp_path, monkeypatch, how):
	# EAGAIN on a full non-blocking pipe, then the reader leaves while the descriptor, made blocking, waits for room (the test
	# has it leave as os.set_blocking is called, which makes it certain): what the wait had not written is written again at
	# stdout's file, whole, once. [write]: a line larger than the buffer, whose rest the wait is writing; [flush]: a line the
	# buffer took, whose flush the wait is.
	r, w = _full_pipe()
	err = hpcp._Stderr(io.BufferedWriter(io.FileIO(w, 'w', closefd=False)), 'line' if how == 'flush' else None, encoding='utf-8',
		errors='backslashreplace')
	out = _stdout_file(tmp_path / 'stdout.log')
	line = 'Copy failed: cannot open ' + ('f' * 20000 if how == 'write' else 'f1') + '\n'
	set_blocking, left = os.set_blocking, []
	def leaves(fd, blocking):
		set_blocking(fd, blocking)
		left.append(os.close(r))
	monkeypatch.setattr(os, 'set_blocking', leaves)
	monkeypatch.setattr(sys, 'stdout', out)
	try:
		err.write(line)
		if how == 'write':
			err.flush()
		out.flush()
		got = (tmp_path / 'stdout.log').read_text()
	finally:
		monkeypatch.undo()
		if not left:
			os.close(r)
		try:
			err.close()
		finally:
			os.close(w)
			out.close()
	assert left, 'the wait was not reached: the test did not meet EAGAIN'
	assert got == NOTE + line, (len(got), got[:200], got[-100:])


@posix_only
def test_1000_an_unbuffered_stderr_is_wrapped_and_still_writes_each_write_at_once(monkeypatch):
	# hpcp's own stderr (main(), a pool worker's start): Python's is replaced by _Stderr over the same buffer, here an
	# unbuffered one (python -u), whose raw file's short count or None for a full pipe Python's text layer ignores (9.99 lost
	# such lines without a word); put behind a buffer and flushed after every write, so what is written arrives at once.
	r, w = os.pipe()
	try:
		raw = io.FileIO(w, 'w', closefd=False)
		monkeypatch.setattr(sys, 'stdout', io.StringIO())
		monkeypatch.setattr(sys, 'stderr', io.TextIOWrapper(raw, encoding='utf-8', errors='backslashreplace', write_through=True))
		monkeypatch.setattr(hpcp, '_STRICT_STDERR', None)
		hpcp._escape_unencodable_stdout()
		assert type(sys.stderr) is hpcp._Stderr
		sys.stderr.write('a warning without a line end')
		os.set_blocking(r, False)
		assert os.read(r, 1 << 16) == b'a warning without a line end'
	finally:
		monkeypatch.undo()
		os.close(r)
		os.close(w)


# ---- hpcp's raw writes to descriptor 2 ----

@posix_only
def test_1000_a_stop_s_line_waits_for_a_full_non_blocking_stderr():
	# _say writes a stop's line (Stopping: cleaning up first ...; Waiting for N worker(s) ...) straight to descriptor 2, from
	# a signal handler too. 9.99 lost it where that descriptor was non-blocking and full (its EAGAIN was suppressed).
	got = _on_a_full_stderr(lambda: hpcp._say('Stopping: a stop line'))
	assert got == b'\nStopping: a stop line\n', got[-200:]


@posix_only
@pytest.mark.skipif(not os.path.exists('/dev/full'), reason='needs /dev/full (a disk that is full)')
def test_1000_the_note_that_stdout_cannot_be_written_waits_for_a_full_non_blocking_stderr():
	# A stdout that cannot be written (a full disk) is dropped from there, with one note on stderr, written straight to
	# descriptor 2: 9.99 lost the note where that descriptor was non-blocking and full.
	full = os.open('/dev/full', os.O_WRONLY)
	out = hpcp._Stdout(io.BufferedWriter(io.FileIO(full, 'w', closefd=False)), 'line', encoding='utf-8', errors='backslashreplace')
	try:
		got = _on_a_full_stderr(lambda: out.write('a line of the log\n'))
	finally:
		out.close()
		os.close(full)
	assert got.startswith(b'hpcp: cannot write to stdout (No space left on device)') and got.endswith(b'\n'), got[-200:]


# ---- A copy whose stderr fills ----

@posix_only
@not_root
@pytest.mark.parametrize('shape', ['stderr', 'stderr-PYTHONUNBUFFERED', 'stderr-pooled', '2>&1'])
def test_1000_a_copy_whose_non_blocking_stderr_fills_writes_every_error_line_there_once(tmp_path, shape):
	# The run of 9.99's final review: 2,000 sources that cannot be read (one 'Copy failed' line each), stderr a pipe set
	# non-blocking whose reader starts late. 9.99 put every line written while the pipe was full on stdout, behind
	# 'Error: Cannot print to stderr', and exited 120 (the interpreter's last flush of stderr failed); under PYTHONUNBUFFERED
	# it lost those lines without a word. [stderr-pooled]: the pool's jobs hand their lines to the parent, which prints them.
	# [2>&1]: stdout and stderr one such pipe, where 9.99 named a source twice.
	root = os.path.realpath(str(tmp_path))  # as hpcp names it (macOS: /var is a link to /private/var)
	os.makedirs(root + '/src')
	sources = ['%s/src/f%04d' % (root, number) for number in range(2000)]
	for path in sources:
		with open(path, 'w') as handle:
			handle.write('x')
		os.chmod(path, 0)
	r, w = os.pipe()
	os.set_blocking(w, False)
	env = {k: v for k, v in os.environ.items() if k != 'PYTHONUNBUFFERED'}
	if 'PYTHONUNBUFFERED' in shape:
		env['PYTHONUNBUFFERED'] = '1'
	log = root + '/stdout.log'
	try:
		with open(log, 'wb') as stdout:
			proc = subprocess.Popen([sys.executable, HPCP, 'src/', '-d', 'dst/'] + ([] if shape == 'stderr-pooled' else ['-s']),
				cwd=root, stdout=w if shape == '2>&1' else stdout, stderr=w, stdin=subprocess.DEVNULL, env=env)
		def lines_on_stdout():
			with open(log, 'rb') as handle:
				return handle.read().count(b'\n')
		# Read once the pipe is full and the run has blocked on it (nothing more on stdout for a second) or ended; with 2>&1
		# 0.3 s after it filled.
		reader, chunks, full = _read_once_full(r, w, lambda: proc.poll() is None, None if shape == '2>&1' else lines_on_stdout)
		try:
			proc.wait(300)
		finally:
			os.close(w)
			reader.join(120)
		err = b''.join(chunks).decode('utf-8', 'replace')
		with open(log, 'rb') as handle:
			out = handle.read().decode('utf-8', 'replace')
	finally:
		for path in sources:
			os.chmod(path, 0o600)
	# (Each check a bool: pytest's diff of a text this long takes minutes.)
	assert full, 'the pipe never filled: the test did not reach EAGAIN'
	moved = 'Cannot print to stderr' in err + out
	assert not moved, (err + out)[-3000:]
	assert proc.returncode == 190, (err + out)[-3000:]
	line = 'Copy failed: cannot open %s, leaving'
	named = [path for path in sources if err.count('\n' + line % path) + err.startswith(line % path) != 1]
	assert not named, (len(named), named[:3], err[-500:])
	on_stdout = [text for text in out.split('\n') if text.startswith('Copy failed')]
	assert not on_stdout, on_stdout[:3]


# ---- A copy whose stderr cannot be written ----

@posix_only
@pytest.mark.parametrize('unbuffered', [False, True], ids=['buffered', 'u'])
@pytest.mark.parametrize('run', [pytest.param('errors', marks=not_root), 'warning'])
@pytest.mark.parametrize('shape', ['reader-gone', 'disk-full', '2>&1-reader-gone'])
def test_1000_a_copy_whose_stderr_cannot_be_written_ends_with_its_own_status(tmp_path, shape, run, unbuffered):
	# 9.99 and 10.00's first build, stderr a pipe whose reader has left, or /dev/full (a full disk under 2> log): [errors] five
	# sources that cannot be read: each line on stdout behind 'Error: Cannot print to stderr' and exit 120 where the status is 190
	# (under -u 9.99 ended 190, and 10.00's first build 120); [warning] the CP_PATH warning, a plain print written before the
	# copy: the run ended there, nothing copied (exit 120; under -u 9.99 ended 1). Now one note on stdout, the lines there, the
	# copy made, and the run's own status: 190 for the errors, 0 with the warning. [2>&1-reader-gone] stdout is the broken pipe too:
	# its first write has dropped both (stdout's rule), so nothing is left to read and the status is the same; the earlier builds
	# had these shapes right apart from the buffered warning run (exit 1), so the others guard that the redirect leaves it so.
	if shape == 'disk-full' and not os.path.exists('/dev/full'):
		pytest.skip('needs /dev/full (a disk that is full)')
	root = os.path.realpath(str(tmp_path))  # as hpcp names it (macOS: /var is a link to /private/var)
	os.makedirs(root + '/src')
	sources = ['%s/src/f%d' % (root, number) for number in range(5)]
	for path in sources:
		with open(path, 'w') as handle:
			handle.write('x')
		os.chmod(path, 0 if run == 'errors' else 0o600)
	env = {k: v for k, v in os.environ.items() if k not in ('PYTHONUNBUFFERED', 'CP_PATH')}
	if run == 'warning':
		env['CP_PATH'] = root + '/no-such-cp'
	if shape == 'disk-full':
		w = os.open('/dev/full', os.O_WRONLY)
	else:
		r, w = os.pipe()
		os.close(r)
	try:
		proc = subprocess.run([sys.executable] + ['-u'] * unbuffered + [HPCP, 'src/', '-d', 'dst/', '-s'], cwd=root,
			stdout=w if shape.startswith('2>&1') else subprocess.PIPE, stderr=w, stdin=subprocess.DEVNULL, env=env, timeout=300)
	finally:
		os.close(w)
		for path in sources:
			os.chmod(path, 0o600)
	out = (proc.stdout or b'').decode('utf-8', 'replace')
	assert proc.returncode == (190 if run == 'errors' else 0), (proc.returncode, out[-2000:])
	assert 'Cannot print to stderr' not in out, out[-2000:]
	if run == 'warning':
		assert os.path.exists(root + '/dst/f4'), 'the run ended before its copy'
	if shape.startswith('2>&1'):
		return
	assert out.count('hpcp: cannot write to stderr (') == 1, out[-2000:]
	if run == 'errors':
		line = '\nCopy failed: cannot open %s, leaving'
		named = [path for path in sources if out.count(line % path) != 1]
		assert not named, (named, out[-2000:])
	else:
		assert out.count('Warning: CP_PATH=') == 1, out[-2000:]
