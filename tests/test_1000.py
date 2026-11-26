'''hpcp 10.00: the entry 9.99 deferred (docs/limitations.md): a non-blocking stderr that is full for a moment. Each test fails
on 9.99 unless it says it guards what 9.99 already gets right.'''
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


def _on_a_full_stderr(do):
	'''do() while descriptor 2 is a pipe whose write end is non-blocking and full, and whose reader is late (_read_once_full);
	what the pipe held after the dots that filled it. pytest's own descriptor 2 is put back before the reader is joined.'''
	r, w = os.pipe()
	os.set_blocking(w, False)
	for size in (4096, 1):  # no room left for a byte
		with contextlib.suppress(BlockingIOError):
			while True:
				os.write(w, b'.' * size)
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
		err.close()
		os.close(w)
		reader.join(120)
	assert full, 'the pipe never filled: the test did not reach EAGAIN'
	got = b''.join(chunks).decode('utf-8')
	assert got == want, (len(got), len(want), got[-200:])


@posix_only
def test_1000_a_stderr_that_cannot_be_written_still_puts_the_line_on_stdout(monkeypatch):
	# A stderr whose reader has left (EPIPE) is not one full for a moment: its write raises, as Python's stderr does, and
	# _error_line puts the line on stdout behind 'Error: Cannot print to stderr'. Guards what 9.99 gets right (stdout's rule,
	# the output dropped, is not stderr's).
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
