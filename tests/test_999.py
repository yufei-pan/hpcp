'''hpcp 9.99: the three entries 9.98 deferred (docs/limitations.md): a non-blocking stdout that is full for a moment, a pooled
read of entries' states that meets a crash, and a macOS -co rerun of a file whose names of the content alone changed. Each
test fails on 9.98 unless it says it guards what 9.98 already gets right.'''
import concurrent.futures
import io
import os
import select
import subprocess
import sys
import threading
import time

import pytest

import hpcp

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

def _read_once_full(r, w, running=lambda: True):
	'''Start a thread that reads the pipe (r) to its end, but only once the pipe has been full (its write end, w, not writable)
	for a moment, so that the writer meets EAGAIN. (thread, chunks read, [whether the pipe was full]).'''
	chunks, full = [], []
	def read():
		deadline = time.monotonic() + 120
		while select.select([], [w], [], 0)[1] and running() and time.monotonic() < deadline:
			time.sleep(0.01)
		if not select.select([], [w], [], 0)[1]:
			full.append(True)
		time.sleep(0.3)  # the writer goes on meeting the full pipe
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
	out = hpcp._Stdout(io.BufferedWriter(io.FileIO(w, 'w', closefd=False)), lines, encoding='utf-8', errors='backslashreplace')
	reader, chunks, full = _read_once_full(r, w)
	want = ''.join('line %d of the log ▂\n' % number for number in range(20000))
	try:
		for number in range(20000):
			out.write('line %d of the log ▂\n' % number)
		out.flush()
	finally:
		out.close()
		os.close(w)
		reader.join(120)
	assert full, 'the pipe never filled: the test did not reach EAGAIN'
	got = b''.join(chunks).decode('utf-8')
	assert got == want, (len(got), len(want), got[-200:])


@posix_only
def test_999_a_copy_whose_non_blocking_stdout_fills_writes_its_whole_log(tmp_path):
	# The run of 9.98's final review: -v into a pipe set non-blocking, whose reader starts late. 9.98 copied every file but
	# dropped the log part way, with 'hpcp: cannot write to stdout (write could not complete without blocking)' on stderr.
	root = os.path.realpath(str(tmp_path))  # as hpcp names it (macOS: /var is a link to /private/var)
	files = ['%s/src/d%d/f%04d' % (root, number % 20, number) for number in range(2000)]
	for path in files:
		_write(path)
	r, w = os.pipe()
	os.set_blocking(w, False)
	proc = subprocess.Popen([sys.executable, HPCP, 'src/', '-d', 'dst/', '-s', '-v'], cwd=root, stdout=w,
		stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
	reader, chunks, full = _read_once_full(r, w, lambda: proc.poll() is None)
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
