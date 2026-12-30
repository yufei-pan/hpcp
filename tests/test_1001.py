'''hpcp 10.01: the three entries 10.00 deferred (docs/limitations.md): a stopped run with stdout closed dropped the end of
stderr's buffer; a stop's line came before the lines in stderr's buffer; at the descriptor limit, a stream that cannot be
written raised. And what the build found of the first one's cause, a flush of a closed stdout (>&-) that skipped what came
after it: a stopped pool worker's lines and a pool job's space warning were not written, and the space warnings' repeat ended
the run 1 with a traceback. And the standard descriptors closed at the start (`>&- 2>&-`, `<&- 2>&-`, ...): the first files hpcp
opened took their numbers, a stop's line, written straight to descriptor 2, went into one, and a destination file under
descriptor 1 or 2 that was handed to cp was cp's own stdout or stderr there (an empty file, exit 0). Each test fails on 10.00
unless it says it guards what 10.00 already gets right.'''
import io
import json
import multiprocessing
import os
import select
import signal
import stat
import subprocess
import sys
import time

import pytest

import hpcp
from conftest import BY_CP
from test_1000 import HPCP, _five_sources, _stderr_that_cannot_be_written, _stdout_file

posix_only = pytest.mark.skipif(os.name != 'posix', reason='POSIX: pipes, descriptor limits, signals')


# The child's timeout: the slowest run here takes 0.4 s (Python 3.14 in Docker), so a child alive after 300 s has hung.
TIMEOUT = 300


def _run(script, args, **options):
	'''script run by this Python, hpcp's directory and args its arguments; stdin closed to it, TIMEOUT seconds at most, and
	PYTHONUNBUFFERED out of its environment: set, it would flush the lines the tests leave in stderr's buffer on purpose.'''
	env = {k: v for k, v in os.environ.items() if k != 'PYTHONUNBUFFERED'}
	return subprocess.run([sys.executable, '-c', script, os.path.dirname(HPCP)] + list(args), stdin=subprocess.DEVNULL,
		timeout=TIMEOUT, env=env, **options)


def _closed_stdout():
	os.close(1)


# ---- A stopped run with stdout closed ----

# A process with hpcp's streams that ends as a stopped run or one with no stop recorded does (_end_now), or as a pool worker
# a stop ends (_end_by), with lines in stderr's buffer: a whole line and a part of one (Python 3.6 to 3.8 keep both for a pipe;
# 3.9 and later the part).
END = r'''
import signal, sys
sys.path.insert(0, sys.argv[1])
import hpcp
hpcp._escape_unencodable_stdout()
sys.stderr.write('Warning: a whole line\n')
sys.stderr.write('a part of a line')
if sys.stdout is not None:
	sys.stdout.write('a part of stdout')
how = sys.argv[2]
if how == 'worker':
	hpcp._end_by(signal.SIGTERM)
hpcp._STOPPED = {'Ctrl-C': signal.SIGINT, 'SIGTERM': signal.SIGTERM}.get(how)
hpcp._end_now(0)
'''


@posix_only
@pytest.mark.parametrize('how', ['Ctrl-C', 'SIGTERM', 'no-stop', 'worker'])
def test_1001_a_stopped_run_with_stdout_closed_writes_what_stderr_s_buffer_holds(how):
	# Stdout closed (>&-: Python's sys.stdout is None), stderr a pipe. 10.00 flushed stdout and stderr under one suppress, so
	# stdout's flush (an AttributeError) skipped stderr's, and os._exit (or the signal's default action) dropped what its buffer
	# held: on 3.9 and later the part of a line, on 3.6 to 3.8 every line not yet flushed. [Ctrl-C] _end_now's exit with 130;
	# [SIGTERM] _end_now ending by the signal (_end_by); [no-stop] _end_now with no stop recorded, its own status (how a run
	# that left a pool behind ends); [worker] a pool worker a stop ends (_end_by, which had the same pair).
	proc = _run(END, [how], stdout=None, stderr=subprocess.PIPE, preexec_fn=_closed_stdout)
	assert proc.returncode == {'Ctrl-C': 130, 'no-stop': 0}.get(how, -15), (proc.returncode, proc.stderr)
	assert proc.stderr == b'Warning: a whole line\na part of a line', proc.stderr


@posix_only
@pytest.mark.parametrize('how', ['Ctrl-C', 'SIGTERM', 'no-stop', 'worker'])
def test_1001_a_stopped_run_writes_what_stdout_s_buffer_holds(how):
	# The same ends with stdout a pipe too, and a part of a line in its buffer: os._exit (or the signal's default action) would
	# drop it, so it is flushed first. A guard: 10.00 flushed stdout there too; it fails where _end_now ([Ctrl-C], [no-stop]) or
	# _end_by ([worker]) leaves out stdout's flush ([SIGTERM] goes through both, so either one writes it).
	proc = _run(END, [how], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
	assert proc.returncode == {'Ctrl-C': 130, 'no-stop': 0}.get(how, -15), (proc.returncode, proc.stderr)
	assert (proc.stdout, proc.stderr) == (b'a part of stdout', b'Warning: a whole line\na part of a line'), (proc.stdout, proc.stderr)


# ---- A stop's line after the lines in stderr's buffer ----

@posix_only
@pytest.mark.parametrize('stdout', ['a-file', 'closed'])
def test_1001_a_stop_s_line_comes_after_the_lines_in_stderr_s_buffer(tmp_path, monkeypatch, stdout):
	# _say writes a stop's line (Stopping: cleaning up first ...; Waiting for N worker(s) ...) straight to descriptor 2. 10.00
	# flushed stdout first, not stderr, so a print's lines still in stderr's buffer (3.6 to 3.8 keep them for a pipe or a file;
	# 3.9 and later only a part of a line) came after it. [closed]: stdout closed (>&-), whose failing flush must not skip
	# stderr's.
	r, w = os.pipe()
	saved = os.dup(2)
	try:
		os.dup2(w, 2)
		err = hpcp._Stderr(io.BufferedWriter(io.FileIO(2, 'w', closefd=False)), None, encoding='utf-8', errors='backslashreplace')
		out = None if stdout == 'closed' else _stdout_file(tmp_path / 'stdout.log')
		monkeypatch.setattr(sys, 'stderr', err)
		monkeypatch.setattr(sys, 'stdout', out)
		try:
			print('Warning: a whole line', file=err)
			err.write('a part of a line')
			hpcp._say('Stopping: a stop line')
			err.flush()
		finally:
			monkeypatch.undo()
			err.close()
			if out is not None:
				out.close()
	finally:
		os.dup2(saved, 2)
		os.close(saved)
		os.close(w)
	with io.FileIO(r, 'r') as pipe:
		got = pipe.read()
	assert got == b'Warning: a whole line\na part of a line\nStopping: a stop line\n', got


@posix_only
def test_1001_a_stop_s_line_comes_after_the_text_in_stdout_s_buffer_on_one_pipe(monkeypatch):
	# stdout and stderr one pipe (> log 2>&1): _say flushes stdout first, so text still in stdout's buffer is written before the
	# stop's line, not after it. A guard: 10.00 flushed stdout first too; it fails where _say leaves stdout's flush out.
	r, w = os.pipe()
	saved = os.dup(2)
	try:
		os.dup2(w, 2)
		err = hpcp._Stderr(io.BufferedWriter(io.FileIO(2, 'w', closefd=False)), None, encoding='utf-8', errors='backslashreplace')
		out = hpcp._Stdout(io.BufferedWriter(io.FileIO(2, 'w', closefd=False)), None, encoding='utf-8', errors='backslashreplace')
		monkeypatch.setattr(sys, 'stderr', err)
		monkeypatch.setattr(sys, 'stdout', out)
		try:
			out.write('a stdout part')
			hpcp._say('Stopping: a stop line')
			err.flush()
			out.flush()
		finally:
			monkeypatch.undo()
			err.close()
			out.close()
	finally:
		os.dup2(saved, 2)
		os.close(saved)
		os.close(w)
	with io.FileIO(r, 'r') as pipe:
		got = pipe.read()
	assert got == b'a stdout part\nStopping: a stop line\n', got


# The cleanup of a run, stopped by a real SIGINT: hpcp's handler (_stop) records it and says so (_say_stopping), with lines in
# stderr's buffer.
SIGINT_IN_THE_CLEANUP = r'''
import os, signal, sys
sys.path.insert(0, sys.argv[1])
import hpcp
hpcp._MAIN_PID = os.getpid()
signal.signal(signal.SIGINT, signal.default_int_handler)  # a parent that ignores SIGINT (a background job of a non-interactive shell) leaves it so here
signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGINT])  # a parent that blocks SIGINT leaves it blocked here, the kill pending
hpcp._install_stops()
hpcp._escape_unencodable_stdout()
print('Warning: a whole line', file=sys.stderr)
sys.stderr.write('a part of a line')
hpcp._CLEANING = True
os.kill(os.getpid(), signal.SIGINT)
sys.stderr.write('after the stop\n')
'''


@posix_only
def test_1001_a_stop_in_the_cleanup_says_so_after_the_lines_in_stderr_s_buffer():
	# The same through a real SIGINT and hpcp's own handler, stderr a pipe: 10.00 wrote 'Stopping: ...' ahead of the lines
	# (on 3.6 to 3.8 of both, on 3.9 and later of the part, which then went on after the stop's line).
	proc = _run(SIGINT_IN_THE_CLEANUP, [], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
	err = proc.stderr.decode('utf-8', 'replace')
	assert proc.returncode == 0, (proc.returncode, err)
	assert err.startswith('Warning: a whole line\na part of a line\nStopping: cleaning up first ') and err.endswith(
		'which may leave them\nafter the stop\n'), err


class _Reentrant(io.StringIO):
	'''A stderr whose flush is refused as a call into a write it interrupted (the BufferedWriter's 'reentrant call').'''
	def flush(self):
		raise RuntimeError('reentrant call inside <_io.BufferedWriter name=\'<stderr>\'>')


@posix_only
def test_1001_a_stop_s_line_is_written_where_stderr_s_flush_is_refused(monkeypatch):
	# Where the signal lands inside a write to stderr, the stream's flush from the handler is refused (RuntimeError): the line is
	# written all the same, as in 10.00. A guard: 10.00 did not flush stderr there at all.
	r, w = os.pipe()
	saved = os.dup(2)
	try:
		os.dup2(w, 2)
		monkeypatch.setattr(sys, 'stderr', _Reentrant())
		monkeypatch.setattr(sys, 'stdout', None)
		try:
			hpcp._say('Stopping: a stop line')
		finally:
			monkeypatch.undo()
	finally:
		os.dup2(saved, 2)
		os.close(saved)
		os.close(w)
	with io.FileIO(r, 'r') as pipe:
		assert pipe.read() == b'\nStopping: a stop line\n'


# ---- At the descriptor limit ----

# hpcp's main(), with every descriptor below a lowered limit taken from the start of get_args (after the streams are wrapped)
# to the end of the CP_PATH warning, then let go: the run's first lines (the command line on stdout, the warning on stderr) are
# written and flushed while no descriptor can be opened. What raised out of main(), if anything, goes to raised.txt.
AT_THE_LIMIT = r'''
import os, resource, sys
sys.path.insert(0, sys.argv[1])
import hpcp
taken = []
def at_the_limit():
	limit = resource.getrlimit(resource.RLIMIT_NOFILE)
	resource.setrlimit(resource.RLIMIT_NOFILE, (64, limit[1]))
	taken.append(limit)
	try:
		while True:
			taken.append(os.open(os.devnull, os.O_RDONLY))
	except OSError:
		pass
def let_go():
	limit, fds = taken[0], taken[1:]
	del taken[:]
	for fd in fds:
		os.close(fd)
	resource.setrlimit(resource.RLIMIT_NOFILE, limit)
get_args, warn = hpcp.get_args, hpcp._warn_bad_overrides
def get_args_at_the_limit():
	at_the_limit()
	return get_args()
def warn_at_the_limit():
	try:
		warn()
		for stream in (sys.stdout, sys.stderr):
			if stream is not None:
				stream.flush()
	finally:
		let_go()
hpcp.get_args, hpcp._warn_bad_overrides = get_args_at_the_limit, warn_at_the_limit
sys.argv = ['hpcp', 'src/', '-d', 'dst/', '-s']
raised = ''
try:
	hpcp.main()
except SystemExit:
	raise
except BaseException as e:
	raised = type(e).__name__
	raise
finally:
	if taken:  # a raise in the window
		let_go()
	with open('raised.txt', 'w') as handle:
		handle.write(raised)
'''


@posix_only
@pytest.mark.parametrize('unbuffered', [False, True], ids=['buffered', 'u'])
@pytest.mark.parametrize('stream', ['stderr', 'stdout'])
def test_1001_a_stream_that_cannot_be_written_at_the_descriptor_limit_raises_nothing(tmp_path, stream, unbuffered):
	# [stderr] the entry's shape: stderr a pipe whose reader has left, stdout closed (>&-), and the process at its descriptor
	# limit as the CP_PATH warning is written: 10.00 opened os.devnull there to point descriptor 2 at, the open failed, the
	# descriptor stayed the broken pipe, and the stream's retried write raised (BrokenPipeError out of main(): exit 1, nothing
	# copied). [stdout] stdout's own rule met there by the command line hpcp prints (a pipe whose reader has left, stderr a
	# file): the same. Now the os.devnull opened as the streams were wrapped is pointed at, and the run copies and ends 0.
	root, env = _five_sources(tmp_path, 'warning')
	w = _stderr_that_cannot_be_written('reader-gone')
	try:
		with open(root + '/stderr.log', 'wb') as log:
			if stream == 'stderr':
				where = dict(stdout=None, stderr=w, preexec_fn=_closed_stdout)
			else:
				where = dict(stdout=w, stderr=log)
			proc = subprocess.run([sys.executable] + ['-u'] * unbuffered + ['-c', AT_THE_LIMIT, os.path.dirname(HPCP), stream],
				cwd=root, stdin=subprocess.DEVNULL, env=env, timeout=TIMEOUT, **where)
	finally:
		os.close(w)
	with open(root + '/stderr.log', 'rb') as handle:
		err = handle.read()
	assert os.path.exists(root + '/raised.txt'), (proc.returncode, err[-2000:])
	with open(root + '/raised.txt') as handle:
		raised = handle.read()
	assert (proc.returncode, raised) == (0, ''), (proc.returncode, raised, err[-2000:])
	assert os.path.exists(root + '/dst/f4'), 'the run ended before its copy'
	if stream == 'stdout':
		assert err.count(b'Warning: CP_PATH=') == 1 and b'Traceback' not in err, err[-2000:]


# ---- A closed stdout's flush skipped what came after it ----

def test_1001_a_stopped_pool_worker_writes_its_stderr_lines_with_stdout_closed(monkeypatch):
	# A pool worker a stop ends during its task writes the lines it holds (_write_task_lines). 10.00 flushed stdout in the
	# suppress that wrote each stderr line, so with stdout closed (>&-) none of them was written.
	err = io.StringIO()
	monkeypatch.setattr(sys, 'stdout', None)
	monkeypatch.setattr(sys, 'stderr', err)
	monkeypatch.setattr(hpcp, '_LINE_START', [os.getpid(), '', False])
	monkeypatch.setattr(hpcp, '_TASK_LINES', [('err', 'Error copying a to b\n'), ('out', 'a line of stdout\n'),
		('err', 'Copy failed: c\n')])
	monkeypatch.setattr(hpcp, '_TASK_LINES_OVER', 0)
	hpcp._write_task_lines()
	assert err.getvalue() == 'Error copying a to b\nCopy failed: c\n', err.getvalue()


def test_1001_a_pool_job_s_space_warning_is_written_with_stdout_closed(tmp_path, monkeypatch):
	# A pool job writes its space warning at once, before cp (_space_warning). 10.00 flushed stdout in the suppress that wrote it,
	# so with stdout closed (>&-) the warning was not written.
	(tmp_path / 'src').write_bytes(b'x')
	err = io.StringIO()
	monkeypatch.setattr(sys, 'stdout', None)
	monkeypatch.setattr(sys, 'stderr', err)
	monkeypatch.setattr(hpcp, '_IN_TASK', True)
	monkeypatch.setattr(hpcp, '_LINE_START', [os.getpid(), '', False])
	monkeypatch.setattr(hpcp, '_mount_type', lambda dev: 'ext4')
	monkeypatch.setattr(hpcp, '_claim_space', lambda dev: True)
	monkeypatch.setattr(hpcp, 'ERRORS', [])
	hpcp._space_warning(str(tmp_path / 'dst'), str(tmp_path / 'src'), 1024, 1 << 20, 0)
	assert err.getvalue().startswith('Space warning: %s has ' % tmp_path) and err.getvalue().endswith('again.\n'), err.getvalue()


def test_1001_the_space_warnings_repeat_raises_nothing_with_stdout_closed(monkeypatch):
	# At a run's end its space warnings are repeated on stderr (_repeat_space_warnings), after a flush of stdout that 10.00 made
	# bare: with stdout closed (>&-) it raised AttributeError out of hpcp(), and the run ended 1 with a traceback, the repeat
	# lost.
	err = io.StringIO()
	monkeypatch.setattr(sys, 'stdout', None)
	monkeypatch.setattr(sys, 'stderr', err)
	monkeypatch.setattr(hpcp, 'ERRORS', ['Space warning: /t has 1.00 MiB free', 'Copy failed: x'])
	hpcp._repeat_space_warnings()
	assert err.getvalue() == '\nSpace warnings in this run (repeated from above):\nSpace warning: /t has 1.00 MiB free\n', err.getvalue()
	assert hpcp.ERRORS == ['Copy failed: x'], hpcp.ERRORS


# ---- The standard descriptors closed at the start ----

# hpcp's main() with its arguments read by a stand-in that does what a run's first files do (opens two, which take the lowest
# free descriptors) and writes a stop's line (_say, straight to descriptor 2); the report says which of descriptors 0 to 2 are
# open and inheritable, what each is (kind), which descriptors the files took, what they hold, and which of 0 to 2 a child that
# inherits its parent's descriptors finds open (bits 0 to 2 of its exit status) and as os.devnull (bits 3 to 5).
START = r"""
import json, os, subprocess, sys
sys.path.insert(0, sys.argv[1])
import hpcp
where = sys.argv[2]
def is_open(fd):
	try:
		os.fstat(fd)
		return True
	except OSError:
		return False
def kind(fd):
	for name, path in (('null', os.devnull), ('urandom', '/dev/urandom')):
		try:
			if os.path.samestat(os.fstat(fd), os.stat(path)):
				return name
		except OSError:
			pass
	return 'other'
def stand_in():
	standard = [fd for fd in (0, 1, 2) if is_open(fd)]
	inheritable = [fd for fd in standard if os.get_inheritable(fd)]
	files = [open('%s/f%d' % (where, number), 'w') for number in range(2)]
	hpcp._say('Stopping: a stop line')
	for handle in files:
		handle.flush()
	child = subprocess.run([sys.executable, '-c', 'import os, sys\n'
		'def is_open(fd):\n try:\n  os.fstat(fd)\n  return True\n except OSError:\n  return False\n'
		'def null(fd):\n try:\n  return os.path.samestat(os.fstat(fd), os.stat(os.devnull))\n except OSError:\n  return False\n'
		'sys.exit(sum(1 << fd for fd in (0, 1, 2) if is_open(fd)) + sum(8 << fd for fd in (0, 1, 2) if null(fd)))'],
		stdin=None, stdout=None, stderr=None)
	report = dict(standard=standard, inheritable=inheritable, kinds=[kind(fd) for fd in (0, 1, 2)], files=[handle.fileno() for handle in files],
		held=[open(handle.name).read() for handle in files], child=child.returncode,
		streams_none=[sys.stdin is None, sys.stdout is None, sys.stderr is None])
	with open(where + '/report.json', 'w') as handle:
		json.dump(report, handle)
	raise SystemExit(0)
hpcp.get_args = stand_in
sys.argv = ['hpcp']
hpcp.main()
"""

# The descriptors closed at the start, as the shell's `>&- 2>&-`, `<&- 2>&-`, `<&- >&- 2>&-` and `>&-`.
CLOSED = {'out+err': (1, 2), 'in+err': (0, 2), 'all': (0, 1, 2), 'out': (1,)}


def _close(numbers, stoppable=False):
	'''A preexec_fn that closes descriptors numbers in the child, and with stoppable gives it SIGINT's default action and lets it in:
	a parent that ignores or blocks SIGINT (a background job of a non-interactive shell) leaves it so, and hpcp keeps an ignored one.'''
	def close():
		if stoppable:
			signal.signal(signal.SIGINT, signal.SIG_DFL)
			signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGINT])
		for number in numbers:
			os.close(number)
	return close


def _where(closed, stoppable=False):
	'''The stdout and stderr arguments of a child that has descriptors closed (None where preexec_fn closes it), the rest piped.'''
	return dict(stdout=None if 1 in closed else subprocess.PIPE, stderr=None if 2 in closed else subprocess.PIPE,
		preexec_fn=_close(closed, stoppable))


@posix_only
@pytest.mark.parametrize('shape', sorted(CLOSED))
def test_1001_main_points_each_closed_standard_descriptor_at_devnull_that_a_child_inherits(tmp_path, shape):
	# Each of descriptors 0 to 2 that is closed at the start is os.devnull once main() has begun, so the first files hpcp opens
	# take numbers above 2 and a stop's line (descriptor 2) lands in os.devnull, in no file (10.00: the files took the free
	# numbers, and the line went into the one that took 2). Inheritable, so a child that execs with its parent's descriptors (a
	# forkserver or spawn pool worker, the resource tracker) finds each of the closed ones open as os.devnull (10.01's first
	# build held them non-inheritable: closed in the child, where multiprocessing's start-up took the numbers);
	# sys.stdout and sys.stderr, which Python made None for the closed ones, stay None (sys.stdin reads os.devnull). [out+err] and [in+err] are the shapes where
	# descriptor 2 was free for a file (the kept os.devnull, opened as the streams are wrapped, is not opened at all in the first,
	# and took descriptor 0 in the second); [all] has all three closed; [out] one closed descriptor.
	closed = CLOSED[shape]
	proc = _run(START, [str(tmp_path)], **_where(closed))
	assert proc.returncode == 0, (proc.returncode, proc.stderr)
	with open(str(tmp_path / 'report.json')) as handle:
		report = json.load(handle)
	assert report['standard'] == [0, 1, 2], report
	assert min(report['files']) > 2 and report['held'] == ['', ''], report
	assert report['streams_none'] == [False] + [fd in closed for fd in (1, 2)], report
	# Each closed number is os.devnull, or the interpreter's own /dev/urandom, which a Python without getrandom or getentropy
	# (macOS before 3.11) keeps open from its first `import random` (hpcp's own imports make it, before main() or hpcp() runs),
	# at the lowest free number: read-only, and not for a file to take either. Every os.devnull one is inheritable, and a child
	# that inherits finds it open and os.devnull.
	assert all(report['kinds'][fd] in ('null', 'urandom') for fd in closed), report
	held = [fd for fd in closed if report['kinds'][fd] == 'null']
	assert all(fd in report['inheritable'] for fd in held), report
	assert all(report['child'] >> fd & 1 and report['child'] >> (3 + fd) & 1 for fd in held), report


# ---- A copy with standard descriptors closed, as the command line and as a program that calls hpcp() ----

# The shells' `>&- 2>&-`, `<&- 2>&-`, `<&- >&-` and `<&- >&- 2>&-`.
COPY_CLOSED = {'out+err': (1, 2), 'in+err': (0, 2), 'in+out': (0, 1), 'all': (0, 1, 2)}

# A program that calls hpcp(): it does not go through main(). It reports which of descriptors 0 to 2 are open afterwards, and
# which of those are os.devnull.
LIBRARY = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
import hpcp
rc = hpcp.hpcp('src/', ['dst/'], single_thread=True)
def kind(fd):
	try:
		for name, path in (('null', os.devnull), ('urandom', '/dev/urandom')):
			if os.path.samestat(os.fstat(fd), os.stat(path)):
				return name
		return 'other'
	except OSError:
		return 'closed'
with open('report.json', 'w') as handle:
	json.dump([kind(fd) for fd in (0, 1, 2)], handle)
sys.exit(rc or 0)
'''


def _sources(root, text):
	'''Files in root/src, at its top and in three directories, each holding text.'''
	for directory in ('d0', 'd1', 'd2'):
		os.makedirs('%s/src/%s' % (root, directory), exist_ok=True)
		for number in range(4):
			with open('%s/src/%s/f%d' % (root, directory, number), 'w') as handle:
				handle.write('%s %s %d\n' % (text, directory, number) * 20)
	for number in range(4):
		with open('%s/src/t%d' % (root, number), 'w') as handle:
			handle.write('%s top %d\n' % (text, number) * 20)


def _trees_differ(root):
	'''The files of root/src that root/dst lacks or holds other bytes of.'''
	bad = []
	for top, directories, files in os.walk(root + '/src'):
		for name in files:
			path = os.path.join(top, name)
			other = root + '/dst' + path[len(root + '/src'):]
			try:
				with open(path, 'rb') as handle, open(other, 'rb') as copy:
					if handle.read() != copy.read():
						bad.append('content ' + other[len(root):])
			except OSError:
				bad.append('missing ' + other[len(root):])
	return sorted(bad)


@posix_only
@pytest.mark.parametrize('update', [False, True], ids=['first', 'update'])
@pytest.mark.parametrize('shape', sorted(COPY_CLOSED))
@pytest.mark.parametrize('how', ['command-line', 'library'])
def test_1001_a_serial_copy_with_standard_descriptors_closed_is_right(tmp_path, how, shape, update):
	# A serial copy with two or all of descriptors 0 to 2 closed (an update too: the destination files are the ones that are
	# there). 9.89 to 10.00 (9.88 with all three closed): the first file hpcp opened for the destination took descriptor 1 or 2 and was handed to cp as
	# /proc/self/fd/N, which in cp is its own stdout or stderr (a pipe multiCMD gives it), so the data went into that pipe: the
	# file stayed empty or unchanged, exit 0 (Python 3.6 to 3.12, the command line; 10.01's first build, a program calling
	# hpcp(); not seen on 3.14, where these rows guard). Now descriptors 0 to 2 are os.devnull before the first file opens, in
	# main() and in hpcp(): the trees are equal.
	root = os.path.realpath(str(tmp_path))
	_sources(root, 'data')
	env = {k: v for k, v in os.environ.items() if k not in ('PYTHONUNBUFFERED', 'CP_PATH')}
	command = [sys.executable, HPCP, 'src/', '-d', 'dst/', '-s'] if how == 'command-line' else [sys.executable, '-c', LIBRARY, os.path.dirname(HPCP)]
	if update:
		first = subprocess.run(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=TIMEOUT)
		assert first.returncode == 0 and not _trees_differ(root), (first.returncode, first.stderr)
		_sources(root, 'changed and longer')
	closed = COPY_CLOSED[shape]
	proc = subprocess.run(command, cwd=root, env=env, stdin=subprocess.DEVNULL, timeout=TIMEOUT, **_where(closed))
	assert proc.returncode == 0, (proc.returncode, proc.stderr)
	assert _trees_differ(root) == []
	if how == 'library':
		# What the program is left with: each of the standard descriptors it had closed is os.devnull, or the interpreter's own
		# /dev/urandom, which a Python without getrandom or getentropy (macOS before 3.11) keeps open from its first `import random` at the lowest free number.
		with open(root + '/report.json') as handle:
			kinds = json.load(handle)
		assert [fd for fd in closed if kinds[fd] not in ('null', 'urandom')] == [], kinds


# A pooled run in a program that sets the start method (fork, spawn or forkserver) and calls main(); cp is a
# stand-in that notes what its parent (the hpcp process that runs it: a worker or the first process) holds at 0 to 2 and then
# is cp (Linux: /proc).
POOLED = r'''
import multiprocessing, sys
sys.path.insert(0, sys.argv[1])
import hpcp
multiprocessing.set_start_method(sys.argv[2], force=True)
sys.argv = ['hpcp', 'src/', '-d', 'dst/', '-j', '3']
hpcp.main()
'''
NOTING_CP = '''#!/bin/sh
line="parent"
for n in 0 1 2; do line="$line $n=$(readlink /proc/$PPID/fd/$n 2>/dev/null || echo closed)"; done
echo "$line" >> %(log)s
exec cp "$@"
'''


@posix_only
@pytest.mark.parametrize('start', [pytest.param(m, marks=pytest.mark.skipif(m == 'fork' and sys.platform == 'darwin', reason='macOS starts workers with spawn (fork there can crash a child)')) for m in ('fork', 'spawn', 'forkserver') if m in multiprocessing.get_all_start_methods()])
def test_1001_a_pooled_run_with_the_standard_descriptors_closed_starts_workers_that_have_them_at_devnull(tmp_path, start):
	# A program that sets fork, spawn or forkserver and calls main() with all three descriptors closed. [fork] (Linux's default
	# up to Python 3.13): a worker has its parent's descriptors, so without the hold it has the destination directory at 0 and the
	# pool's pipes at 1 and 2 (the trees are still equal, so the noted line is what fails), and the cp it starts is given those.
	# [spawn], [forkserver]: the pool's workers are exec'd, and what they inherit is what the hold left them. 10.01's first build
	# held them non-inheritable, so a worker started with them closed, and multiprocessing's start-up and the first file took the
	# numbers: on Python 3.6 and 3.7 forkserver and on 3.6 to 3.7 spawn gave wrong copies (an empty file, exit 0), on later Pythons
	# the numbers were taken by multiprocessing's own pipes and the cp that each worker starts found a pipe or a file where it
	# expected os.devnull. Now the trees are equal and every cp's parent (a worker, or the first process) has os.devnull at 0, 1
	# and 2.
	root = os.path.realpath(str(tmp_path))
	_sources(root, 'data')
	log = root + '/noted'
	with open(root + '/cp-notes', 'w') as handle:
		handle.write(NOTING_CP % dict(log=log))
	os.chmod(root + '/cp-notes', 0o755)
	env = {k: v for k, v in os.environ.items() if k not in ('PYTHONUNBUFFERED', 'CP_PATH')}
	env['CP_PATH'] = root + '/cp-notes'
	proc = subprocess.run([sys.executable, '-c', POOLED, os.path.dirname(HPCP), start], cwd=root, env=env, stdin=subprocess.DEVNULL,
		timeout=TIMEOUT, **_where((0, 1, 2)))
	assert proc.returncode == 0, (proc.returncode, proc.stderr)
	assert _trees_differ(root) == []
	if os.path.isdir('/proc/self/fd'):
		with open(log) as handle:
			noted = handle.read().splitlines()
		assert noted and all(line == 'parent 0=/dev/null 1=/dev/null 2=/dev/null' for line in noted), noted


# A program started with stderr closed that opens a file of its own, which takes descriptor 2, and then calls hpcp(): sys.stderr is
# None, and descriptor 2 is its file. Then what hpcp writes to descriptor 2 itself: a stop's or a wait's line (_say), and the
# note of a stdout that cannot be written (_Stdout._reader_gone, which also points descriptor 2 where stdout's file is).
HOST_FILE = r'''
import errno, json, os, sys
sys.path.insert(0, sys.argv[1])
host = os.open('host', os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
import hpcp
hpcp._escape_unencodable_stdout()
rc = hpcp.hpcp('src/', ['dst/'], single_thread=True) if sys.argv[2] == 'copy' else 0
hpcp._say('Waiting for 1 worker(s) still finishing a file')
sys.stdout._reader_gone(OSError(errno.ENOSPC, os.strerror(errno.ENOSPC)))
with open('report.json', 'w') as handle:
	json.dump(dict(host=host, rc=rc, stderr_is_none=sys.stderr is None, two_is_host=os.path.samestat(os.fstat(2), os.stat('host'))), handle)
'''


@posix_only
@pytest.mark.parametrize('stdout', ['pipe', 'same-file'])
def test_1001_hpcp_writes_nothing_to_descriptor_2_of_a_program_that_has_no_stderr(tmp_path, stdout):
	# stderr closed at the start, so Python has no sys.stderr, and the program's own file took descriptor 2: _say (a stop's or a
	# wait's line) wrote its line into that file, and _Stdout._reader_gone wrote its note into it (10.00 and the 10.01 builds before
	# this: the same) and, where stdout is the same file, pointed descriptor 2 at os.devnull, so the program's file was replaced
	# under it. Now neither touches descriptor 2 where sys.stderr is None; the library's copy is right. [pipe]: the file is only
	# descriptor 2 (the line and the note); [same-file]: stdout is that file too (the redirect), and hpcp() is not called, as
	# its own output would be in the file.
	root = os.path.realpath(str(tmp_path))
	os.makedirs(root + '/src')
	with open(root + '/src/f', 'w') as handle:
		handle.write('x\n')
	env = {k: v for k, v in os.environ.items() if k not in ('PYTHONUNBUFFERED', 'CP_PATH')}
	options = dict(stdout=subprocess.PIPE) if stdout == 'pipe' else dict(stdout=open(root + '/host', 'wb'))
	try:
		proc = subprocess.run([sys.executable, '-c', HOST_FILE, os.path.dirname(HPCP), 'copy' if stdout == 'pipe' else 'none'], cwd=root, env=env,
			stdin=subprocess.DEVNULL, timeout=TIMEOUT, preexec_fn=_close((2,)), **options)
	finally:
		if stdout != 'pipe':
			options['stdout'].close()
	assert proc.returncode == 0, (proc.returncode, proc.stderr)
	with open(root + '/report.json') as handle:
		report = json.load(handle)
	assert report['host'] == 2 and report['stderr_is_none'] and report['rc'] in (0, None) and report['two_is_host'], report
	with open(root + '/host', 'rb') as handle:
		assert handle.read() == b''
	if stdout == 'pipe':
		with open(root + '/dst/f') as handle:
			assert handle.read() == 'x\n'


# A serial copy whose cp is a stand-in that waits: it marks its start, and stopped (SIGTERM, as hpcp stops cp) it marks that and
# waits for the test's go before it ends, so the test sends the second stop while hpcp is in the cleanup waiting for cp. Each
# wait ends by itself (10 s for the first stop, 30 s for go), so a stand-in the test did not get to finish does not stay.
SLOW_CP = '''#!/bin/sh
case "$*" in
*hpcp-held-probe-*) exec cp "$@";;
*/src/*|*/proc/self/fd/*)
	trap 'touch %(root)s/trapped; n=0; while [ ! -e %(root)s/go ] && [ $n -lt 600 ]; do sleep 0.05; n=$((n+1)); done; exit 143' TERM INT
	touch %(root)s/started
	n=0
	while [ $n -lt 200 ]; do sleep 0.05; n=$((n+1)); done
	;;
*) exec cp "$@";;
esac
'''


def _wait_for(path, proc):
	'''Until path exists, or fail where hpcp has ended (or TIMEOUT seconds have passed) without it.'''
	deadline = time.monotonic() + TIMEOUT
	while not os.path.exists(path):
		assert proc.poll() is None and time.monotonic() < deadline, 'hpcp ended before %s: %s' % (path, proc.poll())
		time.sleep(0.01)


def _held_files(pid):
	'''{descriptor: the bytes of the file} for each regular file process pid holds open, deleted ones too (/proc, Linux).'''
	held = {}
	for name in os.listdir('/proc/%d/fd' % pid):
		path = '/proc/%d/fd/%s' % (pid, name)
		try:
			if stat.S_ISREG(os.stat(path).st_mode):
				with open(path, 'rb') as handle:
					held[name] = handle.read(1 << 20)
		except OSError:
			pass  # a descriptor that has gone since the listing, or one the test may not read
	return held


@pytest.mark.skipif(not os.path.isdir('/proc/self/fd'), reason="/proc lists and reads the files hpcp holds open")
@pytest.mark.parametrize('shape', ['out+err', 'in+err', 'stderr-open'])
def test_1001_a_stop_s_line_lands_in_no_file_with_standard_descriptors_closed(tmp_path, shape):
	# A serial copy stopped twice, as a second Ctrl-C does, while cp ends (hpcp then says 'Stopping: cleaning up first ...' on
	# descriptor 2): with stderr closed and stdout (`>&- 2>&-`) or stdin (`<&- 2>&-`) closed too, 10.00 had no os.devnull at
	# descriptor 2, so the first files hpcp opened took the free numbers and the line was written into one (here, a file the
	# process holds open; in a pool, the pool's pipe). Now descriptor 2 is os.devnull and the line goes there. [stderr-open] is
	# the control: stderr a pipe, and the line is on it when the other two shapes are looked at, so the two stops land as the
	# test means and the wait is long enough for the line to have been written.
	root = os.path.realpath(str(tmp_path))
	os.makedirs(root + '/src')
	with open(root + '/src/f0', 'w') as handle:
		handle.write('x')
	with open(root + '/slow-cp', 'w') as handle:
		handle.write(SLOW_CP % dict(root=root))
	os.chmod(root + '/slow-cp', 0o755)
	env = {k: v for k, v in os.environ.items() if k not in ('PYTHONUNBUFFERED', 'CP_PATH')}
	env['CP_PATH'] = root + '/slow-cp'
	closed = {'out+err': (1, 2), 'in+err': (0, 2), 'stderr-open': ()}[shape]
	proc = subprocess.Popen([sys.executable, BY_CP, 'src/', '-d', 'dst/', '-s'], cwd=root, env=env, stdin=subprocess.DEVNULL,
		**_where(closed, stoppable=True))
	try:
		_wait_for(root + '/started', proc)
		# The stand-in runs, but hpcp may not yet have its command: a Ctrl-C that lands while Popen starts it (Python 3.11 and
		# later) ends hpcp at once with the command running on, never stopped (multiCMD's docs/limitations.md). At a load
		# average of about 190 on 32 threads that was 5 runs in 3,000 of the same steps without pytest; with 0.5 s, none in 600
		# runs of this test's three shapes at that load.
		time.sleep(0.5)
		proc.send_signal(signal.SIGINT)
		_wait_for(root + '/trapped', proc)
		proc.send_signal(signal.SIGINT)
		time.sleep(0.5)  # for the second stop's handler to run
		early = b''
		while shape == 'stderr-open' and select.select([proc.stderr], [], [], 0)[0]:
			chunk = os.read(proc.stderr.fileno(), 65536)
			if not chunk:
				break
			early += chunk
		held = _held_files(proc.pid)
		two = os.readlink('/proc/%d/fd/2' % proc.pid)
		with open(root + '/go', 'w'):
			pass
		out, err = proc.communicate(timeout=TIMEOUT)
	finally:
		with open(root + '/go', 'w'):
			pass  # the stand-in ends where the test did not get so far
		if proc.poll() is None:
			proc.kill()
			proc.wait()
	assert proc.returncode == 130, (proc.returncode, err)
	assert held and not [name for name, data in held.items() if b'Stopping' in data], held
	# Descriptor 2 itself: a directory (10.01's earlier build with `<&- 2>&-`) takes no line, but what takes the number in another
	# run (a pipe, a device) would.
	assert shape == 'stderr-open' or two == os.devnull, two
	if shape == 'stderr-open':
		assert early.count(b'Stopping: cleaning up first ') == 1 and err.count(b'Stopping: cleaning up first ') == 0, (early, err)
