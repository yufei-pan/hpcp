'''hpcp 10.01: the three entries 10.00 deferred (docs/limitations.md): a stopped run with stdout closed dropped the end of
stderr's buffer; a stop's line came before the lines in stderr's buffer; at the descriptor limit, a stream that cannot be
written raised. And what the build found of the first one's cause, a flush of a closed stdout (>&-) that skipped what came
after it: a stopped pool worker's lines and a pool job's space warning were not written, and the space warnings' repeat ended
the run 1 with a traceback. Each test fails on 10.00 unless it says it guards what 10.00 already gets right.'''
import io
import os
import subprocess
import sys

import pytest

import hpcp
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
signal.signal(signal.SIGINT, signal.default_int_handler)  # a parent that ignores SIGINT (nohup, a background job) leaves it so here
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
