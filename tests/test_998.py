'''hpcp 9.98: the deferred entries of 9.97's reviews (the pool's lines; the macOS -co entries are their own part). Each test
fails on 9.97 unless it says it guards what 9.97 already gets right. The in-process tests stand a task's state in (_IN_TASK, a
done future, a worker's _MAIN_PID) rather than wait on a pool; the pool tests fork their workers, as before Python 3.14.'''
import concurrent.futures
import errno
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

import hpcp
from test_landings import _ended, _wrapped

posix_only = pytest.mark.skipif(os.name != 'posix', reason='POSIX')
forks = pytest.mark.skipif(sys.platform == 'darwin' or os.name != 'posix',
	reason='forks the pool; macOS starts workers with spawn (fork there can crash a child)')
HPCP = os.path.abspath(hpcp.__file__)


def _write(path, text='x'):
	path = str(path)
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, 'w') as handle:
		handle.write(text)


def _done(result):
	'''A done future holding a task's result (_run_task's four-tuple), as a pool hands it to the parent.'''
	future = concurrent.futures.Future()
	future.set_result(result)
	return future


def _settings():
	return {name: getattr(hpcp, name) for name in hpcp._TASK_SETTINGS}


# ---- A stdout that fails while a task's lines print ----

class _FullDisk:
	'''A stdout on a full disk (> log): every write and flush fails.'''
	def write(self, text):
		raise OSError(errno.ENOSPC, 'No space left on device')
	def flush(self):
		raise OSError(errno.ENOSPC, 'No space left on device')


def test_998_a_stdout_that_fails_while_a_task_s_lines_print_is_no_crash(capsys, monkeypatch, reset_hpcp_globals):
	# With a frame open, the parent's print of a task's stdout line ended the frame's line first (_end_line, outside _line's own
	# try), which raised on a full disk, and _settled took that for the task's crash: 'Copy process crashed: OSError', and the
	# job's sizes and links were left out of the run's totals though its files were copied. Now the line is lost, as an error
	# line on a failing stderr is, and the result stands.
	monkeypatch.setattr(sys, 'stdout', _FullDisk())
	hpcp._BAR_DRAWN = True
	lines = [('out', 'Error copying a to b, why\n'), ('note', 'Note: B/sub is a link\n'), ('err', 'Copy failed: x\n')]
	result = hpcp._task_result(_done(((5, 1.5, {'l': ['d']}), ['Copy failed: x'], None, lines)), (0, 0, {}), 'Copy process crashed')
	assert result == (5, 1.5, {'l': ['d']})
	assert hpcp.ERRORS == ['Copy failed: x'], hpcp.ERRORS
	assert capsys.readouterr().err.endswith('Copy failed: x\n')


@pytest.mark.skipif(not os.path.exists('/dev/full'), reason='/dev/full (Linux)')
def test_998_a_stdout_on_a_full_disk_drops_its_output_and_the_copy_goes_on(tmp_path):
	# hpcp src -d dst > log on a full disk: the first pool's start flushed stdout and the run ended with exit 70 and a
	# traceback, nothing copied (9.97; a closed pipe was already dropped, 9.96). Now the output is dropped as for a closed pipe,
	# said once on stderr, and the copy finishes with its own exit status.
	for number in range(20):
		_write(tmp_path / 'src' / ('d%d' % (number % 4)) / ('f%d' % number), 'x%d' % number)
	with open('/dev/full', 'w') as full:
		done = subprocess.run([sys.executable, HPCP, 'src/', '-d', 'dst/', '-j', '2'], cwd=str(tmp_path), stdout=full,
			stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, timeout=300)
	err = done.stderr.decode('utf-8', 'replace')
	assert done.returncode == 0, err[-3000:]
	assert err.count('cannot write to stdout (No space left on device): its output is dropped from here on') == 1, err[-3000:]
	assert sorted(os.listdir(str(tmp_path / 'dst' / 'd1'))) == ['f1', 'f13', 'f17', 'f5', 'f9']


# ---- Rates where the clock has not moved (Windows's monotonic clock ticked every 15.6 ms before Python 3.13) ----

class _FrozenClock:
	'''hpcp's time module, with a monotonic clock that does not move.'''
	def __init__(self):
		self.now = time.monotonic()
	def monotonic(self):
		return self.now
	def __getattr__(self, name):
		return getattr(time, name)


@posix_only
def test_998_the_link_bar_draws_no_rate_where_the_clock_has_not_moved(tmp_path, capsys, monkeypatch, reset_hpcp_globals):
	# The first link made inside one tick divided by zero: 'Create symlink general error' for a link that was made.
	monkeypatch.setattr(hpcp, 'time', _FrozenClock())
	os.makedirs(str(tmp_path / 'src'))
	os.makedirs(str(tmp_path / 'dst'))
	links = {}
	for name in ('a', 'b'):
		os.symlink('target-' + name, str(tmp_path / 'src' / name))
		links[str(tmp_path / 'src' / name)] = [str(tmp_path / 'dst' / name)]
	hpcp.create_sym_links(links)
	assert not [error for error in hpcp.ERRORS if 'symlink' in error.lower()], hpcp.ERRORS
	assert os.readlink(str(tmp_path / 'dst' / 'a')) == 'target-a' and os.readlink(str(tmp_path / 'dst' / 'b')) == 'target-b'
	assert '2 Symbolic Links Created' in capsys.readouterr().out


@posix_only
def test_998_a_serial_copy_draws_no_speed_where_the_clock_has_not_moved(tmp_path, capsys, monkeypatch, reset_hpcp_globals):
	# The same division in the copy's bar (its first frame, after a small file) and in the summary: a serial copy (-s, -j 1)
	# ended with 'float division by zero' and a traceback. Added in 9.98 beside the link bar's entry: the same cause.
	monkeypatch.setattr(hpcp, 'time', _FrozenClock())
	for name in ('a', 'b'):
		_write(tmp_path / 'src' / name, name)
	count, size, links, files = hpcp.copy_files_serial_batch([(str(tmp_path / 'src'), [str(tmp_path / 'dst')])])
	assert count == 2 and sorted(os.listdir(str(tmp_path / 'dst'))) == ['a', 'b']
	out = capsys.readouterr().out
	assert 'Time taken:             0.0000 seconds' in out and 'Average speed' not in out, out[-2000:]


# ---- A -pfl listing's line after a worker was killed outright ----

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
def test_998_a_listing_s_line_drops_the_counts_of_a_worker_killed_outright(tmp_path, monkeypatch, forked_workers, reset_hpcp_globals):
	# A job that raises takes the counts it published off the line (9.97), but a worker killed outright (SIGKILL, the kernel's
	# out-of-memory kill) never reaches that, and its counts stayed on the line while the run failed. Each job here publishes
	# 1000 files and is killed; a frame is drawn at each turn of the loop. Four folders for two workers: the loop turns once
	# more after the jobs fail, draws a frame, and its next submit meets the broken pool.
	for folder in ('d0', 'd1', 'd2', 'd3'):
		_write(tmp_path / 'src' / folder / 'f')
	real = hpcp.get_file_list_serial
	def listing(path, *args, known_dir=False, **kwargs):
		if not known_dir:
			return real(path, *args, **kwargs)  # the parent's listing of the top
		live, first = hpcp._my_live()
		live[first] += 1000
		os.kill(os.getpid(), signal.SIGKILL)
	listing.__module__, listing.__qualname__ = 'hpcp', 'get_file_list_serial'  # a task is pickled by its name
	frames = []
	def show(path, seconds, files, links, folders, size, rate_limiter=None):
		frames.append((hpcp._POOL_BROKEN, files))
	for name, value in (('get_file_list_serial', listing), ('_show_listing', show), ('_LINE_INTERVAL', 0), ('_ABANDONED', False),
			('_LEFT', [])):
		monkeypatch.setattr(hpcp, name, value)
	with pytest.raises(concurrent.futures.process.BrokenProcessPool):
		hpcp.get_file_list_parallel(str(tmp_path / 'src'), max_workers=2)
	assert any(error.startswith('Listing error:') and 'BrokenProcessPool' in error for error in hpcp.ERRORS), hpcp.ERRORS
	after = [files for broken, files in frames if broken]
	assert after and max(after) < 1000, frames


# ---- At a stop, the lines of every result the parent holds or still gets ----

def _a_line_after(seconds, text='LINE-OF-A-JOB'):
	'''A job that says a line when it is done (a module-level function: a task is pickled by its name).'''
	time.sleep(seconds)
	hpcp._line(text + '\n', sys.stdout)


@pytest.fixture
def a_stop_after_the_first_jobs_were_taken(monkeypatch, forked_workers, reset_hpcp_globals):
	'''Each task a pool runs hands back one more line of its own (a uuid), and the parent's stop is recorded the second time a
	wait finds jobs done, as _stop records it inside a pool region: the jobs the first wait found are taken by their loop, those
	of the second are read by no one. Returns the lines of the jobs the first wait found.'''
	import uuid
	first = []
	real_run_task, real_wait = hpcp._run_task, concurrent.futures.wait
	def run_task(settings, func, *args, **kwargs):
		result, errors, crash, lines = real_run_task(settings, func, *args, **kwargs)
		return result, errors, crash, lines + [('out', 'LINE-OF-A-JOB %s\n' % uuid.uuid4())]
	run_task.__module__, run_task.__qualname__ = 'hpcp', '_run_task'  # a task is pickled by its name
	waits = []
	def wait(futures, **kwargs):
		result = real_wait(futures, **kwargs)
		if result.done and len(waits) < 2:
			waits.append(1)
			if len(waits) == 1:
				first.extend(future.result()[3][-1][1] for future in result.done)
			else:
				hpcp._STOPPED, hpcp._STOPPED_PID = signal.SIGINT, os.getpid()
		return result
	for name, value in (('_MAIN_PID', os.getpid()), ('_STOPPED', None), ('_STOPPED_PID', None), ('_STOP_ACTED', False),
			('_ABANDONED', False), ('_LEFT', []), ('_run_task', run_task)):
		monkeypatch.setattr(hpcp, name, value)
	monkeypatch.setattr(concurrent.futures, 'wait', wait)
	return first


def _tree(root, folders=3, files=6):
	for folder in range(folders):
		for number in range(files):
			_write(root / ('d%d' % folder) / ('f%d' % number), 'x%d' % number)
	return str(root)


@forks
@pytest.mark.parametrize('kind', ['removal-no-report', 'pfl-removal'])
def test_998_a_job_its_loop_took_without_report_has_its_lines_printed_at_a_stop(kind, tmp_path, capsys, a_stop_after_the_first_jobs_were_taken):
	# A removal's loop leaves a job's lines out for the walk after it, which meets and reports again what the job could not
	# remove (-rm -pfl, -rwloff); a stop skips that walk, so the lines of the jobs the loop had taken were lost, and which
	# 'could not remove' lines showed depended on the timing (9.97; 9.96 printed none). The pool's exit prints them.
	root = _tree(tmp_path / 'src')
	with pytest.raises(KeyboardInterrupt):
		if kind == 'removal-no-report':
			files = sorted(os.path.join(root, d, f) for d in os.listdir(root) for f in os.listdir(os.path.join(root, d)))
			hpcp.delete_file_list_parallel(files, 2, files_per_job=2, report=False)
		else:
			info = os.lstat(root)
			hpcp._remove_trees_parallel([(root, (info.st_dev, info.st_ino))], 2)
	out = capsys.readouterr().out
	first = a_stop_after_the_first_jobs_were_taken
	assert first and all(out.count(line) == 1 for line in first), (first, out)


def _die():
	'''A job whose worker is killed outright (SIGKILL), as the kernel's out-of-memory kill does.'''
	os.kill(os.getpid(), signal.SIGKILL)


@forks
def test_998_a_pool_that_broke_after_the_last_submit_leaves_the_held_lines_to_the_walk(capsys, monkeypatch, forked_workers, reset_hpcp_globals):
	# A removal loop's jobs are taken without report (-rm -pfl, -rwloff), their lines held for the walk after the loop, which
	# meets again what they could not remove. The second job's worker is killed after the last submit: the pool breaks, the
	# loop takes the crash and ends by itself, and the pool's exit printed the held lines too (every unremovable file's line
	# twice: 9.98's first build; 9.97 held nothing). A loop that ended by itself leaves them to the walk.
	monkeypatch.setattr(hpcp, '_ABANDONED', False)
	monkeypatch.setattr(hpcp, '_LEFT', [])
	with hpcp._pool(2) as executor:
		first = hpcp._submit_task(executor, _a_line_after, 0)
		for done in hpcp._wait({first}, executor, 60):
			hpcp._task_result(done, None, 'Remove process exception', report=False)
		assert [text for _, text in hpcp._HELD_LINES] == ['LINE-OF-A-JOB\n']  # held: what the exit must not print
		second = hpcp._submit_task(executor, _die)
		for done in hpcp._wait({second}, executor, 60):
			assert hpcp._task_result(done, 'crashed', 'Remove process exception', report=False) == 'crashed'
		assert hpcp._POOL_BROKEN
	out = capsys.readouterr()
	assert 'LINE-OF-A-JOB' not in out.out, out
	assert 'Remove process exception: BrokenProcessPool' in out.err, out


@pytest.fixture
def a_worker_killed_once_the_loop_holds_a_line(tmp_path, monkeypatch, forked_workers, reset_hpcp_globals):
	'''Each task a pool runs hands back one line of its own (LINE-OF-A-JOB), except one whose arguments name KILL: its worker
	waits until the parent holds a line (the loop took a job without report: _HELD_LINES) and is then killed outright, after the
	last job was submitted. Returns the file the parent makes once it holds one.'''
	marker = str(tmp_path / 'held')
	real_run_task, real_settled = hpcp._run_task, hpcp._settled
	def run_task(settings, func, *args, **kwargs):
		if 'KILL' in repr(args):
			deadline = time.monotonic() + 120
			while not os.path.exists(marker) and time.monotonic() < deadline:
				time.sleep(0.05)
			os.kill(os.getpid(), signal.SIGKILL)
		result, errors, crash, lines = real_run_task(settings, func, *args, **kwargs)
		return result, errors, crash, lines + [('out', 'LINE-OF-A-JOB\n')]
	run_task.__module__, run_task.__qualname__ = 'hpcp', '_run_task'  # a task is pickled by its name
	def settled(future, report=True):
		result = real_settled(future, report)
		if hpcp._HELD_LINES:
			open(marker, 'w').close()
		return result
	for name, value in (('_ABANDONED', False), ('_LEFT', []), ('_run_task', run_task), ('_settled', settled)):
		monkeypatch.setattr(hpcp, name, value)
	return marker


@forks
@pytest.mark.parametrize('kind', ['removal-no-report', 'pfl-removal'])
def test_998_a_removal_whose_pool_broke_after_the_last_submit_leaves_its_lines_to_the_walk(kind, tmp_path, capsys, a_worker_killed_once_the_loop_holds_a_line):
	# The same in the two removals that hold their jobs' lines (-rwloff's job phase, -pfl's loops): the loop ends by itself on
	# the broken pool and returns to the walk, which reports what the jobs could not remove. The jobs' lines show nowhere here.
	root = _tree(tmp_path / 'src', folders=2, files=2)
	_write(os.path.join(root, 'KILL', 'f'))
	if kind == 'removal-no-report':
		# (the job that is killed is the last one submitted: nothing is submitted to a broken pool)
		files = sorted(os.path.join(root, d, f) for d in os.listdir(root) if d != 'KILL' for f in os.listdir(os.path.join(root, d)))
		hpcp.delete_file_list_parallel(files + [os.path.join(root, 'KILL', 'f')], 2, files_per_job=1, report=False)
	else:
		info = os.lstat(root)
		hpcp._remove_trees_parallel([(root, (info.st_dev, info.st_ino))], 2)
	assert os.path.exists(a_worker_killed_once_the_loop_holds_a_line)  # the loop did hold a line
	assert hpcp._POOL_BROKEN
	out = capsys.readouterr()
	assert 'LINE-OF-A-JOB' not in out.out, out
	assert 'BrokenProcessPool' in out.err, out


@forks
def test_998_a_loop_without_report_that_ends_normally_leaves_the_lines_to_the_walk(tmp_path, capsys, monkeypatch, forked_workers, reset_hpcp_globals):
	# Guards what 9.97 gets right: without a stop the walk after the loop reports what the jobs could not do, once (9.95
	# reported it twice), and the pool's exit prints nothing of what the loop held.
	monkeypatch.setattr(hpcp, '_ABANDONED', False)
	monkeypatch.setattr(hpcp, '_LEFT', [])
	with hpcp._pool(1) as executor:
		future = hpcp._submit_task(executor, _a_line_after, 0)
		for done in hpcp._wait({future}, executor, 60):
			assert hpcp._task_result(done, 'crashed', 'Remove process exception', report=False) is None  # the job ran, no crash
		assert [text for _, text in hpcp._HELD_LINES] == ['LINE-OF-A-JOB\n']  # held, for the walk
	out = capsys.readouterr()
	assert 'LINE-OF-A-JOB' not in out.out and not out.err, out


@posix_only
def test_998_a_done_job_s_crash_is_printed_at_a_stop(capsys, monkeypatch, reset_hpcp_globals):
	# The pool's exit printed a done, unread job's lines, but not its crash, whose prefix is its loop's (9.97). Printed now, as
	# its lines are; not recorded, as its errors are not (the run's error list is its loop's).
	monkeypatch.setattr(hpcp, '_ABANDONED', False)
	monkeypatch.setattr(hpcp, '_LEFT', [])
	with pytest.raises(KeyboardInterrupt):
		with hpcp._pool(1) as pool:
			pool.unread.add(_done((None, [], 'OSError: [Errno 5] Input/output error', [('err', 'Copy failed: one\n')])))
			raise KeyboardInterrupt
	err = capsys.readouterr().err
	assert 'Copy failed: one\n' in err and 'A pool job crashed: OSError: [Errno 5] Input/output error\n' in err, err
	assert not hpcp.ERRORS, hpcp.ERRORS


@forks
def test_998_a_result_still_in_the_pool_s_thread_when_the_workers_have_ended_is_printed(capsys, monkeypatch, forked_workers, reset_hpcp_globals):
	# The pool's exit printed again once its workers had ended, but a job's result can still be on its way through the pool's
	# thread then (it reads results as they come, under load late), and its lines were lost (9.97's last re-review). The exit
	# now waits for the results in flight. Here the pool's thread takes a second to hand the job's result over.
	monkeypatch.setattr(hpcp, '_ABANDONED', False)
	monkeypatch.setattr(hpcp, '_LEFT', [])
	real = concurrent.futures.Future.set_result
	arrived = threading.Event()
	def slow(future, result):
		arrived.set()  # the job has run and its result is sent: the worker waits for its next job
		time.sleep(1)
		real(future, result)
	monkeypatch.setattr(concurrent.futures.Future, 'set_result', slow)
	with pytest.raises(KeyboardInterrupt):
		with hpcp._pool(1) as executor:
			hpcp._submit_task(executor, _a_line_after, 0)
			assert arrived.wait(60)
			raise KeyboardInterrupt
	assert capsys.readouterr().out == 'LINE-OF-A-JOB\n'


@forks
@pytest.mark.parametrize('stop', [False, True], ids=['failure', 'stop-in-the-drain'])
def test_998_after_a_loop_s_failure_the_done_jobs_lines_are_printed(stop, capsys, monkeypatch, forked_workers, reset_hpcp_globals):
	# A loop that fails (not a stop) has its running jobs waited for; the lines of the jobs done then, and of those it had
	# not taken, were never printed, and a stop during that wait was swallowed (9.97: only a stop's exit printed them). Every
	# way out but the normal one prints them now.
	monkeypatch.setattr(hpcp, '_ABANDONED', False)
	monkeypatch.setattr(hpcp, '_LEFT', [])
	for name, value in (('_MAIN_PID', os.getpid()), ('_STOPPED', None), ('_STOPPED_PID', None), ('_STOP_ACTED', False)):
		monkeypatch.setattr(hpcp, name, value)
	if stop:
		real = concurrent.futures.wait
		def wait(futures, **kwargs):
			hpcp._STOPPED, hpcp._STOPPED_PID = signal.SIGINT, os.getpid()  # a stop as the drain waits
			return real(futures, **kwargs)
		monkeypatch.setattr(concurrent.futures, 'wait', wait)
	with pytest.raises(RuntimeError):
		with hpcp._pool(2) as executor:
			ready = hpcp._submit_task(executor, _a_line_after, 0, 'LINE-OF-A-DONE-JOB')
			running = hpcp._submit_task(executor, _a_line_after, 0.5, 'LINE-OF-A-RUNNING-JOB')
			ready.exception(timeout=60)  # done, and not taken by the loop
			# The second job is the pool's to run, not a call the pool's thread has yet to queue (the exit cancels that one: on a
			# loaded host the thread was still on the first job's result, and the line never came).
			deadline = time.monotonic() + 60
			while not running.running() and not running.done() and time.monotonic() < deadline:
				time.sleep(0.01)
			assert running.running() or running.done()
			raise RuntimeError('the loop failed')
	out = capsys.readouterr().out
	assert 'LINE-OF-A-DONE-JOB\n' in out, out
	if not stop:
		assert 'LINE-OF-A-RUNNING-JOB\n' in out, out


# ---- A pool whose worker dies while jobs are still to be submitted ----

# Run in every process of the run (a wrapper script's top level; only the parent's _submit_task is ever called): the first pool
# that gets a second job has its first done, a worker of it killed outright (the kernel's out-of-memory kill) and the pool
# marked broken, so no job of the pool is left for the death to fail and the second submit meets the broken pool itself. (A
# copy has a pool of one job before its main pool: the pools are kept, so that an id is never taken for another's.)
_KILL_A_WORKER_BEFORE_THE_SECOND_SUBMIT = '''
real_submit = hpcp._submit_task
pools = []
def submit_task(pool, func, *args, **kwargs):
	futures = next((futures for kept, futures in pools if kept is pool), None)
	if futures is None:
		futures = []
		pools.append((pool, futures))
	if len(futures) == 1:
		futures[0].result(timeout=60)
		os.kill(list(pool.executor._processes.values())[0].pid, signal.SIGKILL)
		deadline = time.monotonic() + 60
		while not pool.executor._broken and time.monotonic() < deadline:
			time.sleep(0.01)
	futures.append(real_submit(pool, func, *args, **kwargs))
	return futures[-1]
hpcp._submit_task = submit_task
'''


@posix_only
@pytest.mark.parametrize('how', ['copy', 'removal'])
def test_998_a_pool_whose_worker_died_before_the_last_submit_ends_191(how, tmp_path):
	# A worker killed with no job of the pool left to fail (the kernel's out-of-memory kill between two jobs): the next submit
	# raises BrokenProcessPool, which main's handler took for hpcp's own clean exit (a RuntimeError with no ':' records no
	# error), so the run ended 'Done.' with exit 0 and the rest of the files uncopied (9.97, 9.98). A copy, and -rm -rwloff's
	# jobs, which end in the same handler.
	for number in range(40):
		_write(tmp_path / 'src' / ('d%d' % (number % 4)) / ('f%d' % number), 'x%d' % number)
	args = ['src/', '-d', 'dst/', '-j', '2'] if how == 'copy' else ['-rm', '-rf', '-rwloff', '-j', '2', 'src/']
	code, output, _ = _ended(_wrapped(tmp_path, args, _KILL_A_WORKER_BEFORE_THE_SECOND_SUBMIT))
	text = output.decode('utf-8', 'replace')
	assert code == 191 and 'Copy process crashed: ' in text and 'Done.' not in text, (code, text[-3000:])


class _Ended(BaseException):
	'''What a stand-in _end_by raises: the worker ends there, nothing after it runs.'''


def _ending(ended):
	def end_by(signum):
		ended.append(signum)
		raise _Ended(signum)
	return end_by


@posix_only
def test_998_a_stop_after_a_task_s_result_is_made_is_recorded_and_the_result_goes_back(monkeypatch, reset_hpcp_globals):
	# A stop that lands after the task's last check (here as it marks itself between tasks) ended the worker there, with no
	# result: the job's lines were lost (9.97's last re-review), and one landing as the result was sent cut its message, on
	# which the pool waited for good. Now it is only recorded: the result goes back whole and the worker ends at its next job.
	ended = []
	for name, value in (('_worker_initialized', True), ('_MAIN_PID', None), ('_STOPPED', None), ('_STOPPED_PID', None),
			('_end_by', _ending(ended))):
		monkeypatch.setattr(hpcp, name, value)
	real = hpcp._slot_state
	def slot_state(in_task):
		if not in_task:
			hpcp._stop(signal.SIGINT, sys._getframe())  # the terminal's Ctrl-C
		real(in_task)
	monkeypatch.setattr(hpcp, '_slot_state', slot_state)
	def task():
		hpcp._line('Trying to copy from a to b without sparse\n', sys.stdout)
		return 'done'
	result = hpcp._run_task(_settings(), task)
	assert result == ('done', [], None, [('out', 'Trying to copy from a to b without sparse\n')]) and not ended, (result, ended)
	assert hpcp._STOPPED_PID == os.getpid() and hpcp._RESULT_OUT
	# Its next job ends it at once, before anything runs.
	monkeypatch.setattr(hpcp, '_slot_state', real)
	with pytest.raises(_Ended):
		hpcp._run_task(_settings(), task)
	assert ended == [signal.SIGINT], ended


class _Frame:
	'''A stand-in for an interrupted frame (_stop's): its code and the frame that called it.'''
	def __init__(self, code, back=None):
		self.f_code, self.f_back, self.f_locals = code, back, {}


@posix_only
def test_998_a_stop_while_a_worker_fetches_its_next_job_ends_it(monkeypatch, reset_hpcp_globals):
	# Once the result has gone, the worker waits for its next job in the call queue's get: a stop there ends it, as in 9.97,
	# though its last result was made (_RESULT_OUT); one anywhere else before that job's start is only recorded.
	ended = []
	for name, value in (('_MAIN_PID', None), ('_STOPPED', None), ('_STOPPED_PID', None), ('_RESULT_OUT', True),
			('_end_by', _ending(ended))):
		monkeypatch.setattr(hpcp, name, value)
	sending = _Frame(hpcp.multiprocessing.queues.SimpleQueue.put.__code__, _Frame(hpcp._POOL_LOOP))
	hpcp._stop(signal.SIGTERM, sending)
	assert hpcp._STOPPED_PID == os.getpid() and not ended
	fetching = _Frame(hpcp._FETCH_CODE, _Frame(hpcp._POOL_LOOP))
	with pytest.raises(_Ended):
		hpcp._stop(signal.SIGINT, fetching)
	assert ended == [signal.SIGTERM], ended


# ---- The space warning in a pool task, where stdout and stderr are one file ----

_SPACE_IN_A_TASK = r'''
import os, sys
sys.path.insert(0, sys.argv[1])
import hpcp
root = sys.argv[2]
hpcp._mount_type = lambda dev: 'tmpfs'
hpcp._claim_space = lambda dev: True
hpcp._SPACE_WARNED = hpcp._space_share()  # the run's, which carries the parent's mark
def warn():
	hpcp._IN_TASK = True  # a pool task
	hpcp._space_warning(os.path.join(root, 'out'), os.path.join(root, 'f'), 1, 2, 0)
	hpcp._IN_TASK = False
sys.stdout.write('Processing 1 files with 32 workers\n')
sys.stdout.flush()
warn()
bar = hpcp.Adaptive_Progress_Bar(total_count=3, total_size=3)  # the parent's frame, its line left open
bar.update(1, 1, 1)
bar.print_progress()
sys.stdout.flush()
warn()
warn()  # another filesystem's: the one before it ended the frame's line
'''


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='the space warning is Linux only (_mount_type)')
@pytest.mark.parametrize('to', ['log', 'pipe'])
def test_998_a_task_s_space_warning_in_a_combined_log_starts_a_line_only_where_one_is_open(tmp_path, to):
	# hpcp big -d /small/out/ > log 2>&1: an empty line between 'Processing ...' and 'Space warning: ...' where no frame was
	# open (9.96 and 9.97: a task took the line start for an open line whatever the parent's mark said; 9.98 to 10.05 still so
	# through a pipe, 2>&1 | tee log). The parent's mark, in the run's space slots, says it; after a frame the warning still
	# ends the frame's line first.
	_write(tmp_path / 'f')
	log = tmp_path / 'log'
	with open(str(log), 'w') as out:  # > log 2>&1: one write-only description for both
		done = subprocess.run([sys.executable, '-c', _SPACE_IN_A_TASK, os.path.dirname(HPCP), str(tmp_path)],
			stdout=out if to == 'log' else subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=120, check=True)
	# (bytes: read_text would turn the frame's carriage return into a line end)
	text = (log.read_bytes() if to == 'log' else done.stdout).decode()
	assert text.startswith('Processing 1 files with 32 workers\nSpace warning: '), text
	assert '\r' in text and text.count('Space warning: ') == 3 == text.count('\nSpace warning: ') and '\n\n' not in text, text


_MARK_IN_A_WORKER = r'''
import sys
sys.path.insert(0, sys.argv[1])
import hpcp
hpcp._SPACE_WARNED = hpcp._space_share()
starts = []
with hpcp._copy_pool(1) as pool:
	for is_open in (False, True, False):
		hpcp._mark_line(is_open)
		starts.append(pool.submit(hpcp._task_line_start).result())
print(starts)
'''


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='the space warning is Linux only (_mount_type)')
def test_998_the_parent_s_mark_reaches_a_copy_s_workers():
	# Under this Python's own start method (fork: the inherited mapping; forkserver, 3.14's default: the Array through the
	# pool's initializer), marked after the worker started too, as a run's frames are.
	done = subprocess.run([sys.executable, '-c', _MARK_IN_A_WORKER, os.path.dirname(HPCP)], stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=120, check=True)
	assert done.stdout.decode().splitlines()[-1] == repr(['', '\n', '']), done.stdout
