'''hpcp 9.98: the deferred entries of 9.97's reviews (the pool's lines; the macOS -co entries are their own part). Each test
fails on 9.97 unless it says it guards what 9.97 already gets right. The in-process tests stand a task's state in (_IN_TASK, a
done future, a worker's _MAIN_PID) rather than wait on a pool; the pool tests fork their workers, as before Python 3.14.'''
import concurrent.futures
import errno
import os
import signal
import subprocess
import sys
import time

import pytest

import hpcp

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
	count, size, links, files = hpcp.copy_files_serial(str(tmp_path / 'src'), [str(tmp_path / 'dst')])
	assert count == 2 and sorted(os.listdir(str(tmp_path / 'dst'))) == ['a', 'b']
	out = capsys.readouterr().out
	assert 'Time taken:             0.0000 seconds' in out and 'Average speed' not in out, out[-2000:]
