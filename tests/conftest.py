import contextlib
import errno
import gc
import os
import sys
import shutil
import subprocess
import tempfile
import warnings
import pytest

# Repo root on path for `import hpcp` if pythonpath not honored
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if _ROOT not in sys.path:
	sys.path.insert(0, _ROOT)

import hpcp

# ctypes before any test (hpcp imports it on first use): where libffi is linked into the interpreter with its static
# trampolines (python-build-standalone, which uv installs), importing it opens the interpreter's own binary and holds that
# descriptor for the process's life, so the first test to import it failed _a_test_closes_what_it_opens (VM 901, 3.14.10).
try:
	import ctypes  # noqa: F401
except ImportError:  # a Python built without _ctypes
	pass

# hpcp keeps one descriptor of os.devnull for the process's life (_devnull: where a stream cannot be written its descriptor is
# pointed there, with no new descriptor needed at the limit); opened before any test, or the first test to wrap a stream or
# have one fail would fail _a_test_closes_what_it_opens.
hpcp._devnull()

if sys.version_info < (3, 7):
	# The tests' own subprocess calls use capture_output and text (Python 3.7). Translated for calls from the tests
	# only, so one in hpcp would still fail here, as it would for a user.
	import subprocess
	_TESTS_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep
	_subprocess_run = subprocess.run

	def _run_for_python_36(*args, **kwargs):
		if sys._getframe(1).f_code.co_filename.startswith(_TESTS_DIR):
			if kwargs.pop('capture_output', False):
				kwargs.setdefault('stdout', subprocess.PIPE)
				kwargs.setdefault('stderr', subprocess.PIPE)
			if 'text' in kwargs:
				kwargs['universal_newlines'] = kwargs.pop('text')
		return _subprocess_run(*args, **kwargs)

	subprocess.run = _run_for_python_36


def _in_a_vm():
	"""Whether this machine is a virtual one: x86's CPUID hypervisor bit, which Linux lists among /proc/cpuinfo's flags. A
	KVM guest (the test VM), Hyper-V, Xen or VMware sets it; bare metal does not, nor a container there, which shares its
	host's CPU. Where it cannot be read, or another CPU lists no such flag (ARM), the answer is no."""
	try:
		with open('/proc/cpuinfo') as f:
			return any(line.startswith('flags') and 'hypervisor' in line.split() for line in f)
	except OSError:
		return False


# As root the tests make loop devices and mounts (images, a bind mount below a destination), and one writes below /.
# Loop devices and mounts are the whole machine's: one a crashed run leaves stays, and a later removal of the temporary
# tree (pytest's own of older runs, or by hand) deletes through a bind mount into what it shows. So as root the suite runs
# only in a VM, whose kernel is its own; elsewhere (on bare metal, in a container there) the run stops at its start, not
# only the tests that need root: they are some 40 checks in 18 files, and a list would miss the next test that asks
# os.geteuid() itself. It stops with a status, not with every test skipped and 0: a gate or CI script that reads the status
# must not pass with nothing tested. As any other user nothing changes.
_ROOT_OUTSIDE_A_VM = hasattr(os, 'geteuid') and os.geteuid() == 0 and not _in_a_vm()

# 69, sysexits' EX_UNAVAILABLE (what the tests need, a VM, is not here): not pytest's own 0 to 5 (5 is "no tests collected",
# which scripts often take for a pass) and not 1 (tests failed), so a script can tell this stop from both.
_EXIT_ROOT_OUTSIDE_A_VM = 69


@pytest.hookimpl(tryfirst=True)  # ahead of pytest-xdist's controller, which starts its workers at the session's start
def pytest_sessionstart(session):
	if _ROOT_OUTSIDE_A_VM and not session.config.option.collectonly:  # listing the tests runs none
		pytest.exit('as root these tests run only in a VM: their loop devices and mounts are the whole machine\'s (run them here '
			'as a user other than root)', returncode=_EXIT_ROOT_OUTSIDE_A_VM)


_REAL_SCANDIR_FD = hpcp._SCANDIR_FD


def _can_list_descriptors():
	"""Whether open_descriptors can look: Linux's /proc/self/fd, or macOS's /dev/fd with fcntl's F_GETPATH (Python 3.9's)."""
	return os.path.isdir('/proc/self/fd') or (os.path.isdir('/dev/fd') and hasattr(__import__('fcntl'), 'F_GETPATH'))


def open_descriptors():
	"""{descriptor: the path it leads to} for the files, directories and terminals this process holds open (not pipes, sockets
	or other kernel objects: they have no path; Linux's readlink gives them a name that is no path, macOS's F_GETPATH
	fails; an unlinked file keeps its last path on both). Linux asks /proc/self/fd, macOS /dev/fd; {} where it cannot look
	(_can_list_descriptors: Windows, a macOS Python before 3.9, a Linux with no /proc)."""
	found = {}
	if os.path.isdir('/proc/self/fd'):
		for name in os.listdir('/proc/self/fd'):
			try:
				where = os.readlink('/proc/self/fd/' + name)  # the descriptor listdir itself held is gone: ENOENT
			except OSError:
				continue
			if where.startswith('/'):
				found[int(name)] = where
	elif _can_list_descriptors():
		import fcntl
		for name in os.listdir('/dev/fd'):
			try:
				found[int(name)] = fcntl.fcntl(int(name), fcntl.F_GETPATH, bytes(1024)).split(b'\0')[0].decode('utf-8', 'replace')
			except (OSError, ValueError):
				continue
	return found


def descriptors_opened_since(before):
	"""{descriptor: path} of what this process holds open now that it did not at before (open_descriptors()), except the
	arenas of multiprocessing's allocator: it makes them when a process first shares memory with a pool (pym-PID-N, deleted),
	and keeps them for the process's life, as it does its pipes and sockets."""
	return {fd: where for fd, where in open_descriptors().items()
		if before.get(fd) != where and not os.path.basename(where).startswith('pym-')}


def descriptors_left_since(before):
	"""descriptors_opened_since(before), after a garbage collection where there are any: a file object that a reference cycle
	still holds closes with it, and is no leak."""
	left = descriptors_opened_since(before)
	if left:
		gc.collect()
		left = descriptors_opened_since(before)
	return left


def close_descriptors(found):
	"""Close each descriptor of found ({descriptor: path}) that still leads where it did."""
	now = open_descriptors()
	for fd, where in found.items():
		if now.get(fd) == where:
			with contextlib.suppress(OSError):
				os.close(fd)


def warn_if_descriptors_cannot_be_listed():
	"""A check that cannot look says so: where open_descriptors cannot (_can_list_descriptors), every test passes the guard
	below, and the run says that, once."""
	if not _can_list_descriptors():
		warnings.warn('open_descriptors cannot list the descriptors this process holds here (no /proc/self/fd, and no /dev/fd with '
			'fcntl.F_GETPATH): the guard that fails a test that leaves a file open (_a_test_closes_what_it_opens) checks nothing',
			RuntimeWarning)


@pytest.fixture(scope='session', autouse=True)
def _say_when_descriptors_cannot_be_listed():
	warn_if_descriptors_cannot_be_listed()


@pytest.fixture(scope='session', autouse=sys.platform == 'darwin')
def _no_acl_left_in_the_temporary_tree(tmp_path_factory):
	"""macOS: a copy of a list of full paths makes the directories on the way with their ACLs (the home's 'everyone deny
	delete'), and test_darwin gives files that entry on purpose: rm -rf, and pytest's removal of old runs, cannot remove them.
	The run's temporary tree loses its ACLs at its end."""
	yield
	subprocess.run(['chmod', '-R', '-N', str(tmp_path_factory.getbasetemp())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@pytest.fixture(autouse=True)
def _a_test_closes_what_it_opens():
	"""A file, directory or terminal a test opens is closed when it ends. One that leaves them holds them for the rest of the run,
	and later tests meet them far from the cause: 9.88's stop tests left about 100 each (374 in one run here), and on CI's
	Python 3.14 job the process then held over a thousand, so the pty of test_list_sources's helper got a number select() refuses
	(39 failures of 'filedescriptor out of range in select()'). The test that left them is the one that fails here. They are
	not closed here: the number would be the next test's, and what still owns the descriptor (a file object a failed test's
	traceback keeps alive, a scandir iterator, the door's cursors) would close that test's file when it let go. The first of
	the autouse fixtures (pytest sets them up in name order), so it is the last torn down."""
	before = open_descriptors()
	yield
	left = descriptors_left_since(before)
	assert not left, 'the test left %d descriptors open: %s' % (len(left), sorted(left.items())[:10])


@pytest.fixture(autouse=hasattr(os, 'sync'))  # Windows has no os.sync
def _no_global_sync():
	"""sync(2) writes every filesystem on the host (from a container too), backup disks included. hpcp flushes what it
	wrote instead (_flush_loop_device, and _syncfs for a patched filesystem); a test that reaches os.sync fails. A run in a subprocess is covered by
	test_hpcp_never_calls_global_sync. Not monkeypatch: a fixture using it would outlive the autouse teardowns that
	run with a test's own patches still in place."""
	def refuse():
		raise AssertionError('os.sync() flushes every filesystem on the host: flush the file or device itself')
	real = os.sync
	os.sync = refuse
	try:
		yield
	finally:
		os.sync = real


@pytest.fixture(autouse=True)
def _the_parent_only_loops_inside_a_pool():
	"""Inside a pool region (hpcp._DEFER) the parent only loops: no cp or other command, no prompt, so a stop is acted on
	within 1 s (_check_stop). Every in-process run of the suite checks it; a forked worker inherits the check, and is not
	the parent. Not monkeypatch, for the reason _no_global_sync gives; a test that replaces either function replaces the
	check with it."""
	parent, broken = os.getpid(), []
	def guard(func):
		def checked(*args, **kwargs):
			if hpcp._DEFER and os.getpid() == parent:
				broken.append(func.__name__)
			return func(*args, **kwargs)
		return checked
	real = hpcp.run_command_in_multicmd_with_path_check, hpcp._confirm
	hpcp.run_command_in_multicmd_with_path_check, hpcp._confirm = guard(real[0]), guard(real[1])
	try:
		yield
	finally:
		hpcp.run_command_in_multicmd_with_path_check, hpcp._confirm = real
	assert not broken, f'called in the parent inside a pool region: {broken}'


@pytest.fixture(params=['fd', 'proc', 'path'])
def scan_mode(request, monkeypatch):
	"""How hpcp reads a directory it holds open: scandir on the descriptor (Python 3.7+), /proc/self/fd/N (3.6 on
	Linux), or by its path with the descriptor held (3.6 elsewhere)."""
	mode = request.param
	if mode == 'fd' and not _REAL_SCANDIR_FD:
		pytest.skip('this Python has no scandir on a descriptor')
	if mode == 'proc' and not os.path.isdir('/proc/self/fd'):
		pytest.skip('no /proc/self/fd')
	monkeypatch.setattr(hpcp, '_SCANDIR_FD', mode == 'fd')
	monkeypatch.setattr(hpcp, '_PROC_FD', mode == 'proc', raising=False)
	return mode


@pytest.fixture
def usual_umask():
	"""For a test that reads the modes of what it makes. Named before trees in the arguments: trees makes folders too."""
	mask = os.umask(0o022)
	yield
	os.umask(mask)


@pytest.fixture
def hpcp_mod():
	return hpcp


# hpcp's command line with every file copied by cp, a small one too: for a test that puts a cp of its own in CP_PATH.
BY_CP = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'by_cp.py')


@pytest.fixture
def by_cp(monkeypatch):
	"""The same in this process: for a test that puts something in the place of the call that starts cp."""
	monkeypatch.setattr(hpcp, '_PLAIN_BYTES', -1)


@pytest.fixture
def restore_argv():
	old = sys.argv[:]
	try:
		yield
	finally:
		sys.argv = old


def _clear_hpcp_transient_state():
	"""Drop cross-test pollution from caches and the global ERRORS list."""
	if hasattr(hpcp, '_get_file_list_cache'):
		hpcp._get_file_list_cache.clear()
	if hasattr(hpcp, 'ERRORS'):
		hpcp.ERRORS.clear()
	if hasattr(hpcp, '_EXT_MKFS_FEATURE_KNOWN'):
		hpcp._EXT_MKFS_FEATURE_KNOWN.clear()
	# Reading a list from stdin sets it and only hpcp() clears it: a test calling further in would ask /dev/tty.
	hpcp._STDIN_HELD_LIST = False
	# A task run in this process (_run_task) leaves its parent's handed answer (_held_route) behind.
	hpcp._HELD_GIVEN = None
	# And its mark that a result is out, under which a stop is only recorded (_stop): a later test's stops would not raise.
	hpcp._RESULT_OUT = False
	# A frame of a removal's progress line left open (_RemoveProgress.show) by a test that did not end it.
	hpcp._BAR_DRAWN = False
	# The door's descriptors (by RUN_ID: None outside hpcp()) would hold a directory pytest has removed.
	if hasattr(hpcp, '_close_cursors'):
		hpcp._close_cursors()
	elif hasattr(hpcp, '_DOORS'):
		hpcp._DOORS.clear()
	hash_file = getattr(hpcp, 'hash_file', None)
	if hash_file is not None and hasattr(hash_file, 'cache_clear'):
		hash_file.cache_clear()


@pytest.fixture
def reset_hpcp_globals():
	"""Snapshot and restore module globals tests commonly mutate."""
	snap = {
		'CONTENT_ONLY': hpcp.CONTENT_ONLY,
		'WRITE_BESIDE': hpcp.WRITE_BESIDE,
		'READ_FIRST': hpcp.READ_FIRST,
		'MAKE_HOLES': hpcp.MAKE_HOLES,
		'NO_CREATE_DIR': hpcp.NO_CREATE_DIR,
		'NO_DIRECTORY_SYNC': hpcp.NO_DIRECTORY_SYNC,
		'HASH_SIZE': hpcp.HASH_SIZE,
		'BYTES_RATE_LIMIT': hpcp.BYTES_RATE_LIMIT,
		'FILES_RATE_LIMIT': hpcp.FILES_RATE_LIMIT,
		'COMMAND_TIMEOUT': hpcp.COMMAND_TIMEOUT,
		'REMOVE_FILES_WHILE_LISTING': hpcp.REMOVE_FILES_WHILE_LISTING,
		'RANDOM_DESTINATION_SELECTION': hpcp.RANDOM_DESTINATION_SELECTION,
		'MIRROR_FS_PARAMS': hpcp.MIRROR_FS_PARAMS,
		'SYNC_COPIES': hpcp.SYNC_COPIES,
	}
	_clear_hpcp_transient_state()
	try:
		yield hpcp
	finally:
		for k, v in snap.items():
			setattr(hpcp, k, v)
		_clear_hpcp_transient_state()


@pytest.fixture
def tmp_tree(tmp_path):
	"""Build a small src/dst tree under tmp_path. Returns paths namespace."""
	class Tree:
		def __init__(self):
			self.root = tmp_path
			self.src = tmp_path / 'src'
			self.dst = tmp_path / 'dst'
			self.src.mkdir()
			self.dst.mkdir()

		def add_file(self, rel, content=b'hello', under='src'):
			base = self.src if under == 'src' else self.dst
			path = base / rel
			path.parent.mkdir(parents=True, exist_ok=True)
			path.write_bytes(content if isinstance(content, (bytes, bytearray)) else content.encode())
			return str(path)

		def add_dir(self, rel, under='src'):
			base = self.src if under == 'src' else self.dst
			path = base / rel
			path.mkdir(parents=True, exist_ok=True)
			return str(path)

		def add_symlink(self, rel, target, under='src'):
			base = self.src if under == 'src' else self.dst
			path = base / rel
			path.parent.mkdir(parents=True, exist_ok=True)
			os.symlink(target, path)
			return str(path)

	return Tree()


def _have_losetup():
	return shutil.which('losetup') is not None


def _can_use_loop():
	if os.name == 'nt':
		return False
	if not _have_losetup():
		return False
	# Non-root often fails; detect by dry permission check later in fixture
	return True


@pytest.fixture
def loop_image(tmp_path, reset_hpcp_globals):
	"""Create a small sparse file and attach via create_loop_device; detach on teardown.

	Skips when losetup is missing or loop attach fails (typically needs root).
	"""
	if not _can_use_loop():
		pytest.skip('losetup / loop devices not available')
	img = tmp_path / 'test.img'
	# 8 MiB empty image is enough for attach smoke
	with open(img, 'wb') as f:
		f.truncate(8 * 1024 * 1024)
	loop_dev = None
	try:
		loop_dev = hpcp.create_loop_device(str(img), read_only=True)
	except Exception as e:
		pytest.skip(f'cannot create loop device (need privileges?): {e}')
	try:
		yield {'image': str(img), 'loop': loop_dev}
	finally:
		if loop_dev:
			hpcp.detach_loop_device(loop_dev)


@pytest.fixture
def require_linux():
	if os.name == 'nt':
		pytest.skip('Linux-only test')


@pytest.fixture
def require_windows():
	if os.name != 'nt':
		pytest.skip('Windows-only test')


# ---- what the test's own filesystem does (macOS's default APFS folds case and Unicode form, and takes only UTF-8 names)

def same_name(directory, first, second):
	"""Whether directory's filesystem takes first and second for one name, asked by making first and looking for second, each
	behind a prefix of its own (so names the test made there already do not answer)."""
	directory, prefix = os.fsencode(str(directory)), b'.same-name-probe-'
	probe = os.path.join(directory, prefix + os.fsencode(first))
	os.close(os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
	try:
		return os.path.lexists(os.path.join(directory, prefix + os.fsencode(second)))
	finally:
		os.unlink(probe)


def folds_case(directory):
	"""Whether directory's filesystem takes two names that differ only in case for one (macOS's default APFS does)."""
	return same_name(directory, 'a', 'A')


def takes_name(directory, name):
	"""Whether directory's filesystem takes name (str or bytes), asked by making it: APFS refuses one that is not UTF-8
	(EILSEQ); Linux's filesystems take any bytes but '/' and NUL."""
	probe = os.path.join(os.fsencode(str(directory)), os.fsencode(name))
	try:
		os.close(os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
	except OSError as e:
		if e.errno == errno.EILSEQ:
			return False
		raise
	os.unlink(probe)
	return True


def skip_unless_apart(directory, *pairs):
	"""Skip where directory's filesystem takes a pair of names the test needs apart for one name (case or Unicode form)."""
	for first, second in pairs:
		if same_name(directory, first, second):
			pytest.skip('needs %a and %a as two names: this filesystem takes them for one (case-insensitive APFS)' % (first, second))


def skip_unless_takes(directory, *names):
	"""Skip where directory's filesystem refuses one of names (APFS takes only UTF-8 names)."""
	for name in names:
		if not takes_name(directory, name):
			pytest.skip('needs the name %a: this filesystem refuses it (APFS takes only UTF-8 names)' % (name,))


def levels_that_fit(directory, per_level, levels, room):
	"""levels, or as many (each per_level bytes) as the platform's path limit takes below directory with room bytes to
	spare (PC_PATH_MAX: 4096 bytes on Linux, 1,024 on macOS)."""
	path_max = os.pathconf(str(directory), 'PC_PATH_MAX')
	return min(levels, (path_max - 1 - len(os.fsencode(str(directory))) - room) // per_level)


HELD_PREFIX = '/dev/fd/' if sys.platform == 'darwin' else '/proc/self/fd/'


def fd_path(fd):
	"""The path this process's descriptor fd leads to: Linux's /proc/self/fd/N link, macOS's F_GETPATH (Python 3.9's)."""
	if os.path.isdir('/proc/self/fd'):
		return os.readlink('/proc/self/fd/%d' % fd)
	import fcntl
	return os.fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b'\0')[0])


def held_target(argument):
	"""What cp's destination argument names, asked while cp runs: the file hpcp holds for /proc/self/fd/N (macOS: /dev/fd/N),
	else the argument itself."""
	if argument.startswith(HELD_PREFIX) and argument[len(HELD_PREFIX):].isdigit():
		return fd_path(int(argument[len(HELD_PREFIX):]))
	return argument


def descriptor_count():
	"""How many descriptors this process holds, pipes and sockets too: Linux lists them in /proc/self/fd, macOS in /dev/fd."""
	return len(os.listdir('/proc/self/fd' if os.path.isdir('/proc/self/fd') else '/dev/fd'))


def trailing_copy_args(tmp_tree, **kwargs):
	"""Build hpcp() kwargs that land src contents directly under dest."""
	opts = dict(
		dest_paths=[str(tmp_tree.dst) + os.sep],
		single_thread=True,
		max_workers=1,
		verbose=False,
		batch=True,
		do_not_remove_files_while_listing=True,
	)
	opts.update(kwargs)
	return [str(tmp_tree.src) + os.sep], opts


@pytest.fixture
def copy_args(tmp_tree):
	"""Return (src_paths, kwargs) for an hpcp() copy that lands under dest."""
	def _args(**kwargs):
		return trailing_copy_args(tmp_tree, **kwargs)
	return _args


def _runs_scripts(directory):
	"""True if a script written to `directory` can be executed there (it is not a noexec mount)."""
	try:
		path = os.path.join(directory, 'hpcp_exec_probe')
		with open(path, 'w') as f:
			f.write('#!/bin/sh\nexit 0\n')
		os.chmod(path, 0o755)
		try:
			return subprocess.call([path]) == 0
		finally:
			os.unlink(path)
	except OSError:
		return False


@pytest.fixture
def exec_dir(tmp_path):
	"""A directory that allows executing the scripts a test writes as fake tools: tmp_path unless it is on a
	noexec mount (a hardened /tmp), else the first of the usual alternatives that is not one; skip when none."""
	if os.name != 'posix':
		pytest.skip('runs shell scripts')
	if _runs_scripts(str(tmp_path)):
		yield tmp_path
		return
	for base in ('/dev/shm', '/var/tmp', os.path.expanduser('~'), os.getcwd()):
		if not os.path.isdir(base) or not os.access(base, os.W_OK):
			continue
		try:
			directory = tempfile.mkdtemp(prefix='hpcp-test-', dir=base)
		except OSError:
			continue  # writable by access(2) but no room or not allowed (ENOSPC, SELinux): try the next
		if _runs_scripts(directory):
			try:
				yield type(tmp_path)(directory)
			finally:
				shutil.rmtree(directory, ignore_errors=True)
			return
		shutil.rmtree(directory, ignore_errors=True)
	pytest.skip('no writable directory allows executing scripts (every candidate is mounted noexec)')


@pytest.fixture
def stop_alarms(monkeypatch, reset_hpcp_globals):
	"""run(handler, call, count, settle=None): call(index, got) count times, each with SIGALRM at a random moment over 1.5
	times its median unstopped run (timed first), as a stop: hpcp's handler (handler 'hpcp': _stop as the main process's, no
	stop recorded before each call, none passed on) or Python's own ('python': signal.default_int_handler, as in a program
	that imports hpcp). call stores its result in got by C (list.extend over map), so a stop after the call returned is not
	taken for one inside it; settle(got) runs once the alarm is off. Returns the indexes of the calls that raised.
	The handler acts only while the call runs (armed): Python runs a handler at its next check, not when the signal comes, so
	an alarm that came as the call returned (or as setitimer disarmed it) could run its handler past the try, in settle or
	the loop, and its KeyboardInterrupt ended the test session (3.12: once in a full suite; 38 of 120 runs, 8 side by side).
	close_left: a stop that lands in a cleanup that closes descriptors cuts it, and what follows stays open, as in a process
	that is ending; the descriptors the calls left are closed at the end (a test that checks for them itself leaves it off)."""
	import random
	import signal
	import time
	def run(handler, call, count, settle=lambda got: None, close_left=False):
		before = open_descriptors()
		timings = []
		for index in range(50):
			got = []
			started = time.perf_counter()
			call(-1 - index, got)
			timings.append(time.perf_counter() - started)
			settle(got)
		window = sorted(timings)[len(timings) // 2] * 1.5
		for name, value in (('_MAIN_PID', os.getpid()), ('_DEFER', 0), ('_pass_stop_on', lambda signum: None)):
			monkeypatch.setattr(hpcp, name, value)
		stop = hpcp._stop if handler == 'hpcp' else signal.default_int_handler
		armed = []
		def alarm(signum, frame):
			if armed:
				stop(signum, frame)
		old = signal.signal(signal.SIGALRM, alarm)
		stopped = []
		try:
			for index in range(count):
				hpcp._STOPPED = hpcp._STOPPED_PID = None
				hpcp._STOP_ACTED = hpcp._STOP_NOTED = False
				got = []
				try:
					armed[:] = [True]
					signal.setitimer(signal.ITIMER_REAL, random.uniform(1e-6, window))
					call(index, got)
					armed[:] = []
				except KeyboardInterrupt:
					armed[:] = []
				signal.setitimer(signal.ITIMER_REAL, 0)
				settle(got)
				if not got:
					stopped.append(index)
		finally:
			signal.setitimer(signal.ITIMER_REAL, 0)
			signal.signal(signal.SIGALRM, old)
			hpcp._STOPPED = hpcp._STOPPED_PID = None
			hpcp._STOP_ACTED = hpcp._STOP_NOTED = False
			if close_left:
				close_descriptors(descriptors_opened_since(before))
		return stopped
	return run

_REAL_HELD = hpcp._HELD


@pytest.fixture(autouse=True)
def _no_route_does_not_outlive_its_test():
	"""_held_route keeps its answer for the process. A test that got "no route" because of what it stood in for (hpcp.tempfile
	replaced by a namespace with no tempdir: test_dd_errors.py; cp_supports_sparse answering False: test_copy.py), as the first
	of its process to ask, handed it to every later test of its xdist worker: the ones that assert cp got /proc/self/fd/N then
	failed (test_landings.py::test_a_link_swapped_in_after_the_open_is_not_written_through, once under -n 24; never in the
	serial run, where an earlier file has asked). "No route" is asked again by the next test."""
	yield
	if _REAL_HELD[0] == os.getpid() and _REAL_HELD[1] is None:
		_REAL_HELD[:] = [None, None]
