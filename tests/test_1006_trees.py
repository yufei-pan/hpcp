'''hpcp 10.06, trees that others write in: a file's copy is made, kept and given its rights from the one file hpcp looked at,
on both sides, and a root run gives a source's set-ID bits and capabilities only to a file it wrote.'''
import contextlib
import errno
import io
import itertools
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile

import pytest

import hpcp
from conftest import held_target

posix_only = pytest.mark.skipif(os.name != 'posix', reason='POSIX')
linux_only = pytest.mark.skipif(not (sys.platform.startswith('linux') and hpcp._PATH_FDS), reason='Linux with /proc: O_PATH and /proc/self/fd')
root_only = pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0, reason='needs root')

_RUNS = itertools.count()
_TAIL = 65536  # what the skip check reads by default (-hs)


def write(path, data, mode=None, like=None):
	'''path with data (text or bytes), mode, and the times of like.'''
	path = str(path)
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, 'wb') as handle:
		handle.write(data if isinstance(data, bytes) else data.encode())
	if mode is not None:
		os.chmod(path, mode)
	if like is not None:
		st = os.stat(str(like))
		os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
	return path


def read(path):
	with open(str(path), 'rb') as handle:
		return handle.read()


def mode_of(path):
	return stat.S_IMODE(os.lstat(str(path)).st_mode)


@pytest.fixture
def copy(reset_hpcp_globals, monkeypatch):
	'''copy(src, dest, **how): copy_file of one source to one landing, its folder named by the operator, with the command line's -hs.'''
	monkeypatch.setattr(hpcp, 'HASH_SIZE', _TAIL)
	def run(src, dest, **how):
		monkeypatch.setattr(hpcp, 'NAMED_DESTS', frozenset([os.path.dirname(os.path.abspath(str(dest)))]))
		monkeypatch.setattr(hpcp, 'RUN_ID', 'trees-%d' % next(_RUNS))
		with contextlib.redirect_stdout(io.StringIO()):
			return hpcp.copy_file(str(src), [str(dest)], **how)
	return run


def _once_at(monkeypatch, name, act):
	'''act() runs once, just before hpcp's function name is first called. Returns what tells whether it did.'''
	real, done = getattr(hpcp, name), []
	def first(*args, **kwargs):
		if not done:
			done.append(True)
			act()
		return real(*args, **kwargs)
	monkeypatch.setattr(hpcp, name, first)
	return done


def _user_xattrs(path):
	return {name: os.getxattr(str(path), name) for name in os.listxattr(str(path)) if name.startswith('user.')}


def _needs_xattrs(path):
	try:
		os.setxattr(str(path), 'user.probe', b'1')
		os.removexattr(str(path), 'user.probe')
	except (OSError, AttributeError):
		pytest.skip('no user xattrs here')


def _route():
	if not hpcp._held_route():
		pytest.skip('cp cannot write a held file here')


# ---- the source: one file, from the look to the copy's end

@linux_only
@pytest.mark.parametrize('put', ['link', 'file'])
@pytest.mark.parametrize('case', ['first-copy', 'rewrite', 'beside'])
@pytest.mark.parametrize('content_only', [False, True], ids=['plain', 'content-only'])
def test_a_copy_is_of_the_file_that_was_looked_at(tmp_path, copy, monkeypatch, content_only, case, put):
	# Its content, mode, times and xattrs are the file's the run decided on, whatever is at its path once cp starts.
	_route()
	monkeypatch.setattr(hpcp, 'CONTENT_ONLY', content_only)
	monkeypatch.setattr(hpcp, 'WRITE_BESIDE', case == 'beside')
	src = write(tmp_path / 'src/f', 'the file looked at', 0o644)
	_needs_xattrs(src)
	os.setxattr(src, 'user.mine', b'1')
	other = write(tmp_path / 'other/f', 'another file', 0o600)
	os.setxattr(other, 'user.other', b'1')
	landing = str(tmp_path / 'out/f')
	os.makedirs(os.path.dirname(landing))
	if case != 'first-copy':
		write(landing, 'old', 0o640)
	st = os.stat(src)
	def replaced():
		os.rename(src, src + '.away')
		if put == 'link':
			os.symlink(other, src)
		else:
			os.rename(other, src)
	done = _once_at(monkeypatch, '_can_make_node', replaced)  # asked last before the copy
	copy(src, landing)
	assert done and read(landing) == b'the file looked at' and not hpcp.ERRORS, (read(landing), hpcp.ERRORS)
	if content_only:
		mask = os.umask(0)
		os.umask(mask)
		assert mode_of(landing) == (0o644 & ~mask if case == 'first-copy' else 0o640)
	else:
		assert mode_of(landing) == 0o644 and os.stat(landing).st_mtime_ns == st.st_mtime_ns
		assert _user_xattrs(landing) == {'user.mine': b'1'}


@linux_only
def test_an_identical_landing_is_given_what_the_file_looked_at_has(tmp_path, copy, monkeypatch):
	src = write(tmp_path / 'src/f', 'same', 0o644)
	_needs_xattrs(src)
	os.setxattr(src, 'user.mine', b'1')
	landing = write(tmp_path / 'out/f', 'same', 0o600, like=src)
	inode = os.stat(landing).st_ino
	other = write(tmp_path / 'other', 'same', 0o644, like=src)
	os.setxattr(other, 'user.other', b'1')
	def replaced():
		os.rename(src, src + '.away')
		os.rename(other, src)
	done = _once_at(monkeypatch, '_settle_identical', replaced)
	copy(src, landing)
	assert done and os.stat(landing).st_ino == inode and mode_of(landing) == 0o644 and not hpcp.ERRORS, hpcp.ERRORS
	assert _user_xattrs(landing) == {'user.mine': b'1'}


@linux_only
@pytest.mark.parametrize('case', ['first-copy', 'rewrite', 'identical', 'settled', 'once-cp-runs'])
@pytest.mark.usefixtures('by_cp')
def test_a_source_that_another_client_replaced_is_looked_at_again(tmp_path, copy, monkeypatch, case):
	# On NFS a file renamed over by another client is the old one to every look for as long as the lookup is cached; its open
	# is what meets ESTALE.
	_route()
	src, new = write(tmp_path / 'src/f', 'version one'), write(tmp_path / 'src/new', 'version two, longer')
	landing = str(tmp_path / 'out/f')
	os.makedirs(os.path.dirname(landing))
	if case in ('rewrite', 'identical', 'settled'):
		write(landing, 'old' if case == 'rewrite' else 'version one', like=src)
	inode, stale, armed = os.stat(src).st_ino, [], [True] * (case not in ('settled', 'once-cp-runs'))
	def held(path, *args):
		if not armed or not str(path).startswith('/proc/self/fd/') or (args and args[0] & os.O_PATH) or os.stat(path).st_ino != inode:
			return
		if not stale:
			os.rename(new, src)
		stale.append(path)
		raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), path)
	real_open, real_file = os.open, io.FileIO
	if case == 'settled':
		real_settle = hpcp._settle_identical
		def settle(*args):
			armed.append(True)  # the check has read it; its xattrs are asked for next
			if not stale:
				held('/proc/self/fd/%d' % args[5])
			return real_settle(*args)
		monkeypatch.setattr(hpcp, '_settle_identical', settle)
	monkeypatch.setattr(os, 'open', lambda path, flags, *args, **kwargs: held(path, flags) or real_open(path, flags, *args, **kwargs))
	monkeypatch.setattr(hpcp.io, 'FileIO', lambda path, *args, **kwargs: held(path) or real_file(path, *args, **kwargs))
	real_cp, runs = hpcp.run_command_in_multicmd_with_path_check, []
	def cp(command, *args, **kwargs):
		runs.append(command)
		if case == 'once-cp-runs' and len(runs) == 1:
			armed.append(True)  # it was there when hpcp opened it
			hpcp.ERRORS.append("cp: cannot open '%s' for reading: Stale file handle" % command[-2])
			raise RuntimeError(hpcp.ERRORS[-1])
		return real_cp(command, *args, **kwargs)
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', cp)
	copy(src, landing)
	assert stale and read(landing) == b'version two, longer' and not hpcp.ERRORS, hpcp.ERRORS


@linux_only
def test_a_source_replaced_by_a_fifo_is_not_waited_for(tmp_path, copy, monkeypatch):
	# The skip check reads the file looked at. (A FIFO opened for reading waits for a writer: the read fails here instead.)
	src = write(tmp_path / 'src/f', 'same', 0o644)
	landing = write(tmp_path / 'out/f', 'same', 0o600, like=src)
	def replaced():
		os.rename(src, src + '.away')
		os.mkfifo(src)
	real = open
	def never_the_fifo(path, *args, **kwargs):
		if not isinstance(path, int) and stat.S_ISFIFO(os.stat(path).st_mode):
			raise AssertionError('opened a FIFO')
		return real(path, *args, **kwargs)
	monkeypatch.setattr(hpcp, 'open', never_the_fifo, raising=False)
	done = _once_at(monkeypatch, '_known_identical', replaced)
	copy(src, landing)
	assert done and read(landing) == b'same' and mode_of(landing) == 0o644 and not hpcp.ERRORS, hpcp.ERRORS


@posix_only
def test_content_only_by_name_never_follows_a_link_at_the_source(tmp_path, copy, monkeypatch):
	# Where cp takes names (no held route), it copies what is there when it starts: a link as a link, never what it leads to.
	if sys.platform == 'darwin':
		pytest.skip("macOS's cp knows -P only with -R")
	monkeypatch.setattr(hpcp, '_held_route', lambda: None)
	monkeypatch.setattr(hpcp, 'CONTENT_ONLY', True)
	src = write(tmp_path / 'src/f', 'the file looked at', 0o644)
	other = write(tmp_path / 'other', 'another file', 0o600)
	os.makedirs(str(tmp_path / 'out'))
	def replaced():
		os.rename(src, src + '.away')
		os.symlink(other, src)
	done = _once_at(monkeypatch, '_can_make_node', replaced)
	copy(src, tmp_path / 'out/f')
	assert done and (os.path.islink(str(tmp_path / 'out/f')) or not os.path.lexists(str(tmp_path / 'out/f')) or
		read(tmp_path / 'out/f') != b'another file')


@linux_only
@pytest.mark.usefixtures('by_cp')
def test_an_error_names_the_source_by_its_path(tmp_path, copy, monkeypatch):
	# cp gets the source by a descriptor; what hpcp says of a failure names the file.
	_route()
	src = write(tmp_path / 'src/f', 'x')
	os.makedirs(str(tmp_path / 'out'))
	def cp(command, *args, **kwargs):
		hpcp.ERRORS.append("Command failed: '%s' returned 1: cp: error reading '%s': Input/output error" % (' '.join(command), command[-2]))
		raise RuntimeError(hpcp.ERRORS[-1])
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', cp)
	copy(src, tmp_path / 'out/f')
	assert hpcp.ERRORS and all('/proc/' not in error and src in error for error in hpcp.ERRORS), hpcp.ERRORS


# ---- the landing: the file that was read is the one settled

@linux_only
def test_the_landing_settled_is_the_one_that_was_read(tmp_path, copy, monkeypatch):
	# The file at the landing when it was looked at is not the one the skip check read: it is looked at again, and the run
	# ends with the source's content there.
	src = write(tmp_path / 'src/f', 'the content', 0o755)
	landing = write(tmp_path / 'out/f', 'not the one', 0o600, like=src)
	good = write(tmp_path / 'good', 'the content', 0o600, like=src)
	real, swaps = os.open, []
	def opened(path, flags, *args, **kwargs):
		if path != 'f' or 'dir_fd' not in kwargs or flags & getattr(os, 'O_PATH', 0) or flags & os.O_ACCMODE != os.O_RDONLY or swaps:
			return real(path, flags, *args, **kwargs)
		swaps.append(True)
		os.rename(landing, landing + '.first')
		os.rename(good, landing)
		fd = real(path, flags, *args, **kwargs)
		os.rename(landing, good)
		os.rename(landing + '.first', landing)
		return fd
	monkeypatch.setattr(os, 'open', opened)
	copy(src, landing)
	monkeypatch.setattr(os, 'open', real)
	assert swaps and read(landing) == b'the content' and mode_of(landing) == 0o755 and not hpcp.ERRORS, hpcp.ERRORS


# ---- a root run's rights: a set-ID bit or a capability to a new file, the rest to what the skip check takes for the source's

class _Owned:
	'''A stat with another owner, and group.'''
	def __init__(self, st, uid, gid=None):
		self._st, self.st_uid, self.st_gid = st, uid, st.st_gid if gid is None else gid
	def __getattr__(self, name):
		return getattr(self._st, name)


def _as_root(monkeypatch, owned=None):
	'''The run takes itself for root's (its chowns, all to its own ids, still work). owned: {inode: the uid its looks give, or (uid, gid)}.'''
	monkeypatch.setattr(os, 'geteuid', lambda: 0)
	for name in ('_OWNERS_KEPT', '_OWNERS_GIVEN'):
		monkeypatch.setattr(hpcp, name, {}, raising=False)
	if not owned:
		return
	for name in ('lstat', 'fstat', 'stat'):
		real = getattr(os, name)
		def look(*args, _real=real, **kwargs):
			st = _real(*args, **kwargs)
			owner = owned.get(st.st_ino)
			return st if owner is None else _Owned(st, *(owner if isinstance(owner, tuple) else (owner,)))
		monkeypatch.setattr(os, name, look)


def _pair(tmp_path, mode=0o755, landing_mode=0o755, head=4096):
	'''A source above the skip check's read, and a landing of its size, time and end whose start differs.'''
	src = write(tmp_path / 'src/f', b'S' * head + b'e' * _TAIL, mode)
	landing = write(tmp_path / 'out/f', b'L' * head + b'e' * _TAIL, landing_mode, like=src)
	return src, landing, os.stat(landing).st_ino


@posix_only
@pytest.mark.parametrize('mode', [0o4755, 0o2755, 0o6711])
def test_a_root_run_gives_set_id_bits_to_a_file_it_wrote(tmp_path, copy, monkeypatch, mode):
	src, landing, inode = _pair(tmp_path, mode)
	if mode_of(src) != mode:
		pytest.skip('a set-ID bit does not stay here')
	_as_root(monkeypatch)
	copy(src, landing)
	assert read(landing) == read(src) and mode_of(landing) == mode and os.stat(landing).st_ino != inode and not hpcp.ERRORS, hpcp.ERRORS
	# a rerun finds them the same, and keeps the file
	inode = os.stat(landing).st_ino
	copy(src, landing)
	assert os.stat(landing).st_ino == inode and sorted(os.listdir(str(tmp_path / 'out'))) == ['f']


@posix_only
def test_a_root_run_rewrites_a_set_id_source_s_copy_as_a_new_file(tmp_path, copy, monkeypatch):
	src = write(tmp_path / 'src/f', 'new content', 0o4755)
	landing = write(tmp_path / 'out/f', 'old', 0o4755)
	inode = os.stat(landing).st_ino
	_as_root(monkeypatch)
	copy(src, landing)
	assert read(landing) == b'new content' and mode_of(landing) == 0o4755 and os.stat(landing).st_ino != inode and not hpcp.ERRORS


def _bytes_read():
	'''What this process has read so far, where Linux tells.'''
	with contextlib.suppress(OSError), open('/proc/self/io') as handle:
		return int(handle.readline().split()[1])
	return 0


@posix_only
@pytest.mark.parametrize('whose', ['another-user-s', 'root-s'])
@pytest.mark.parametrize('case', ['looks-the-same', 'compared-whole', 'changed'])
def test_a_root_run_takes_a_copy_for_what_it_looks_like_whoever_it_belongs_to(tmp_path, copy, monkeypatch, case, whose):
	# As 10.05 did. A copy that looks the same (given to another account since, by a chown -R say) gets its source's owner and mode where it
	# stands, and nothing is read but the two ends. One that changed, or that -fh finds changed, is written as any other: in place.
	src, landing, inode = _pair(tmp_path, landing_mode=0o600, head=64 * _TAIL)
	if case == 'changed':
		write(landing, 'old')
	st, uid = os.stat(src), 0 if whose == 'root-s' else os.getuid() + 1
	chowned, real = [], os.chown
	monkeypatch.setattr(os, 'chown', lambda path, uid, gid, **how: chowned.append((uid, gid)) or real(path, uid, gid, **how))
	_as_root(monkeypatch, {inode: uid})
	before = _bytes_read()
	copy(src, landing, full_hash=case == 'compared-whole')
	taken = _bytes_read() - before
	if case == 'looks-the-same':
		assert read(landing)[:1] == b'L' and taken < 4 * _TAIL and chowned == [(st.st_uid, st.st_gid)] * (uid != st.st_uid)
	else:
		assert read(landing) == read(src)
	assert os.stat(landing).st_ino == inode and mode_of(landing) == 0o755 and os.stat(landing).st_mtime_ns == st.st_mtime_ns
	assert sorted(os.listdir(str(tmp_path / 'out'))) == ['f'] and not hpcp.ERRORS, hpcp.ERRORS


@posix_only
@pytest.mark.parametrize('mode', [0o755, 0o4755])
def test_a_rerun_where_the_filesystem_keeps_no_owners_copies_nothing(tmp_path, copy, monkeypatch, mode):
	# A mount that gives every file one owner (vfat, CIFS with uid=): each landing is another user's, on every rerun, and says
	# nothing of whose it is.
	src, landing, inode = _pair(tmp_path, mode)
	real_fstat, real_lstat, mounts = os.fstat, os.lstat, str(tmp_path / 'out')
	_as_root(monkeypatch)
	def shown(st, inside):
		return _Owned(st, os.getuid() + 1) if inside else st
	monkeypatch.setattr(os, 'fstat', lambda fd: shown(real_fstat(fd), stat.S_ISREG(real_fstat(fd).st_mode) and
		os.readlink('/proc/self/fd/%d' % fd).startswith(mounts)) if os.path.isdir('/proc/self/fd') else real_fstat(fd))
	monkeypatch.setattr(os, 'lstat', lambda path, **how: shown(real_lstat(path, **how), 'dir_fd' in how or str(path).startswith(mounts + os.sep)))
	if not os.path.isdir('/proc/self/fd'):
		pytest.skip('no /proc/self/fd to tell the files below the mount by')
	copy(src, landing)
	assert os.stat(landing).st_ino == inode and not hpcp.ERRORS and sorted(os.listdir(mounts)) == ['f'] and read(landing) != read(src), hpcp.ERRORS


@posix_only
def test_a_run_that_is_not_root_s_keeps_and_rewrites_as_before(tmp_path, copy):
	if os.geteuid() == 0:
		pytest.skip('for a user')
	src, landing, inode = _pair(tmp_path, 0o4755)
	copy(src, landing)
	assert os.stat(landing).st_ino == inode and mode_of(landing) == 0o4755 and not hpcp.ERRORS, hpcp.ERRORS
	write(landing, 'old')
	copy(src, landing)
	assert os.stat(landing).st_ino == inode and read(landing) == read(src) and not hpcp.ERRORS, hpcp.ERRORS


@posix_only
def test_what_owners_a_filesystem_keeps_is_asked_once_and_leaves_nothing(tmp_path, monkeypatch):
	monkeypatch.setattr(hpcp, '_OWNERS_KEPT', {})
	made, real = [], hpcp._create
	monkeypatch.setattr(hpcp, '_create', lambda *args: made.append(args[1]) or real(*args))
	dev = os.stat(str(tmp_path)).st_dev
	assert [hpcp._keeps_owner(str(tmp_path), dev, os.geteuid()) for _ in range(3)] == [True] * 3
	assert len(made) == 1 and os.listdir(str(tmp_path)) == []
	if os.geteuid() != 0:
		assert hpcp._keeps_owner(str(tmp_path), dev, os.geteuid() + 1) is False and os.listdir(str(tmp_path)) == []
	# a directory that takes no file: the copy that follows says why, and the next directory of the filesystem is asked
	assert hpcp._keeps_owner(str(tmp_path / 'missing'), -1, 12345) is True and all(key[0] == dev for key in hpcp._OWNERS_KEPT)


def _refused(base, name, flags, mode, opened):
	'''hpcp._create where root makes a file in a folder like /tmp on an export that maps root, and may not open it, as it is another
	user's (Linux's fs.protected_regular).'''
	os.close(os.open(hpcp._at(base, name)[0], flags, mode, **hpcp._fd_of(base)))
	raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), name)


@posix_only
def test_a_file_that_linux_refuses_once_it_is_made_goes_too(tmp_path, monkeypatch):
	_as_root(monkeypatch)
	monkeypatch.setattr(hpcp, '_create', _refused)
	dev = os.stat(str(tmp_path)).st_dev
	# (no server keeps an owner that refuses root itself; whose root's files are there is not known yet, and asked anew each time)
	assert hpcp._keeps_owner(str(tmp_path), dev, 12345) is False and os.listdir(str(tmp_path)) == [] and hpcp._OWNERS_KEPT == {} and hpcp._OWNERS_GIVEN == {dev: None}


# ---- a root run onto a filesystem that keeps no owners: the copy is made, and the exit code speaks of the data

_GNU_CP = '''#!/bin/sh
# cp as root has it where an owner cannot be given: the file is whole, and the exit code 1. (hpcp's own question to cp aside.)
cp "$@" || exit
case " $* " in
	*hpcp-held-probe*|*" --no-preserve=ownership "*) exit 0 ;;
	*" -a"*) echo "cp: failed to preserve ownership" >&2; exit 1 ;;
esac
'''


@pytest.fixture
def no_owners(tmp_path, reset_hpcp_globals, monkeypatch):
	"""no_owners(*paths): the run is root's, paths are another user's, and nothing can be given to that user."""
	if not (sys.platform.startswith('linux') and hpcp.cp_supports_sparse()):
		pytest.skip("GNU cp's options")
	tool = tmp_path / 'tools' / 'cp'
	write(tool, _GNU_CP, 0o755)
	for name, fresh in (('_binPaths', dict(hpcp._binPaths, cp=str(tool))), ('_HELD', [None, None]), ('_SPARSE', [None, False]), ('_NOTED', set()),
			('HASH_SIZE', _TAIL)):
		monkeypatch.setattr(hpcp, name, fresh)
	assert hpcp._bin('cp') == str(tool)
	def given(*paths):
		_as_root(monkeypatch, {os.lstat(str(path)).st_ino: os.getuid() + 1 for path in paths})
		for name in ('chown', 'fchown'):  # (a real root's would go through)
			def refuse(path, uid, gid, _real=getattr(os, name), **how):
				if uid == os.getuid() + 1:
					raise OSError(errno.EPERM, os.strerror(errno.EPERM), path)
				return _real(path, uid, gid, **how)
			monkeypatch.setattr(os, name, refuse)
	return given


@pytest.mark.parametrize('held', [True, False], ids=['held', 'by-name'])
@pytest.mark.parametrize('beside', [False, True], ids=['in-place', 'beside'])
def test_a_root_run_copies_where_no_owner_is_kept(tmp_path, no_owners, monkeypatch, capsys, beside, held):
	for name in ('src/d/f', 'src/d/changed', 'src/d/same'):
		write(tmp_path / name, name)
	os.symlink('f', str(tmp_path / 'src/d/link'))
	os.utime(str(tmp_path / 'src/d/link'), (1_577_934_245,) * 2, follow_symlinks=False)
	os.utime(str(tmp_path / 'src/d'), (1_577_934_245,) * 2)
	write(tmp_path / 'out/d/changed', 'old')
	write(tmp_path / 'out/d/same', 'src/d/same', like=tmp_path / 'src/d/same')
	if not held:
		monkeypatch.setattr(hpcp, '_held_route', lambda: None)
	no_owners(*[tmp_path / name for name in ('src', 'src/d', 'src/d/f', 'src/d/changed', 'src/d/same', 'src/d/link')])
	for _ in range(2):  # (and again, with nothing to copy)
		assert hpcp.hpcp([str(tmp_path / 'src') + '/'], [str(tmp_path / 'out') + '/'], single_thread=True, write_beside=beside) == 0, hpcp.ERRORS
		assert {name: read(tmp_path / 'out/d' / name) for name in ('f', 'changed', 'same')} == {name: b'src/d/' + name.encode() for name in ('f', 'changed', 'same')}
		assert sorted(os.listdir(str(tmp_path / 'out/d'))) == ['changed', 'f', 'link', 'same']
		assert os.stat(str(tmp_path / 'out/d')).st_mtime == os.lstat(str(tmp_path / 'out/d/link')).st_mtime == 1_577_934_245
	assert capsys.readouterr().out.count('Note: a destination does not keep the owners') == 1


@pytest.mark.parametrize('held', [True, False], ids=['held', 'by-name'])
@pytest.mark.parametrize('kept', ['owner', 'nothing'])
def test_a_set_id_program_arrives_without_its_bit_where_the_bit_or_its_owner_cannot_be_given(tmp_path, no_owners, copy, monkeypatch, held, kept):
	# A FAT takes no mode with such a bit (EPERM), from the owner neither.
	src = write(tmp_path / 'src/f', 'program', 0o4755)
	if mode_of(src) != 0o4755:
		pytest.skip('a set-ID bit does not stay here')
	os.makedirs(str(tmp_path / 'out'))
	if not held:
		monkeypatch.setattr(hpcp, '_held_route', lambda: None)
	no_owners(*([] if kept == 'owner' else [src]))
	if kept == 'owner':
		for name in ('chmod', 'fchmod'):
			def refuse(path, mode, _real=getattr(os, name), **how):
				if mode & 0o7000:
					raise PermissionError(errno.EPERM, os.strerror(errno.EPERM), path)
				return _real(path, mode, **how)
			monkeypatch.setattr(os, name, refuse)
	for _ in range(2):
		copy(src, tmp_path / 'out/f')
		inode = os.stat(str(tmp_path / 'out/f')).st_ino
		assert read(tmp_path / 'out/f') == b'program' and mode_of(tmp_path / 'out/f') == 0o755 and not hpcp.ERRORS, hpcp.ERRORS
	copy(src, tmp_path / 'out/f')
	assert os.stat(str(tmp_path / 'out/f')).st_ino == inode


@pytest.mark.parametrize('held', [True, False], ids=['held', 'by-name'])
@pytest.mark.parametrize('mode', [0o644, 0o4755])
@pytest.mark.parametrize('whose', ['another-user-s', 'root-s', 'the-source-s-owner-s', 'an-earlier-run-s'])
def test_only_the_run_s_own_file_is_written_where_a_server_maps_root(tmp_path, no_owners, copy, monkeypatch, whose, mode, held):
	# The server gives what root makes to one user, so such a file at a landing can be this run's own: it is written in place.
	# Any other is still its owner's, who may have it open, and the run cannot give it a mode: root's data would stay open to all.
	src = write(tmp_path / 'src/f', "root's own", mode)
	landing = write(tmp_path / 'out/f', 'theirs', 0o666)
	if not held:
		monkeypatch.setattr(hpcp, '_held_route', lambda: None)
	no_owners(src)
	me = os.getuid()
	theirs = {'another-user-s': me + 2, 'root-s': 0, 'the-source-s-owner-s': (me + 1, os.getgid() + 1), 'an-earlier-run-s': me}[whose]
	if theirs != me:  # (as root, what this test makes is root's)
		_as_root(monkeypatch, {os.stat(landing).st_ino: theirs})
	theirs = theirs != me
	with open(landing) as before:
		copy(src, landing)
		assert before.read() == ('theirs' if theirs else "root's own")
	assert read(landing) == b"root's own" and mode_of(landing) == mode & 0o777 and sorted(os.listdir(str(tmp_path / 'out'))) == ['f'] and not hpcp.ERRORS, hpcp.ERRORS


@pytest.mark.parametrize('whose', ['another-user-s', 'root-s', 'the-source-s-owner-s'])
def test_a_copy_that_looks_the_same_stays_as_it_is_where_a_server_maps_root(tmp_path, no_owners, copy, monkeypatch, whose):
	# Whoever it belongs to: nothing is written to it, and the run can give it nothing.
	src, landing, inode = _pair(tmp_path, 0o600, 0o666)
	no_owners(src)
	_as_root(monkeypatch, {inode: {'another-user-s': os.getuid() + 2, 'root-s': 0, 'the-source-s-owner-s': os.getuid() + 1}[whose]})
	def refuse(path, *args, **how):
		raise PermissionError(errno.EPERM, os.strerror(errno.EPERM), path)
	monkeypatch.setattr(os, 'chmod', refuse)
	copy(src, landing)
	assert os.stat(landing).st_ino == inode and mode_of(landing) == 0o666 and read(landing) != read(src) and not hpcp.ERRORS, hpcp.ERRORS


def _refusing(monkeypatch, inode):
	'''No chmod of the file inode, whatever leads to it: it is another user's.'''
	def refuse(path, mode, _real=os.chmod, **how):
		if os.stat(path, **how).st_ino == inode:
			raise PermissionError(errno.EPERM, os.strerror(errno.EPERM), path)
		return _real(path, mode, **how)
	monkeypatch.setattr(os, 'chmod', refuse)


@pytest.mark.parametrize('whose', ['another-user-s', 'an-earlier-run-s'])
def test_a_move_keeps_its_source_where_the_copy_that_stays_is_another_user_s(tmp_path, no_owners, monkeypatch, capsys, whose):
	# Where a server maps root: the source would go, and its one copy be a file that somebody else can change or remove. What an earlier run
	# put there is the run's own, and the source goes. (10.05 kept every source there.)
	src = write(tmp_path / 'src/f', 'the same', 0o600)
	landing = write(tmp_path / 'out/f', 'the same', 0o644, like=src)
	no_owners(tmp_path / 'src', src)
	if whose == 'another-user-s':
		_as_root(monkeypatch, {os.stat(landing).st_ino: os.getuid() + 2})
		_refusing(monkeypatch, os.stat(landing).st_ino)
	rc = hpcp.hpcp([str(tmp_path / 'src') + '/'], [str(tmp_path / 'out') + '/'], single_thread=True, remove=True, remove_force=True)
	said = capsys.readouterr().err
	if whose == 'another-user-s':
		assert rc == 212 and read(src) == b'the same' and mode_of(landing) == 0o644 and 'cannot be set' in said, said
	else:
		assert rc == 0 and not os.path.exists(src) and mode_of(landing) == 0o600, said
	assert read(landing) == b'the same' and sorted(os.listdir(str(tmp_path / 'out'))) == ['f']


@posix_only
def test_a_copy_that_can_be_given_nothing_is_an_error_where_owners_are_kept(tmp_path, copy, monkeypatch):
	# (10.05 too: an immutable file, a rule of SELinux.)
	src, landing, inode = _pair(tmp_path, landing_mode=0o600)
	_as_root(monkeypatch)
	_refusing(monkeypatch, inode)
	copy(src, landing)
	assert 'cannot be set' in ' '.join(hpcp.ERRORS) and os.stat(landing).st_ino == inode and mode_of(landing) == 0o600, hpcp.ERRORS


def test_a_folder_that_refuses_root_a_file_says_nothing_of_the_next(tmp_path, no_owners, copy, monkeypatch):
	# Whose the run's files are on a server that maps root is learned in the first folder that takes one: an earlier run's are written in place.
	src = write(tmp_path / 'src/f', 'new')
	shut, landing = write(tmp_path / 'shut/f', 'old', 0o666), write(tmp_path / 'out/f', 'old')
	inode, folder, real = os.stat(landing).st_ino, os.stat(os.path.dirname(shut)), hpcp._create
	no_owners(src)
	monkeypatch.setattr(hpcp, '_create', lambda base, *args: (_refused if os.path.samestat(os.stat(base), folder) else real)(base, *args))
	copy(src, shut)
	assert read(shut) == b'old' and hpcp.ERRORS and list(hpcp._OWNERS_GIVEN.values()) == [None], hpcp.ERRORS
	del hpcp.ERRORS[:]
	copy(src, landing)
	assert read(landing) == b'new' and os.stat(landing).st_ino == inode and not hpcp.ERRORS, hpcp.ERRORS


@pytest.mark.usefixtures('by_cp')
def test_a_file_that_an_attempt_has_written_is_not_said_to_be_as_it_was(tmp_path, no_owners, copy, monkeypatch):
	# Its source's owner has it already, so cp -a tries first, as everywhere; and in a folder that is shut to root there nothing takes its place.
	if os.getuid() == 0:
		pytest.skip('for a user: root may remove what cp wrote')
	src = write(tmp_path / 'src/f', 'new')
	landing = write(tmp_path / 'out/f', 'old', 0o666)
	no_owners(src, landing)
	assert hpcp._held_route()  # (asked before no file can be made)
	os.chmod(str(tmp_path / 'out'), 0o555)
	try:
		copy(src, landing)
	finally:
		os.chmod(str(tmp_path / 'out'), 0o755)
	said = ' '.join(hpcp.ERRORS)
	assert read(landing) == b'new' and 'failed to preserve ownership' in said and 'as it is' not in said, said


@pytest.mark.parametrize('whose', ['another-user-s', 'root-s'])
def test_no_data_goes_into_another_s_file_where_a_server_refuses_root_one_beside_it(tmp_path, no_owners, copy, monkeypatch, whose):
	# Whose the run's files would be there cannot be asked, so no file there is taken for one of them.
	src = write(tmp_path / 'src/f', "root's own", 0o600)
	landing = write(tmp_path / 'out/f', 'theirs', 0o666)
	no_owners(src)
	_as_root(monkeypatch, {os.stat(landing).st_ino: 0 if whose == 'root-s' else os.getuid() + 2})
	assert hpcp._held_route()  # (asked before no file can be made)
	monkeypatch.setattr(hpcp, '_create', _refused)
	copy(src, landing)
	assert read(landing) == b'theirs' and mode_of(landing) == 0o666 and 'a root run is another user there' in ' '.join(hpcp.ERRORS), hpcp.ERRORS


@pytest.mark.parametrize('held', [True, False], ids=['held', 'by-name'])
def test_a_user_s_own_old_copy_is_replaced_where_a_server_maps_root(tmp_path, no_owners, copy, monkeypatch, held):
	# It has its source's owner and group, so cp -a tries first, as everywhere. The new file that goes beside it (there because root may not
	# write it, here because it has another name) cannot have them.
	src = write(tmp_path / 'src/f', 'new')
	landing = write(tmp_path / 'out/f', 'old')
	os.link(landing, str(tmp_path / 'other'))
	if not held:
		monkeypatch.setattr(hpcp, '_held_route', lambda: None)
	no_owners(src, landing)
	copy(src, landing)
	assert read(landing) == b'new' and read(tmp_path / 'other') == b'old' and sorted(os.listdir(str(tmp_path / 'out'))) == ['f'] and not hpcp.ERRORS, hpcp.ERRORS


def test_a_read_only_directory_takes_its_files_where_a_server_maps_root(tmp_path, no_owners):
	# (Root is a user like any other there, as this test's is: it makes nothing in a 0555 directory of its own.)
	below, landing = tmp_path / 'src/d/sub', tmp_path / 'out/d/sub'
	source = write(below / 'f', 'one')
	os.symlink('f', str(below / 'link'))
	shut = [str(below), str(tmp_path / 'src/d')]
	for path in shut:
		os.chmod(path, 0o555)
	no_owners(tmp_path / 'src', source, below / 'link', *shut)
	try:
		for text in ('one', 'one', 'two'):  # (and again, with nothing to copy and with a change)
			write(source, text)
			assert hpcp.hpcp([str(tmp_path / 'src') + '/'], [str(tmp_path / 'out') + '/'], single_thread=True) == 0, hpcp.ERRORS
			assert read(landing / 'f') == text.encode() and sorted(os.listdir(str(landing))) == ['f', 'link']
			assert mode_of(landing) == mode_of(tmp_path / 'out/d') == 0o555
			hpcp._OWNERS_KEPT.clear()  # (each run asks for itself)
			hpcp._OWNERS_GIVEN.clear()
	finally:
		for path in reversed(shut + [str(landing), str(tmp_path / 'out/d')]):
			with contextlib.suppress(OSError):
				os.chmod(path, 0o755)


@posix_only
def test_a_root_run_asks_nothing_for_a_landing_that_has_the_owner(tmp_path, copy, monkeypatch):
	src = write(tmp_path / 'src/f', 'new')
	landing = write(tmp_path / 'out/f', 'old')
	_as_root(monkeypatch)
	monkeypatch.setattr(hpcp, '_keeps_owner', lambda *args: pytest.fail('asked'))
	copy(src, landing)
	assert read(landing) == b'new' and not hpcp.ERRORS, hpcp.ERRORS


# ---- times a second or more apart

@pytest.mark.parametrize('apart, fat, wanted', [
	# One time on a FAT alone, where the end is compared as before; else the whole content says. Two seconds are none's step.
	(1.0, False, 'whole'), (1.0, True, 'end'), (1.9, False, 'whole'), (1.9, True, 'end'), (2.0, False, 'whole'), (2.0, True, 'whole'),
	# Less than a second: a filesystem that keeps whole seconds, or a tool that writes them.
	(0.9, False, 'end'), (0, False, 'end'), (2.1, True, 'copied'), (3.0, False, 'copied')])
def test_what_a_copy_a_little_older_than_its_source_is(tmp_path, copy, monkeypatch, apart, fat, wanted):
	monkeypatch.setattr(hpcp, '_keeps_even_seconds_only', lambda path, dev: fat, raising=False)
	compared, real = [], hpcp._same_contents
	monkeypatch.setattr(hpcp, '_same_contents', lambda *args: compared.append(args) or real(*args))
	src, landing, inode = _pair(tmp_path)
	then = 1_700_000_000 * 10**9
	os.utime(src, ns=(then + int(apart * 10) * 10**8,) * 2)
	os.utime(landing, ns=(then, then))
	copy(src, landing)
	assert (read(landing) == read(src)) is (wanted != 'end') and bool(compared) is (wanted == 'whole') and not hpcp.ERRORS, hpcp.ERRORS
	assert os.stat(landing).st_mtime_ns == os.stat(src).st_mtime_ns
	# one that holds the source's content is left where it is, and is read whole once: it has its source's time then
	with open(landing, 'r+b') as handle:
		handle.write(b'S')
	os.utime(landing, ns=(then, then))
	del compared[:]
	for _ in range(2):
		copy(src, landing)
		assert os.stat(landing).st_ino == inode
	assert len(compared) == (wanted == 'whole')


@pytest.mark.parametrize('flags', [['-s'], ['-j', '2']], ids=['serial', 'pool'])
@pytest.mark.parametrize('move', [False, True], ids=['copy', 'move'])
def test_a_source_written_anew_a_second_later_is_copied(tmp_path, flags, move):
	new, old = b'S' * 4096 + b'e' * _TAIL, b'L' * 4096 + b'e' * _TAIL
	for name, later in (('one', 1), ('two', 2)):
		os.utime(write(tmp_path / 'src' / name, new), (1_700_000_000 + later,) * 2)
		os.utime(write(tmp_path / 'out' / name, old), (1_700_000_000,) * 2)
	task = subprocess.run([sys.executable, hpcp.__file__, 'src/', '-d', 'out/'] + flags + (['-rf'] if move else []), cwd=str(tmp_path),
		stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
	assert task.returncode == 0 and [read(tmp_path / 'out' / name) for name in ('one', 'two')] == [new, new], task.stdout
	assert (tmp_path / 'src').exists() is not move


@linux_only
def test_a_fat_is_told_by_its_type(tmp_path, monkeypatch):
	dev = os.stat(str(tmp_path)).st_dev
	monkeypatch.setattr(hpcp, '_MOUNT_TYPES', {})
	assert hpcp._keeps_even_seconds_only(str(tmp_path), dev) is False
	monkeypatch.setattr(hpcp, '_MOUNT_TYPES', {(os.major(dev), os.minor(dev)): 'vfat'})
	assert hpcp._keeps_even_seconds_only(str(tmp_path), dev) is True


_CAPABILITY = struct.pack('<IIIII', 0x02000001, 1 << 13, 0, 0, 0)


@linux_only
@root_only
@pytest.mark.parametrize('identical', [True, False], ids=['identical', 'changed'])
def test_a_root_run_gives_a_capability_to_a_file_it_wrote(tmp_path, copy, identical):
	src, landing, inode = _pair(tmp_path)
	try:
		os.setxattr(src, 'security.capability', _CAPABILITY)
	except OSError as e:
		pytest.skip('no file capabilities here (%s)' % e)
	if not identical:
		write(landing, 'old')
	copy(src, landing)
	assert read(landing) == read(src) and os.stat(landing).st_ino != inode and not hpcp.ERRORS, hpcp.ERRORS
	assert os.getxattr(landing, 'security.capability') == _CAPABILITY
	inode = os.stat(landing).st_ino
	copy(src, landing)
	assert os.stat(landing).st_ino == inode and not hpcp.ERRORS, hpcp.ERRORS


@linux_only
@root_only
@pytest.mark.parametrize('changed', [False, True], ids=['looks-the-same', 'changed'])
@pytest.mark.parametrize('uid', [0, 1000, 1001], ids=['root-s', 'the-source-owner-s', 'another-s'])
def test_a_root_run_gives_the_file_that_is_there_to_its_source_s_owner(tmp_path, copy, uid, changed):
	src, landing, inode = _pair(tmp_path)
	if changed:
		write(landing, 'old')
	os.chown(src, 1000, 1000)
	os.chown(landing, uid, uid)
	copy(src, landing)
	st = os.stat(landing)
	assert (st.st_ino, st.st_uid, st.st_gid) == (inode, 1000, 1000) and (read(landing) == read(src)) is changed and not hpcp.ERRORS, hpcp.ERRORS


@linux_only
@root_only
def test_a_root_rerun_takes_back_copies_that_were_given_away(tmp_path):
	# The command line: a tree deployed, its copies given to another account, and deployed again.
	for name, size in (('small', 10), ('large', 3 * _TAIL)):
		write(tmp_path / 'app' / name, name.encode() * size)
	assert _run(tmp_path, 'app/', '-d', 'www/', '-j', '2').returncode == 0
	inodes = {name: os.stat(str(tmp_path / 'www' / name)).st_ino for name in ('small', 'large')}
	for name in inodes:
		os.chown(str(tmp_path / 'www' / name), 1001, 1001)
	done = _run(tmp_path, 'app/', '-d', 'www/', '-j', '2')
	assert done.returncode == 0, done.stdout[-2000:]
	for name in inodes:
		st = os.stat(str(tmp_path / 'www' / name))
		assert (st.st_ino, st.st_uid, st.st_gid) == (inodes[name], 0, 0), name


# ---- -co beside: the new file is as private as the old one while it is written

@posix_only
@pytest.mark.usefixtures('by_cp')
def test_a_content_only_rewrite_beside_starts_private(tmp_path, copy, monkeypatch):
	monkeypatch.setattr(hpcp, 'CONTENT_ONLY', True)
	monkeypatch.setattr(hpcp, 'WRITE_BESIDE', True)
	_route()
	src = write(tmp_path / 'src/f', 'new content', 0o644)
	landing = write(tmp_path / 'out/f', 'old', 0o600)
	modes, real = [], hpcp.run_command_in_multicmd_with_path_check
	def cp(command, *args, **kwargs):
		modes.append(stat.S_IMODE(os.stat(held_target(command[-1])).st_mode))  # (by its path: on macOS the stat of /dev/fd/N has the mode of the open)
		return real(command, *args, **kwargs)
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', cp)
	copy(src, landing)
	assert modes == [0o600] and mode_of(landing) == 0o600 and read(landing) == b'new content' and not hpcp.ERRORS, (modes, hpcp.ERRORS)


# ---- a source that is no file any more: hpcp says so, and cp is not asked

@posix_only
@pytest.mark.parametrize('now', ['directory', 'gone', 'gone-then-directory'])
def test_a_source_that_is_no_file_any_more_is_not_given_to_cp(tmp_path, copy, monkeypatch, now):
	src = str(tmp_path / 'src/f')
	os.makedirs(os.path.dirname(src))
	os.makedirs(str(tmp_path / 'out'))
	write(tmp_path / 'elsewhere/x', 'not listed')
	if now == 'directory':
		os.rename(str(tmp_path / 'elsewhere'), src)
	ran = []
	real = hpcp.run_command_in_multicmd_with_path_check
	def cp(command, *args, **kwargs):
		ran.append(command)
		return real(command, *args, **kwargs)
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', cp)
	if now == 'gone-then-directory':  # after the look
		_once_at(monkeypatch, '_landing_of', lambda: os.rename(str(tmp_path / 'elsewhere'), src))
	copy(src, tmp_path / 'out/f')
	assert ran == [] and not os.path.lexists(str(tmp_path / 'out/f'))
	assert len(hpcp.ERRORS) == 1 and hpcp.ERRORS[0].startswith('Copy failed: cannot copy %s (' % src) and hpcp.get_rc_from_error() == 190, hpcp.ERRORS


# ---- a directory has its owner and mode before its xattrs, and without them where they cannot be given

def _sync(src, dest):
	'''The sync and the finish of one directory; what was printed.'''
	with contextlib.redirect_stdout(io.StringIO()) as printed:
		hpcp.sync_directory_metadata(str(src), [str(dest)])
	return printed.getvalue()


def _xattr_calls(monkeypatch, **replaced):
	'''Linux's xattr calls as hpcp takes them, some replaced.'''
	calls = dict(zip(('listxattr', 'getxattr', 'setxattr', 'removexattr'), hpcp._XATTRS))
	calls.update(replaced)
	monkeypatch.setattr(hpcp, '_XATTRS', tuple(calls[name] for name in ('listxattr', 'getxattr', 'setxattr', 'removexattr')))


@linux_only
def test_a_directory_whose_xattrs_do_not_fit_has_its_mode_and_times(tmp_path, reset_hpcp_globals, monkeypatch):
	src = tmp_path / 'src'
	src.mkdir()
	_needs_xattrs(src)
	os.setxattr(str(src), 'user.big', b'1')
	os.chmod(str(src), 0o700)
	os.utime(str(src), (1000000000, 1000000000))
	def no_room(path, name, value, **how):
		raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), path)
	_xattr_calls(monkeypatch, setxattr=no_room)
	_sync(src, tmp_path / 'out')
	st = os.stat(str(tmp_path / 'out'))
	assert stat.S_IMODE(st.st_mode) == 0o700 and st.st_mtime == 1000000000
	assert len(hpcp.ERRORS) == 1 and hpcp.ERRORS[0].startswith('Directory sync error: %s to %s: ' % (src, tmp_path / 'out')), hpcp.ERRORS
	assert '/proc/' not in hpcp.ERRORS[0] and hpcp.get_rc_from_error() == 193


# user::rwx user:1000:r-x group::--- mask::r-x other::---: what a private directory shared with one user has. Its mode is 0750.
_SHARED = struct.pack('<I', 2) + b''.join(struct.pack('<HHI', *entry) for entry in
	[(0x01, 7, 0xffffffff), (0x02, 5, 1000), (0x04, 0, 0xffffffff), (0x10, 5, 0xffffffff), (0x20, 0, 0xffffffff)])


def _shared_directory(path):
	path.mkdir()
	try:
		os.setxattr(str(path), 'system.posix_acl_access', _SHARED)
	except OSError as e:
		pytest.skip('no POSIX ACLs here (%s)' % e)
	assert mode_of(path) == 0o750
	return path


@linux_only
def test_a_directory_s_acl_that_cannot_go_with_it_gives_its_group_nothing_more(tmp_path, reset_hpcp_globals, monkeypatch):
	src = _shared_directory(tmp_path / 'src')
	real = os.setxattr
	def without_acls(path, name, value, **how):
		if name.startswith(('system.posix_acl', 'trusted.SGI_ACL')):  # (the second is XFS's own name for it, which root sees)
			raise OSError(errno.EOPNOTSUPP, os.strerror(errno.EOPNOTSUPP), path)
		return real(path, name, value, **how)
	_xattr_calls(monkeypatch, setxattr=without_acls)
	modes, real_chmod, real_fchmod = [], os.chmod, os.fchmod
	monkeypatch.setattr(os, 'chmod', lambda path, mode, **how: modes.append(mode) or real_chmod(path, mode, **how))
	monkeypatch.setattr(os, 'fchmod', lambda fd, mode: modes.append(mode) or real_fchmod(fd, mode))
	said = _sync(src, tmp_path / 'out')
	assert mode_of(tmp_path / 'out') == 0o700 and not [mode for mode in modes if mode & 0o070] and not hpcp.ERRORS, (modes, hpcp.ERRORS)
	assert 'takes no POSIX ACLs' in said
	# a rerun finds it so, and sets nothing
	del modes[:]
	_sync(src, tmp_path / 'out')
	assert modes == [] and mode_of(tmp_path / 'out') == 0o700


@linux_only
def test_a_directory_s_acl_goes_with_it_and_a_rerun_sets_nothing(tmp_path, reset_hpcp_globals, monkeypatch):
	src = _shared_directory(tmp_path / 'src')
	said = _sync(src, tmp_path / 'out')
	assert os.getxattr(str(tmp_path / 'out'), 'system.posix_acl_access') == _SHARED and mode_of(tmp_path / 'out') == 0o750
	assert 'takes no POSIX ACLs' not in said and not hpcp.ERRORS, hpcp.ERRORS
	# (counted: a file's times move in the kernel's ticks, 1 to 4 ms, and two changes within one leave the same ctime)
	changes, real_chmod, real_fchmod = [], os.chmod, os.fchmod
	_xattr_calls(monkeypatch, setxattr=lambda *args, **how: changes.append(args), removexattr=lambda *args, **how: changes.append(args))
	monkeypatch.setattr(os, 'chmod', lambda path, mode, **how: changes.append(mode) or real_chmod(path, mode, **how))
	monkeypatch.setattr(os, 'fchmod', lambda fd, mode: changes.append(mode) or real_fchmod(fd, mode))
	_sync(src, tmp_path / 'out')
	assert changes == [] and not hpcp.ERRORS, (changes, hpcp.ERRORS)


@pytest.fixture
def unlisted(tmp_path, monkeypatch):
	"""tmp_path/src as on CentOS 7's tmpfs (kernel 3.10): listxattr leaves the POSIX ACLs out, and getxattr gives them. Returns what was
	asked by name."""
	asked, real_list, real_get = [], os.listxattr, os.getxattr
	source = os.path.realpath(str(tmp_path / 'src'))
	def listed(path, **how):
		where = os.path.realpath('/proc/self/fd/%d' % path if isinstance(path, int) else path)
		return [name for name in real_list(path, **how) if 'posix_acl' not in name or not where.startswith(source)]
	def get(path, name, **how):
		if 'posix_acl' in name:
			asked.append(name)
		return real_get(path, name, **how)
	monkeypatch.setattr(os, 'listxattr', listed)
	_xattr_calls(monkeypatch, listxattr=listed, getxattr=get)
	monkeypatch.setattr(hpcp, '_ACLS_UNLISTED', True)
	monkeypatch.setattr(hpcp, '_mount_type', lambda dev: 'tmpfs')
	return asked


@linux_only
def test_a_directory_s_acls_go_with_it_from_a_tmpfs_that_does_not_name_them(tmp_path, reset_hpcp_globals, unlisted):
	# (To 10.06 the copy had neither, and its group what is the ACL's mask in the mode.)
	src = _shared_directory(tmp_path / 'src')
	os.setxattr(str(src), 'system.posix_acl_default', _SHARED)
	for _ in range(2):
		said = _sync(src, tmp_path / 'out')
		assert [os.getxattr(str(tmp_path / 'out'), name) for name in ('system.posix_acl_access', 'system.posix_acl_default')] == [_SHARED, _SHARED]
		assert mode_of(tmp_path / 'out') == 0o750 and 'takes no POSIX ACLs' not in said and not hpcp.ERRORS, hpcp.ERRORS


@linux_only
@pytest.mark.parametrize('content', [b'same', b'other'], ids=['rerun', 'rewrite'])
def test_a_file_keeps_an_acl_that_its_source_s_filesystem_does_not_name(tmp_path, copy, unlisted, content):
	# (cp -a gave it to the first copy; to 10.06 the rerun, or the rewrite, then took it off as a stale one.)
	src = write(tmp_path / 'src' / 'f', b'same')
	try:
		os.setxattr(src, 'system.posix_acl_access', _SHARED)
	except OSError as e:
		pytest.skip('no POSIX ACLs here (%s)' % e)
	out = tmp_path / 'out' / 'f'
	os.makedirs(str(out.parent))
	copy(src, out)
	if not any(name == 'system.posix_acl_access' for name in _real_names(out)):
		pytest.skip('cp here carries no ACL')
	if content == b'other':  # (a source that is written again is no rerun: its copy is rewritten, and the skip check settles nothing)
		write(src, content)
	copy(src, out)
	assert read(out) == content and os.getxattr(str(out), 'system.posix_acl_access') == _SHARED and not hpcp.ERRORS, hpcp.ERRORS


def _real_names(path):
	"""The names of path's ACLs, asked one by one."""
	found = []
	for name in ('system.posix_acl_access', 'system.posix_acl_default'):
		with contextlib.suppress(OSError):
			os.getxattr(str(path), name)
			found.append(name)
	return found


@linux_only
@pytest.mark.parametrize('kernel, holds, calls', [(True, 'tmpfs', 4), (True, 'xfs', 0), (False, 'tmpfs', 0)], ids=['3.10-tmpfs', '3.10-xfs', 'newer'])
def test_only_an_old_kernel_s_tmpfs_is_asked_for_acls_by_name(tmp_path, reset_hpcp_globals, unlisted, monkeypatch, kernel, holds, calls):
	# (two for the source and, on such a tmpfs as the destination, two for the copy)
	monkeypatch.setattr(hpcp, '_ACLS_UNLISTED', kernel)
	monkeypatch.setattr(hpcp, '_mount_type', lambda dev: holds)
	folders = [tmp_path / 'src' / ('d%d' % number) for number in range(20)]
	for folder in folders:
		folder.mkdir(parents=True)
	for _ in range(2):
		del unlisted[:]
		for folder in folders:
			_sync(folder, tmp_path / 'out' / folder.name)
		assert len(unlisted) == calls * len(folders)


@pytest.fixture
def unnamed(tmp_path, monkeypatch):
	"""All below tmp_path as on CentOS 7's tmpfs, the destinations too. Returns the names that a run set, and with a '-' those it removed."""
	changes, real_list, real_set, real_remove = [], os.listxattr, os.setxattr, os.removexattr
	below = os.path.realpath(str(tmp_path))
	def listed(path, **how):
		where = os.path.realpath('/proc/self/fd/%d' % path if isinstance(path, int) else path)
		return [name for name in real_list(path, **how) if 'posix_acl' not in name or not where.startswith(below)]
	monkeypatch.setattr(os, 'listxattr', listed)
	_xattr_calls(monkeypatch, listxattr=listed, setxattr=lambda path, name, value, **how: changes.append(name) or real_set(path, name, value, **how),
		removexattr=lambda path, name, **how: changes.append('-' + name) or real_remove(path, name, **how))
	monkeypatch.setattr(hpcp, '_ACLS_UNLISTED', True)
	monkeypatch.setattr(hpcp, '_mount_type', lambda dev: 'tmpfs')
	return changes


@linux_only
def test_a_directory_on_a_tmpfs_destination_that_names_no_acls_has_its_list_kept_and_taken_off(tmp_path, reset_hpcp_globals, unnamed):
	# (To 10.06 each rerun set the list again, and one taken off the source stayed on the copy.)
	src = _shared_directory(tmp_path / 'src')
	said = _sync(src, tmp_path / 'out')
	assert mode_of(tmp_path / 'out') == 0o750 and 'takes no POSIX ACLs' not in said and not hpcp.ERRORS, (said, hpcp.ERRORS)
	del unnamed[:]
	_sync(src, tmp_path / 'out')
	assert unnamed == [] and os.getxattr(str(tmp_path / 'out'), 'system.posix_acl_access') == _SHARED
	os.removexattr(str(src), 'system.posix_acl_access')
	_sync(src, tmp_path / 'out')
	assert _real_names(tmp_path / 'out') == [] and not hpcp.ERRORS, (unnamed, hpcp.ERRORS)


@linux_only
@pytest.mark.parametrize('content', [b'same', b'other'], ids=['rerun', 'rewrite'])
def test_a_file_on_a_tmpfs_destination_that_names_no_acls_keeps_its_list_or_loses_it(tmp_path, copy, unnamed, content):
	# (What its source has, a rerun sets no second time; what its source has no longer, the rerun or the rewrite takes off.)
	src = write(tmp_path / 'src' / 'f', b'same')
	try:
		os.setxattr(src, 'system.posix_acl_access', _SHARED)
	except OSError as e:
		pytest.skip('no POSIX ACLs here (%s)' % e)
	out = tmp_path / 'out' / 'f'
	os.makedirs(str(out.parent))
	copy(src, out)
	if _real_names(out) != ['system.posix_acl_access']:
		pytest.skip('cp here carries no ACL')
	del unnamed[:]
	copy(src, out)
	assert unnamed == [] and not hpcp.ERRORS, (unnamed, hpcp.ERRORS)
	os.removexattr(src, 'system.posix_acl_access')
	if content != b'same':  # (a source that is written again is no rerun: its copy is rewritten, and the skip check settles nothing)
		write(src, content)
	copy(src, out)
	assert read(out) == content and _real_names(out) == [] and not hpcp.ERRORS, (unnamed, hpcp.ERRORS)


@linux_only
def test_acls_go_from_the_tmpfs_that_is_here(tmp_path, reset_hpcp_globals):
	'''With this kernel's own answers: on CentOS 7 its tmpfs does not name them.'''
	if not (os.path.isdir('/dev/shm') and os.access('/dev/shm', os.W_OK)):
		pytest.skip('no /dev/shm here')
	above = type(tmp_path)(tempfile.mkdtemp(prefix='hpcp-acl-', dir='/dev/shm'))
	try:
		src = _shared_directory(above / 'src')
		_sync(src, tmp_path / 'out')
		assert _real_names(tmp_path / 'out') == ['system.posix_acl_access'] and mode_of(tmp_path / 'out') == 0o750
		assert os.getxattr(str(tmp_path / 'out'), 'system.posix_acl_access') == _SHARED and not hpcp.ERRORS, hpcp.ERRORS
	finally:
		shutil.rmtree(str(above))


# ---- links

def _links(links, **options):
	with contextlib.redirect_stdout(io.StringIO()):
		return hpcp.create_sym_links(links, **options)


@posix_only
def test_a_link_is_made_without_a_look_at_its_target(tmp_path, reset_hpcp_globals, monkeypatch):
	# (a target on a mount that does not answer would hold the run)
	os.makedirs(str(tmp_path / 'src'))
	os.makedirs(str(tmp_path / 'out'))
	os.symlink('../far/away', str(tmp_path / 'src/l'))
	os.symlink('/far/away', str(tmp_path / 'src/m'))
	looked = []
	for name in ('stat', 'lstat', 'access'):
		real = getattr(os, name)
		def look(path, *args, _real=real, **kwargs):
			if 'far' in str(path):
				looked.append(path)
			return _real(path, *args, **kwargs)
		monkeypatch.setattr(os, name, look)
	_links({str(tmp_path / 'src' / name): [str(tmp_path / 'out' / name)] for name in 'lm'})
	assert [os.readlink(str(tmp_path / 'out' / name)) for name in 'lm'] == ['../far/away', '/far/away']
	assert looked == [] and not hpcp.ERRORS, (looked, hpcp.ERRORS)


@linux_only
@pytest.mark.parametrize('content_only', [False, True], ids=['plain', 'content-only'])
def test_a_link_has_its_source_s_times(tmp_path, reset_hpcp_globals, monkeypatch, content_only):
	monkeypatch.setattr(hpcp, 'CONTENT_ONLY', content_only)
	os.makedirs(str(tmp_path / 'src'))
	target = write(tmp_path / 'target', 'x')
	os.utime(target, (900000000, 900000000))
	link = str(tmp_path / 'src/l')
	os.symlink(target, link)
	os.utime(link, (1000000000, 1000000001), follow_symlinks=False)
	os.makedirs(str(tmp_path / 'out'))
	for _ in range(2):  # a first copy and a rerun
		_links({link: [str(tmp_path / 'out/l')]})
		st = os.lstat(str(tmp_path / 'out/l'))
		assert stat.S_ISLNK(st.st_mode) and (st.st_mtime == 1000000001) is not content_only
	assert os.stat(target).st_mtime == 900000000 and not hpcp.ERRORS, hpcp.ERRORS


@linux_only
def test_what_stands_at_a_new_link_s_name_is_left_as_it_is(tmp_path, reset_hpcp_globals, monkeypatch):
	link, other = str(tmp_path / 'l'), write(tmp_path / 'other', 'x', 0o600)
	os.symlink('nowhere', link)
	before = os.stat(other)
	hpcp._settle_link(str(tmp_path), 'other', link, os.lstat(link))
	hpcp._settle_link(str(tmp_path), 'missing', link, os.lstat(link))
	after = os.stat(other)
	assert (after.st_mtime_ns, after.st_uid, after.st_ctime_ns) == (before.st_mtime_ns, before.st_uid, before.st_ctime_ns)


@linux_only
@root_only
def test_a_root_run_gives_a_link_its_source_s_owner(tmp_path, reset_hpcp_globals):
	os.makedirs(str(tmp_path / 'src'))
	os.makedirs(str(tmp_path / 'out'))
	target = write(tmp_path / 'target', 'x')
	link = str(tmp_path / 'src/l')
	os.symlink(target, link)
	os.lchown(link, 1000, 1001)
	_links({link: [str(tmp_path / 'out/l')]})
	st = os.lstat(str(tmp_path / 'out/l'))
	assert (st.st_uid, st.st_gid) == (1000, 1001) and os.stat(target).st_uid == 0 and not hpcp.ERRORS


# ---- a destination that is a link (-d): one answer to where it leads

@linux_only
def test_where_a_named_link_leads_is_asked_once(tmp_path, reset_hpcp_globals, monkeypatch):
	first, second = write(tmp_path / 'first', '1'), write(tmp_path / 'second', '2')
	dest = str(tmp_path / 'dest')
	os.symlink(first, dest)
	def retargeted():
		os.unlink(dest)
		os.symlink(second, dest)
	looks = []
	for name in ('stat', 'open'):
		real = getattr(os, name)
		def look(path, *args, _real=real, **kwargs):
			result = _real(path, *args, **kwargs)
			if path == dest:
				looks.append(_real)
				if len(looks) == 1:
					retargeted()
			return result
		monkeypatch.setattr(os, name, look)
	assert hpcp._landing_path(dest) == (os.path.realpath(first), True) and len(looks) == 1


@posix_only
@pytest.mark.parametrize('why, text', [(errno.EACCES, 'cannot be followed'), (errno.EIO, 'cannot be followed'), (errno.ENOENT, 'does not exist')])
def test_a_named_link_that_cannot_be_followed_keeps_what_is_there(tmp_path, copy, monkeypatch, why, text):
	if why == errno.ENOENT and not hpcp._PATH_FDS:
		pytest.skip('by path, a link that leads nowhere is resolved, and this one leads to a file')
	target, src = write(tmp_path / 'target', 'theirs'), write(tmp_path / 'src', 'mine')
	dest = str(tmp_path / 'dest')
	os.symlink(target, dest)
	for name in ('stat', 'open'):
		real = getattr(os, name)
		def refused(path, *args, _real=real, **kwargs):
			if path == dest:
				raise OSError(why, os.strerror(why), path)
			return _real(path, *args, **kwargs)
		monkeypatch.setattr(os, name, refused)
	monkeypatch.setattr(hpcp, 'NAMED_DESTS', frozenset([dest]))
	with contextlib.redirect_stdout(io.StringIO()):
		hpcp.copy_file(src, [dest])
	assert os.readlink(dest) == target and read(target) == b'theirs'
	assert len(hpcp.ERRORS) == 1 and text in hpcp.ERRORS[0] and hpcp.get_rc_from_error() == 190, hpcp.ERRORS


def _run(tmp_path, *words):
	return subprocess.run([sys.executable, hpcp.__file__] + [str(word) for word in words], cwd=str(tmp_path), stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT, timeout=120)


@linux_only
@pytest.mark.parametrize('flags', [[], ['-co'], ['-wb'], ['-rf']], ids=['plain', 'content-only', 'beside', 'move'])
def test_a_named_link_that_leads_to_a_pipe_stays(tmp_path, flags):
	# A pipe has no path to be written at, and the link is the operator's: neither is a landing.
	src = write(tmp_path / 'src', 'x')
	os.symlink('/proc/self/fd/1', str(tmp_path / 'out'))
	done = _run(tmp_path, src, '-d', 'out', *flags)
	assert os.readlink(str(tmp_path / 'out')) == '/proc/self/fd/1' and read(src) == b'x' and done.returncode in (190, 212), done.stdout[-2000:]
	assert b'is a link to /proc/self/fd/1, which leads to something without a path' in done.stdout, done.stdout[-2000:]


@linux_only
@pytest.mark.parametrize('named', ['out', '/proc/self/fd/7'], ids=['by-a-link', 'itself'])
@pytest.mark.parametrize('flags', [[], ['-s'], ['-rf']], ids=['pool', 'serial', 'move'])
def test_a_descriptor_that_is_named_is_the_run_s_own(tmp_path, flags, named):
	# A pool's worker has descriptors of its own (forkserver, the default from 3.14 on): its 7 is another file.
	os.symlink('/proc/self/fd/7', str(tmp_path / 'out'))
	for opened, code, content in (('7> kept', (0,), b'x' * 100), ('7>&1', (190, 212), b'x' * 100)):
		src = write(tmp_path / 'src', b'x' * 100)
		done = subprocess.run(['sh', '-c', 'exec "$@" ' + opened, 'sh', sys.executable, hpcp.__file__, src, '-d', named] + flags, cwd=str(tmp_path),
			stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
		assert done.returncode in code and read(tmp_path / 'kept') == content, done.stdout[-2000:]
		assert os.readlink(str(tmp_path / 'out')) == '/proc/self/fd/7'
		assert os.path.exists(src) is (code != (0,) or flags != ['-rf'])


@linux_only
def test_a_named_link_that_leads_to_a_removed_file_stays(tmp_path, copy, monkeypatch):
	src, dest = write(tmp_path / 'src', 'x'), str(tmp_path / 'dest')
	with open(write(tmp_path / 'removed', ''), 'wb') as handle:
		os.unlink(str(tmp_path / 'removed'))
		os.symlink('/proc/self/fd/%d' % handle.fileno(), dest)
		monkeypatch.setattr(hpcp, 'NAMED_DESTS', frozenset([dest]))
		with contextlib.redirect_stdout(io.StringIO()):
			hpcp.copy_file(src, [dest])
	assert os.path.islink(dest) and sorted(os.listdir(str(tmp_path))) == ['dest', 'src'] and hpcp.get_rc_from_error() == 190, hpcp.ERRORS


# ---- -lt: a tracked tree's directories are as private as at the source

@posix_only
@pytest.mark.parametrize('flags', [['-s'], ['-j', '2']], ids=['serial', 'parallel'])
def test_a_tracked_tree_has_its_directories_modes_and_times(tmp_path, flags):
	write(tmp_path / 'data/private/tree/sub/f', 'x', 0o644)
	for name, mode in (('data/private/tree/sub', 0o750), ('data/private/tree', 0o711), ('data/private', 0o700)):
		os.chmod(str(tmp_path / name), mode)
		os.utime(str(tmp_path / name), (1000000000, 1000000000))
	os.makedirs(str(tmp_path / 'data/src'))
	os.symlink('../private/tree', str(tmp_path / 'data/src/l'))
	os.makedirs(str(tmp_path / 'backup'))
	done = subprocess.run([sys.executable, hpcp.__file__, 'data/src', '-d', 'backup/', '-lt'] + flags, cwd=str(tmp_path), stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT, timeout=120)
	assert done.returncode == 0 and read(tmp_path / 'backup/src/l/sub/f') == b'x', done.stdout[-2000:]
	for name, mode in (('private', 0o700), ('private/tree', 0o711), ('private/tree/sub', 0o750)):
		st = os.stat(str(tmp_path / 'backup' / name))
		assert (stat.S_IMODE(st.st_mode), st.st_mtime) == (mode, 1000000000), name


@posix_only
def test_a_tracked_file_s_directories_are_as_private_as_at_the_source(tmp_path):
	write(tmp_path / 'data/private/f', 'x', 0o644)
	os.chmod(str(tmp_path / 'data/private'), 0o700)
	os.makedirs(str(tmp_path / 'data/src'))
	os.symlink('../private/f', str(tmp_path / 'data/src/l'))
	for flags, mode in ((['-nds'], None), ([], 0o700)):
		out = tmp_path / ('backup%d' % len(flags))
		out.mkdir()
		done = subprocess.run([sys.executable, hpcp.__file__, 'data/src', '-d', str(out) + '/', '-lt'] + flags, cwd=str(tmp_path), stdout=subprocess.PIPE,
			stderr=subprocess.STDOUT, timeout=120)
		assert done.returncode == 0 and read(out / 'src/l') == b'x', done.stdout[-2000:]
		assert mode is None or mode_of(out / 'private') == mode


# ---- a FIFO the operator named (-d) is theirs, whatever becomes of the copy into it

@posix_only
@pytest.mark.parametrize('flags', [[], ['-co'], ['-s']], ids=['plain', 'content-only', 'serial'])
def test_a_fifo_whose_reader_leaves_stays_a_fifo(tmp_path, flags):
	# The reader takes a part and goes: the copy failed, is not tried again (nobody reads), and the FIFO stays.
	src, feed = write(tmp_path / 'src', b'x' * (1 << 20)), str(tmp_path / 'feed')
	os.mkfifo(feed)
	inode = os.lstat(feed).st_ino
	reader = subprocess.Popen([sys.executable, '-c', 'import sys; open(sys.argv[1], "rb", 0).read(10)', feed])
	try:
		done = subprocess.run([sys.executable, hpcp.__file__, src, '-d', feed] + flags, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
	finally:
		reader.kill()
		reader.wait()
	st = os.lstat(feed)
	assert stat.S_ISFIFO(st.st_mode) and st.st_ino == inode and done.returncode == 190, done.stdout[-2000:]
	assert done.stdout.count(b'Copy failed: ') >= 1 and b'/proc/' not in done.stdout, done.stdout[-2000:]


@posix_only
@pytest.mark.parametrize('through_link', [False, True], ids=['named', 'through-a-link'])
@pytest.mark.parametrize('flags', [[], ['-co'], ['-wb']], ids=['plain', 'content-only', 'beside'])
def test_a_fifo_that_is_written_keeps_its_own_owner_mode_and_times(tmp_path, flags, through_link):
	# What the copy writes is the feed's; the node is the operator's, for the next writer and reader too.
	src, feed = write(tmp_path / 'src', b'x' * 1000, 0o640), str(tmp_path / 'feed')
	if os.geteuid() == 0:
		os.chown(src, 1000, 1000)
	os.mkfifo(feed)
	os.chmod(feed, 0o622)
	os.symlink(feed, str(tmp_path / 'link'))
	before = os.lstat(feed)
	with open(str(tmp_path / 'got'), 'wb') as got:
		reader = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdout.buffer.write(open(sys.argv[1], "rb").read())', feed], stdout=got)
	try:
		done = _run(tmp_path, src, '-d', 'link' if through_link else feed, *flags)
		reader.wait(60)
	finally:
		reader.kill()
		reader.wait()
	st = os.lstat(feed)
	assert done.returncode == 0 and read(tmp_path / 'got') == b'x' * 1000, done.stdout[-2000:]
	assert (st.st_ino, st.st_mode, st.st_uid, st.st_gid) == (before.st_ino, before.st_mode, before.st_uid, before.st_gid)
	assert os.path.islink(str(tmp_path / 'link'))


@posix_only
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'content-only'])
def test_a_fifo_that_cannot_be_opened_is_not_replaced(tmp_path, flags):
	if os.geteuid() == 0:
		pytest.skip('root opens it')
	src, feed = write(tmp_path / 'src', 'x'), str(tmp_path / 'feed')
	os.mkfifo(feed)
	os.chmod(feed, 0o400)
	inode = os.lstat(feed).st_ino
	done = _run(tmp_path, src, '-d', feed, *flags)
	assert os.lstat(feed).st_ino == inode and stat.S_ISFIFO(os.lstat(feed).st_mode) and done.returncode == 190, done.stdout[-2000:]


# ---- a listed file is copied from the directory it was listed in

def _listed_copy(monkeypatch, src, out, before, route):
	'''src listed, then before(), then its files copied to out as a pool's job does it or as -s does.'''
	src, out = str(src) + os.sep, str(out) + os.sep
	os.makedirs(out, exist_ok=True)
	monkeypatch.setattr(hpcp, 'NAMED_DESTS', frozenset([out.rstrip(os.sep)]))
	monkeypatch.setattr(hpcp, 'RUN_ID', 'trees-%d' % next(_RUNS))
	with contextlib.redirect_stdout(io.StringIO()):
		files = hpcp.get_file_list(src, parallel_file_listing=False)[0]
		before()
		if route == 'pool':
			hpcp.copy_files_bulk_batch(list(hpcp.get_copy_file_job_iter([(src, [out], files)])))
		else:
			hpcp.copy_files_serial_batch([(src, [out])])


_ROUTES = pytest.mark.parametrize('route', ['pool', 'serial'])


@linux_only
@_ROUTES
@pytest.mark.parametrize('leads', ['outside', 'inside'])
def test_a_file_is_not_copied_through_a_link_put_in_its_directory_s_place(tmp_path, reset_hpcp_globals, monkeypatch, route, leads):
	write(tmp_path / 'src/d/f', 'listed')
	write(tmp_path / 'src/e/g', 'beside')
	other = tmp_path / ('elsewhere' if leads == 'outside' else 'src/e')
	def replaced():
		write(other / 'f', 'not from there')
		os.rename(str(tmp_path / 'src/d'), str(tmp_path / 'd.away'))
		os.symlink(str(other), str(tmp_path / 'src/d'))
	_listed_copy(monkeypatch, tmp_path / 'src', tmp_path / 'out', replaced, route)
	assert not os.path.lexists(str(tmp_path / 'out/d/f')) and read(tmp_path / 'out/e/g') == b'beside'
	assert len(hpcp.ERRORS) == 1 and hpcp.ERRORS[0].startswith('Copy failed: cannot copy %s (' % (tmp_path / 'src/d/f')), hpcp.ERRORS
	assert hpcp.get_rc_from_error() == 190


@linux_only
@_ROUTES
@pytest.mark.parametrize('hash_size', [_TAIL, 0], ids=['compared', 'by-size-and-time'])
def test_a_copy_that_is_there_is_not_settled_through_a_link_put_in_its_directory_s_place(tmp_path, reset_hpcp_globals, monkeypatch, route, hash_size):
	# The file the link leads to looks the same as the copy: that gives the copy neither its mode nor anything else.
	monkeypatch.setattr(hpcp, 'HASH_SIZE', hash_size)
	write(tmp_path / 'src/d/f', 'listed')
	landing = write(tmp_path / 'out/d/f', 'the same', 0o644)
	other = write(tmp_path / 'elsewhere/f', 'the same', 0o600, like=landing)
	def replaced():
		os.rename(str(tmp_path / 'src/d'), str(tmp_path / 'd.away'))
		os.symlink(os.path.dirname(other), str(tmp_path / 'src/d'))
	_listed_copy(monkeypatch, tmp_path / 'src', tmp_path / 'out', replaced, route)
	assert mode_of(landing) == 0o644 and read(landing) == b'the same'
	assert len(hpcp.ERRORS) == 1 and hpcp.ERRORS[0].startswith('Copy failed: cannot copy %s (' % (tmp_path / 'src/d/f')), hpcp.ERRORS


@linux_only
@_ROUTES
def test_a_listed_file_no_descriptor_is_to_be_had_for_is_copied_by_its_path(tmp_path, reset_hpcp_globals, monkeypatch, route):
	src = write(tmp_path / 'src/d/f', 'listed')
	real, refused = os.open, []
	def full(path, flags, *args, **kwargs):
		if path == src and flags & os.O_PATH:
			refused.append(path)
			raise OSError(errno.ENFILE, os.strerror(errno.ENFILE), path)
		return real(path, flags, *args, **kwargs)
	monkeypatch.setattr(os, 'open', full)
	_listed_copy(monkeypatch, tmp_path / 'src', tmp_path / 'out', lambda: None, route)
	assert refused and read(tmp_path / 'out/d/f') == b'listed' and not hpcp.ERRORS, hpcp.ERRORS


@linux_only
def test_a_move_keeps_a_source_whose_directory_was_replaced(tmp_path, reset_hpcp_globals, monkeypatch):
	write(tmp_path / 'src/d/f', 'listed')
	write(tmp_path / 'elsewhere/f', 'not from there')
	def replaced():
		os.rename(str(tmp_path / 'src/d'), str(tmp_path / 'd.away'))
		os.symlink(str(tmp_path / 'elsewhere'), str(tmp_path / 'src/d'))
	done = _once_at(monkeypatch, 'copy_file', replaced)
	with contextlib.redirect_stdout(io.StringIO()):
		rc = hpcp.hpcp([str(tmp_path / 'src') + os.sep], dest_paths=[str(tmp_path / 'out') + os.sep], single_thread=True, max_workers=1, remove=True,
			remove_force=True)
	assert done and rc != 0 and not os.path.lexists(str(tmp_path / 'out/d/f')), hpcp.ERRORS
	assert read(tmp_path / 'elsewhere/f') == b'not from there' and read(tmp_path / 'd.away/f') == b'listed' and os.path.islink(str(tmp_path / 'src/d'))


@linux_only
@_ROUTES
def test_a_listed_file_that_became_a_node_or_a_directory_is_not_copied(tmp_path, reset_hpcp_globals, monkeypatch, route):
	for name in ('fifo', 'directory'):
		write(tmp_path / 'src' / name, 'listed')
	def replaced():
		for name in ('fifo', 'directory'):
			os.unlink(str(tmp_path / 'src' / name))
		os.mkfifo(str(tmp_path / 'src/fifo'))
		write(tmp_path / 'src/directory/x', 'not listed')
	_listed_copy(monkeypatch, tmp_path / 'src', tmp_path / 'out', replaced, route)
	assert os.listdir(str(tmp_path / 'out')) == [] and len(hpcp.ERRORS) == 2 and hpcp.get_rc_from_error() == 190, hpcp.ERRORS


@posix_only
@pytest.mark.parametrize('through', ['file', 'link-above'])
def test_a_listed_directory_that_became_a_file_is_not_copied(tmp_path, reset_hpcp_globals, through):
	write(tmp_path / 'src/a/b/f', 'listed')
	write(tmp_path / 'elsewhere/b', 'not listed')
	src, out = str(tmp_path / 'src') + os.sep, str(tmp_path / 'out') + os.sep
	with contextlib.redirect_stdout(io.StringIO()):
		hpcp.get_file_list(src, parallel_file_listing=False)
		os.rename(str(tmp_path / 'src/a'), str(tmp_path / 'a.away'))
		if through == 'file':
			os.makedirs(str(tmp_path / 'src/a'))
			os.rename(str(tmp_path / 'elsewhere/b'), str(tmp_path / 'src/a/b'))
		else:
			os.symlink(str(tmp_path / 'elsewhere'), str(tmp_path / 'src/a'))
		hpcp.sync_directories_serial_batch([(src, [out])])
	assert not os.path.lexists(str(tmp_path / 'out/a/b')), os.listdir(str(tmp_path / 'out/a'))
	assert 'Directory sync error: %s is no longer a directory' % (tmp_path / 'src/a/b') in hpcp.ERRORS and hpcp.get_rc_from_error() == 193


_ODD_NAMES = [b'line\nend', b'not-utf8-\xff', b'x (deleted)', b' blanks ', b'd (deleted)/f']


@linux_only
@_ROUTES
def test_every_other_listed_file_is_copied(tmp_path, reset_hpcp_globals, monkeypatch, route):
	# Odd names; a root that is a link, as named; a file replaced within its directory between the listing and the copy, or
	# renamed or removed between the look and the copy.
	_route()
	real_root = tmp_path / 'real'
	for name in _ODD_NAMES:
		write(os.path.join(os.fsencode(str(real_root)), name).decode('utf-8', 'surrogateescape'), 'odd')
	for name in ('replaced', 'rotated', 'removed'):
		write(real_root / 'd' / name, name)
	os.symlink('real', str(tmp_path / 'ln'))
	def replaced():
		write(real_root / 'd/.new', 'replaced, later')
		os.rename(str(real_root / 'd/.new'), str(real_root / 'd/replaced'))
	real, moved = hpcp._as_listed, []
	def moving(fd, st, listed):
		name = os.path.basename(listed[2])
		if name == 'rotated':
			os.rename(str(real_root / 'd/rotated'), str(real_root / 'd/rotated.1'))
		elif name == 'removed':
			os.unlink(str(real_root / 'd/removed'))
		moved.append(name)
		return real(fd, st, listed)
	monkeypatch.setattr(hpcp, '_as_listed', moving)
	_listed_copy(monkeypatch, tmp_path / 'ln', tmp_path / 'out', replaced, route)
	assert not hpcp.ERRORS and {'rotated', 'removed'} <= set(moved), hpcp.ERRORS
	for name in _ODD_NAMES:
		assert read(os.path.join(os.fsencode(str(tmp_path / 'out')), name).decode('utf-8', 'surrogateescape')) == b'odd', name
	assert read(tmp_path / 'out/d/replaced') == b'replaced, later'
	assert read(tmp_path / 'out/d/rotated') == b'rotated' and read(tmp_path / 'out/d/removed') == b'removed'


@linux_only
@_ROUTES
@pytest.mark.parametrize('answer', ['another-case', 'too-long'])
def test_a_directory_the_kernel_names_otherwise_is_asked_by_what_it_is(tmp_path, reset_hpcp_globals, monkeypatch, route, answer):
	write(tmp_path / 'src/Dir/f', 'listed')
	real, asked = os.readlink, []
	def readlink(path, *args, **kwargs):
		found = real(path, *args, **kwargs)
		if str(path).startswith('/proc/self/fd/') and found.endswith('/src/Dir/f'):
			asked.append(path)
			if answer == 'too-long':
				raise OSError(errno.ENAMETOOLONG, os.strerror(errno.ENAMETOOLONG), path)
			return found.replace('/Dir/', '/DIR/')
		return found
	monkeypatch.setattr(os, 'readlink', readlink)
	_listed_copy(monkeypatch, tmp_path / 'src', tmp_path / 'out', lambda: None, route)
	assert asked and read(tmp_path / 'out/Dir/f') == b'listed' and not hpcp.ERRORS, hpcp.ERRORS


@linux_only
def test_a_rerun_asks_once_where_a_file_lies(tmp_path, reset_hpcp_globals, monkeypatch):
	for name in 'abc':
		write(tmp_path / 'src/d' / name, name)
	_listed_copy(monkeypatch, tmp_path / 'src', tmp_path / 'out', lambda: None, 'serial')
	hpcp._get_file_list_cache.clear()
	real, asked = os.readlink, []
	monkeypatch.setattr(os, 'readlink', lambda path, *args, **kwargs: asked.append(path) or real(path, *args, **kwargs))
	_listed_copy(monkeypatch, tmp_path / 'src', tmp_path / 'out', lambda: None, 'serial')
	assert len(asked) == 4 and not hpcp.ERRORS, asked  # the root, and each file: of /proc, no file server hears of it
