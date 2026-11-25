'''hpcp 9.98, what -co keeps on macOS (the design of docs/limitations.md's four macOS -co entries of 9.97): the names that
belong to the content follow it from the source, and every other name and the ACL stay the old file's, in place, beside and
(with nothing to keep) on a first copy; and the group a new file takes by itself (macOS and the BSDs: the directory's;
Linux: a set-group-ID directory's). Each test fails on 9.97 (v9.97) unless it says it guards what 9.97 already gets right.
Every swap is forced in this process, at the call it is timed by. The macOS tests make every xattr with libc's own setxattr,
never hpcp's calls.'''
import contextlib
import errno
import io
import itertools
import os
import stat
import subprocess
import sys
import time

import pytest

import hpcp

mac = pytest.mark.skipif(sys.platform != 'darwin', reason="macOS: its cp, its xattr calls and ACLs")
linux = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux: a new file takes a set-group-ID directory\'s group')
not_root = pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='root may give any group')
root_only = pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0, reason='needs root to make another user\'s files')

_RUNS = itertools.count()
FORK, FINDER, QUARANTINE, ENCODING = ('com.apple.ResourceFork', 'com.apple.FinderInfo', 'com.apple.quarantine',
	'com.apple.TextEncoding')
TAGS = 'com.apple.metadata:_kMDItemUserTags'
SRC_FINDER = bytes.fromhex('5445585474747874' + '00' * 24)  # type TEXT, creator ttxt
OLD_FINDER = bytes.fromhex('4f4c44204f4c4420' + '00' * 23 + 'ff')
# What a -co rewrite of the fixture (_fixture) leaves: the source's names that belong to the content, the old file's others.
SIGNATURE = 'com.apple.cs.CodeSignature'  # where codesign keeps a script's signature: content, beyond Apple's table
CONTENT = {FINDER: SRC_FINDER, FORK: b'SOURCE-FORK', ENCODING: b'utf-8;134217984', QUARANTINE: b'0083;6565a000;Safari;SRC',
	'org.example.sum#C': b'sum-of-NEW', SIGNATURE: b'signed-NEW'}
OLD_OWN = {TAGS: b'OLD-TAG', 'org.example.old': b'old-own', 'org.example.both': b'old-both'}
SRC_OWN = {TAGS: b'SRC-TAG', 'org.example.src': b'src-own', 'org.example.both': b'src-both'}
OLD_CONTENT = {FINDER: OLD_FINDER, FORK: b'OLD-FORK-LONGER-THAN-SOURCE', ENCODING: b'macintosh;0',
	QUARANTINE: b'0083;11110000;Mail;OLD', 'org.example.sum#C': b'sum-of-OLD-OLD', SIGNATURE: b'signed-OLD-OLD'}
OLD_ACL, SRC_ACL = 'everyone allow readextattr', 'everyone allow readsecurity'


def write(path, text, mode=None):
	path = str(path)
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, 'w') as handle:
		handle.write(text)
	if mode is not None:
		os.chmod(path, mode)
	return path


def read(path):
	with open(str(path)) as handle:
		return handle.read()


def _setx(path, name, value):
	'''Give path the xattr name with value, by libc's setxattr (not hpcp's calls; on a file without one, so a resource fork
	is whole).'''
	import ctypes
	libc = ctypes.CDLL(None, use_errno=True)
	libc.setxattr.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int)
	if libc.setxattr(os.fsencode(path), name.encode(), value, len(value), 0, 0) == -1:
		number = ctypes.get_errno()
		raise OSError(number, os.strerror(number), path)


def _names(path):
	'''{name: value} of path's xattrs (its link's own, never followed).'''
	return {name: hpcp._mac_getxattr(path, name, follow_symlinks=False) for name in hpcp._mac_listxattr(path, follow_symlinks=False)}


def _acl(path):
	'''path's ACL entries without their numbers, as ls -le lists them ('group:everyone allow readextattr' as 'everyone allow
	readextattr').'''
	lines = subprocess.run(['ls', '-led', path], stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout.splitlines()[1:]
	return [line.split(': ', 1)[1].replace('group:', '', 1) for line in lines]


def _add_acl(path, entry):
	subprocess.run(['chmod', '+a', entry, path], check=True)


def _fixture(root, source_names=None, old_names=None):
	'''A source root/x (NEW, mode 0604) and an old landing root/out/x (OLD-OLD, mode 0640), each with names of the content and
	of the file, and an ACL entry of its own (mk.sh of the design's runs). (source, landing).'''
	src, dest = write(os.path.join(root, 'x'), 'NEW', 0o604), write(os.path.join(root, 'out', 'x'), 'OLD-OLD', 0o640)
	for path, names in ((src, dict(CONTENT, **SRC_OWN) if source_names is None else source_names),
			(dest, dict(OLD_CONTENT, **OLD_OWN) if old_names is None else old_names)):
		for name, value in names.items():
			_setx(path, name, value)
	_add_acl(src, SRC_ACL)
	_add_acl(dest, OLD_ACL)
	return src, dest


@pytest.fixture
def root(tmp_path):
	'''The test's directory by its real path (macOS's temporary directory is below /var, a link to /private/var).'''
	return os.path.realpath(str(tmp_path))


@pytest.fixture
def fresh(monkeypatch, reset_hpcp_globals):
	'''Each test asks cp anew (the held route).'''
	monkeypatch.setattr(hpcp, '_binPaths', {})
	monkeypatch.setattr(hpcp, '_badOverrides', {})
	monkeypatch.setattr(hpcp, '_SPARSE', [None, False])
	monkeypatch.setattr(hpcp, '_HELD', [None, None])
	hpcp.check_path.cache_clear()
	yield hpcp
	hpcp.check_path.cache_clear()


def _copy(monkeypatch, src, dest, beside=False, content_only=True, named=None, results=None):
	'''copy_file of src to the landing dest in a run of its own, -co (content_only) and -wb (beside) as asked; named: the
	directory the operator named (dest's own by default). The run's errors; results: a list that gets copy_file's return.'''
	monkeypatch.setattr(hpcp, 'CONTENT_ONLY', content_only)
	monkeypatch.setattr(hpcp, 'WRITE_BESIDE', beside)
	monkeypatch.setattr(hpcp, 'NAMED_DESTS', frozenset([named or os.path.dirname(dest)]))
	monkeypatch.setattr(hpcp, 'RUN_ID', '998co-%d' % next(_RUNS))
	monkeypatch.setattr(hpcp, 'NAMED_IDS', hpcp._named_ids(hpcp.NAMED_DESTS))
	with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
		result = hpcp.copy_file(src, [dest])
	if results is not None:
		results.append(result)
	return list(hpcp.ERRORS)


def _temporaries(directory):
	return [name for name in os.listdir(directory) if name.startswith('.hpcp_tmp_')]


# ---- the routes

@mac
@pytest.mark.parametrize('route', ['in-place', 'beside', 'other-name', 'in-place-by-name', 'beside-by-name'])
def test_998_co_a_rewrite_keeps_the_file_s_names_and_takes_the_content_s(root, fresh, monkeypatch, route):
	# 9.97: in place every name became the source's (its Finder tag in, the old file's out); beside (-wb, or a file with other
	# names) none of the old file's names or ACL came, and the source's names did. Now the same in every route: the names
	# that belong to the content (resource fork, FinderInfo, quarantine, TextEncoding, a #C name) are the source's, the
	# others and the ACL the old file's. By name: cp makes or writes the file by its name where it fails the held-file
	# question (cp -f by name there, as 9.97; the carry then puts the old file's names back).
	src, dest = _fixture(root)
	inode = os.lstat(dest).st_ino
	if route == 'other-name':
		os.link(dest, dest + '.other')
	if route.endswith('-by-name'):
		monkeypatch.setattr(hpcp, '_held_route', lambda: None)
	errors = _copy(monkeypatch, src, dest, beside=route.startswith('beside'))
	assert not errors, errors
	assert read(dest) == 'NEW' and _temporaries(os.path.dirname(dest)) == []
	assert _names(dest) == dict(CONTENT, **OLD_OWN)
	assert _acl(dest) == [OLD_ACL] and stat.S_IMODE(os.lstat(dest).st_mode) == 0o640
	assert (os.lstat(dest).st_ino == inode) == route.startswith('in-place')
	if route == 'other-name':
		assert read(dest + '.other') == 'OLD-OLD' and _names(dest + '.other') == dict(OLD_CONTENT, **OLD_OWN)


@mac
@pytest.mark.parametrize('route', ['held', 'by-name'])
def test_998_co_a_first_copy_takes_the_names_of_the_content(root, fresh, monkeypatch, route):
	# A first copy (nothing to keep) takes the source's names that belong to the content, quarantine included, and none of
	# the file's (Finder tags, a program's names) nor its ACL, as Linux gives a first copy no user.* xattr; 9.97 gave it every
	# name of the source's. [by-name] guards 9.97's: cp makes the file by name (no held route) and copies them all.
	src, dest = _fixture(root)
	os.unlink(dest)
	if route == 'by-name':
		monkeypatch.setattr(hpcp, '_held_route', lambda: None)
	errors = _copy(monkeypatch, src, dest)
	assert not errors, errors
	assert read(dest) == 'NEW' and _acl(dest) == []
	assert _names(dest) == (CONTENT if route == 'held' else dict(CONTENT, **SRC_OWN))


@mac
@pytest.mark.parametrize('beside', [False, True], ids=['in-place', 'beside'])
def test_998_co_a_name_of_the_content_the_source_lacks_goes(root, fresh, monkeypatch, beside):
	# The source has no resource fork, quarantine, TextEncoding or signature: the old file's go with its old content (9.97 in place kept
	# the old quarantine mark, as cp -f does, and gave the source's other names), its other names stay.
	source = dict((name, value) for name, value in dict(CONTENT, **SRC_OWN).items() if name not in (FORK, QUARANTINE, ENCODING, SIGNATURE))
	src, dest = _fixture(root, source_names=source)
	errors = _copy(monkeypatch, src, dest, beside=beside)
	assert not errors, errors
	assert _names(dest) == dict(OLD_OWN, **{FINDER: SRC_FINDER, 'org.example.sum#C': b'sum-of-NEW'})


@mac
@pytest.mark.parametrize('beside', [False, True], ids=['in-place', 'beside'])
def test_998_co_a_resource_fork_follows_the_content(root, fresh, monkeypatch, beside):
	# The fork is a stream of the content: x (old fork, a shorter source fork), y (no old fork) and z (an old fork, the source
	# none) end with the source's, whole. Guards what 9.97 gets right (cp -f copied the fork); 9.97's first build of the carry
	# left x 'OLD-FORKORK' beside, and z's old fork.
	cases = {'x': ('OLD-FORK-LONGER', 'SRC-FORK'), 'y': (None, 'SRC-FORK-Y'), 'z': ('OLD-FORK-Z', None)}
	for name, (old, new) in cases.items():
		write(os.path.join(root, name), 'new ' + name)
		write(os.path.join(root, 'out', name), 'old')
		if new:
			_setx(os.path.join(root, name), FORK, new.encode())
		if old:
			_setx(os.path.join(root, 'out', name), FORK, old.encode())
		errors = _copy(monkeypatch, os.path.join(root, name), os.path.join(root, 'out', name), beside=beside)
		assert not errors, errors
		assert _names(os.path.join(root, 'out', name)) == ({FORK: new.encode()} if new else {}), name


@mac
def test_998_a_plain_rerun_sets_a_resource_fork_whole(root, fresh, monkeypatch):
	# Not -co: a rerun of an identical file whose landing has a longer fork settles it (_settle_identical). macOS's setxattr
	# writes a fork from position 0 and keeps what lay past the value: 9.90 to 9.97 left 'SOURCE-FORK-AT-THE-LANDING'.
	src = write(os.path.join(root, 'x'), 'NEW')
	_setx(src, FORK, b'SOURCE-FORK')
	dest = os.path.join(root, 'out', 'x')
	assert not _copy(monkeypatch, src, dest, content_only=False)
	with open(dest + '/..namedfork/rsrc', 'wb') as fork:
		fork.write(b'LONGER-FORK-AT-THE-LANDING')
	st = os.lstat(src)
	os.utime(dest, ns=(st.st_atime_ns, st.st_mtime_ns))
	inode = os.lstat(dest).st_ino
	cps, results, real = [], [], hpcp.run_command_in_multicmd_with_path_check
	def counting(command, *args, **kwargs):
		if os.path.basename(command[0]) == 'cp':
			cps.append(command)
		return real(command, *args, **kwargs)
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', counting)
	assert not _copy(monkeypatch, src, dest, content_only=False, results=results)
	assert os.lstat(dest).st_ino == inode  # settled in place, not copied again:
	assert not cps and results[0][0] == 0, (cps, results)  # no cp ran, and no bytes were copied
	assert _names(dest)[FORK] == b'SOURCE-FORK'


# ---- beside: the old file read through its descriptor

@mac
@pytest.mark.parametrize('at', ['_mac_open_old', '_co_carry', '_carry_over'])
def test_998_co_beside_reads_the_old_file_through_what_the_door_holds(root, fresh, monkeypatch, at):
	# 9.97's final review (F2): its first build of the carry read the old file's xattrs and ACL by its full path, so a
	# directory on the way swapped for a link as they were read gave the new file another file's (an ACL 'everyone allow
	# read,write' too). The old file is opened by its name in the directory the door holds: swapped at its open, at the carry's
	# read, or at the carry itself, the new file gets the old file's own tag and no ACL, and the other file is untouched.
	src = write(os.path.join(root, 'src', 'd', 'x'), 'new content')
	old = write(os.path.join(root, 'real', 'd', 'x'), 'old', 0o600)
	_setx(old, 'org.example.tag', b'mine')
	evil = write(os.path.join(root, 'evil', 'x'), 'evil', 0o644)
	_setx(evil, 'org.example.evil', b'theirs')
	_add_acl(evil, 'everyone allow read,write')
	swapped = []
	real = getattr(hpcp, at)

	def swap_then_call(*args, **kwargs):
		if not swapped:
			swapped.append(args[0])
			os.rename(os.path.join(root, 'real', 'd'), os.path.join(root, 'real', 'd.away'))
			os.symlink(os.path.join(root, 'evil'), os.path.join(root, 'real', 'd'))
		return real(*args, **kwargs)
	monkeypatch.setattr(hpcp, at, swap_then_call)
	errors = _copy(monkeypatch, src, old, beside=True, named=os.path.join(root, 'real'))
	monkeypatch.undo()
	assert swapped and not errors, (swapped, errors)
	kept = os.path.join(root, 'real', 'd.away', 'x')
	assert read(kept) == 'new content' and _names(kept) == {'org.example.tag': b'mine'} and _acl(kept) == []
	assert stat.S_IMODE(os.lstat(kept).st_mode) == 0o600
	assert read(evil) == 'evil' and _names(evil) == {'org.example.evil': b'theirs'} and _acl(evil) == ['everyone allow read,write']


@mac
def test_998_co_beside_looks_again_where_the_old_file_changed_at_its_open(root, fresh, monkeypatch):
	# Another file put at the old file's name between hpcp's look and its open (a user who can write the directory): what
	# opened is not what the look saw (device, inode, type), so the landing is looked at again and the file there now is the
	# one whose names and mode the new file gets, never one file's names with another's mode.
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD', 0o600)
	_setx(dest, 'org.example.tag', b'looked-at')
	other = write(os.path.join(root, 'out', 'other'), 'OTHER', 0o640)
	_setx(other, 'org.example.tag', b'put-there')
	real = hpcp._mac_open_old
	swapped = []

	def swap_then_open(base, name, st):
		if not swapped:
			swapped.append(name)
			os.rename(other, dest)
		return real(base, name, st)
	monkeypatch.setattr(hpcp, '_mac_open_old', swap_then_open)
	errors = _copy(monkeypatch, src, dest, beside=True)
	assert swapped and not errors, errors
	assert read(dest) == 'NEW' and _names(dest) == {'org.example.tag': b'put-there'}
	assert stat.S_IMODE(os.lstat(dest).st_mode) == 0o640


@mac
@not_root
@pytest.mark.parametrize('mode', [0o200, 0o000])
def test_998_co_beside_keeps_an_old_file_whose_mode_gives_its_owner_no_read(root, fresh, monkeypatch, mode):
	# macOS reads a file's xattr names only with read permission, through any descriptor: the runner's own 0200 or 0000 file
	# cannot tell hpcp whether it has names to carry, and keeps its old copy (190), as a file whose metadata cannot be
	# carried. 9.97 completed it and dropped the old file's names and ACL. (A design call waiting on the user; chmod u+r
	# completes it.)
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD')
	if mode:
		_setx(dest, 'org.example.tag', b'mine')
	os.chmod(dest, mode)
	try:
		errors = _copy(monkeypatch, src, dest, beside=True)
	finally:
		os.chmod(dest, 0o600)
	assert read(dest) == 'OLD-OLD' and _temporaries(os.path.dirname(dest)) == []
	# (A 0000 file does not open for writing either: no word on what the default would do.)
	hint = '; without -wb it would be written in place' if mode else ''
	assert any(error.startswith('Copy failed') and error.endswith('leaving %s as it is: -wb writes beside it; its xattrs cannot be '
		'read without read permission%s' % (dest, hint)) for error in errors), errors
	assert _names(dest) == ({'org.example.tag': b'mine'} if mode else {})


@mac
@pytest.mark.parametrize('mode', [0o200, 0o000], ids=['0200', '0000'])
def test_998_co_a_fifo_source_replaces_an_old_file_whose_mode_gives_its_owner_no_read(root, fresh, monkeypatch, mode):
	# A FIFO (or device) source is made anew by cp -a and is given none of the old file's names or ACL, so an old file that may
	# not be read has nothing to lose: it is replaced and the copy completes, as in 9.97. (The first 9.98 build refused it, 190:
	# "no regular file, which cp makes anew; its xattrs cannot be read without read permission".)
	src = os.path.join(root, 'x')
	os.mkfifo(src)
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD')
	_setx(dest, 'org.example.tag', b'mine')
	os.chmod(dest, mode)
	errors = _copy(monkeypatch, src, dest)
	assert not errors, errors
	st = os.lstat(dest)
	assert stat.S_ISFIFO(st.st_mode) and stat.S_IMODE(st.st_mode) == mode and _temporaries(os.path.dirname(dest)) == []


@mac
@not_root
def test_998_co_an_unreadable_old_file_with_other_names_gets_a_new_file_of_the_runner_s(root, fresh, monkeypatch):
	# A 0000 file with another name goes beside by default; its names cannot be read, so its metadata is not carried, and its
	# other name keeps the old content (the rule for a file whose metadata cannot be carried). 9.97 gave it the old mode.
	src = write(os.path.join(root, 'x'), 'NEW', 0o644)
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD')
	os.link(dest, dest + '.other')
	os.chmod(dest, 0)
	try:
		errors = _copy(monkeypatch, src, dest)
	finally:
		os.chmod(dest + '.other', 0o600)
	assert not errors, errors
	assert read(dest) == 'NEW' and stat.S_IMODE(os.lstat(dest).st_mode) == 0o644 and read(dest + '.other') == 'OLD-OLD'


@mac
@pytest.mark.parametrize('case', ['0400-default', '0444-source', 'system-marks'])
def test_998_co_beside_carries_the_old_file_s_names(root, fresh, monkeypatch, case):
	# A 0400 file does not open for writing and goes beside by default; a 0444 source's new file has owner write only while
	# the names are set; the system's own marks (provenance, last use, the sandbox's list) are carried as any name of the
	# file. 9.97 lost every one of them.
	src = write(os.path.join(root, 'x'), 'NEW', 0o444 if case == '0444-source' else 0o644)
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD', 0o644)
	names = {'org.example.tag': b'mine'}
	if case == 'system-marks':
		names.update({'com.apple.provenance': b'0123456789a', 'com.apple.lastuseddate#PS': b'0123456789abcdef', 'com.apple.macl': b'0123'})
	for name, value in names.items():
		_setx(dest, name, value)
	if case == '0400-default':
		os.chmod(dest, 0o400)
	errors = _copy(monkeypatch, src, dest, beside=case != '0400-default')
	assert not errors, errors
	assert read(dest) == 'NEW' and _names(dest) == names
	assert stat.S_IMODE(os.lstat(dest).st_mode) == (0o400 if case == '0400-default' else 0o644)


@mac
def test_998_co_beside_skips_a_mark_of_the_system_s_that_cannot_be_set(root, fresh, monkeypatch):
	# A mark macOS keeps on a file by itself (_MAC_OWN_XATTRS: provenance, last use, the sandbox's list) that the new file
	# cannot be given (forced: EPERM) is skipped, as a rerun skips one; the file's other names still come. Any other name
	# refused keeps the old copy (the refused-name test above).
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD')
	_setx(dest, 'com.apple.provenance', b'0123456789a')
	_setx(dest, 'org.example.tag', b'mine')
	real = hpcp._mac_setxattr

	def refuse_provenance(target, name, value, follow_symlinks=True):
		if name == 'com.apple.provenance':
			raise OSError(errno.EPERM, 'Operation not permitted')
		return real(target, name, value, follow_symlinks)
	monkeypatch.setattr(hpcp, '_mac_setxattr', refuse_provenance)
	errors = _copy(monkeypatch, src, dest, beside=True)
	assert not errors and read(dest) == 'NEW', errors
	assert _names(dest) == {'org.example.tag': b'mine'}


@mac
def test_998_co_in_place_on_a_0200_file_gives_it_the_content_s_names(root, fresh, monkeypatch):
	# The runner's own 0200 landing opens for writing and is written in place; its xattrs can be listed only with read, which
	# it gets for the step, its mode put back: the old fork goes with the old content (the source has none), the tag stays.
	# 9.97's cp -f removed the fork and the tag.
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD')
	_setx(dest, 'org.example.tag', b'mine')
	_setx(dest, FORK, b'OLD-FORK')
	os.chmod(dest, 0o200)
	inode = os.lstat(dest).st_ino
	try:
		errors = _copy(monkeypatch, src, dest)
		mode = stat.S_IMODE(os.lstat(dest).st_mode)
	finally:
		os.chmod(dest, 0o600)
	assert not errors, errors
	assert mode == 0o200 and os.lstat(dest).st_ino == inode and read(dest) == 'NEW'
	assert _names(dest) == {'org.example.tag': b'mine'}


@mac
@pytest.mark.parametrize('old_acl', [True, False], ids=['old-has-one', 'old-has-none'])
def test_998_co_beside_gives_the_new_file_the_old_acl_exactly(root, fresh, monkeypatch, old_acl):
	# The directory gives new files an inherited entry: the new file ends with the old file's ACL, exactly (9.97: the
	# inherited entry, in both cases).
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD')
	if old_acl:
		_add_acl(dest, OLD_ACL)
	_add_acl(os.path.dirname(dest), 'everyone allow readsecurity,file_inherit')
	errors = _copy(monkeypatch, src, dest, beside=True)
	assert not errors, errors
	assert _acl(dest) == ([OLD_ACL] if old_acl else [])


# ---- failures

@mac
@pytest.mark.parametrize('route', ['first-copy', 'in-place', 'beside'])
def test_998_co_a_name_of_the_content_that_cannot_be_given_fails_the_copy(root, fresh, monkeypatch, route):
	# An SMB share without named streams answers EINVAL to a resource fork (the design's run): the copy fails with cp's own
	# cleanup, as cp -f failed it in 9.97 ('could not copy extended attributes'): a first copy leaves no file, a file written
	# in place loses its torn name, and beside keeps the old copy. 9.97 completed these here (cp copied the fork, so this
	# refusal never came).
	src = write(os.path.join(root, 'x'), 'NEW')
	_setx(src, FORK, b'SOURCE-FORK')
	dest = os.path.join(root, 'out', 'x')
	if route != 'first-copy':
		write(dest, 'OLD-OLD')
	else:
		os.makedirs(os.path.dirname(dest))
	real = hpcp._mac_setxattr

	def refuse_a_fork(target, name, value, follow_symlinks=True):
		if name == FORK:
			raise OSError(errno.EINVAL, 'Invalid argument')
		return real(target, name, value, follow_symlinks)
	monkeypatch.setattr(hpcp, '_mac_setxattr', refuse_a_fork)
	errors = _copy(monkeypatch, src, dest, beside=route == 'beside')
	assert any(error.startswith('Copy failed') and "the source's xattrs that belong to its content cannot be given to it (Invalid "
		'argument)' in error for error in errors), errors
	assert _temporaries(os.path.dirname(dest)) == []
	if route == 'beside':
		assert read(dest) == 'OLD-OLD'
	else:
		assert not os.path.lexists(dest)


@mac
def test_998_co_beside_keeps_the_old_copy_where_a_name_of_the_old_file_cannot_be_read(root, fresh, monkeypatch):
	# A name of the old file whose value cannot be read is a refusal, as on Linux: the old copy is kept (190), never a new
	# file that silently lacks it. 9.97 carried no names at all, and completed.
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD')
	_setx(dest, 'org.example.tag', b'mine')
	real = hpcp._mac_getxattr
	refused = []

	def refuse_the_old_tag(target, name, follow_symlinks=True):
		if isinstance(target, int) and name == 'org.example.tag':  # every attempt: copy_file tries again
			refused.append(target)
			raise OSError(errno.EPERM, 'Operation not permitted')
		return real(target, name, follow_symlinks)
	monkeypatch.setattr(hpcp, '_mac_getxattr', refuse_the_old_tag)
	errors = _copy(monkeypatch, src, dest, beside=True)
	assert refused and read(dest) == 'OLD-OLD', errors
	assert any(error.endswith('-wb writes beside it; its owner, group or an xattr cannot be given to a new file; without -wb it '
		'would be written in place') for error in errors), errors


@mac
@pytest.mark.parametrize('beside', [False, True], ids=['in-place', 'beside'])
def test_998_co_on_a_filesystem_without_xattrs_completes(root, fresh, monkeypatch, beside):
	# A filesystem that answers ENOTSUP to every listing has no names to give or keep: the copy completes, as on Linux.
	# (Forced: the test Mac has no such filesystem.) Guards what 9.97 gets right; the first build of 9.98 kept the old copy
	# beside (the new file's listing raised).
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(root, 'out', 'x'), 'OLD-OLD')

	def no_xattrs(target, follow_symlinks=True):
		raise OSError(errno.ENOTSUP, 'Operation not supported')
	monkeypatch.setattr(hpcp, '_mac_listxattr', no_xattrs)
	errors = _copy(monkeypatch, src, dest, beside=beside)
	assert not errors and read(dest) == 'NEW', errors


@mac
def test_998_co_root_installed_that_cannot_be_set_is_skipped_as_copyfile_skips_it(root, fresh, monkeypatch):
	# com.apple.root.installed belongs to the content (Apple's table) and only root may set it: copyfile, and so cp -f, skips
	# it where setting it is refused, and so does hpcp's content step; any other name refused fails it. A removal the system
	# refuses leaves the name, as copyfile ignores every failed removal (copyfile_xattr).
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(root, 'out', 'x'), '')
	real_list, real_get, real_set = hpcp._mac_listxattr, hpcp._mac_getxattr, hpcp._mac_setxattr
	marks = {'com.apple.root.installed': b'1', ENCODING: b'utf-8;134217984'}
	monkeypatch.setattr(hpcp, '_mac_listxattr', lambda target, follow_symlinks=True:
		real_list(target, follow_symlinks) + (list(marks) if target == src else []))
	monkeypatch.setattr(hpcp, '_mac_getxattr', lambda target, name, follow_symlinks=True:
		marks[name] if target == src else real_get(target, name, follow_symlinks))
	refused = set()

	def refuse(target, name, value, follow_symlinks=True):
		if name in refused:
			raise OSError(errno.EPERM, 'Operation not permitted')
		return real_set(target, name, value, follow_symlinks)
	monkeypatch.setattr(hpcp, '_mac_setxattr', refuse)
	fd = os.open(dest, os.O_RDWR)
	try:
		refused.add('com.apple.root.installed')
		hpcp._mac_content_xattrs(src, fd)
		assert _names(dest) == {ENCODING: b'utf-8;134217984'}
		refused.add(ENCODING)
		hpcp._mac_removexattr(fd, ENCODING)
		with pytest.raises(PermissionError):
			hpcp._mac_content_xattrs(src, fd)
		# a name of the content the source lacks that the system will not let the runner remove stays, as copyfile leaves it
		del marks[ENCODING]
		real_set(fd, FINDER, OLD_FINDER)
		def refuse_removal(target, name, follow_symlinks=True):
			raise OSError(errno.EPERM, 'Operation not permitted')
		monkeypatch.setattr(hpcp, '_mac_removexattr', refuse_removal)
		hpcp._mac_content_xattrs(src, fd)
		assert _names(dest) == {FINDER: OLD_FINDER}
	finally:
		os.close(fd)


# ---- the group a new file takes by itself

def _foreign_to_hpcp(monkeypatch, gid):
	'''hpcp is told the runner is not in group gid (os.getegid and os.getgroups replaced, for _co_carry): the test user cannot
	make a directory of a group it is not in.'''
	egid, groups = os.getegid(), [group for group in os.getgroups() if group != gid]
	if egid == gid:
		egid = max(groups + [gid]) + 1
	monkeypatch.setattr(os, 'getegid', lambda: egid)
	monkeypatch.setattr(os, 'getgroups', lambda: list(groups))


@mac
def test_998_co_beside_keeps_a_file_of_its_directory_s_group(root, fresh, monkeypatch):
	# macOS (and the BSDs) give a new file its directory's group, whoever makes it: a file of that group can stand beside it
	# whether the runner is in the group or not (macOS's /tmp is wheel's). 9.97 kept the old copy (190).
	out = os.path.join(root, 'out')
	os.makedirs(out)
	for group in sorted(set(os.getgroups()) - {os.getegid()}):
		with contextlib.suppress(OSError):
			os.chown(out, -1, group)
			break
	else:
		pytest.skip('no other group of the runner\'s to give a directory')
	src = write(os.path.join(root, 'x'), 'NEW')
	dest = write(os.path.join(out, 'x'), 'OLD-OLD')
	_setx(dest, 'org.example.tag', b'mine')
	assert os.lstat(dest).st_gid == group
	_foreign_to_hpcp(monkeypatch, group)
	errors = _copy(monkeypatch, src, dest, beside=True)
	monkeypatch.undo()
	assert not errors, errors
	assert read(dest) == 'NEW' and os.lstat(dest).st_gid == group and _names(dest) == {'org.example.tag': b'mine'}


@linux
@not_root
@pytest.mark.parametrize('setgid', [True, False], ids=['set-group-ID', 'plain'])
def test_998_co_beside_keeps_a_file_of_its_set_group_id_directory_s_group(tmp_path, reset_hpcp_globals, monkeypatch, setgid):
	# Linux gives a new file the directory's group where the directory is set-group-ID: there a file of that group can stand
	# beside it whether the runner is in the group or not (9.97: 190). [plain] guards what 9.97 gets right: a new file in a
	# plain directory takes the runner's group, so a file of a group the runner is not in keeps its old copy.
	out = tmp_path / 'out'
	out.mkdir()
	if setgid:
		os.chmod(str(out), 0o2775)
	src = write(tmp_path / 'x', 'NEW')
	dest = write(out / 'x', 'OLD-OLD')
	gid = os.lstat(dest).st_gid
	_foreign_to_hpcp(monkeypatch, gid)
	errors = _copy(monkeypatch, src, dest, beside=True)
	monkeypatch.undo()
	assert os.lstat(dest).st_gid == gid
	if setgid:
		assert not errors and read(dest) == 'NEW', errors
	else:
		assert read(dest) == 'OLD-OLD'
		assert any(error.endswith('its owner, group or an xattr cannot be given to a new file; without -wb it would be written in '
			'place') for error in errors), errors


@linux
@root_only
def test_998_co_beside_as_a_user_outside_the_set_group_id_directory_s_group():
	# The real case, in a root run's tree: a set-group-ID directory of group 4242, and nobody's file of that group in it;
	# nobody (not in 4242) rewrites it with -co -wb. A new file there takes 4242 by itself and needs no chown (which nobody
	# could not make): rc 0, nobody:4242 kept (9.97: 190, "its owner, group or an xattr cannot be given to a new file").
	import shutil
	import tempfile
	# nobody cannot pass pytest's 0700 temporary directories (or a --basetemp below /root): a directory of its own, removed after
	outer = tempfile.mkdtemp(prefix='hpcp-998co-', dir='/tmp')
	try:
		os.chmod(outer, 0o755)
		code = shutil.copy(hpcp.__file__, os.path.join(outer, 'hpcp.py'))
		os.chmod(code, 0o644)
		above = os.path.dirname(os.path.realpath(sys.executable))
		while above != os.path.dirname(above):
			if not os.stat(above).st_mode & stat.S_IXOTH:
				pytest.skip(f'nobody cannot run {sys.executable}: {above} is not searchable by others')
			above = os.path.dirname(above)
		out = os.path.join(outer, 'out')
		os.mkdir(out)
		os.chown(out, 65534, 4242)
		os.chmod(out, 0o2775)
		write(os.path.join(outer, 'x'), 'NEW', 0o644)
		dest = write(os.path.join(out, 'x'), 'OLD-OLD')
		os.chown(dest, 65534, 4242)
		os.chmod(dest, 0o640)
		task = subprocess.run([os.path.realpath(sys.executable), code, 'x', '-d', 'out/', '-co', '-wb'], cwd=outer,
			stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
			preexec_fn=lambda: (os.setgroups([]), os.setgid(65534), os.setuid(65534)))
		st = os.lstat(dest)
		assert task.returncode == 0 and read(dest) == 'NEW', task.stdout[-2000:]
		assert (st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)) == (65534, 4242, 0o640)
	finally:
		shutil.rmtree(outer)


# ---- a running program at a landing (macOS)

@mac
def test_998_a_running_program_rewritten_in_place_ends_on_its_old_code(root):
	# macOS has no ETXTBSY: a running program at a landing opens for writing and is written in place, as cp writes it, and the
	# running process keeps its pages and ends on its old code; a new launch runs the new program (nine runs of the design,
	# among them 9 MiB of code not yet paged in, the file shrunk under it, its pages pushed out first: proposed as not an issue).
	# Guards what 9.97 gets right.
	programs = {}
	for name, says in (('a', 'A'), ('b', 'B')):
		# (with a file's name as its argument it waits until that file is there: it is running while hpcp writes over it, however
		# long that takes on a loaded Mac)
		write(os.path.join(root, name + '.c'), '#include <stdio.h>\n#include <unistd.h>\nint main(int argc, '
			'char **argv) { while (argc > 1 && access(argv[1], F_OK)) usleep(10000); puts("%s"); return 0; }\n' % says)
		programs[name] = os.path.join(root, 'src' if name == 'b' else 'out', 'exe')
		os.makedirs(os.path.dirname(programs[name]), exist_ok=True)
		if subprocess.run(['cc', '-o', programs[name], os.path.join(root, name + '.c')]).returncode:
			pytest.skip('cc built no program')
	inode = os.lstat(programs['a']).st_ino
	go = os.path.join(root, 'go')
	running = subprocess.Popen([programs['a'], go], stdout=subprocess.PIPE)
	try:
		time.sleep(0.3)
		assert running.poll() is None
		task = subprocess.run([sys.executable, hpcp.__file__, programs['b'], '-d', os.path.dirname(programs['a']) + '/'],
			stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
		assert task.returncode == 0 and os.lstat(programs['a']).st_ino == inode, task.stdout[-2000:]
		assert running.poll() is None  # it ran through the copy: the file was written under a running program
		write(go, '')
		assert running.wait(timeout=60) == 0 and running.stdout.read() == b'A\n'
	finally:
		if running.poll() is None:
			running.kill()
			running.wait()
		running.stdout.close()
	assert subprocess.run([programs['a']], stdout=subprocess.PIPE, timeout=60).stdout == b'B\n'
