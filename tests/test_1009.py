'''hpcp 10.09: a patch brings what is new before what replaces something, and deletes last.'''
import contextlib
import errno
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import types

import pytest

import hpcp
from test_1006_names import names
from test_1006_trees import root_only
from test_diff_image import _changes, _clone, _fake_mounts, _patch_from, _write, trees  # noqa: F401 (trees is a fixture)
from test_landings import run, write

COPY = hpcp._copy_payload  # (the tests that stand something in its place call it)
pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')
linux_only = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='needs Linux')


# ---- A patch: what is new first, then what replaces something, then the deletions

def _to(target, path):
	os.makedirs(os.path.dirname(str(path)), exist_ok=True)
	os.symlink(target, str(path))


def _an_update(new, base):
	'''What an update does to a machine, in small: a library and a kernel whose names hold their version, and what names them; and a name
	of each kind that becomes one of another.'''
	for tree, version in ((base, '1'), (new, '2')):
		_write(tree / 'boot' / ('kernel-' + version), version)
		_write(tree / 'boot' / 'grub.cfg', 'kernel-' + version)
		_write(tree / 'usr' / 'lib' / ('liba.so.1.' + version), version)
		_to('liba.so.1.' + version, tree / 'usr' / 'lib' / 'liba.so.1')
		_write(tree / 'etc' / 'passwd', version)
	_to('liba.so.1', base / 'usr' / 'lib' / 'a.so')
	_to('liba.so.2', new / 'usr' / 'lib' / 'a.so')  # through a link that is new itself, and comes later by its name
	_to('liba.so.1.2', new / 'usr' / 'lib' / 'liba.so.2')
	_write(base / 'bin' / 'sh', 'a file that becomes a link')
	_to('dash', new / 'bin' / 'sh')
	_write(new / 'bin' / 'dash', 'sh')
	_to('dash', base / 'bin' / 'vi')
	_write(base / 'bin' / 'dash', 'sh')
	_write(new / 'bin' / 'vi', 'a link that becomes a file')
	_write(base / 'lib' / 'ld.so', 'ld')
	_write(new / 'usr' / 'lib' / 'ld.so', 'ld')
	_to('usr/lib', new / 'lib')
	_write(base / 'etc' / 'conf', 'c')
	_write(new / 'etc' / 'conf' / 'main', 'c')
	_write(base / 'etc' / 'rc' / 'a', 'a')
	_write(new / 'etc' / 'rc', 'rc')
	_write(base / 'opt' / 'Name', 'n')
	_write(new / 'opt' / 'name', 'n')
	_write(base / 'opt' / 'gone' / 'd' / 'f', 'f')
	_write(new / 'opt' / 'app' / 'f', 'f')
	os.chmod(str(new / 'opt' / 'app'), 0o2750)


# What runs asks for these, the old or the new.
_ASKED_FOR = ['usr/lib/liba.so.1', 'usr/lib/a.so', 'bin/sh', 'bin/vi', 'lib/ld.so', 'etc/passwd', 'boot/grub.cfg']


def _missing(target):
	missing = {name for name in _ASKED_FOR if not (target / name).exists()}
	return missing | ({'the kernel'} if 'boot/grub.cfg' not in missing and not (target / 'boot' / (target / 'boot' / 'grub.cfg').read_text()).exists() else set())


class _Stopped(BaseException):
	pass


def _named(path, how):
	'''path, as a call names it: by a directory's descriptor, or by its own.'''
	above = how.get('dir_fd', how.get('dst_dir_fd'))
	if above is not None:
		return os.path.join(os.readlink('/proc/self/fd/%d' % above), path)
	return os.readlink(path) if str(path).startswith('/proc/self/fd/') else str(path)


def _changes_of(monkeypatch, target, log, stop=None):
	'''Each change of a name below target goes into log; the one numbered stop does not happen, and the run ends there.'''
	def watched(name, call):
		def change(path, *args, **kwargs):
			shown = _named(args[0] if name in ('replace', 'rename', 'symlink') else path, kwargs)
			# (Left out: a temporary name that was renamed, and the probe of an owner, which root makes in the first apply of its process.)
			if shown.startswith(str(target) + os.sep) and not (name == 'unlink' and ('.hpcp_tmp_' in shown or '.hpcp-owner-probe-' in shown)):
				log.append((name, os.path.relpath(shown, str(target))))
				if len(log) - 1 == stop:
					raise _Stopped
			return call(path, *args, **kwargs)
		return change
	for name in ('unlink', 'rmdir', 'replace', 'rename', 'mkdir', 'symlink', 'chmod', 'utime'):
		monkeypatch.setattr(hpcp.os, name, watched(name, getattr(os, name)))


def _a_disk(hpcp_mod, monkeypatch, target, free, shown=True):
	'''target on a disk of its own with free bytes left: a copy that does not fit there fails as cp does. shown: the free room can be asked for (a
	quota, or a link to another disk, cannot be seen by it).'''
	def used():
		return sum(os.lstat(os.path.join(path, name)).st_size for path, _, files in os.walk(str(target)) for name in files)
	size = used() + free
	def copy(src_path, dest, *args):
		if used() + os.stat(src_path).st_size > size:
			open(dest, 'w').close()
			raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
		COPY(src_path, dest, *args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: size - used() if shown else 1 << 40)
	monkeypatch.setattr(hpcp_mod, '_mount_type', lambda dev: 'ext4')


def _rows_and_roots(hpcp_mod, vol):
	_, rows, roots = hpcp_mod.load_patch_volumes([str(vol)])
	return rows, roots


ONE_BY_ONE, GOES_FIRST = 'each file takes its place as soon as it is copied', 'what it deletes there goes first now'


def _notes(shown):
	return [note for line in shown.splitlines() for note in (ONE_BY_ONE, GOES_FIRST) if line.startswith('Note: the patch') and line.endswith(': ' + note)]


def _patched(vol, target, **kwargs):
	hpcp._get_file_list_cache.clear()
	return hpcp.apply_patch_tree([str(vol)], str(target), max_workers=1, **kwargs)


@linux_only
def test_a_patch_that_is_stopped_anywhere_leaves_what_runs_and_goes_on(tmp_path, usual_umask, trees, hpcp_mod, monkeypatch, capsys):
	'''10.07 removed first: a library, the shell and the kernel that grub.cfg names were gone from the first change to the one that wrote
	them, and a new folder stayed 0700, which the next run took for another's (it asked for -fa).'''
	new, base = trees
	_an_update(new, base)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	stops, gone = 0, []
	while True:
		target, log = tmp_path / ('target%d' % stops), []
		_clone(base, target)
		with monkeypatch.context() as patched:
			_changes_of(patched, target, log, stops)
			try:
				_patched(tmp_path / 'vol', target)
			except _Stopped:
				pass
		gone += [(name, log[-1]) for name in _missing(target)]
		assert not [path for path, _, _ in os.walk(str(target)) if not os.stat(path).st_mode & 0o50 and '.hpcp_tmp_' not in path], log[-1]
		if len(log) <= stops:
			break
		assert _patched(tmp_path / 'vol', target)['failed'] == 0, log[-1]
		assert _changes(hpcp_mod, new, target) == [], log[-1]
		assert [name for _, folders, files in os.walk(str(target)) for name in folders + files if '.hpcp_tmp_' in name] == [], log[-1]
		shutil.rmtree(str(target))
		stops += 1
	assert stops > 40
	# (No rename puts a link in the place of a folder: that name is not there from the removal of what it holds to the link.)
	assert [(name, change[0]) for name, change in gone] == [('lib/ld.so', 'rmdir'), ('lib/ld.so', 'symlink'), ('lib/ld.so', 'replace')], gone


@linux_only
@pytest.mark.parametrize('fails', ['boot/kernel-2', 'usr/lib/liba.so.1.2', 'opt/app/f', 'etc/passwd'])
def test_a_file_that_cannot_be_written_costs_nothing_that_was_there(tmp_path, trees, hpcp_mod, monkeypatch, capsys, fails):
	'''A disk that cannot be read or written, say: 10.07 had removed the old kernel by then, and grub.cfg, which came, named the new one.'''
	new, base = trees
	_an_update(new, base)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	def copy(src_path, *args):
		if src_path.endswith('/' + fails):
			raise OSError(errno.EIO, os.strerror(errno.EIO))
		COPY(src_path, *args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	target = tmp_path / 'target'
	_clone(base, target)
	summary = _patched(tmp_path / 'vol', target)
	added = fails != 'etc/passwd'
	# (One that would replace an old file keeps every other old file and link in its place too.)
	assert summary['failed'] == (1 if added else 10) and summary['deleted'] == (0 if added else summary['deleted']) and _missing(target) == set()
	left = {(row.op, row.path) for row in _changes(hpcp_mod, new, target)}
	# All that was there is there, and as it was where the file that fails was to be a new one.
	assert {('D', 'boot/kernel-1'), ('D', 'usr/lib/liba.so.1.1'), ('D', 'opt/gone/d/f'), ('M', 'boot/grub.cfg'), ('M', 'usr/lib/liba.so.1')} <= left
	assert (('A', 'boot/kernel-2') in left) == (fails == 'boot/kernel-2')
	shown = capsys.readouterr().err
	assert re.search(r'^\d+ path\(s\) wait for a re-run, as something that goes with or before them could not be written$', shown, re.M), shown
	monkeypatch.setattr(hpcp_mod, '_copy_payload', COPY)
	hpcp_mod.ERRORS.clear()
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == []


@linux_only
def test_a_mode_that_the_target_does_not_take_keeps_nothing_back(tmp_path, trees, hpcp_mod, monkeypatch, capsys):
	# (Nor an owner or an xattr: such a run fails on every machine of a kind, and has patched it all the same. The content is there.)
	new, base = trees
	for name in ('new', 'boot/new'):
		_write(new / name, 'new')
		os.chmod(str(new / name), 0o640)
	for name in ('gone', 'boot/gone'):
		_write(base / name, 'gone')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	def copy(src_path, dest, *args):
		COPY(src_path, dest, *args)
		os.chmod(dest, 0o644)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	target = tmp_path / 'target'
	_clone(base, target)
	_fake_mounts(hpcp_mod, monkeypatch, (target, 'ext4'), (target / 'boot', 'ext4'))
	summary = _patched(tmp_path / 'vol', target)
	assert (summary['added'], summary['deleted'], summary['failed']) == (2, 2, 2) and names(target) == ['boot/new', 'new']
	assert len(hpcp_mod.ERRORS) == 2 and all(error.startswith('Patch verify error: A ') for error in hpcp_mod.ERRORS)
	assert 'wait for a re-run' not in capsys.readouterr().err


@linux_only
def test_a_deletion_that_fails_keeps_no_other_back(tmp_path, trees, hpcp_mod, monkeypatch):
	new, base = trees
	for name in ('a/f', 'b/f', 'boot/f'):
		_write(base / name, name)
	(new / 'boot').mkdir()
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	_fake_mounts(hpcp_mod, monkeypatch, (target, 'ext4'), (target / 'boot', 'ext4'))
	unlink = os.unlink
	def refuse(path, *args, **kwargs):
		if _named(path, kwargs).endswith('/a/f'):
			raise OSError(errno.EBUSY, 'Device or resource busy')
		return unlink(path, *args, **kwargs)
	monkeypatch.setattr(hpcp_mod.os, 'unlink', refuse)
	assert _patched(tmp_path / 'vol', target)['failed'] == 2  # (it and its folder)
	assert names(target) == ['a/f', 'boot/']


@linux_only
@pytest.mark.parametrize('free, written, notes', [(3, 1, [ONE_BY_ONE, GOES_FIRST]), (5, 2, [ONE_BY_ONE, GOES_FIRST]), (7, 3, [])], ids=['one-fits', 'two-fit', 'all-fit'])
@pytest.mark.parametrize('kind', ['file', 'link'])
def test_a_patch_deletes_first_only_where_a_write_finds_no_room(tmp_path, trees, hpcp_mod, monkeypatch, capsys, kind, free, written, notes):
	# (Three times 2 MiB come and two go.)
	new, base = trees
	for name in ('x', 'y'):
		_write(base / 'v1' / name, b'1' * (2 << 20))
	for name in ('x', 'y', 'z'):
		_write(new / 'v2' / name, b'2' * (2 << 20))
	if kind == 'link':  # a folder that becomes a link: what it holds makes room for the link alone, and goes with the rest here
		_to('v2', new / 'v1')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log = tmp_path / 'target', []
	_clone(base, target)
	_a_disk(hpcp_mod, monkeypatch, target, free << 20)
	capsys.readouterr()
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == []
	order = [change for change in log if change[0] in ('unlink', 'replace') and change[1] != 'v1']
	comes = [('replace', 'v2/' + name) for name in 'xyz']
	assert order == comes[:written] + [('unlink', 'v1/x'), ('unlink', 'v1/y')] + comes[written:], order
	assert _notes(capsys.readouterr().out) == notes and _changes(hpcp_mod, new, target) == []


@linux_only
def test_where_files_go_one_by_one_their_order_counts_the_blocks_that_they_take(tmp_path, trees, hpcp_mod, monkeypatch, capsys):
	'''A sparse file that keeps its size and takes more blocks was taken for one that does not grow, and went before the file that grows: with room
	for the growing one first and then the other, the patch failed on every run (10.08 applied it, by the order of the names).'''
	new, base = trees
	_write(base / 'big', b'1' * (64 << 10))
	_write(new / 'big', b'2' * (96 << 10))
	def sparse(path, byte, data, when):
		with open(str(path), 'wb') as f:
			f.write(byte * data)
			f.truncate(1 << 20)
		os.utime(str(path), (when, when))
	sparse(base / 'sparse', b'1', 4096, 1_500_000_000)
	sparse(new / 'sparse', b'2', 16384, 1_500_000_009)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	if os.lstat(str(tmp_path / 'vol' / 'sparse')).st_blocks * 512 >= 1 << 20:
		pytest.skip('no sparse files here')
	target, log = tmp_path / 'target', []
	_clone(base, target)
	sparse(target / 'sparse', b'1', 4096, 1_500_000_000)  # (copytree fills the holes, before Python 3.14)
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: 8192)
	monkeypatch.setattr(hpcp_mod, '_mount_type', lambda dev: 'btrfs')  # (one that may compress: the count does not say no)
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0
	assert _names_changed(log) == [('replace', 'big'), ('replace', 'sparse')]
	assert _notes(capsys.readouterr().out) == [ONE_BY_ONE]


@linux_only
def test_nothing_goes_for_what_plainly_does_not_fit(tmp_path, trees, hpcp_mod, monkeypatch, capsys):
	'''A /boot that has no room for the new kernel, in the place of the old one neither: 10.08 had removed that one by then. (A quota that ends
	first is not seen: then the deletions go first, as they did.)'''
	new, base = trees
	for tree, version, size in ((base, '1', 2), (new, '2', 4)):
		_write(tree / ('kernel-' + version), version.encode() * (size << 20))
		_write(tree / 'grub.cfg', version * 2000)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	_a_disk(hpcp_mod, monkeypatch, target, 1 << 20)
	assert _patched(tmp_path / 'vol', target)['failed'] == 1
	assert names(target) == ['grub.cfg', 'kernel-1'] and (target / 'grub.cfg').read_text() == '1' * 2000
	assert _notes(capsys.readouterr().out) == []
	hpcp_mod.ERRORS.clear()
	_a_disk(hpcp_mod, monkeypatch, target, 3 << 20)
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == [] and _changes(hpcp_mod, new, target) == []


@linux_only
def test_root_has_the_room_that_the_filesystem_keeps_for_it(tmp_path, hpcp_mod, monkeypatch):
	# (ext4 keeps 5 of 100 for root: without it a root run turned to one file at a time, or to deleting first, with room on the disk.)
	monkeypatch.setattr(hpcp_mod.os, 'statvfs', lambda path: types.SimpleNamespace(f_bfree=3, f_bavail=2, f_frsize=1000))
	assert (hpcp_mod.get_free_space_bytes(str(tmp_path), True), hpcp_mod.get_free_space_bytes(str(tmp_path))) == (3000, 2000)


@linux_only
@pytest.mark.parametrize('why', ['nothing', 'compresses', 'forced'])
def test_the_count_says_no_only_where_it_holds(tmp_path, trees, hpcp_mod, monkeypatch, why):
	'''Where it says no, nothing is deleted or replaced, so it does not say so where it cannot know: on a filesystem that may compress what comes,
	or with a tree that is removed by force, whose content it does not count.'''
	new, base = trees
	_write(base / 'old' / 'x', b'1' * 4096)
	_write(new / 'big', b'2' * (3 << 20))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	if why == 'forced':
		_write(target / 'old' / 'more', b'm' * (3 << 20))
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: 1 << 20)
	monkeypatch.setattr(hpcp_mod, '_mount_type', lambda dev: 'btrfs' if why == 'compresses' else 'ext4')
	plan = hpcp_mod._plan_section('root', *_rows_and_roots(hpcp_mod, tmp_path / 'vol'), str(target), True, False, 1)
	assert hpcp_mod._room_on([plan])[:2] == (False, why != 'nothing')
	asked = []
	monkeypatch.setattr(hpcp_mod.os, 'geteuid', lambda: 0)
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, for_root=False: asked.append(for_root) or 1 << 20)
	hpcp_mod._room_on([plan])
	assert asked == [True]  # (as root also what the filesystem keeps for root)


@linux_only
def test_a_new_folder_made_before_the_disk_was_full_has_the_time_of_the_patch(tmp_path, trees, hpcp_mod, monkeypatch):
	# (Its time comes after what goes into it, which the full disk kept from coming: taken for done, it had the time of the run.)
	new, base = trees
	_write(new / 'd' / 'f', 'f')
	os.utime(str(new / 'd'), (1_500_000_000, 1_500_000_000))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, full = tmp_path / 'target', iter([OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))])
	_clone(base, target)
	def copy(*args):
		error = next(full, None)
		if error:
			raise error
		COPY(*args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and os.stat(str(target / 'd')).st_mtime == 1_500_000_000


@linux_only
def test_a_stop_while_the_waiting_copies_are_removed_waits_for_the_last(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# (A disk that is full is when they are removed, and what stayed of them kept it full for the next run.)
	new, base = trees
	for name in 'abc':
		_write(base / name, 'old')
		_write(new / name, 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, removed, discard = tmp_path / 'target', [], hpcp_mod._discard_temp
	_clone(base, target)
	def copy(src_path, *args):
		if src_path.endswith('/c'):
			raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
		COPY(src_path, *args)
	def discarded(*args):
		discard(*args)
		removed.append(args)
		if len(removed) == 2:  # (the first of the two that wait; before it, the one that failed)
			hpcp_mod._stop(signal.SIGINT, None)
	for name, value in (('_MAIN_PID', os.getpid()), ('_STOPPED', None), ('_STOPPED_PID', None), ('_STOP_ACTED', False), ('_STOP_NOTED', False),
			('_pass_stop_on', lambda signum: None), ('_copy_payload', copy), ('_discard_temp', discarded)):
		monkeypatch.setattr(hpcp_mod, name, value)
	with pytest.raises(KeyboardInterrupt):
		_patched(tmp_path / 'vol', target)
	assert names(target) == ['a', 'b', 'c']


@linux_only
def test_two_disks_are_not_taken_for_one_that_is_too_small(tmp_path, trees, hpcp_mod, monkeypatch, capsys):
	'''A link of the target leads to another disk: what comes to both does not fit into the first by the count, and fits.'''
	new, base = trees
	for name in ('a', 'opt/b'):
		_write(base / (name + '1'), b'1' * (1 << 20))
		_write(new / (name + '2'), b'2' * (3 << 20))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, other, look = tmp_path / 'target', tmp_path / 'other', os.stat
	_clone(base, target)
	os.rename(str(target / 'opt'), str(other))
	_to(str(other), target / 'opt')
	class _There:
		st_dev = 1 << 40
	_a_disk(hpcp_mod, monkeypatch, target, 5 << 19)
	monkeypatch.setattr(hpcp_mod.os, 'stat', lambda path, *args, **kwargs: _There if path == str(other) and not kwargs else look(path, *args, **kwargs))
	fits, ends, _ = hpcp_mod._room_on([hpcp_mod._plan_section('root', *_rows_and_roots(hpcp_mod, tmp_path / 'vol'), str(target), True, False, 1)])
	assert (fits, ends) == (False, True)
	os.unlink(str(target / 'opt'))
	os.rename(str(other), str(target / 'opt'))
	fits, ends, _ = hpcp_mod._room_on([hpcp_mod._plan_section('root', *_rows_and_roots(hpcp_mod, tmp_path / 'vol'), str(target), True, False, 1)])
	assert (fits, ends) == (False, False)


def _finds_no_room(hpcp_mod, monkeypatch, name, then=None):
	'''The first copy of the file that ends in name finds the disk full. then: called at each copy after it, with its source.'''
	full = []
	def copy(src_path, *args):
		if full:
			if then:
				then(src_path)
		elif src_path.endswith(name):
			full.append(src_path)
			raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
		COPY(src_path, *args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	return full


@linux_only
def test_where_the_deletions_go_first_a_link_that_they_leave_leading_nowhere_goes_next(tmp_path, trees, hpcp_mod, monkeypatch):
	'''A program finds its library again as soon as the new one is there, not once all the rest has come. (An absolute link leads from the target's top; what
	is on this host by that name does not count.)'''
	new, base = trees
	for tree, version in ((base, '1'), (new, '2')):
		_write(tree / 'lib' / ('libc-' + version), version)
		_to('libc-' + version, tree / 'lib' / 'libc.so')
		_write(tree / 'etc' / ('passwd' if version == '1' else 'z'), version * 100000)  # (the last by its size, also in blocks of 64 KiB)
		_to('/etc/' + ('passwd' if version == '1' else 'z'), tree / 'lib' / 'absolute')
	_write(base / 'bin' / 'sh', 'sh')
	_write(new / 'usr' / 'bin' / 'sh', 'sh')
	_to('usr/bin', new / 'bin')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log = tmp_path / 'target', []
	_clone(base, target)
	assert _finds_no_room(hpcp_mod, monkeypatch, '/z') == []
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == []
	order = [name for call, name in log if call in ('unlink', 'rmdir', 'replace')]
	assert order[:2] == ['lib/libc-2', 'usr/bin/sh'] and set(order[2:6]) == {'lib/libc-1', 'etc/passwd', 'bin/sh', 'bin'}, order
	assert set(order[6:9]) == {'lib/libc.so', 'lib/absolute', 'bin'} and order[9:] == ['etc/z'] and _changes(hpcp_mod, new, target) == [], order


@linux_only
def test_where_the_deletions_go_first_a_link_waits_for_the_folder_that_it_comes_in(tmp_path, trees, hpcp_mod, monkeypatch):
	'''The target has a link in the place of that folder, which goes by force: switched ahead, the link in it was left, with an error (246).'''
	new, base = trees
	for tree, to, mode in ((base, 'gone', 0o755), (new, 'f', 0o750)):
		_to(to, tree / 'd' / 'link')
		os.chmod(str(tree / 'd'), mode)
	_write(new / 'comes', 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	os.rename(str(target / 'd'), str(target / 'other'))
	_to('other', target / 'd')
	_finds_no_room(hpcp_mod, monkeypatch, '/comes')
	assert _patched(tmp_path / 'vol', target, force=True)['failed'] == 0 and hpcp_mod.ERRORS == []
	assert os.readlink(str(target / 'd' / 'link')) == 'f' and not (target / 'd').is_symlink()


@linux_only
def test_where_the_deletions_go_first_a_link_to_what_is_there_waits_for_the_new(tmp_path, trees, hpcp_mod, monkeypatch):
	# (The old release serves until all of the new one is in its folder.)
	new, base = trees
	for tree in trees:
		_write(tree / 'releases' / '1' / 'app', '1')
	_to('releases/1', base / 'current')
	for name in ('app', 'more'):
		_write(new / 'releases' / '2' / name, '2')
	_to('releases/2', new / 'current')
	_write(base / 'gone', 'g')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, seen = tmp_path / 'target', []
	_clone(base, target)
	_finds_no_room(hpcp_mod, monkeypatch, '/more', lambda src_path: seen.append((os.readlink(str(target / 'current')), (target / 'gone').exists())))
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == []
	assert seen == [('releases/1', False)]


@linux_only
def test_where_the_deletions_go_first_a_file_that_cannot_be_copied_holds_nothing_else_back(tmp_path, trees, hpcp_mod, monkeypatch):
	'''What it would hold back has lost what it leads to: the old kernel that grub.cfg names, the old library of a link.'''
	new, base = trees
	_an_update(new, base)
	_write(new / 'data', 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	def fails(src_path):
		if src_path.endswith('/etc/passwd'):
			raise OSError(errno.EIO, os.strerror(errno.EIO))
	_finds_no_room(hpcp_mod, monkeypatch, '/data', fails)
	assert _patched(tmp_path / 'vol', target)['failed'] == 1 and [error for error in hpcp_mod.ERRORS if 'etc/passwd' not in error] == []
	assert _missing(target) == set() and [(row.op, row.path) for row in _changes(hpcp_mod, new, target)] == [('M', 'etc/passwd')]


@linux_only
@pytest.mark.parametrize('kind', ['folder', 'file'])
@pytest.mark.parametrize('force', [False, True], ids=['', 'forced'])
def test_what_has_come_before_the_disk_was_full_is_not_deleted_again(tmp_path, trees, hpcp_mod, monkeypatch, capsys, kind, force):
	'''The name of a file that becomes a folder, or of a folder that becomes a file, is one that the patch deletes too.'''
	new, base = trees
	if kind == 'folder':
		_write(base / 'x', 'a file')
		_write(new / 'x' / 'f1', '1')
		_write(new / 'x' / 'f2', '22')
	else:
		_write(base / 'x' / 'f1', '1' * 100000)  # (its blocks make room enough, also in blocks of 64 KiB)
		_write(new / 'x', 'a file')
		_write(new / 'y', 'to change')
		_write(base / 'y', '')  # (y gives no room back, so x comes before it)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log = tmp_path / 'target', []
	_clone(base, target)
	if force:
		_write(target / ('x' if kind == 'folder' else 'x/f1'), 'changed on the target')
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: 0)  # (one at a time)
	_finds_no_room(hpcp_mod, monkeypatch, '/f2' if kind == 'folder' else '/y')
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		summary = _patched(tmp_path / 'vol', target, force=force)
	assert hpcp_mod.ERRORS == [] and _changes(hpcp_mod, new, target) == [] and GOES_FIRST in capsys.readouterr().out
	assert summary == dict(hpcp_mod._NONE, deleted=1 if kind == 'folder' else 2, added=3 if kind == 'folder' else 1, modified=kind == 'file', forced=force)
	taken = [name for call, name in log if call in ('unlink', 'rmdir')]
	assert taken == (['x'] if kind == 'folder' else ['x/f1', 'x']), log


@linux_only
def test_an_old_file_with_other_names_gives_no_room(tmp_path, trees, hpcp_mod, monkeypatch):
	# (Its other name keeps its blocks: b, which is smaller than it was, gives some and comes first.)
	new, base = trees
	for name, old, by in (('a', 40000, 20000), ('b', 60000, 40000)):
		_write(base / name, 'o' * old)
		_write(new / name, 'n' * by)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log = tmp_path / 'target', []
	_clone(base, target)
	os.link(str(target / 'a'), str(tmp_path / 'other-name'))
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: 45000)
	monkeypatch.setattr(hpcp_mod, '_mount_type', lambda dev: 'ext4')
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0
	assert _names_changed(log) == [('replace', 'b'), ('replace', 'a')]


@linux_only
def test_a_new_link_takes_no_inode_that_a_file_needs_beside_the_old_one(tmp_path, trees, hpcp_mod, monkeypatch):
	'''A disk without a free inode: 10.08 applied this, one file goes, one is replaced and a link is new.'''
	new, base = trees
	_write(base / 'gone', 'g')
	_write(base / 'x', 'old')
	_write(new / 'x', 'new')
	_to('x', new / 'link')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, symlink = tmp_path / 'target', os.symlink
	_clone(base, target)
	def one_more():
		if len(os.listdir(str(target))) >= 2:
			raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
	monkeypatch.setattr(hpcp_mod, '_copy_payload', lambda *args: (one_more(), COPY(*args)))
	monkeypatch.setattr(hpcp_mod.os, 'symlink', lambda *args, **kwargs: (one_more(), symlink(*args, **kwargs)))
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == [] and _changes(hpcp_mod, new, target) == []


@linux_only
def test_a_stop_among_the_deletions_that_go_first_waits_for_their_links(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# (A machine whose C library has gone, and whose link does not lead to the new one yet, starts no second run.)
	new, base = trees
	for tree, version in ((base, '1'), (new, '2')):
		_write(tree / 'lib' / ('libc-' + version), version)
		_to('libc-' + version, tree / 'lib' / 'libc.so')
	_write(new / 'z', 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, unlink, copied = tmp_path / 'target', os.unlink, []
	_clone(base, target)
	_finds_no_room(hpcp_mod, monkeypatch, '/z', copied.append)
	def gone(path, *args, **kwargs):
		unlink(path, *args, **kwargs)
		if path == 'libc-1':
			hpcp_mod._stop(signal.SIGINT, None)
	for name, value in (('_MAIN_PID', os.getpid()), ('_STOPPED', None), ('_STOPPED_PID', None), ('_STOP_ACTED', False), ('_STOP_NOTED', False),
			('_pass_stop_on', lambda signum: None)):
		monkeypatch.setattr(hpcp_mod, name, value)
	monkeypatch.setattr(hpcp_mod.os, 'unlink', gone)
	with pytest.raises(KeyboardInterrupt):
		_patched(tmp_path / 'vol', target)
	assert (target / 'lib' / 'libc.so').read_text() == '2' and copied == [] and names(target) == ['lib/libc-2', 'lib/libc.so']


@linux_only
@root_only
def test_a_full_disk_that_another_user_s_link_leads_to_changes_no_order(tmp_path, trees, hpcp_mod, monkeypatch, capsys):
	new, base = trees
	for tree in trees:
		_write(tree / 'home' / 'keep', 'k')
	_write(new / 'home' / 'comes', 'new')
	_write(base / 'gone', 'g')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	os.rename(str(base / 'home'), str(base / 'other'))
	_to('other', base / 'home')
	os.lchown(str(base / 'home'), 1234, 1234)
	_finds_no_room(hpcp_mod, monkeypatch, '/comes')
	assert _patched(tmp_path / 'vol', base)['failed'] == 1 and _notes(capsys.readouterr().out) == []
	assert names(base) == ['home', 'other/keep']


@linux_only
@pytest.mark.parametrize('link', [None, 'own', pytest.param('another', marks=root_only)])
def test_a_full_disk_is_known_by_the_number_of_the_error(tmp_path, hpcp_mod, reset_hpcp_globals, link):
	# (By words before, which a name can hold, and which a system says in its own language. Where another user's link leads, it is not this disk.)
	(tmp_path / 'other').mkdir()
	if link:
		_to('other', tmp_path / 'd')
		if link == 'another':
			os.lchown(str(tmp_path / 'd'), 1234, 1234)
	row = hpcp_mod.ChangeRow('A', 'd/No space left on device', '-', 'l:x')
	for number in (errno.ENOSPC, errno.EDQUOT):
		with pytest.raises(hpcp_mod._NoRoom) if link != 'another' else contextlib.suppress():
			hpcp_mod._not_made(str(tmp_path), row, OSError(number, 'x'), True)
	assert len(hpcp_mod.ERRORS) == 2 * (link == 'another')
	hpcp_mod.ERRORS.clear()
	hpcp_mod._not_made(str(tmp_path), row, OSError(errno.EIO, os.strerror(errno.ENOSPC)), True)
	hpcp_mod._not_made(str(tmp_path), row, OSError(errno.ENOSPC, 'x'))
	assert len(hpcp_mod.ERRORS) == 2


@linux_only
def test_two_mounts_of_one_filesystem_make_room_for_each_other(tmp_path, trees, hpcp_mod, monkeypatch):
	'''(Subvolumes of a btrfs.) Each counts the same free room, and what goes in the one is the room of the other.'''
	new, base = trees
	(new / 'home').mkdir()
	(base / 'home').mkdir()
	_write(base / 'old', b'1' * (3 << 20))
	_write(new / 'home' / 'new', b'2' * (3 << 20))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	entry = {'devnum': (0, 99), 'root': '/', 'options': ['rw'], 'fstype': 'btrfs', 'source': 'none'}
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda *_: [dict(entry, mount_point=os.path.realpath(str(path))) for path in (target, target / 'home')])
	_a_disk(hpcp_mod, monkeypatch, target, 1 << 20)
	home, look = os.path.realpath(str(target / 'home')), os.stat
	class _Subvolume:  # (it has a device number of its own)
		st_dev = 1 << 40
		def __init__(self, st):
			self.st = st
		def __getattr__(self, name):
			return getattr(self.st, name)
	monkeypatch.setattr(hpcp_mod.os, 'stat', lambda path, *args, **kwargs: _Subvolume(look(path, *args, **kwargs)) if path == home else look(path, *args, **kwargs))
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == [] and _changes(hpcp_mod, new, target) == []


def _make(path, kind, text):
	if kind == 'link':
		_to(text, path)
	elif kind == 'folder':
		_write(path / 'in' / text, text)
	else:
		_write(path, text)


@linux_only
@pytest.mark.parametrize('mounted', ['ext4', 'vfat'])
@pytest.mark.parametrize('after', ['file', 'link', 'folder'])
@pytest.mark.parametrize('before', ['file', 'link', 'folder'])
def test_a_name_of_one_kind_becomes_one_of_another(tmp_path, trees, hpcp_mod, monkeypatch, before, after, mounted):
	new, base = trees
	_make(base / 'd' / 'x', before, 'old')
	_make(new / 'd' / 'x', after, 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log = tmp_path / 'target', []
	_clone(base, target)
	_fake_mounts(hpcp_mod, monkeypatch, (target, mounted))
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == []
	assert _changes(hpcp_mod, new, target) == []
	if 'folder' not in (before, after):
		assert ('unlink', 'd/x') not in log and log.count(('replace', 'd/x')) == 1  # never gone
	again = _patched(tmp_path / 'vol', target)
	assert (again['added'], again['modified'], again['deleted'], again['failed']) == (0, 0, 0, 0)


@linux_only
def test_a_new_folder_comes_with_its_own_mode(tmp_path, trees, hpcp_mod, monkeypatch):
	# (0700 to the end of the run in 10.07: on a machine that runs, nobody but root could enter it.)
	new, base = trees
	_write(new / 'app' / 'sub' / 'f', 'f')
	os.chmod(str(new / 'app' / 'sub'), 0o2551)
	os.chmod(str(new / 'app'), 0o750)
	for name in ('app/sub', 'app'):
		os.utime(str(new / name), (1_500_000_000, 1_500_000_000))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, seen = tmp_path / 'target', []
	_clone(base, target)
	def copy(*args):
		seen.append([os.stat(str(target / name)).st_mode & 0o7777 for name in ('app', 'app/sub')])
		COPY(*args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	assert _patched(tmp_path / 'vol', target)['failed'] == 0
	assert seen == [[0o750, 0o2551 if os.geteuid() == 0 else 0o2751]]  # (a user who is not root needs its write bit until the file is in)
	for name in ('app/sub', 'app'):
		assert (os.stat(str(target / name)).st_mode, os.stat(str(target / name)).st_mtime) == (os.stat(str(new / name)).st_mode, 1_500_000_000)


def _share(folder, how):
	'''folder is one that others may write in: by its mode (its group's part counts where root runs), or as another user's.'''
	if how == 'owner':
		os.chown(str(folder), 1234, 1234)
	else:
		os.chmod(str(folder), {'all': 0o2777, 'group': 0o2775}[how])


_shared_by = pytest.mark.parametrize('how', ['all', pytest.param('group', marks=root_only), pytest.param('owner', marks=root_only)])


@linux_only
@_shared_by
def test_a_new_folder_that_is_shared_has_its_mode_once_all_is_in_it(tmp_path, trees, hpcp_mod, monkeypatch, how):
	# (As every new folder in 10.07.)
	new, base = trees
	_write(new / 'team' / 'sub' / 'f', 'f')
	_write(new / 'team' / 'z', 'z')
	_share(new / 'team', how)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, seen = tmp_path / 'target', []
	_clone(base, target)
	def copy(*args):
		st = os.stat(str(target / 'team'))
		seen.append((st.st_mode & 0o777, st.st_uid))
		COPY(*args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == []
	assert seen == [(0o700, os.geteuid())] * 2


@linux_only
@_shared_by
def test_a_stopped_patch_goes_on_with_a_folder_that_waits_for_its_mode(tmp_path, trees, hpcp_mod, monkeypatch, capsys, how):
	'''Also with one that takes the place of a file, and one that no row names, as both trees have it, and that the target lacks.'''
	new, base = trees
	for tree in trees:
		(tree / 'opt' / 'both').mkdir(parents=True)
		_share(tree / 'opt' / 'both', how)
	_write(new / 'opt' / 'both' / 'x', 'x')
	_write(new / 'opt' / 'team' / 'sub' / 'f', 'f')
	_share(new / 'opt' / 'team', how)
	_write(base / 'opt' / 'was', 'a file')
	_write(new / 'opt' / 'was' / 'f', 'f')
	_share(new / 'opt' / 'was', how)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	stops = 0
	while True:
		target, log = tmp_path / ('target%d' % stops), []
		_clone(base, target)
		os.rmdir(str(target / 'opt' / 'both'))
		with monkeypatch.context() as patched:
			_changes_of(patched, target, log, stops)
			with contextlib.suppress(_Stopped):
				_patched(tmp_path / 'vol', target)
		if len(log) <= stops:
			break
		left = (target / 'opt' / 'both').exists()
		capsys.readouterr()
		assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == [], log[-1]
		assert not (left and 'opt/both/ is not on the target' in capsys.readouterr().out), log[-1]  # (it is there, and said so)
		stops += 1
	assert stops > 10


@linux_only
@pytest.mark.parametrize('mode, owner', [(0o700, None), pytest.param(0o1700, 4321, marks=root_only)], ids=['mode', 'owner'])
def test_a_folder_that_no_stopped_run_left_stays_a_conflict(tmp_path, trees, hpcp_mod, mode, owner):
	new, base = trees
	_write(new / 'team' / 'f', 'f')
	_share(new / 'team', 'all')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	(base / 'team').mkdir()
	if owner:
		os.chown(str(base / 'team'), owner, owner)
	os.chmod(str(base / 'team'), mode)
	with pytest.raises(RuntimeError, match='^Patch conflict: 1 conflicting'):
		_patched(tmp_path / 'vol', base)
	assert os.stat(str(base / 'team')).st_mode & 0o7777 == mode and names(base) == ['team/']


@linux_only
def test_a_new_folder_whose_mode_cannot_be_given_is_said_once(tmp_path, trees, hpcp_mod, monkeypatch):
	new, base = trees
	_write(new / 'app' / 'f', 'f')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	def refuse(*args):
		raise PermissionError(errno.EPERM, 'Operation not permitted')
	monkeypatch.setattr(hpcp_mod, '_start_directory', refuse)
	_patched(tmp_path / 'vol', target)
	assert (target / 'app' / 'f').read_text() == 'f'
	assert [error for error in hpcp_mod.ERRORS if error.startswith('Copy failed')] == ['Copy failed: app/: [Errno 1] Operation not permitted']


@linux_only
def test_an_xattr_that_a_new_folder_does_not_take_is_said_of_the_folder(tmp_path, trees, hpcp_mod, monkeypatch):
	# (It was said of the hidden name that the folder is made under, which is gone by then.)
	new, base = trees
	_write(new / 'app' / 'f', 'f')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	def full(*args):
		raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
	monkeypatch.setattr(hpcp_mod, '_sync_xattrs', full)
	_patched(tmp_path / 'vol', target)
	said = [error for error in hpcp_mod.ERRORS if error.startswith('Directory sync error')]
	assert len(said) == 1 and ' to %s: ' % (target / 'app') in said[0] and '.hpcp' not in said[0], said


@linux_only
@pytest.mark.parametrize('what', ['file', 'link', 'folder'])
def test_a_folder_that_the_target_lacks_is_made_for_what_comes_into_it(tmp_path, trees, hpcp_mod, capsys, what):
	'''A patch does not name a folder that both of its trees have. On a machine where it is gone, 10.07 failed the row ('is not a
	directory; skipped') on every run, and the other rows would wait for it now.'''
	new, base = trees
	for tree in trees:
		(tree / 'opt' / 'tool').mkdir(parents=True)
		os.chmod(str(tree / 'opt' / 'tool'), 0o750)
		os.utime(str(tree / 'opt' / 'tool'), (1_500_000_000, 1_500_000_000))
	_make(new / 'opt' / 'tool' / 'x', what, 'new')
	_write(new / 'etc' / 'f', 'new')
	_write(base / 'etc' / 'f', 'old')
	os.utime(str(new / 'opt' / 'tool'), (1_500_000_000, 1_500_000_000))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	shutil.rmtree(str(target / 'opt'))
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == []
	assert _changes(hpcp_mod, new, target) == []
	assert (os.stat(str(target / 'opt' / 'tool')).st_mode & 0o7777, os.stat(str(target / 'opt' / 'tool')).st_mtime) == (0o750, 1_500_000_000)
	shown = capsys.readouterr().out
	assert [line for line in shown.splitlines() if 'is not on the target' in line] == ['Note: %s is not on the target: made as the patch has it, for what comes into it' % key
		for key in ('opt/', 'opt/tool/')], shown


@linux_only
@pytest.mark.parametrize('whose', [['own'], ['own', 'own'], ['shared'], pytest.param(['another'], marks=root_only), pytest.param(['own', 'another'], marks=root_only)], ids='-'.join)
def test_a_folder_that_the_target_lacks_is_made_where_a_link_of_the_runner_s_leads(tmp_path, trees, hpcp_mod, whose):
	# (/opt on another disk, say. Through another user's link none is made, also where one of the runner's leads to that: the file fails, and the rest is
	# applied, as in 10.07. The same holds for a link in a folder that others may write in.)
	new, base = trees
	for tree in trees:
		(tree / 'opt' / 'tool').mkdir(parents=True)
		_write(tree / 'other' / 'f', 'f')
	_write(new / 'opt' / 'tool' / 'x', 'new')
	_write(base / 'gone', 'gone')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	shutil.rmtree(str(base / 'opt'))
	links = ['opt', 'way'][:len(whose)]
	for link, target, owner in zip(links, links[1:] + [str(base / 'other')], whose):
		_to(target, base / link)
		if owner == 'another':
			os.lchown(str(base / link), 1234, 1234)
		elif owner == 'shared':
			os.chmod(str(base), 0o777)
	assert _patched(tmp_path / 'vol', base)['failed'] == (whose[-1] != 'own')
	assert names(base) == sorted(links + ['other/f'] + ['other/tool/x'] * (whose[-1] == 'own'))


@linux_only
@pytest.mark.parametrize('what', ['taken', 'written on'])
def test_what_another_program_does_to_a_new_file_holds_nothing_back(tmp_path, trees, hpcp_mod, monkeypatch, capsys, what):
	# (On a machine that runs: a job that is taken up, a log. Its row fails, and the rest is applied, as in 10.07.)
	new, base = trees
	_write(new / 'spool' / 'job', 'job')
	_write(new / 'etc' / 'conf', 'new')
	_write(base / 'etc' / 'conf', 'old')
	_write(base / 'gone', 'gone')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, apply_rows = tmp_path / 'target', hpcp_mod._apply_rows
	_clone(base, target)
	job = target / 'spool' / 'job'
	def and_the_other_program(*args, **kwargs):
		done = apply_rows(*args, **kwargs)
		if job.exists():
			job.unlink() if what == 'taken' else _write(job, 'job done')
		return done
	monkeypatch.setattr(hpcp_mod, '_apply_rows', and_the_other_program)
	summary = _patched(tmp_path / 'vol', target)
	assert (summary['added'], summary['modified'], summary['deleted'], summary['failed']) == (2, 1, 1, 1)
	assert (target / 'etc' / 'conf').read_text() == 'new' and not (target / 'gone').exists()
	assert 'wait for a re-run' not in capsys.readouterr().err


@linux_only
@pytest.mark.parametrize('what', ['comes', 'changes', 'moved'])
def test_a_file_that_fails_where_others_may_write_holds_nothing_back(tmp_path, usual_umask, trees, hpcp_mod, monkeypatch, capsys, what):
	# (The rest is applied all the same, as in 10.08, also where the file's folder leads elsewhere by then.)
	new, base = trees
	for tree, text in ((new, 'new'), (base, 'old')):
		_write(tree / 'etc' / 'conf', text)
		_write(tree / 'team' / 'sub' / 'changes', text)
		os.chmod(str(tree / 'team'), 0o777)
	_write(new / 'team' / 'sub' / 'comes', 'new')
	_write(base / 'gone', 'gone')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	def copy(src_path, *args):
		if src_path.endswith('/' + ('changes' if what == 'moved' else what)):
			if what == 'moved':
				os.rename(str(target / 'team' / 'sub'), str(target / 'team' / 'away'))
				_to('../etc', target / 'team' / 'sub')
			raise OSError(errno.EIO, os.strerror(errno.EIO))
		COPY(src_path, *args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	target = tmp_path / 'target'
	_clone(base, target)
	assert _patched(tmp_path / 'vol', target)['failed'] == (2 if what == 'moved' else 1)
	assert (target / 'etc' / 'conf').read_text() == 'new' and not (target / 'gone').exists()
	assert 'wait for a re-run' not in capsys.readouterr().err


@linux_only
def test_a_copy_with_other_content_holds_back_what_names_it(tmp_path, trees, hpcp_mod, monkeypatch, capsys):
	# (No error is said for one that has the size and the time of the right one: a patch that was damaged on its way, say.)
	new, base = trees
	_an_update(new, base)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	def copy(src_path, dest, *args):
		COPY(src_path, dest, *args)
		if src_path.endswith('/boot/kernel-2'):
			_write(dest, '?')
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	target = tmp_path / 'target'
	_clone(base, target)
	summary = _patched(tmp_path / 'vol', target)
	assert (summary['modified'], summary['deleted'], summary['failed']) == (0, 0, 1) and _missing(target) == set()
	assert 'wait for a re-run' in capsys.readouterr().err


@linux_only
@pytest.mark.parametrize('force', [False, True], ids=['', 'a-tree'])
def test_a_file_that_another_program_takes_is_not_written_again(tmp_path, trees, hpcp_mod, monkeypatch, force):
	# (What a removal of the run took by another name is. There is one here, of something else; with -fa, of a whole tree.)
	new, base = trees
	_write(new / 'spool' / 'job', 'job')
	_write(base / 'gone' / 'f', 'f')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, apply_section = tmp_path / 'target', hpcp_mod._apply_section
	_clone(base, target)
	if force:
		_write(target / 'gone' / 'more', 'more')
	def and_the_other_program(plan, *args):
		summary = apply_section(plan, *args)
		if summary['added']:
			(target / 'spool' / 'job').unlink()
		return summary
	monkeypatch.setattr(hpcp_mod, '_apply_section', and_the_other_program)
	summary = _patched(tmp_path / 'vol', target, force=force)
	assert (summary['deleted'], summary['restored'], summary['failed']) == (2, 0, 1) and names(target) == ['spool/']


@linux_only
def test_a_file_that_goes_with_a_tree_by_another_name_is_written_again(tmp_path, trees, hpcp_mod):
	# (As test_a_file_that_a_deletion_takes_by_another_name_is_written_again, with a folder that -fa takes whole.)
	new, base = trees
	for tree in trees:
		_write(tree / 'lib' / 'stays', 's')
		_write(tree / 'usr' / 'lib' / 'keep', 'k')
	for name in ('a', 'b'):
		_write(base / 'lib' / 'old' / name, name)
		_write(new / 'usr' / 'lib' / 'old' / name, name)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_write(target / 'usr' / 'lib' / 'keep', 'k')
	for name in ('a', 'b', 'more'):
		_write(target / 'usr' / 'lib' / 'old' / name, name)
	_to('usr/lib', target / 'lib')
	summary = _patched(tmp_path / 'vol', target, force=True)
	assert names(target) == ['lib', 'usr/lib/keep', 'usr/lib/old/a', 'usr/lib/old/b'] and (summary['restored'], summary['failed']) == (3, 3)


@linux_only
@pytest.mark.parametrize('free', [1 << 40, 20000], ids=['room-for-all', 'little-room'])
def test_a_copy_is_renamed_in_the_folder_that_it_was_planned_for(tmp_path, trees, hpcp_mod, monkeypatch, free):
	# (Or not at all: a folder that has become a link by then is another one.)
	new, base = trees
	for tree, text in ((new, 'new'), (base, 'old')):
		for name in ('d/f', 'z'):
			_write(tree / name, text * 3000)
		_write(tree / 'other' / 'f', 'of its own')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, fsync_file = tmp_path / 'target', hpcp_mod._fsync_file
	_clone(base, target)
	def synced(path, *args):  # (what comes last before a copy waits for its rename)
		fsync_file(path, *args)
		if os.path.dirname(path) == str(target / 'd'):
			os.rename(str(target / 'd'), str(target / 'moved'))
			_to('other', target / 'd')
	monkeypatch.setattr(hpcp_mod, '_fsync_file', synced)
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: free)
	assert _patched(tmp_path / 'vol', target)['failed'] == 1
	assert (target / 'other' / 'f').read_text() == 'of its own' and (target / 'z').read_text() == 'new' * 3000
	assert [error for error in hpcp_mod.ERRORS if error.startswith('Copy failed')] == ['Copy failed: d/f: %s is another directory now' % (target / 'd')]


@linux_only
@pytest.mark.parametrize('stopped', [False, True], ids=['', 'after-a-stop'])
def test_what_a_patch_does_to_a_name_it_does_in_the_folder_that_it_checked(tmp_path, usual_umask, trees, hpcp_mod, monkeypatch, stopped):
	'''A folder is moved while a patch is applied, at any moment, and a link to another has its place: there nothing is written, deleted or given
	a mode or an owner, and a run once the folder is back goes on.'''
	new, base = trees
	for tree, text in ((new, 'new'), (base, 'old')):
		for name in ('d/changes', 'd/both/changes', 'z'):
			_write(tree / name, text)
		_to(text, tree / 'd' / 'link')
		(tree / 'd' / 'folder').mkdir(mode=0o711 if tree == new else 0o755)
		for name in ('changes', 'both/changes', 'both/own', 'folder/own', 'team/own', 'goes', 'old/f', 'turns'):
			_write(tree / 'other' / name, 'of its own')
		_to('own', tree / 'other' / 'link')
		for name in ('both', 'folder', 'team', 'old'):
			os.chmod(str(tree / 'other' / name), 0o700)
		(tree / 'other' / 'empty').mkdir()
	(base / 'd' / 'empty').mkdir()
	_write(new / 'd' / 'comes', 'new')
	_write(new / 'd' / 'team' / 'f', 'new')
	_share(new / 'd' / 'team', 'all')
	for path in (base / 'd' / 'turns', base / 'turns'):  # (a removal in the second step: the repair looks for what it took)
		_to('x', path)
	for path in (new / 'd' / 'turns' / 'f', new / 'turns' / 'f', base / 'd' / 'goes', base / 'd' / 'old' / 'f', base / 'gone'):
		_write(path, 'x')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	moment = 0
	while True:
		target, seen = tmp_path / ('target%d' % moment), []
		_clone(base, target)
		os.chmod(str(target / 'd' / 'both'), 0o1700)  # (no row names it: it is given what the patch has)
		if stopped:
			_write(target / 'd' / 'comes', 'new')
			_write(target / 'd' / 'team' / 'f', 'new')
			os.chmod(str(target / 'd' / 'team'), 0o1700)
		def watched(call):
			def and_the_other_program(*args, **kwargs):
				seen.append(call)
				if len(seen) - 1 == moment:
					os.rename(str(target / 'd'), str(target / 'moved'))
					_to('other', target / 'd')
				return call(*args, **kwargs)
			return and_the_other_program
		with monkeypatch.context() as patched:
			for name in ('_resolve_section_conflicts', '_apply_section', '_replace_files', '_replace_with_symlink', '_verify_rows', '_restore_across_sections'):
				patched.setattr(hpcp_mod, name, watched(getattr(hpcp_mod, name)))
			for name in ('unlink', 'rmdir', 'replace', 'rename', 'mkdir', 'symlink'):  # (right before each act on a name, and each new file)
				patched.setattr(hpcp_mod.os, name, watched(getattr(os, name)))
			opens, creates = os.open, watched(os.open)
			patched.setattr(hpcp_mod.os, 'open', lambda path, flags, *args, **kwargs: (creates if flags & os.O_CREAT else opens)(path, flags, *args, **kwargs))
			_patched(tmp_path / 'vol', target)
		if len(seen) <= moment:
			break
		assert _changes(hpcp_mod, new / 'other', target / 'other') == [], seen[-1]
		os.unlink(str(target / 'd'))
		os.rename(str(target / 'moved'), str(target / 'd'))
		hpcp_mod.ERRORS.clear()
		assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == [], seen[-1]
		# (A hidden copy can stay in the folder that was moved.)
		assert [row for row in _changes(hpcp_mod, new, target) if '.hpcp_tmp_' not in row.path] == [], seen[-1]
		moment += 1
	assert moment > 40


@linux_only
@pytest.mark.parametrize('since', ['the check', 'the start'])
def test_a_link_that_goes_as_it_is_read_fails_its_own_row_alone(tmp_path, trees, hpcp_mod, monkeypatch, since):
	# (Python up to 3.12 raises then where it is asked for a real path, and the run ended there.)
	new, base = trees
	for tree, text in ((new, 'new'), (base, 'old')):
		for name in ('d/f', 'z'):
			_write(tree / name, text)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	realpath, gone = os.path.realpath, []
	def goes(path, *args, **kwargs):
		if path == str(base / 'd') and (since == 'the check' or not gone):
			gone.append(path)
			raise OSError(errno.EINVAL, 'Invalid argument')
		return realpath(path, *args, **kwargs)
	def begin(*args):
		monkeypatch.setattr(hpcp_mod.os.path, 'realpath', goes)
	if since == 'the start':
		begin()
	else:
		monkeypatch.setattr(hpcp_mod, '_resolve_section_conflicts', begin)
	assert _patched(tmp_path / 'vol', base)['failed'] == 1
	assert [(base / name).read_text() for name in ('d/f', 'z')] == ['old', 'new']


@linux_only
@pytest.mark.parametrize('name', ['comes', 'changes', 'on-the-way', 'missing'])
def test_a_folder_that_is_another_by_then_gets_no_owner_and_no_mode(tmp_path, usual_umask, trees, hpcp_mod, monkeypatch, name):
	'''Only the folder that is meant gets what the patch has for it: one that it brings, one that it changes, one on the way to a file.'''
	new, base = trees
	for tree in trees:
		for folder in ('on-the-way', 'missing'):  # (no row names them)
			_write(tree / 'd' / folder / 'stays', 's')
		(tree / 'd' / 'changes').mkdir()
		os.chmod(str(tree / 'd'), 0o777)
	os.chmod(str(new / 'd' / 'changes'), 0o711)
	for folder in ('comes', 'on-the-way', 'missing'):
		_write(new / 'd' / folder / 'f', 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, replace_files = tmp_path / 'target', hpcp_mod._replace_files
	_clone(base, target)
	os.chmod(str(target / 'd' / 'on-the-way'), 0o1700)
	shutil.rmtree(str(target / 'd' / 'missing'))
	_write(target / 'd' / 'closed' / 'key', 'k')
	os.chmod(str(target / 'd' / 'closed'), 0o700)
	def then(*args, **kwargs):
		whole = replace_files(*args, **kwargs)
		if (target / 'd' / 'closed').exists():
			os.rename(str(target / 'd' / name), str(target / 'd' / 'moved'))
			os.rename(str(target / 'd' / 'closed'), str(target / 'd' / name))
		return whole
	monkeypatch.setattr(hpcp_mod, '_replace_files', then)
	monkeypatch.setattr(hpcp_mod.os, 'geteuid', lambda: 0)  # (what a root run does, whoever runs this)
	_patched(tmp_path / 'vol', target)
	assert (target / 'd' / name / 'key').exists() and os.stat(str(target / 'd' / name)).st_mode & 0o7777 == 0o700
	assert len([error for error in hpcp_mod.ERRORS if error.startswith('Patch verify error: d/%s/: another directory has its name by now' % name)]) == 1


@linux_only
@pytest.mark.parametrize('name', ['comes', 'changes'])
def test_a_folder_that_a_service_changes_meanwhile_gets_what_the_patch_has(tmp_path, usual_umask, trees, hpcp_mod, monkeypatch, name):
	'''One that starts while the patch runs makes its folder, or gives it another mode. Where nobody else may write that is no error (246), as in 10.08.'''
	new, base = trees
	for tree, folder, mode in ((base, 'changes', 0o755), (new, 'changes', 0o711), (new, 'comes', 0o711)):
		(tree / 'lib' / folder).mkdir(parents=True)
		os.chmod(str(tree / 'lib' / folder), mode)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	def starts(*args):
		(target / 'lib' / name).mkdir(exist_ok=True)
		os.chmod(str(target / 'lib' / name), 0o750)
	monkeypatch.setattr(hpcp_mod, '_resolve_section_conflicts', starts)
	monkeypatch.setattr(hpcp_mod, '_others_may_write', lambda path: False)
	monkeypatch.setattr(hpcp_mod.os, 'geteuid', lambda: 0)  # (what a root run does, whoever runs this)
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == []


@linux_only
def test_a_deletion_below_a_link_that_becomes_a_folder_is_done(tmp_path, usual_umask, trees, hpcp_mod):
	# (The target has a link where both trees have a folder, and its mode changes: with -fa a folder has its place by the time of the deletions.)
	new, base = trees
	for tree in trees:
		_write(tree / 'd' / 'stays', 's')
	os.chmod(str(new / 'd'), 0o711)
	_write(base / 'd' / 'gone', 'g')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	os.rename(str(base / 'd'), str(base / 'other'))
	_to('other', base / 'd')
	assert _patched(tmp_path / 'vol', base, force=True)['failed'] == 0 and hpcp_mod.ERRORS == []
	assert names(base) == ['d/', 'other/gone', 'other/stays']


@linux_only
def test_a_patch_across_filesystems_deletes_once_both_are_written_and_on_disk(tmp_path, trees, hpcp_mod, monkeypatch, capsys):
	'''/boot was synced by nobody, and patched once / was: the modules of its old kernel were gone before the new one was there.'''
	new, base = trees
	for tree, version in ((base, '1'), (new, '2')):
		_write(tree / 'lib' / 'modules' / version / 'drv.ko', version)
		_write(tree / 'boot' / ('kernel-' + version), version)
		_write(tree / 'boot' / 'grub.cfg', 'kernel-' + version)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log = tmp_path / 'target', []
	_clone(base, target)
	_fake_mounts(hpcp_mod, monkeypatch, (target, 'ext4'), (target / 'boot', 'ext4'))
	monkeypatch.setattr(hpcp_mod, '_syncfs', lambda path: log.append(('sync', os.path.relpath(path, str(target)))))
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0
	both = [('sync', '.'), ('sync', 'boot')]
	assert [change for change in log if change[0] in ('sync', 'unlink', 'replace')] == [('replace', 'lib/modules/2/drv.ko'), ('replace', 'boot/kernel-2'),
		('replace', 'boot/grub.cfg')] + both + [('unlink', 'lib/modules/1/drv.ko'), ('unlink', 'boot/kernel-1')] + both


@linux_only
@pytest.mark.parametrize('fails', [False, True], ids=['', 'fails'])
def test_a_patch_writes_the_filesystem_of_its_target_whatever_the_apply_does(tmp_path, trees, hpcp_mod, monkeypatch, fails):
	# (-siff onto a directory of a filesystem that somebody else mounted: the unmount that would write it never comes.)
	new, base = trees
	_write(new / 'f', 'f')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	flushed = []
	monkeypatch.setattr(hpcp_mod, '_syncfs', flushed.append)
	if fails:
		monkeypatch.setattr(hpcp_mod, '_apply_section', lambda *args: 1 / 0)
	with pytest.raises(ZeroDivisionError) if fails else contextlib.suppress():
		_patched(tmp_path / 'vol', base)
	assert flushed == [str(base)]


# ---- A patch: a FIFO in a folder that it deletes, and what changes while it is made

@linux_only
@pytest.mark.parametrize('also, held_by', [(False, 'ext4'), (True, 'ext4'), (False, 'tmpfs'), (False, 'devtmpfs')], ids=['', 'and-a-file', 'tmpfs', 'devtmpfs'])
def test_a_fifo_goes_with_the_folder_that_a_patch_deletes(tmp_path, trees, hpcp_mod, monkeypatch, also, held_by):
	'''A listing leaves it out, so no patch names it: 10.07 took it for something that the patch did not know of, and applied nothing. That
	stays so for what a running system keeps in memory (/run, /dev).'''
	new, base = trees
	_write(base / 'run' / 'sub' / 'f', 'f')
	os.mkfifo(str(base / 'run' / 'pipe'))
	os.mkfifo(str(base / 'run' / 'sub' / 'pipe'))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	monkeypatch.setattr(hpcp_mod, '_mount_type', lambda dev: held_by)
	if also:
		_write(base / 'run' / 'sub' / 'theirs', 'x')
	if also or held_by != 'ext4':
		with pytest.raises(RuntimeError, match='^Patch conflict: %d conflicting' % (1 if also else 2)):
			_patched(tmp_path / 'vol', base)
		assert names(base) == ['run/pipe', 'run/sub/f', 'run/sub/pipe'] + ['run/sub/theirs'] * also
	else:
		assert _patched(tmp_path / 'vol', base)['failed'] == 0 and names(base) == []


@linux_only
@pytest.mark.parametrize('whose', ['own', pytest.param('another', marks=root_only)])
def test_a_fifo_goes_with_its_folder_where_a_link_of_the_runner_s_leads_there(tmp_path, trees, hpcp_mod, monkeypatch, whose):
	'''/opt as root's link to another disk, say, and a deleted application's folder with a socket in it: every run ended 246 (10.08 applied it with -fa).
	Through another user's link none goes.'''
	new, base = trees
	for tree in trees:
		_write(tree / 'opt' / 'keep', 'k')
	_write(base / 'opt' / 'app' / 'f', 'f')
	(base / 'opt' / 'app' / 'run').mkdir()
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	os.mkfifo(str(base / 'opt' / 'app' / 'run' / 'pipe'))
	os.rename(str(base / 'opt'), str(base / 'other'))
	_to('other', base / 'opt')
	if whose == 'another':
		os.lchown(str(base / 'opt'), 1234, 1234)
	monkeypatch.setattr(hpcp_mod, '_mount_type', lambda dev: 'ext4')
	assert _patched(tmp_path / 'vol', base)['failed'] == 2 * (whose == 'another')  # (app/run/, and app/, which holds it)
	assert names(base) == ['opt'] + ['other/app/run/pipe'] * (whose == 'another') + ['other/keep']


@linux_only
@pytest.mark.parametrize('since, said', [pytest.param('before', 'Remove directory failed: app/run/: ', marks=root_only), ('the check', 'Patch verify error: app/run/: ')])
def test_a_fifo_goes_with_the_folder_that_the_row_names_alone(tmp_path, trees, hpcp_mod, monkeypatch, since, said):
	# (Not with one of that name where another user's link leads, or a link that has the place of a folder on the way since the check.)
	new, base = trees
	for tree in trees:
		_write(tree / 'app' / 'f', 'f')
		(tree / 'other' / 'run').mkdir(parents=True)
	(base / 'app' / 'run').mkdir()
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	os.mkfifo(str(base / 'other' / 'run' / 'pipe'))
	monkeypatch.setattr(hpcp_mod, '_mount_type', lambda dev: 'ext4')
	def meanwhile(*args):
		os.rename(str(base / 'app'), str(base / 'moved'))
		_to('other', base / 'app')
	if since == 'before':
		meanwhile()
		os.lchown(str(base / 'app'), 1234, 1234)
	else:
		monkeypatch.setattr(hpcp_mod, '_resolve_section_conflicts', meanwhile)
	assert _patched(tmp_path / 'vol', base)['failed'] == 1 and names(base) == ['app', 'moved/f', 'moved/run/', 'other/run/pipe']
	assert [error for error in hpcp_mod.ERRORS if error.startswith(said)], hpcp_mod.ERRORS


@linux_only
@pytest.mark.parametrize('by_root', [True, False], ids=['root', 'user'])
@pytest.mark.parametrize('what', ['file', 'folder', 'nothing'])
def test_a_mode_that_changes_while_a_patch_is_made_stops_it(tmp_path, usual_umask, trees, hpcp_mod, monkeypatch, what, by_root):
	'''(As its content does.) 10.07 made the patch, and each machine that it was applied to failed its verify.'''
	new, base = trees
	_write(new / 'file', 'f')
	(new / 'folder').mkdir()
	(new / 'nothing').mkdir()
	new_map, base_map = hpcp_mod.build_root_maps(str(new), str(base), max_workers=1)
	scan = {}
	rows = hpcp_mod.compute_changes(new_map, base_map, max_workers=1, scan=scan)
	if what != 'nothing':
		os.chmod(str(new / what), 0o700)
	check, euid = hpcp_mod._check_payload, os.geteuid
	def as_root(*args):
		with monkeypatch.context() as patched:
			patched.setattr(hpcp_mod.os, 'geteuid', lambda: 0 if by_root else euid() or 1)
			return check(*args)
	monkeypatch.setattr(hpcp_mod, '_check_payload', as_root)
	make = lambda: hpcp_mod.build_patch_tree(rows, str(new), [str(tmp_path / 'vol')], hpcp_mod.make_patch_meta(rows, 'new', 'base', 'root'), scan=scan)
	(tmp_path / 'vol').mkdir()
	if by_root and what != 'nothing':
		with pytest.raises(RuntimeError, match=r'^Diff image error: 1 path\(s\) changed while the patch was built \(e\.g\. ' + what):
			make()
		assert not (tmp_path / 'vol' / '.hpcp_diff').exists()
	else:
		make()
		assert (tmp_path / 'vol' / '.hpcp_diff' / 'manifest').exists()


# ---- A patch: the room it needs, a filesystem that has little, and what the target has otherwise

def _names_changed(log):
	return [change for change in log if change[0] in ('unlink', 'replace')]


@linux_only
@pytest.mark.parametrize('free, shown, order, notes', [
	(15, True, 'v2/x v2/y v2/z bin/x bin/y v1/x v1/y', []),
	(11, True, 'v2/x v2/y v2/z bin/x bin/y v1/x v1/y', [ONE_BY_ONE]),
	(11, False, 'v2/x v2/y v2/z v1/x v1/y bin/x bin/y', [GOES_FIRST]),
	(7, True, 'v2/x v2/y v2/z v1/x v1/y bin/x bin/y', [ONE_BY_ONE, GOES_FIRST]),
	(3, True, 'v2/x v1/x v1/y bin/x bin/y v2/y v2/z', [ONE_BY_ONE, GOES_FIRST]),
	(3, False, 'v2/x v1/x v1/y bin/x bin/y v2/y v2/z', [GOES_FIRST])],
	ids=['all-at-once', 'one-by-one', 'not-all-at-once-as-a-write-says', 'in-its-place', 'just-in-its-place', 'just-in-its-place-as-a-write-says'])
def test_a_patch_goes_as_far_as_there_is_room_before_it_deletes(tmp_path, trees, hpcp_mod, monkeypatch, capsys, free, shown, order, notes):
	'''6 MiB come, 4 go, 8 are replaced, in two files. A sum of all that said beforehand whether the deletions go first; it missed what it did not
	count (a quota, inodes, a link to another disk, a file that becomes a link), and such a patch, which 10.08 applied, failed on every run.'''
	new, base = trees
	for name in ('x', 'y'):
		_write(base / 'v1' / name, b'1' * (2 << 20))
		_write(base / 'bin' / name, b'1' * (4 << 20))
		_write(new / 'bin' / name, b'2' * (4 << 20))
	for name in ('x', 'y', 'z'):
		_write(new / 'v2' / name, b'2' * (2 << 20))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log = tmp_path / 'target', []
	_clone(base, target)
	_a_disk(hpcp_mod, monkeypatch, target, free << 20, shown)
	capsys.readouterr()
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		summary = _patched(tmp_path / 'vol', target)
	assert summary == {'deleted': 3, 'added': 4, 'modified': 2, 'skipped': 0, 'restored': 0, 'forced': 0, 'failed': 0} and hpcp_mod.ERRORS == []
	assert ' '.join(name for _, name in _names_changed(log)) == order and _notes(capsys.readouterr().out) == notes
	assert _changes(hpcp_mod, new, target) == [] and [name for name in names(target) if 'hpcp' in name] == []


@linux_only
@pytest.mark.parametrize('kind', ['link', 'folder'])
def test_a_file_whose_name_becomes_one_of_another_kind_makes_room(tmp_path, trees, hpcp_mod, monkeypatch, capsys, kind):
	# (3 MiB go with it, 2 come, 1 is free.)
	new, base = trees
	_write(base / 'x', b'1' * (3 << 20))
	_write(new / 'x.2', b'2' * (2 << 20))
	_make(new / 'x', kind, 'x.2')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log = tmp_path / 'target', []
	_clone(base, target)
	_a_disk(hpcp_mod, monkeypatch, target, 1 << 20)
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == []
	order = [change for change in _names_changed(log) if change in (('unlink', 'x'), ('replace', 'x.2'))]
	assert order == [('unlink', 'x'), ('replace', 'x.2')] and GOES_FIRST in capsys.readouterr().out
	assert _changes(hpcp_mod, new, target) == []


@linux_only
def test_a_boot_with_little_room_is_changed_only_once_the_filesystem_before_it_is(tmp_path, trees, hpcp_mod, monkeypatch):
	'''Its deletions go first there: they came with what is new to every filesystem, and grub.cfg after the last of / was replaced, so a / that
	failed left a grub.cfg that names a kernel that is gone.'''
	new, base = trees
	_an_update(new, base)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	_fake_mounts(hpcp_mod, monkeypatch, (target, 'ext4'), (target / 'boot', 'ext4'))
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: 6000 if path.endswith('/boot') else 1 << 40)
	def copy(src_path, *args):
		if src_path.endswith('/etc/passwd'):
			raise OSError(errno.EIO, os.strerror(errno.EIO))
		if src_path.endswith('/kernel-2') and (target / 'boot' / 'kernel-1').exists():
			raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
		COPY(src_path, *args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	assert _patched(tmp_path / 'vol', target)['failed'] == 9  # (it, and what waits with it)
	assert names(target / 'boot') == ['grub.cfg', 'kernel-1'] and _missing(target) == set()
	monkeypatch.setattr(hpcp_mod, '_copy_payload', COPY)
	hpcp_mod.ERRORS.clear()
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == []


@linux_only
def test_a_folder_with_another_mode_does_not_part_what_is_new_from_what_names_it(tmp_path, trees, hpcp_mod, monkeypatch):
	# (0700, as a stopped run of 10.07 left it: with -fa the files in it came with what is replaced, and one that failed held no link back.)
	new, base = trees
	_write(new / 'app' / '2' / 'run', '2')
	_write(base / 'opt' / '1', '1')
	_to('../opt/1', base / 'bin' / 'run')
	_to('../app/2/run', new / 'bin' / 'run')
	os.chmod(str(new / 'app'), 0o755)  # (under umask 077 it was 0700, as on the target: then no conflict, and the test saw nothing)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	(target / 'app').mkdir(mode=0o700)
	def copy(*args):
		raise OSError(errno.EIO, os.strerror(errno.EIO))
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	assert _patched(tmp_path / 'vol', target, force=True)['failed'] == 1
	assert (target / 'bin' / 'run').read_text() == '1'


@linux_only
@pytest.mark.parametrize('beside', [None, 'D'], ids=['', 'beside-its-name-in-another-case'])
def test_a_folder_that_changes_its_mode_has_the_time_of_the_patch(tmp_path, usual_umask, trees, hpcp_mod, beside):
	# (Set before the deletions in it, it was the time of the run. So it was also where the patch deleted a name that differs from the
	# folder's only in case.)
	new, base = trees
	for tree in trees:
		_write(tree / 'd' / 'f', 'f')
	_write(base / 'd' / 'gone', 'g')
	if beside:
		_write(base / beside, 'x')
	os.chmod(str(new / 'd'), 0o711)
	os.utime(str(new / 'd'), (1_500_000_000, 1_500_000_000))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	assert _patched(tmp_path / 'vol', base)['failed'] == 0 and names(base) == ['d/f']
	assert (os.stat(str(base / 'd')).st_mode & 0o7777, os.stat(str(base / 'd')).st_mtime) == (0o711, 1_500_000_000)


@linux_only
def test_a_file_that_a_deletion_takes_by_another_name_is_written_again(tmp_path, trees, hpcp_mod, capsys):
	'''The target's lib is a link to usr/lib, both are folders in the patch's trees, and a file moves from the one to the other. 10.07 deleted
	first and kept it (246 too: the deleted name leads to it).'''
	new, base = trees
	for tree in trees:
		_write(tree / 'lib' / 'stays', 's')
		_write(tree / 'usr' / 'lib' / 'keep', 'k')
	_write(base / 'lib' / 'x', 'old')
	_write(new / 'usr' / 'lib' / 'x', 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_write(target / 'usr' / 'lib' / 'keep', 'k')
	_write(target / 'usr' / 'lib' / 'x', 'old')
	_to('usr/lib', target / 'lib')
	summary = _patched(tmp_path / 'vol', target, force=True)
	assert (target / 'usr' / 'lib' / 'x').read_text() == 'new'
	assert (summary['failed'], summary['restored'], summary['skipped']) == (1, 1, 0)


@linux_only
def test_a_fifo_stays_with_a_folder_that_something_else_keeps(tmp_path, trees, hpcp_mod, monkeypatch, capsys):
	new, base = trees
	_write(base / 'run' / 'busy', 'b')
	_write(base / 'old' / 'f', 'f')
	for name in ('run', 'old'):
		os.mkfifo(str(base / name / 'pipe'))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	monkeypatch.setattr(hpcp_mod, '_mount_type', lambda dev: 'ext4')
	unlink = os.unlink
	def refuse(path, *args, **kwargs):
		if _named(path, kwargs).endswith('/busy'):
			raise OSError(errno.EBUSY, 'Device or resource busy')
		return unlink(path, *args, **kwargs)
	monkeypatch.setattr(hpcp_mod.os, 'unlink', refuse)
	assert _patched(tmp_path / 'vol', base)['failed'] == 2 and names(base) == ['run/busy', 'run/pipe']
	assert [line for line in capsys.readouterr().out.splitlines() if 'pipe' in line] == [
		'Note: old/pipe, a FIFO, socket or device node that no patch names, goes with its directory']


@linux_only
def test_a_folder_is_looked_at_again_once_its_fifos_have_gone(tmp_path, trees, hpcp_mod, monkeypatch):
	# (There can be many, and the way to it can lead to another folder by then: that one stays.)
	new, base = trees
	for tree in trees:
		_write(tree / 'app' / 'f', 'f')
		(tree / 'other' / 'run').mkdir(parents=True)
	(base / 'app' / 'run').mkdir()
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	os.mkfifo(str(base / 'app' / 'run' / 'pipe'))
	monkeypatch.setattr(hpcp_mod, '_mount_type', lambda dev: 'ext4')
	unlink = os.unlink
	def meanwhile(path, *args, **kwargs):
		unlink(path, *args, **kwargs)
		if path == 'pipe':
			os.rename(str(base / 'app'), str(base / 'moved'))
			_to('other', base / 'app')
	monkeypatch.setattr(hpcp_mod.os, 'unlink', meanwhile)
	assert _patched(tmp_path / 'vol', base)['failed'] == 1 and names(base) == ['app', 'moved/f', 'moved/run/', 'other/run/']
	assert hpcp_mod.ERRORS[0].startswith('Remove directory failed: app/run/: '), hpcp_mod.ERRORS


@linux_only
def test_a_tree_that_goes_by_force_goes_in_the_folder_that_was_checked(tmp_path, trees, hpcp_mod, monkeypatch):
	# (Or not at all: the mounts are read between the last look and the removal.)
	new, base = trees
	for tree in trees:
		_write(tree / 'app' / 'f', 'f')
		_write(tree / 'other' / 'run' / 'own', 'of its own')
	(base / 'app' / 'run').mkdir()
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	_write(base / 'app' / 'run' / 'more', 'm')
	remove = hpcp_mod._remove_tree_around_mounts
	def meanwhile(*args, **kwargs):
		os.rename(str(base / 'app'), str(base / 'moved'))
		_to('other', base / 'app')
		return remove(*args, **kwargs)
	monkeypatch.setattr(hpcp_mod, '_remove_tree_around_mounts', meanwhile)
	assert _patched(tmp_path / 'vol', base, force=True)['failed'] == 1 and names(base) == ['app', 'moved/f', 'moved/run/more', 'other/run/own']


@linux_only
def test_a_filesystem_that_the_patch_does_not_touch_is_not_named_as_left(tmp_path, trees, hpcp_mod, monkeypatch):
	new, base = trees
	(base / 'boot').mkdir()
	_write(new / 'boot' / 'kernel', 'k')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	_fake_mounts(hpcp_mod, monkeypatch, (base, 'ext4'), (base / 'boot', 'ext4'))
	def copy(*args):
		raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	assert _patched(tmp_path / 'vol', base)['failed'] == 1
	assert [error for error in hpcp_mod.ERRORS if 'not patched yet' in error] == []


@linux_only
def test_no_more_than_one_copy_stands_beside_the_old_files_where_there_is_little_room(tmp_path, trees, hpcp_mod, monkeypatch):
	'''The workers copy faster than one parent writes to disk and renames, and nearly every new version stood beside its old one: a patch of many
	files that change ran out of room where each alone had plenty.'''
	new, base = trees
	for index in range(24):
		_write(base / ('f%d' % index), b'1' * 4096)
		_write(new / ('f%d' % index), b'2' * 4096)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, waiting, fsync_file = tmp_path / 'target', [], hpcp_mod._fsync_file
	_clone(base, target)
	def slow(path, *args):
		waiting.append(sum(name.startswith('.hpcp_tmp_') for name in os.listdir(str(target))))
		time.sleep(0.05)
		return fsync_file(path, *args)
	monkeypatch.setattr(hpcp_mod, '_fsync_file', slow)
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: 60000)
	hpcp_mod._get_file_list_cache.clear()
	assert hpcp_mod.apply_patch_tree([str(tmp_path / 'vol')], str(target), max_workers=2)['failed'] == 0
	assert waiting == [1] * 24 and _changes(hpcp_mod, new, target) == []


@linux_only
@pytest.mark.parametrize('free, inodes, first', [(1 << 40, 3, 'cccrrr'), (20000, 3, 'crcrcr'), (1 << 40, 2, 'ccccrcrcr')], ids=['room-for-all', 'little-room', 'few-inodes'])
def test_what_is_replaced_is_renamed_once_all_of_it_is_copied(tmp_path, trees, hpcp_mod, monkeypatch, free, inodes, first):
	'''A new ld.so meets the old libc from the rename of the one to that of the other, and hpcp started a cp for each file meanwhile.'''
	new, base = trees
	for name in ('ld.so', 'libb.so', 'libc.so'):
		_write(base / 'lib' / name, b'1' * 8192)
		_write(new / 'lib' / name, b'2' * 8192)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, order, replace = tmp_path / 'target', [], os.replace
	_clone(base, target)
	def copy(*args):
		order.append('c')
		if sum('.hpcp_tmp_' in name for name in os.listdir(str(target / 'lib'))) == inodes:
			raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
		COPY(*args)
	def renamed(*args, **kwargs):
		order.append('r')
		return replace(*args, **kwargs)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	monkeypatch.setattr(hpcp_mod.os, 'replace', renamed)
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: free)
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and ''.join(order) == first and _changes(hpcp_mod, new, target) == []


@linux_only
@pytest.mark.parametrize('ends, free', [('fails', 1 << 40), ('fails', 1024), ('stops', 1 << 40)], ids=['fails', 'fails-with-little-room', 'stops'])  # (on f2fs these files take 512 bytes each)
def test_copies_that_wait_for_their_rename_leave_nothing_behind(tmp_path, trees, hpcp_mod, monkeypatch, capsys, ends, free):
	'''Nor does one of them take the place of an old file where another could not be made: a new ld.so with the old libc, and no program starts
	any more, also not the cp of the next run. (A link neither. What had no old version there is written.)'''
	new, base = trees
	for name in 'abc':
		_write(base / name, 'old')
		_write(new / name, 'new')
	_to('a', base / 'link')
	_to('b', new / 'link')
	_write(base / 'conf', 'a file')
	_write(new / 'conf' / 'main', 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	def copy(src_path, *args):
		if src_path.endswith('/c'):
			raise _Stopped if ends == 'stops' else OSError(errno.EIO, os.strerror(errno.EIO))
		COPY(src_path, *args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: free)
	one_by_one = free < 1 << 40
	with pytest.raises(_Stopped) if ends == 'stops' else contextlib.suppress():
		assert _patched(tmp_path / 'vol', target)['failed'] == (1 if one_by_one else 4)
	assert names(target) == ['a', 'b', 'c', 'conf/' if ends == 'stops' else 'conf/main', 'link']
	assert [(target / name).read_text() for name in 'abc'] == (['new', 'new', 'old'] if one_by_one else ['old'] * 3)
	assert os.readlink(str(target / 'link')) == ('b' if one_by_one else 'a')
	if ends == 'fails':
		assert ('3 path(s) wait for a re-run, as something that goes with or before them could not be written\n' in capsys.readouterr().err) == (not one_by_one)
		monkeypatch.setattr(hpcp_mod, '_copy_payload', COPY)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == []


@linux_only
@pytest.mark.parametrize('kind', ['file', 'link'])
def test_a_stop_between_two_renames_waits_for_the_last(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch, kind):
	'''A Ctrl-C after the rename of ld.so and before that of libc.so left a system in which no program started, also not the next run.'''
	new, base = trees
	for tree, text in ((base, 'old'), (new, 'new')):
		for name in ('ld.so', 'libc.so'):
			if kind == 'link':
				_to(name + '.' + text, tree / 'lib' / name)
			else:
				_write(tree / 'lib' / name, text)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, replace, seen = tmp_path / 'target', os.replace, []
	_clone(base, target)
	for name, value in (('_MAIN_PID', os.getpid()), ('_STOPPED', None), ('_STOPPED_PID', None), ('_STOP_ACTED', False), ('_STOP_NOTED', False),
			('_pass_stop_on', lambda signum: None)):
		monkeypatch.setattr(hpcp_mod, name, value)
	def renamed(*args, **kwargs):
		replace(*args, **kwargs)
		seen.append(os.path.basename(args[1]))
		if len(seen) == 1:
			hpcp_mod._stop(signal.SIGINT, None)
	monkeypatch.setattr(hpcp_mod.os, 'replace', renamed)
	with pytest.raises(KeyboardInterrupt):
		_patched(tmp_path / 'vol', target)
	assert seen == ['ld.so', 'libc.so'] and _changes(hpcp_mod, new, target) == [] and names(target) == ['lib/ld.so', 'lib/libc.so']


@linux_only
def test_a_folder_in_another_case_that_is_there_already_goes_and_comes_in_one_step(tmp_path, trees, hpcp_mod, monkeypatch):
	# (A target blind to case that hpcp does not know as such: the new name leads to the old folder, which has another mode than the new.)
	new, base = trees
	_write(base / 'B' / 'x', 'old')
	_write(new / 'b' / 'x', 'new')
	os.chmod(str(new / 'b'), 0o700)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	_, rows, roots = hpcp_mod.load_patch_volumes([str(tmp_path / 'vol')])
	plan = hpcp_mod._plan_section('root', rows, roots, str(target), True, False, 1)
	plan = plan._replace(checks=[check._replace(action='conflict', found='d:40755:0:0:-') if check.row.path == 'b/' else check for check in plan.checks])
	parts = [[check.row.path for check in part.checks] for part in hpcp_mod._steps_of(plan)]
	assert [sorted(part) for part in parts] == [[], ['B/', 'B/x', 'b/', 'b/x'], []]


@linux_only
def test_a_sparse_file_needs_the_room_of_its_blocks(tmp_path, trees, hpcp_mod, monkeypatch, capsys):
	# (/var/log/lastlog has a place for every user ID: gigabytes by its size, and nothing on disk.)
	new, base = trees
	for tree, when in ((base, 1_400_000_000), (new, 1_500_000_000)):
		_write(tree / 'lastlog', 'x')
		os.truncate(str(tree / 'lastlog'), 64 << 20)
		os.utime(str(tree / 'lastlog'), (when, when))
	_write(base / 'gone', b'1' * (1 << 20))
	_write(new / 'comes', b'1' * (1 << 20))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	if os.stat(str(tmp_path / 'vol' / 'lastlog')).st_blocks > 2048:
		pytest.skip('no sparse files here')
	target, log = tmp_path / 'target', []
	_clone(base, target)
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: 8 << 20)
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0
	assert _names_changed(log) == [('replace', 'comes'), ('replace', 'lastlog'), ('unlink', 'gone')]
	assert _notes(capsys.readouterr().out) == []


# ---- A patch: the copy that hpcp makes itself

def _acl(*entries):
	return struct.pack('<I', 2) + b''.join(struct.pack('<HHI', *entry) for entry in entries)


_KINDS = ['empty', 'one-byte', 'pieces', 'hole-first', 'hole-between', 'hole-last', 'all-hole', 'read-only', 'no-rights', 'set-id', 'xattr', 'acl', pytest.param('owner', marks=root_only),
	pytest.param('capability', marks=root_only)]


def _of_a_kind(path, kind):
	pieces = {'empty': (), 'one-byte': ((0, 1),), 'hole-first': ((1 << 20, 9000),), 'hole-between': ((0, 5000), (3 << 20, 70000)), 'hole-last': ((0, 5000), (2 << 20, 0)),
		'all-hole': ((1 << 20, 0),)}.get(kind, ((0, 70001),))
	with open(str(path), 'wb') as f:
		for at, size in pieces:
			f.seek(at)
			f.write(os.urandom(size))
		f.truncate()
	try:
		if kind == 'xattr':
			os.setxattr(str(path), 'user.a', b'v' * 300)
		elif kind == 'acl':
			os.setxattr(str(path), 'system.posix_acl_access', _acl((1, 6, 0xffffffff), (2, 4, 1234), (4, 4, 0xffffffff), (16, 5, 0xffffffff), (32, 0, 0xffffffff)))
		elif kind == 'capability':
			os.setxattr(str(path), 'security.capability', struct.pack('<IIIII', 0x02000001, 1 << 10, 0, 0, 0))
	except OSError as e:
		pytest.skip('no %s here: %s' % (kind, e))
	if kind == 'owner':
		os.chown(str(path), 1234, 2345)
	if kind != 'acl':
		os.chmod(str(path), {'read-only': 0o444, 'no-rights': 0, 'set-id': 0o6755, 'owner': 0o4710}.get(kind, 0o640))
	os.utime(str(path), ns=(1_400_000_000_123_456_789, 1_300_000_000_987_654_321))


def _shown(path):
	st = os.stat(str(path))
	os.chmod(str(path), st.st_mode | 0o400)
	with open(str(path), 'rb') as f:
		data = f.read()
	return (oct(st.st_mode), st.st_uid, st.st_gid, st.st_size, st.st_mtime_ns, st.st_blocks * 512 < st.st_size, data,
		{name: os.getxattr(str(path), name) for name in os.listxattr(str(path)) if name != 'security.selinux'})


@linux_only
@pytest.mark.parametrize('kind', _KINDS)
@pytest.mark.parametrize('piece', [4099, None], ids=['small-pieces', ''])
def test_a_patch_s_copy_is_the_one_that_cp_makes(tmp_path, hpcp_mod, monkeypatch, kind, piece):
	'''hpcp makes it by itself: cp loads libraries that the patch may be replacing.'''
	if kind == 'no-rights' and os.geteuid():
		pytest.skip('only root reads it')
	_of_a_kind(tmp_path / 'x', kind)
	if piece:
		monkeypatch.setattr(hpcp_mod, '_COPY_PIECE', piece)
	subprocess.run(['cp', '-af', str(tmp_path / 'x'), str(tmp_path / 'by-cp')], check=True)
	COPY(str(tmp_path / 'x'), str(tmp_path / 'itself'))
	assert _shown(tmp_path / 'itself') == _shown(tmp_path / 'by-cp')


@linux_only
def test_a_copy_is_the_runner_s_alone_until_all_is_in_it(tmp_path, usual_umask, hpcp_mod, monkeypatch):
	_write(tmp_path / 'x', 'x' * 10000)
	os.chmod(str(tmp_path / 'x'), 0o644)
	settle, seen = hpcp_mod._settle_identical, []
	def settled(src_path, src_st, dest, *args, **kwargs):
		seen.append((os.stat(dest).st_mode & 0o7777, os.stat(dest).st_size, kwargs))
		return settle(src_path, src_st, dest, *args, **kwargs)
	monkeypatch.setattr(hpcp_mod, '_settle_identical', settled)
	COPY(str(tmp_path / 'x'), str(tmp_path / 'y'))
	assert [(mode, size) for mode, size, _ in seen] == [(0o600, 10000)] and os.stat(str(tmp_path / 'y')).st_mode & 0o7777 == 0o644
	assert seen[0][2]['read_fd'] is not None  # (by the file that was written, whatever has its name)


@linux_only
def test_a_copy_that_finds_a_name_taken_writes_nothing_there(tmp_path, hpcp_mod):
	_write(tmp_path / 'x', 'new')
	_write(tmp_path / 'other', 'of its own')
	_to('other', tmp_path / 'y')
	with pytest.raises(FileExistsError):
		COPY(str(tmp_path / 'x'), str(tmp_path / 'y'))
	assert (tmp_path / 'other').read_text() == 'of its own'


@linux_only
def test_a_copy_is_made_through_no_link(tmp_path, hpcp_mod):
	# (Its folder is named by its real path: a link on it has come since the check.)
	_write(tmp_path / 'x', 'new')
	(tmp_path / 'other' / 'below').mkdir(parents=True)
	_to('other', tmp_path / 'd')
	for name in ('d/y', 'd/below/y'):
		with pytest.raises(OSError):
			COPY(str(tmp_path / 'x'), str(tmp_path / name))
	assert names(tmp_path / 'other') == ['below/']


@linux_only
@pytest.mark.parametrize('answer', [0, errno.EPERM, errno.ENOTSUP, errno.EINVAL], ids=['set', 'EPERM', 'ENOTSUP', 'EINVAL'])
def test_a_copy_has_the_label_that_the_patch_holds(tmp_path, hpcp_mod, monkeypatch, answer):
	# (SELinux's, an xattr like others. Where a target takes none, that is no error, as with cp -a.)
	_write(tmp_path / 'x', 'x')
	listxattr, getxattr, setxattr, removexattr = hpcp_mod._XATTRS
	label, given = b'system_u:object_r:bin_t:s0\0', []
	def names_of(path, **how):
		return [name for name in listxattr(path, **how) if name != 'security.selinux'] + ['security.selinux'] * (path == str(tmp_path / 'x'))
	def value_of(path, name, **how):
		return label if name == 'security.selinux' and path == str(tmp_path / 'x') else getxattr(path, name, **how)
	def give(path, name, value, **how):
		if name != 'security.selinux':
			return setxattr(path, name, value, **how)
		given.append((os.fstat(path).st_ino, value))
		if answer:
			raise OSError(answer, os.strerror(answer))
	monkeypatch.setattr(hpcp_mod, '_XATTRS', (names_of, value_of, give, removexattr))
	COPY(str(tmp_path / 'x'), str(tmp_path / 'y'))
	assert given == [(os.stat(str(tmp_path / 'y')).st_ino, label)] and (tmp_path / 'y').read_text() == 'x'


class _Source:
	'''A file that is read as any other, but for what happens at its second read.'''
	def __init__(self, path, then):
		self.file, self.then, self.reads = open(path, 'rb', 0), then, 0

	def readinto(self, piece):
		self.reads += 1
		if self.reads == 2:
			self.then()
		return self.file.readinto(piece)

	def __getattr__(self, name):
		return getattr(self.file, name)

	def __enter__(self):
		return self

	def __exit__(self, *args):
		self.file.close()


def _reads(monkeypatch, hpcp_mod, source, then):
	'''hpcp reads source, a path, 5,000 bytes at a time, and then() comes before its second read.'''
	monkeypatch.setattr(hpcp_mod, '_COPY_PIECE', 5000)
	monkeypatch.setattr(hpcp_mod, 'open', lambda path, *args, **kwargs: _Source(path, then) if path == source else open(path, *args, **kwargs), raising=False)


@linux_only
@pytest.mark.parametrize('metadata', [True, False], ids=['', 'FAT'])
def test_a_copy_has_its_whole_length_before_its_data(tmp_path, hpcp_mod, monkeypatch, metadata):
	# (XFS keeps room behind the end of a file that grows, also in the hole that comes there. FAT has no holes: it would write zeros up to the end first.)
	_write(tmp_path / 'x', 'n' * 20000)
	os.truncate(str(tmp_path / 'x'), 1 << 20)
	seen = []
	_reads(monkeypatch, hpcp_mod, str(tmp_path / 'x'), lambda: seen.append((tmp_path / 'y').stat().st_size))
	COPY(str(tmp_path / 'x'), str(tmp_path / 'y'), metadata)
	assert seen == [1 << 20 if metadata else 5000] and (tmp_path / 'y').read_bytes() == (tmp_path / 'x').read_bytes()


@linux_only
def test_a_copy_that_is_told_to_end_ends_at_its_next_piece(tmp_path, hpcp_mod, monkeypatch):
	_write(tmp_path / 'x', 'n' * 20000)
	ended = []
	_reads(monkeypatch, hpcp_mod, str(tmp_path / 'x'), lambda: ended.append(True))
	with pytest.raises(RuntimeError, match='stopped'):
		COPY(str(tmp_path / 'x'), str(tmp_path / 'y'), True, ended)


@linux_only
@pytest.mark.parametrize('content', ['data', 'sparse'])
@pytest.mark.parametrize('what, said', [('fails', 'Input/output error'), ('shrinks', 'is shorter than it was|No such device or address'), ('stops', None)])
def test_a_copy_that_breaks_off_leaves_the_old_file_and_nothing_else(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch, what, said, content):
	new, base = trees
	_write(base / 'x', 'old')
	_write(new / 'x', 'n' * 20480)  # (whole blocks: where it is sparse, all that comes after them is a hole)
	if content == 'sparse':
		os.truncate(str(new / 'x'), 1 << 20)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, source = tmp_path / 'target', str(tmp_path / 'vol' / 'x')
	_clone(base, target)
	def then():
		if what == 'shrinks':
			os.truncate(source, 6000 if content == 'data' else 20480)
		else:
			raise OSError(errno.EIO, os.strerror(errno.EIO)) if what == 'fails' else KeyboardInterrupt
	_reads(monkeypatch, hpcp_mod, source, then)
	with pytest.raises(KeyboardInterrupt) if what == 'stops' else contextlib.suppress():
		assert _patched(tmp_path / 'vol', target)['failed'] == 1
	assert names(target) == ['x'] and (target / 'x').read_text() == 'old'
	assert what == 'stops' or re.search('^Copy failed: x: .*(' + said + ')', hpcp_mod.ERRORS[0]), hpcp_mod.ERRORS


@linux_only
@pytest.mark.parametrize('workers', [1, 2])
def test_a_patch_names_each_file_that_it_copies_where_it_is_asked_to_say_more(tmp_path, trees, hpcp_mod, capsys, workers):
	new, base = trees
	for name in ('d/x', 'y'):
		_write(new / name, 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	capsys.readouterr()
	hpcp_mod._get_file_list_cache.clear()
	assert hpcp_mod.apply_patch_tree([str(tmp_path / 'vol')], str(base), max_workers=workers, verbose=True)['failed'] == 0
	assert {line for line in capsys.readouterr().out.splitlines() if line.startswith('Copying ') and 'worker' not in line} == {'Copying d/x', 'Copying y'}


@linux_only
def test_a_stop_ends_the_copies_that_threads_are_making(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# (At their next piece: nobody waits for gigabytes.)
	new, base = trees
	for name in 'abcdef':
		_write(base / name, 'old')
		_write(new / name, 'new')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, said = tmp_path / 'target', []
	_clone(base, target)
	def copy(src_path, dest, metadata, ended, *more):
		if src_path.endswith('/a'):
			hpcp_mod._stop(signal.SIGINT, None)
		until = time.monotonic() + 30
		while not ended and time.monotonic() < until:
			time.sleep(0.01)
		try:
			COPY(src_path, dest, metadata, ended, *more)
		except RuntimeError as e:
			said.append(str(e))
			raise
	for name, value in (('_MAIN_PID', os.getpid()), ('_STOPPED', None), ('_STOPPED_PID', None), ('_STOP_ACTED', False), ('_STOP_NOTED', False),
			('_pass_stop_on', lambda signum: None), ('_copy_payload', copy)):
		monkeypatch.setattr(hpcp_mod, name, value)
	hpcp_mod._get_file_list_cache.clear()
	with pytest.raises(KeyboardInterrupt):
		hpcp_mod.apply_patch_tree([str(tmp_path / 'vol')], str(target), max_workers=2)
	assert said and set(said) == {'stopped'} and names(target) == list('abcdef') and {(target / name).read_text() for name in 'abcdef'} == {'old'}


_ALONE = r'''
import os
import subprocess
import sys
import multiprocessing.process
import hpcp

def main():
	vol, target, how = sys.argv[1:]
	loaded, started, threads = [], [], 'concurrent.futures.thread' in sys.modules
	def first(call):
		def gone(path, *args, **kwargs):
			done = call(path, *args, **kwargs)
			if not loaded and kwargs.get('dir_fd', kwargs.get('dst_dir_fd')) and (args or (path,))[0][:1] in ('o', 'm'):  # (a name of the patch, not a file of Python's own)
				loaded.append(set(sys.modules))
			return done
		return gone
	def told(call):
		def start(*args, **kwargs):
			if loaded:
				started.append(call.__qualname__)
			return call(*args, **kwargs)
		return start
	os.unlink, os.rmdir, os.replace = first(os.unlink), first(os.rmdir), first(os.replace)
	if how == 'one-at-a-time':
		hpcp._room_on = lambda plans: (False, True, 'made up')
	for owner, name in ((subprocess.Popen, '__init__'), (multiprocessing.process.BaseProcess, 'start')):
		setattr(owner, name, told(getattr(owner, name)))
	entry = {'devnum': (0, 99), 'root': '/', 'options': ['rw'], 'source': 'none'}
	hpcp._mountinfo_entries = lambda *_: [dict(entry, mount_point=target, fstype='ext4'), dict(entry, mount_point=target + '/efi', fstype='vfat', devnum=(0, 98))]
	copy, full = hpcp._copy_payload, []
	def copied(src_path, *args):
		if src_path.endswith('/m1') and not full:
			full.append(1)
			raise OSError(28, 'No space left on device')
		copy(src_path, *args)
	hpcp._copy_payload = copied
	summary = hpcp.apply_patch_tree([vol], target, max_workers=4)
	print('RESULT', summary['failed'], len(full), len(loaded), started, sorted(set(sys.modules) - loaded[0]), threads)

if __name__ == '__main__':
	main()
'''


@linux_only
@pytest.mark.parametrize('how', ['all-beside', 'one-at-a-time'])
def test_from_its_first_deletion_on_a_patch_starts_no_process_and_loads_no_module(tmp_path, trees, how):
	'''What they need may be among what the patch replaces: where files take their places one at a time, from the first of them on.
	(Enough paths for the pool that reads many of them, a filesystem that comes after the one whose
	deletions went first, and one that has names for the old attributes of FAT.)'''
	new, base = trees
	for number in range(300):
		_write(base / 'both' / ('o%d' % number), 'o')
		_write(base / 'both' / ('m%d' % number), 'old')
		_write(new / 'both' / ('m%d' % number), 'new')
		_write(new / 'efi' / ('n%d' % number), 'n')
	_write(base / 'efi' / 'grub.cfg', 'old')
	_write(new / 'efi' / 'grub.cfg', 'new')
	_patch_from(hpcp, new, base, [tmp_path / 'vol'])
	_write(tmp_path / 'alone.py', _ALONE)
	done = subprocess.run([sys.executable, str(tmp_path / 'alone.py'), str(tmp_path / 'vol'), str(base), how], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
		env=dict(os.environ, PYTHONPATH=os.path.dirname(hpcp.__file__)))
	shown = done.stdout.decode()
	assert [line for line in shown.splitlines() if line.startswith('RESULT')] == ['RESULT 0 1 1 [] [] True'], shown
