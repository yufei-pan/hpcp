'''hpcp 10.10: patches, images and comparisons.'''
import errno
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile

import pytest

import hpcp

from test_1006_images import _Terminal, _file, tools  # noqa: F401 (tools is a fixture)
from test_1006_names import names
from test_1007 import swapped  # noqa: F401 (a fixture)
from test_1009 import COPY, _changes_of, _patched, linux_only
from test_dd_fs_params import _detach_loops_for_image, _fake_tool, requires_root_and_tools
from test_diff_image import _changes, _clone, _fake_mounts, _patch_from, _write, trees  # noqa: F401 (trees is a fixture)
from test_landings import run

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')


# ---- A patch: a copy that waits for its rename runs as nobody else

def _hidden(target):
	'''{a hidden copy below target: its mode}'''
	return {str(path): stat.S_IMODE(os.lstat(str(path)).st_mode) for path in target.rglob('.hpcp_tmp_*')}


def _programs(new, base, shared=False):
	for tree, text in ((new, 'new'), (base, 'old')):
		for name, mode in (('a', 0o4755), ('b', 0o2711), ('c', 0o755), ('d', 0o6550)):
			_write(tree / 'bin' / name, text + name)
			os.chmod(str(tree / 'bin' / name), mode)
		os.chmod(str(tree / 'bin'), 0o777 if shared else 0o755)


@linux_only
@pytest.mark.parametrize('workers', [1, 4])
@pytest.mark.parametrize('shared', [False, True], ids=['', 'where-others-may-write'])
def test_a_copy_that_waits_for_its_rename_runs_as_nobody_else(tmp_path, usual_umask, trees, hpcp_mod, monkeypatch, shared, workers):
	'''What a kill or a power cut leaves: 10.09 left each of them with its set-ID bits, for as long as nobody removed it.'''
	new, base = trees
	_programs(new, base, shared)
	capable, capability = os.stat(str(new / 'bin' / 'c')).st_size, hpcp_mod._capability
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, seen = tmp_path / 'target', []
	_clone(base, target)
	# (Only root can give a file a capability: c, a copy of which is asked for one by its descriptor, stands for one that has it.)
	monkeypatch.setattr(hpcp_mod, '_capability', lambda src: b'one' if os.fstat(src).st_mode & 0o7777 == 0o755 and os.fstat(src).st_size == capable else capability(src))
	for name in ('chmod', 'replace'):
		def looked_at(*args, call=getattr(os, name), **kwargs):
			seen.append(sorted(_hidden(target).values()))
			return call(*args, **kwargs)
		monkeypatch.setattr(hpcp_mod.os, name, looked_at)
	hpcp_mod._get_file_list_cache.clear()
	assert hpcp_mod.apply_patch_tree([str(tmp_path / 'vol')], str(target), max_workers=workers)['failed'] == 0
	monkeypatch.undo()
	assert [0o600] * 4 in seen, seen  # (all four are there before the first takes its place)
	# One has its bits for the moment in which it takes its place, however many are copied at once.
	assert max(sum(mode != 0o600 for mode in modes) for modes in seen) <= 1, seen
	assert _changes(hpcp_mod, new, target) == [] and names(target) == ['bin/a', 'bin/b', 'bin/c', 'bin/d']


@linux_only
def test_a_copy_whose_owner_cannot_be_given_gets_no_set_id_bit_for_it(tmp_path, usual_umask, trees, hpcp_mod, monkeypatch):
	# (Its mode is the one that it ended with, not the one that the patch names: that was given to a file of another owner once.)
	if not os.geteuid():
		pytest.skip('root can give every owner')
	new, base = trees
	_programs(new, base)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, settle = tmp_path / 'target', hpcp_mod._settle_identical
	_clone(base, target)

	class Anothers:
		'''A file of the patch that is another user's: its look, but for its owner.'''
		def __init__(self, st):
			self.st, self.st_uid = st, st.st_uid + 1
		def __getattr__(self, name):
			return getattr(self.st, name)
	monkeypatch.setattr(hpcp_mod, '_settle_identical', lambda src_path, src_st, *args, **kwargs: settle(src_path, Anothers(src_st), *args, **kwargs))
	_patched(tmp_path / 'vol', target)
	assert {name: oct(os.stat(str(target / 'bin' / name)).st_mode & 0o7777) for name in 'abcd'} == {'a': '0o755', 'b': '0o2711', 'c': '0o755', 'd': '0o2550'}
	assert all((target / 'bin' / name).read_text() == 'new' + name for name in 'bacd') and not _hidden(target)


@linux_only
@pytest.mark.parametrize('how', ['link', 'hard-link', 'file'])
def test_a_set_id_bit_is_for_no_other_file_that_has_the_name_of_a_copy(tmp_path, usual_umask, trees, hpcp_mod, reset_hpcp_globals, monkeypatch, how):
	new, base = trees
	_programs(new, base, shared=True)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, other, replace = tmp_path / 'target', tmp_path / 'other', os.replace
	_clone(base, target)
	_write(other, 'newa')
	os.chmod(str(other), 0o700)
	def another_comes(*args, **kwargs):
		monkeypatch.setattr(hpcp_mod.os, 'replace', replace)
		result = replace(*args, **kwargs)
		for path in _hidden(target):
			replace(path, str(tmp_path / os.path.basename(path)))  # (it keeps its inode number, which another file could have at once if it went)
			if how == 'link':
				os.symlink(str(other), path)
			elif how == 'hard-link':
				os.link(str(other), path)
			else:
				_write(tmp_path / 'made', 'newb')
				replace(str(tmp_path / 'made'), path)
		return result
	monkeypatch.setattr(hpcp_mod.os, 'replace', another_comes)
	assert _patched(tmp_path / 'vol', target)['failed'] > 0
	assert os.stat(str(other)).st_mode & 0o7777 == 0o700
	assert {name: (target / 'bin' / name).read_text() for name in 'abd'} == {'a': 'newa', 'b': 'oldb', 'd': 'oldd'} and not _hidden(target)
	assert all(any(error.startswith('Copy failed: bin/%s: ' % name) for error in hpcp_mod.ERRORS) for name in 'bd'), hpcp_mod.ERRORS


@linux_only
def test_a_set_id_bit_is_for_no_file_of_another_user_s(tmp_path, usual_umask, trees, hpcp_mod, reset_hpcp_globals, monkeypatch):
	'''Also where all else that hpcp asks of the file at a copy's name is as it was.'''
	new, base = trees
	_programs(new, base, shared=True)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, rename, fstat, looks = tmp_path / 'target', hpcp_mod._rename_copy, os.fstat, {}
	_clone(base, target)
	class Anothers:
		'''The look of a file, but for its owner.'''
		def __init__(self, st):
			vars(self).update({name: getattr(st, name) for name in dir(st) if name.startswith('st_')}, st_uid=st.st_uid + 1)
	def another_comes(job, *args, **kwargs):
		if job[0].path == 'bin/b':
			copy = os.lstat(job[3])
			_write(tmp_path / 'made', 'hisb')
			os.replace(str(tmp_path / 'made'), job[3])
			made = os.lstat(job[3])
			looks[made.st_dev, made.st_ino] = Anothers(copy)
		return rename(job, *args, **kwargs)
	def look(fd):
		st = fstat(fd)
		return looks.get((st.st_dev, st.st_ino), st)
	monkeypatch.setattr(hpcp_mod, '_rename_copy', another_comes)
	monkeypatch.setattr(hpcp_mod.os, 'fstat', look)
	assert _patched(tmp_path / 'vol', target)['failed'] == 1
	assert {name: (target / 'bin' / name).read_text() for name in 'abd'} == {'a': 'newa', 'b': 'oldb', 'd': 'newd'} and not _hidden(target)


@linux_only
@pytest.mark.parametrize('workers', [1, 4])
def test_a_program_gets_its_owner_and_its_rights_as_it_takes_its_place(tmp_path, usual_umask, trees, hpcp_mod, monkeypatch, workers):
	'''Once, and right before its rename: until then its copy is the runner's alone, whosever the program is.'''
	new, base = trees
	_programs(new, base)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log, settle, replace = tmp_path / 'target', [], hpcp_mod._settle_identical, os.replace
	_clone(base, target)
	monkeypatch.setattr(hpcp_mod, '_settle_identical', lambda path, *args, **kwargs: log.append(('given', os.path.basename(path))) or settle(path, *args, **kwargs))
	monkeypatch.setattr(hpcp_mod.os, 'replace', lambda path, name, **kwargs: log.append(('renamed', name)) or replace(path, name, **kwargs))
	hpcp_mod._get_file_list_cache.clear()
	assert hpcp_mod.apply_patch_tree([str(tmp_path / 'vol')], str(target), max_workers=workers)['failed'] == 0
	assert all(log.count(('given', name)) == 1 and log[log.index(('renamed', name)) - 1] == ('given', name) for name in 'abd'), log


@linux_only
def test_a_program_whose_xattrs_find_no_room_has_the_deletions_go_first(tmp_path, usual_umask, trees, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	'''An xattr can need a block of its own: as where a file finds none, what the patch deletes makes the room.'''
	new, base = trees
	_programs(new, base)
	_write(base / 'gone', 'g')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, settle, others = tmp_path / 'target', hpcp_mod._settle_identical, []
	_clone(base, target)
	def full(src_path, *args, **kwargs):
		if src_path.endswith('/bin/b'):
			if (target / 'gone').exists():
				raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
			others.append([(target / 'bin' / name).read_text() for name in 'acd'])
		return settle(src_path, *args, **kwargs)
	monkeypatch.setattr(hpcp_mod, '_settle_identical', full)
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and hpcp_mod.ERRORS == []
	assert 'finds no room for bin/b ' in capsys.readouterr().out
	assert others == [['newa', 'newc', 'newd']]  # (not half of them while the deletions run)
	assert _changes(hpcp_mod, new, target) == [] and not _hidden(target)


# ---- A patch: what waits for a file that cannot be copied is one line

@linux_only
def test_what_waits_for_a_file_that_cannot_be_copied_is_one_line_with_its_number(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	'''10.09 said an error for each file that waited, with both of its states, and all of them again in the last line of the run.'''
	new, base = trees
	for tree, text in ((new, 'new'), (base, 'old')):
		for i in range(20):
			_write(tree / 'lib' / ('f%02d' % i), text)
		os.symlink('f' + text, str(tree / 'link'))
	for name in ('a', 'b/c'):
		_write(base / 'usr' / name, 'x')
	os.symlink('lib', str(new / 'usr'))
	_write(base / 'old', 'goes last')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	def copy(src_path, *args):
		if src_path.endswith('/f07'):
			raise OSError(errno.EIO, os.strerror(errno.EIO))
		COPY(src_path, *args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	capsys.readouterr()
	summary = _patched(tmp_path / 'vol', target)
	shown = capsys.readouterr().err.splitlines()
	assert len(shown) == 3 and shown[0].startswith('Copy failed: lib/f07: ') and shown[1].startswith('Patch verify error: M lib/f07: expected '), shown
	# (19 files, two links, the folder that one of them takes the place of, with the three names in it, and the last deletion.)
	assert shown[2] == '26 path(s) wait for a re-run, as something that goes with or before them could not be written'
	assert len(hpcp_mod.ERRORS) == 2 and (summary['failed'], summary['deleted']) == (25, 4)  # (each that is not as the patch has it counts as failed, as before)
	hpcp_mod.ERRORS.clear()
	monkeypatch.setattr(hpcp_mod, '_copy_payload', COPY)
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == [] and not hpcp_mod.ERRORS


# ---- A patch: what a filesystem that is too small holds back

@linux_only
@pytest.mark.parametrize('fails', ['data', 'lib/modules/2/more.ko', None], ids=['an-old-file-stays', 'a-new-one-is-missing', 'none'])
@pytest.mark.parametrize('small', [False, True], ids=['', 'and-a-small-boot'])
def test_where_the_deletions_went_first_a_file_that_still_finds_no_room_does_not_part_boot_from_its_modules(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, fails, small):
	'''10.09 left /boot as it was then: a kernel whose modules had gone, while those of the new one were there.'''
	new, base = trees
	for tree, version in ((base, '1'), (new, '2')):
		_write(tree / 'lib' / 'modules' / version / 'drv.ko', version)
		_write(tree / 'boot' / ('kernel-' + version), version)
		_write(tree / 'boot' / 'grub.cfg', 'kernel-' + version)
		_write(tree / 'data', version)
	_write(new / 'lib' / 'modules' / '2' / 'more.ko', '2')
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, full = tmp_path / 'target', [name for name in ('data' if fails is None else fails, 'boot/kernel-2' if small else None) if name]
	_clone(base, target)
	_fake_mounts(hpcp_mod, monkeypatch, (target, 'ext4'), (target / 'boot', 'ext4'))
	def copy(src_path, *args):
		name = os.path.relpath(src_path, str(tmp_path / 'vol'))
		if name in full:
			if name != fails:  # (the deletions give it its room)
				full.remove(name)
			raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
		COPY(src_path, *args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	capsys.readouterr()
	failed = _patched(tmp_path / 'vol', target)['failed']
	kernel = (target / 'boot' / 'grub.cfg').read_text()
	shown = capsys.readouterr().err
	if fails is None:
		assert failed == 0 and _changes(hpcp_mod, new, target) == [] and 'wait for a re-run' not in shown
	elif fails == 'data':
		# What /boot brings is there, and only its last step waits: where its own deletions went first, none does.
		assert failed == 1 and (target / 'data').read_text() == '1' and names(target / 'lib' / 'modules') == ['2/drv.ko', '2/more.ko']
		assert kernel == 'kernel-2' and names(target / 'boot') == ['grub.cfg'] + ['kernel-1'] * (not small) + ['kernel-2']
		assert ('1 path(s) wait for a re-run' in shown) is not small and [error.partition(': ')[0] for error in hpcp_mod.ERRORS] == ['Copy failed', 'Patch verify error']
	else:
		assert failed == 1 and kernel == 'kernel-1' and 'kernel-1' in names(target / 'boot')
	del full[:]
	hpcp_mod.ERRORS.clear()
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == [] and not hpcp_mod.ERRORS


# ---- A patch: a folder that becomes a file goes once that file stands beside it

def _folders_that_become_files(new, base):
	for name in 'ab':
		for below in ('one', 'two/three'):
			_write(base / name / below, 'old')
		_write(new / name, 'new' + name)
	_write(base / 'z', 'old')
	_write(new / 'z', 'new')


@linux_only
@pytest.mark.parametrize('free', [1 << 40, 1], ids=['', 'with-little-room'])
@pytest.mark.parametrize('kind', ['', 'forced'])
def test_a_folder_that_becomes_a_file_stays_where_that_file_cannot_be_written(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, kind, free):
	'''10.09 removed the folder first: nothing was at the name then, until a run that could write the file.'''
	new, base = trees
	_folders_that_become_files(new, base)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_clone(base, target)
	if kind:
		_write(target / 'a' / 'of its own', 'x')
	def copy(src_path, *args):
		if src_path.endswith('/a'):
			raise OSError(errno.EIO, os.strerror(errno.EIO))
		COPY(src_path, *args)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', copy)
	monkeypatch.setattr(hpcp_mod, 'get_free_space_bytes', lambda path, *_: free)
	capsys.readouterr()
	assert _patched(tmp_path / 'vol', target, force=bool(kind))['failed'] > 0
	own = ['a/of its own'] if kind else []
	# (Where there is room for all, no other file takes its place either; where there is little, each does as soon as it is copied.)
	assert names(target) == sorted(own + ['a/one', 'a/two/three'] + (['b/one', 'b/two/three'] if free > 1 else ['b'])) + ['z']
	shown = capsys.readouterr().err
	assert ('%d path(s) wait for a re-run, as something that goes with or before them could not be written\n' % (4 + (6 if free > 1 else 0))) in shown, shown
	assert [error.partition(': ')[0] for error in hpcp_mod.ERRORS] == ['Copy failed', 'Patch verify error'], hpcp_mod.ERRORS
	hpcp_mod.ERRORS.clear()
	monkeypatch.setattr(hpcp_mod, '_copy_payload', COPY)
	assert _patched(tmp_path / 'vol', target, force=bool(kind))['failed'] == 0 and _changes(hpcp_mod, new, target) == [] and names(target) == ['a', 'b', 'z']


@linux_only
def test_a_folder_that_becomes_a_file_goes_right_before_the_rename_and_after_the_other_renames(tmp_path, trees, hpcp_mod, monkeypatch):
	# (It can hold many files, and what else is replaced, a loader and its C library say, only works together.)
	new, base = trees
	_folders_that_become_files(new, base)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, log = tmp_path / 'target', []
	_clone(base, target)
	with monkeypatch.context() as patched:
		_changes_of(patched, target, log)
		assert _patched(tmp_path / 'vol', target)['failed'] == 0
	changes = [(call, name) for call, name in log if call in ('unlink', 'rmdir', 'replace')]
	of = {name: [change for change in changes if change[1].split('/')[0] == name] for name in 'abz'}
	assert changes == of['z'] + of['a'] + of['b'] and of['z'] == [('replace', 'z')], changes
	assert of['a'] == [('unlink', 'a/two/three'), ('unlink', 'a/one'), ('rmdir', 'a/two'), ('rmdir', 'a'), ('replace', 'a')]
	assert _changes(hpcp_mod, new, target) == []


@linux_only
def test_a_folder_that_only_the_target_has_at_a_name_stays_until_its_link_can_come(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# (The patch turns a file into a link, and with -fa what the target has there goes: not before the file that the link leads to is there.)
	new, base = trees
	for name in 'xy':
		_write(base / name, 'old')
	_write(new / 'y', 'new')
	os.symlink('y', str(new / 'x'))
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target = tmp_path / 'target'
	_write(target / 'y', 'old')
	_write(target / 'x' / 'of its own', 'x')
	def no_copy(*args):
		raise OSError(errno.EIO, os.strerror(errno.EIO))
	with monkeypatch.context() as patched:
		patched.setattr(hpcp_mod, '_copy_payload', no_copy)
		assert _patched(tmp_path / 'vol', target, force=True)['failed'] == 2
	assert names(target) == ['x/of its own', 'y']
	assert _patched(tmp_path / 'vol', target, force=True)['failed'] == 0 and names(target) == ['x', 'y'] and _changes(hpcp_mod, new, target) == []


@linux_only
@pytest.mark.parametrize('free', [1 << 40, 1], ids=['', 'with-little-room'])
def test_a_stop_while_a_folder_makes_way_for_a_file_waits_for_the_file(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch, free):
	new, base = trees
	_folders_that_become_files(new, base)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	target, unlink = tmp_path / 'target', os.unlink
	_clone(base, target)
	for name, value in (('_MAIN_PID', os.getpid()), ('_STOPPED', None), ('_STOPPED_PID', None), ('_STOP_ACTED', False), ('_STOP_NOTED', False),
			('_pass_stop_on', lambda signum: None), ('get_free_space_bytes', lambda path, *_: free)):
		monkeypatch.setattr(hpcp_mod, name, value)
	def gone(path, *args, **kwargs):
		unlink(path, *args, **kwargs)
		if path == 'one' and hpcp_mod._STOPPED is None:
			hpcp_mod._stop(signal.SIGINT, None)
	monkeypatch.setattr(hpcp_mod.os, 'unlink', gone)
	with pytest.raises(KeyboardInterrupt):
		_patched(tmp_path / 'vol', target)
	assert (target / 'a').read_text() == 'newa' and names(target) == (['a', 'b', 'z'] if free > 1 else ['a', 'b/one', 'b/two/three', 'z'])
	monkeypatch.setattr(hpcp_mod.os, 'unlink', unlink)
	for name, value in (('_STOPPED', None), ('_STOPPED_PID', None), ('_STOP_ACTED', False)):
		monkeypatch.setattr(hpcp_mod, name, value)
	assert _patched(tmp_path / 'vol', target)['failed'] == 0 and _changes(hpcp_mod, new, target) == []


# ---- A comparison and a patch: a file that was written again a second or two later, where times are whole seconds

def _written_again(new, base, apart):
	for tree, first, when in ((base, b'1', 1500000000), (new, b'2', 1500000000 + apart)):
		for name, start in (('changed', first), ('same', b'1')):
			_write(tree / name, start + b'x' * 200000)  # (only the last 64 KiB are hashed: both end alike)
			os.utime(str(tree / name), (when, when))


@linux_only
@pytest.mark.parametrize('apart', [1, 2])
def test_a_file_written_again_a_second_or_two_later_is_a_change(tmp_path, trees, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, apart):
	'''10.09 took two times that whole seconds could make of one for one, and looked at the end of the contents alone.'''
	new, base = trees
	_written_again(new, base, apart)
	rows, _ = _patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	assert [(row.op, row.path) for row in rows] == [('M', 'changed')]
	assert hpcp_mod.hpcp([str(new) + '/'], dest_paths=[str(base) + '/'], diff_file_list=str(tmp_path / 'list')) == 0
	assert [line.split('\t')[:2] for line in (tmp_path / 'list').read_text().splitlines()[2:]] == [['M', 'changed']]
	target = tmp_path / 'target'
	_clone(base, target)
	def no_copy(*args):
		raise OSError(errno.EIO, os.strerror(errno.EIO))
	with monkeypatch.context() as patched:
		# (The old file is not taken for the new one by the verify either.)
		patched.setattr(hpcp_mod, '_copy_payload', no_copy)
		assert _patched(tmp_path / 'vol', target)['failed'] == 1
	summary = _patched(tmp_path / 'vol', target)
	assert (summary['modified'], summary['failed']) == (1, 0) and (target / 'changed').read_bytes()[:1] == b'2'
	assert _patched(tmp_path / 'vol', target)['skipped'] == 1


@linux_only
def test_on_a_fat_a_second_is_no_change(tmp_path, trees, hpcp_mod, monkeypatch):
	# (It keeps every other second: the copy's own check does not read such a file to its end there.)
	new, base = trees
	_written_again(new, base, 1)
	monkeypatch.setattr(hpcp_mod, '_keeps_even_seconds_only', lambda path, dev: str(path).startswith(str(base)))
	assert hpcp_mod.compute_changes(*hpcp_mod.build_root_maps(str(new), str(base), max_workers=1), max_workers=1) == []
	monkeypatch.setattr(hpcp_mod, 'HASH_SIZE', 0)  # (-hs 0: by the attributes alone)
	monkeypatch.setattr(hpcp_mod, '_keeps_even_seconds_only', lambda path, dev: False)
	hpcp_mod._get_file_list_cache.clear()
	assert hpcp_mod.compute_changes(*hpcp_mod.build_root_maps(str(new), str(base), max_workers=1), max_workers=1) == []


# ---- An image as a source: an exclude is a path in it

_IN_THE_IMAGE = dict.fromkeys(('home/u/f', 'home/u/tmp/g', 'tmp/x/h', 'tmpfile', 'mnt/m', 'keep'), 'new')


@pytest.fixture
def an_image(tmp_path, tools, monkeypatch):
	'''(an image that holds _IN_THE_IMAGE, mounted below tmp_path/mnt for a run; the destination out/)'''
	tools(fill={'/dev/fakeloop%d' % number: _IN_THE_IMAGE for number in range(2)})
	(tmp_path / 'mnt').mkdir()
	(tmp_path / 'out').mkdir()
	monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'mnt'))
	return _file(tmp_path / 'x.img'), str(tmp_path / 'out') + os.sep


def _files(top):
	return [name for name in names(top) if not name.endswith('/')]


@linux_only
@pytest.mark.parametrize('exclude, left_out', [
	('*/mnt/*', ['mnt/m']), ('tmp*', ['home/u/tmp/g', 'tmp/x/h', 'tmpfile']), ('mnt', ['mnt/m']), ('/home/u/f', ['home/u/f']), ('/tmp/*', ['tmp/x/h']),
	('/home/', ['home/u/f', 'home/u/tmp/g']), ('/home/u/tm?/*', ['home/u/tmp/g'])])
def test_an_exclude_for_an_image_is_a_path_in_it(an_image, tmp_path, exclude, left_out):
	"""'/tmp/*' and 'tmp*' left out everything, with exit code 0, as the image is mounted below /tmp for the run; and a path nothing."""
	image, out = an_image
	assert hpcp.hpcp([], src_image=[image], dest_paths=[out], exclude=[exclude], single_thread=True) == 0
	assert _files(tmp_path / 'out') == sorted(set(_IN_THE_IMAGE).difference(left_out))


@linux_only
def test_a_list_of_an_image_leaves_out_what_a_copy_of_it_does(an_image, tmp_path):
	image, _ = an_image
	assert hpcp.hpcp([], src_image=[image], target_file_list=str(tmp_path / 'list'), exclude=['*/mnt/*'], single_thread=True) == 0
	listed = (tmp_path / 'list').read_text()
	assert 'keep' in listed and 'mnt/m' not in listed


@linux_only
@pytest.mark.parametrize('step', ['copy', 'list', 'mirror'])
def test_what_a_link_on_this_host_leads_to_is_not_left_out_of_an_image(an_image, tmp_path, step):
	# (A machine whose /var/run leads to /run says nothing of the image's. For the destination it does: what an exclude names there by a link stays.)
	image, out = an_image
	os.symlink('/home/u', str(tmp_path / 'link'))
	os.symlink(out, str(tmp_path / 'there'))
	exclude = [str(tmp_path / 'link' / 'f'), str(tmp_path / 'there' / 'own')]
	_write(tmp_path / 'out' / 'own', 'x')
	how = {'target_file_list': str(tmp_path / 'list'), 'append_hash_to_file_list': False} if step == 'list' else {'dest_paths': [out], 'remove_extra': step == 'mirror', 'remove_force': step == 'mirror'}
	assert hpcp.hpcp([], src_image=[image], exclude=exclude, single_thread=True, **how) == 0
	if step == 'list':
		assert 'home/u/f' in (tmp_path / 'list').read_text().splitlines()
	else:
		assert _files(tmp_path / 'out') == sorted(set(_IN_THE_IMAGE) | {'own'})


@linux_only
def test_a_mirror_of_an_image_keeps_the_copy_of_what_an_exclude_names_in_it(an_image, tmp_path, capsys):
	image, out = an_image  # (each run mounts it as another device)
	for name in ('gone', 'home/gone', 'mnt/of its own'):
		_write(tmp_path / 'out' / name, 'x')
	how = dict(src_image=[image], dest_paths=[out], remove_extra=True, remove_force=True, single_thread=True)
	assert hpcp.hpcp([], exclude=['*/mnt/*'], **how) == 0
	assert _files(tmp_path / 'out') == sorted(set(_IN_THE_IMAGE) - {'mnt/m'} | {'mnt/of its own'})
	# One that names the destination too, as a place on this host, keeps all that is there.
	_write(tmp_path / 'out' / 'gone', 'x')
	capsys.readouterr()
	assert hpcp.hpcp([], exclude=[str(tmp_path) + '/*'], **how) == 0
	assert set(_files(tmp_path / 'out')) == set(_IN_THE_IMAGE) | {'mnt/of its own', 'gone'}
	assert 'is excluded: -rme removes nothing there' in capsys.readouterr().out


# ---- An image of a btrfs: a plain mount shows one subvolume

@linux_only
@pytest.mark.parametrize('fstype, root, warned', [('btrfs', '/@/.snapshots/1/snapshot', True), ('btrfs', '/', False), ('xfs', '/@', False)])
def test_a_copy_from_an_image_says_that_it_reads_one_subvolume(tmp_path, tools, monkeypatch, capsys, fstype, root, warned):
	'''openSUSE: /home and /var were missing from the copy, with exit code 0 and without a word.'''
	fake = tools(fill={'/dev/fakeloop0': {'a': 'a'}})
	monkeypatch.setattr(hpcp, '_mountinfo_entries', lambda: [{'mount_point': os.path.realpath(where), 'devnum': (0, 50), 'root': root, 'options': ['ro'],
		'super_options': ['ro'], 'fstype': fstype, 'source': device} for where, device in fake.mounted.items()])
	(tmp_path / 'out').mkdir()
	assert hpcp.hpcp([], src_image=[_file(tmp_path / 'x.img')], dest_paths=[str(tmp_path / 'out') + os.sep], single_thread=True) == 0
	said = 'Warning: /dev/fakeloop0 (btrfs) is read from the subvolume that a plain mount shows: '
	assert names(tmp_path / 'out') == ['a'] and (said in capsys.readouterr().err) is warned
	mounts = []
	hpcp._mount_single_fs_image(str(tmp_path / 'x.img'), True, mounts, [])  # (-diff)
	assert ('(btrfs) is read from the subvolume' in capsys.readouterr().err) is warned
	hpcp.clean_up(mounts, [])


@linux_only
def test_an_image_that_the_operator_has_repaired_says_so_too(tmp_path, tools, monkeypatch, capsys):
	fake = tools(unmountable=['/dev/fakeloop0'])
	monkeypatch.setattr(hpcp, '_shows_one_subvolume', lambda mount_point: True)
	monkeypatch.setattr(hpcp, 'fix_fs', lambda partition: setattr(fake, 'unmountable', ()))
	monkeypatch.setattr(hpcp.multiCMD, 'input_with_timeout_and_countdown', lambda *args: 'f')
	monkeypatch.setattr(sys, 'stdin', _Terminal())
	mounts, sources = [], []
	hpcp.mount_src_image([_file(tmp_path / 'x.img')], sources, mounts, [])
	assert len(sources) == 1 and capsys.readouterr().err.count('is read from the subvolume') == 1
	hpcp.clean_up(mounts, [])


# ---- An image that is there is written by the file that the run holds

@linux_only
@pytest.mark.parametrize('kind', ['-di', '-siff'])
def test_an_image_that_is_there_and_whose_name_is_given_to_another_file_is_not_written(tmp_path, swapped, kind):  # noqa: F811 (swapped is a fixture)
	tools, detached = swapped
	image, mounts, loops = _file(tmp_path / 'v.img', b'an image'), [], []
	with pytest.raises(RuntimeError, match='^Destination image broken: another file was put in the place of .*v.img as it was attached; nothing is written to that$'):
		if kind == '-di':
			hpcp.get_dest_from_image(image, mounts, loops)
		else:
			hpcp._mount_single_fs_image(image, False, mounts, loops)
	assert tools.of('mount') == [] and detached == ['/dev/fakeloop0'] and loops == [] and (tmp_path / 'other').read_bytes() == b'theirs'
	hpcp.clean_up(mounts, [])


@linux_only
def test_a_link_that_has_the_name_of_an_image_by_then_is_not_followed(tmp_path, tools, monkeypatch):
	fake = tools()
	image, link = _file(tmp_path / 'v.img', b'an image'), tmp_path / 'link.img'
	os.symlink(image, str(link))
	with pytest.raises(RuntimeError, match='^Destination image broken: a link was put in the place of .*link.img; nothing is written to what it leads to$'):
		hpcp._attach_disk(str(link), False, [])
	assert fake.attached() == []
	# (One that is only read is followed, and so is the operator's own: it names the image that it leads to when the run begins.)
	assert hpcp._attach_disk(str(link), True, []) == '/dev/fakeloop0'
	mounts, applied = [], []
	monkeypatch.setattr(hpcp, '_patch_layout', lambda roots: 'root')
	monkeypatch.setattr(hpcp, 'apply_patch_tree', lambda roots, target, **how: applied.append(target))
	hpcp.process_load_diff_image([_file(tmp_path / 'p.img')], [], [], str(link), mounts, [])
	assert fake.attached()[-1] == os.path.realpath(image) and len(applied) == 1
	hpcp.clean_up(mounts, [])


@linux_only
def test_the_target_of_a_disk_patch_is_what_its_name_leads_to_as_the_run_begins(tmp_path, tools, monkeypatch):
	tools()
	image, link, mount = _file(tmp_path / 'v.img', b'an image'), str(tmp_path / 'link.img'), hpcp._mount_single_fs_image
	os.symlink(image, link)
	def another_link_comes(*args):
		os.unlink(link)
		os.symlink(str(tmp_path / 'other'), link)
		return mount(*args)
	mounts, applied = [], []
	monkeypatch.setattr(hpcp, '_mount_single_fs_image', another_link_comes)
	monkeypatch.setattr(hpcp, '_patch_layout', lambda roots: 'disk')
	monkeypatch.setattr(hpcp, 'apply_disk_patch', lambda roots, target, *args, **how: applied.append(target))
	hpcp.process_load_diff_image([_file(tmp_path / 'p.img')], [], [link], None, mounts, [])
	assert applied == [os.path.realpath(image)]
	hpcp.clean_up(mounts, [])


@linux_only
def test_a_block_device_that_is_named_as_an_image_is_opened_by_nobody(tmp_path, tools, monkeypatch):
	fake, opened, real_open = tools(), [], os.open
	monkeypatch.setattr(hpcp.os, 'open', lambda path, flags, *args, **kwargs: opened.append(flags) or real_open(path, flags, *args, **kwargs))
	assert hpcp._attach_disk('/dev/fakedisk1', False, []) == '/dev/fakedisk1' and fake.attached() == []
	_file(tmp_path / 'v.img')
	assert hpcp._attach_disk(str(tmp_path / 'v.img'), False, []) == '/dev/fakeloop0'
	assert opened and all(flags & os.O_PATH and flags & os.O_NOFOLLOW for flags in opened)


@requires_root_and_tools
@pytest.mark.parametrize('kind', ['-di', '-siff'])
def test_an_image_that_is_there_and_whose_name_is_a_link_by_then_is_not_written(tmp_path, exec_dir, kind):
	'''With the real tools: the loop device says which file it holds.'''
	image, patch, other = str(tmp_path / 'there.img'), str(tmp_path / 'p.img'), tmp_path / 'other'
	_file(other, os.urandom(8 << 20))
	before = other.read_bytes()
	_write(tmp_path / 'src' / 'a', 'a')
	swap = _fake_tool(exec_dir, 'swap', 'case "$*" in *--show*there.img) mv "$HPCP_TEST_IMAGE" "$HPCP_TEST_IMAGE.made"; ln -s "$HPCP_TEST_OTHER" "$HPCP_TEST_IMAGE";; esac\n'
		'exec %s "$@"\n' % shutil.which('losetup'))
	try:
		assert run(['src/', '-di', image], tmp_path)[0] == 0
		_write(tmp_path / 'src' / 'b', 'b')
		assert run(['-diff', patch, 'src', '-di', image], tmp_path)[0] == 0
		words = ['-siff', patch, '-di', image] if kind == '-siff' else ['src/', '-di', image]
		rc, output = run(words, tmp_path, env={'LOSETUP_PATH': swap, 'HPCP_TEST_IMAGE': image, 'HPCP_TEST_OTHER': str(other)})
		assert rc == 221 and b'another file was put in the place of' in output, output
		assert other.read_bytes() == before and os.path.islink(image)
		os.unlink(image)
		os.rename(image + '.made', image)
		rc, output = run(words, tmp_path)
		assert rc == 0, output
	finally:
		for path in (image, image + '.made', patch, str(other)):
			_detach_loops_for_image(path)


@requires_root_and_tools
@pytest.mark.skipif(shutil.which('mkfs.btrfs') is None or shutil.which('btrfs') is None, reason='needs btrfs-progs')
def test_a_copy_from_a_btrfs_image_says_that_it_reads_its_default_subvolume(tmp_path):
	'''With the real tools: the mount table says so, on every kernel.'''
	image, mounted = str(tmp_path / 'b.img'), str(tmp_path / 'mounted')
	os.mkdir(mounted)
	with open(image, 'wb') as f:
		f.truncate(512 << 20)
	subprocess.run(['mkfs.btrfs', '-q', image], check=True)
	said = b'is read from the subvolume that a plain mount shows'
	try:
		for default in (False, True):
			if subprocess.run(['mount', '-o', 'loop', image, mounted]).returncode:
				pytest.skip('this kernel mounts no btrfs')
			try:
				if default:
					number = subprocess.run(['btrfs', 'inspect-internal', 'rootid', os.path.join(mounted, 'root')], stdout=subprocess.PIPE, check=True).stdout.decode().strip()
					subprocess.run(['btrfs', 'subvolume', 'set-default', number, mounted], check=True)
				else:
					for name in ('root', 'home'):
						subprocess.run(['btrfs', 'subvolume', 'create', os.path.join(mounted, name)], check=True)
						_write(tmp_path / 'mounted' / name / 'in', name)
			finally:
				subprocess.run(['umount', mounted], check=True)
			rc, output = run(['-si', image, '-d', 'out%d/' % default], tmp_path)
			assert (rc, said in output) == (0, default), output
			assert _files(tmp_path / ('out%d' % default)) == (['in'] if default else ['home/in', 'root/in'])
	finally:
		_detach_loops_for_image(image)
