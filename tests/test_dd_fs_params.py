import contextlib
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time

import pytest

# Import sibling module
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import hpcp


def test_no_fs_param_mirror_flag_parses():
	old = sys.argv
	try:
		sys.argv = ['hpcp', '-nfp', '-dd', '/tmp/src.img', '/tmp/dest.img']
		args = hpcp.get_args()
		assert args.no_fs_param_mirror is True
	finally:
		sys.argv = old


def test_no_fs_param_mirror_default_off():
	old = sys.argv
	try:
		sys.argv = ['hpcp', '-dd', '/tmp/src.img', '/tmp/dest.img']
		args = hpcp.get_args()
		assert args.no_fs_param_mirror is False
	finally:
		sys.argv = old


def test_mirror_fs_params_global_defaults_true():
	assert hpcp.MIRROR_FS_PARAMS is True


def test_probe_fs_params_unknown_type_returns_empty():
	assert hpcp.probe_fs_params('/dev/null', 'no_such_fs') == {}


def test_probe_fs_params_never_raises_on_probe_error():
	def boom(device):
		raise RuntimeError('probe exploded')
	hpcp._FS_PARAM_PROBES['test_boom_fs'] = boom
	try:
		assert hpcp.probe_fs_params('/dev/null', 'test_boom_fs') == {}
	finally:
		del hpcp._FS_PARAM_PROBES['test_boom_fs']


def test_probe_fs_params_truncates_errors_left_by_failed_tool():
	# Pins finding 2: run_command_in_multicmd_with_path_check appends
	# "Task return code error: ..." to the global ERRORS even with quiet=True
	# (hpcp.py ~465-467), so a probe tool that exits non-zero (e.g. fsck.fat -nv
	# on a FAT with the dirty bit set) must not leave that entry behind - a
	# clean copy must not come out of it with a poisoned exit code.
	def fake_probe_like_a_failed_quiet_tool(device):
		hpcp.ERRORS.append(f"Task return code error: Command '['dumpe2fs', '-h', '{device}']' failed with return code 19.")
		return {}
	hpcp._FS_PARAM_PROBES['test_quiet_fail_fs'] = fake_probe_like_a_failed_quiet_tool
	saved_errors = list(hpcp.ERRORS)
	hpcp.ERRORS.clear()
	try:
		result = hpcp.probe_fs_params('/dev/null', 'test_quiet_fail_fs')
		assert result == {}
		assert hpcp.ERRORS == []
	finally:
		del hpcp._FS_PARAM_PROBES['test_quiet_fail_fs']
		hpcp.ERRORS.clear()
		hpcp.ERRORS.extend(saved_errors)


def test_get_rc_from_error_returns_zero_for_fs_param_warning_only():
	# Pins finding 1: none of this branch's warning prefixes used to be
	# registered in ERROR_TO_RETURNCODE_TABLE, so when one was the only entry
	# in ERRORS, get_rc_from_error()'s max() over an empty filtered generator
	# raised ValueError at the very end of an otherwise successful -dd run.
	saved_errors = list(hpcp.ERRORS)
	hpcp.ERRORS.clear()
	hpcp.ERRORS.append('FS param warning: mkfs rejected mirrored btrfs parameters -O ^squota on /dev/loop0p1: err')
	try:
		assert hpcp.get_rc_from_error() == 0
	finally:
		hpcp.ERRORS.clear()
		hpcp.ERRORS.extend(saved_errors)


def test_get_rc_from_error_returns_nonzero_for_create_fs_error_only():
	# Sibling to the test above, pinning the follow-up correction: unlike the
	# three FS param *warnings* (a successful copy that degraded to mkfs
	# defaults), "Create fs error" means every fallback tier in
	# _run_mkfs_with_fallback failed and the destination partition has no
	# filesystem at all - a real failure that must keep a non-zero exit code,
	# not be flattened to 0 alongside the warnings.
	saved_errors = list(hpcp.ERRORS)
	hpcp.ERRORS.clear()
	hpcp.ERRORS.append('Create fs error: Failed to create ext4 on /dev/loop0p1: no such device')
	try:
		assert hpcp.get_rc_from_error() == 187
	finally:
		hpcp.ERRORS.clear()
		hpcp.ERRORS.extend(saved_errors)


def test_build_mkfs_params_unknown_type_returns_empty_list():
	assert hpcp.build_mkfs_params('no_such_fs', {'block_size': 4096}) == []


def test_build_mkfs_params_empty_params_returns_empty_list():
	assert hpcp.build_mkfs_params('ext4', {}) == []


def test_build_mkfs_params_never_raises_on_builder_error():
	def boom(params):
		raise RuntimeError('builder exploded')
	hpcp._FS_MKFS_BUILDERS['test_boom_fs'] = boom
	try:
		assert hpcp.build_mkfs_params('test_boom_fs', {'a': 1}) == []
	finally:
		del hpcp._FS_MKFS_BUILDERS['test_boom_fs']


def test_partition_details_dict_has_fs_params_key():
	# get_partition_details builds this key set; assert the contract without running sgdisk.
	import inspect
	src = inspect.getsource(hpcp.get_partition_details)
	assert "'fs_params'" in src


def test_get_partition_details_skips_probe_when_mirroring_disabled(monkeypatch):
	# Pins finding 3: -nfp must stop hpcp from spawning probe tools at all
	# (dumpe2fs / xfs_info / fsck.fat -nv / btrfs dump-super / ...), not just
	# discard the probed result later in write_partition_info.
	sgdisk_output = [
		'Partition GUID code: C12A7328-F81F-11D2-BA4B-00A0C93EC93B (EFI System)',
		'Partition unique GUID: 11111111-1111-1111-1111-111111111111',
		"Partition name: 'ESP'",
		'Attribute flags: 0000000000000000',
		'Partition size: 2048 sectors (1.0 MiB)',
	]
	blkid_output = ['ID_FS_TYPE=vfat']

	def fake_run_cmd(command, **kwargs):
		if command[0] == 'sgdisk':
			return sgdisk_output
		if command[0] == 'blkid':
			return blkid_output
		return ['']

	probe_calls = []

	def spy_probe(target_partition, fs_type):
		probe_calls.append((target_partition, fs_type))
		return {}

	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', fake_run_cmd)
	monkeypatch.setattr(hpcp, 'get_target_partition', lambda device, partition: (device, None))
	monkeypatch.setattr(hpcp, 'probe_fs_params', spy_probe)
	monkeypatch.setattr(hpcp, 'MIRROR_FS_PARAMS', False)

	hpcp.get_partition_details.cache_clear()
	try:
		result = hpcp.get_partition_details('/dev/fake_nfp_test_img', '1')
		assert probe_calls == []
		assert result['fs_type'] == 'vfat'
		assert result['fs_params'] == {}
	finally:
		hpcp.get_partition_details.cache_clear()


class _FakeTask:
	def __init__(self, returncode, stderr=None):
		self.returncode = returncode
		self.stdout = []
		self.stderr = stderr or []


def test_mkfs_fallback_uses_mirrored_params_when_they_succeed(monkeypatch):
	calls = []

	def fake_run(commands, **kwargs):
		calls.append(list(commands[0]))
		return [_FakeTask(0)]

	monkeypatch.setattr(hpcp, '_binPaths', {})
	monkeypatch.setattr(hpcp, 'check_path', lambda name: False)  # bare names, whatever check_path's cache holds
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', fake_run)
	ok = hpcp._run_mkfs_with_fallback(['mkfs', '-t', 'ext4'], ['-b', '1024'], '/dev/fake1', 'ext4')
	assert ok is True
	assert len(calls) == 1
	assert calls[0] == ['mkfs', '-t', 'ext4', '-b', '1024', '/dev/fake1']


def test_mkfs_fallback_retries_without_params_on_failure(monkeypatch):
	calls = []

	def fake_run(commands, **kwargs):
		calls.append(list(commands[0]))
		# First attempt (with mirrored params) fails, second succeeds.
		return [_FakeTask(1, ['invalid block size'])] if len(calls) == 1 else [_FakeTask(0)]

	monkeypatch.setattr(hpcp, '_binPaths', {})
	monkeypatch.setattr(hpcp, 'check_path', lambda name: False)  # bare names, whatever check_path's cache holds
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', fake_run)
	ok = hpcp._run_mkfs_with_fallback(['mkfs', '-t', 'ext4'], ['-b', '1024'], '/dev/fake1', 'ext4')
	assert ok is True
	assert len(calls) == 2
	assert calls[0] == ['mkfs', '-t', 'ext4', '-b', '1024', '/dev/fake1']
	assert calls[1] == ['mkfs', '-t', 'ext4', '/dev/fake1']


def test_mkfs_fallback_reports_failure_when_both_attempts_fail(monkeypatch):
	def fake_run(commands, **kwargs):
		return [_FakeTask(1, ['no such device'])]

	monkeypatch.setattr(hpcp, '_binPaths', {})
	monkeypatch.setattr(hpcp, 'check_path', lambda name: False)  # bare names, whatever check_path's cache holds
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', fake_run)
	assert hpcp._run_mkfs_with_fallback(['mkfs', '-t', 'ext4'], ['-b', '1024'], '/dev/fake1', 'ext4') is False


def test_mkfs_fallback_single_attempt_when_no_params(monkeypatch):
	calls = []

	def fake_run(commands, **kwargs):
		calls.append(list(commands[0]))
		return [_FakeTask(0)]

	monkeypatch.setattr(hpcp, '_binPaths', {})
	monkeypatch.setattr(hpcp, 'check_path', lambda name: False)  # bare names, whatever check_path's cache holds
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', fake_run)
	assert hpcp._run_mkfs_with_fallback(['mkfs.xfs'], [], '/dev/fake1', 'xfs') is True
	assert calls == [['mkfs.xfs', '/dev/fake1']]


def test_mkfs_fallback_resolves_binary_path_from_binpaths(monkeypatch):
	calls = []

	def fake_run(commands, **kwargs):
		calls.append(list(commands[0]))
		return [_FakeTask(0)]

	monkeypatch.setattr(hpcp, '_binPaths', {'mkfs': '/usr/sbin/mkfs'})
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', fake_run)
	ok = hpcp._run_mkfs_with_fallback(['mkfs', '-t', 'ext4'], ['-b', '1024'], '/dev/fake1', 'ext4')
	assert ok is True
	assert len(calls) == 1
	# Verify the resolved path is used, remaining args are preserved
	assert calls[0][0] == '/usr/sbin/mkfs'
	assert calls[0][1:] == ['-t', 'ext4', '-b', '1024', '/dev/fake1']


def test_mkfs_fallback_drops_only_dash_o_on_middle_retry(monkeypatch):
	# Pins finding 4: an unrecognised -O feature name must not drag down the
	# rest of the mirrored parameters (block size, inode size, -m, ...) with
	# it. When -O is present and the full set is rejected, the middle retry
	# must strip only the -O pair and keep everything else, before falling
	# all the way back to bare defaults.
	calls = []

	def fake_run(commands, **kwargs):
		calls.append(list(commands[0]))
		# First two attempts fail; the third (bare defaults) succeeds.
		return [_FakeTask(0)] if len(calls) >= 3 else [_FakeTask(1, [f'attempt {len(calls)} rejected'])]

	monkeypatch.setattr(hpcp, '_binPaths', {})
	monkeypatch.setattr(hpcp, 'check_path', lambda name: False)  # bare names, whatever check_path's cache holds
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', fake_run)
	param_args = ['-b', '1024', '-O', 'has_journal,^orphan_file', '-m', '0.00']
	ok = hpcp._run_mkfs_with_fallback(['mkfs', '-t', 'ext4'], param_args, '/dev/fake1', 'ext4')

	assert ok is True
	assert len(calls) == 3
	# Attempt 1: the full mirrored parameter set, -O included.
	assert calls[0] == ['mkfs', '-t', 'ext4', '-b', '1024', '-O', 'has_journal,^orphan_file', '-m', '0.00', '/dev/fake1']
	# Attempt 2: -O and its value gone, the other mirrored parameters kept.
	assert calls[1] == ['mkfs', '-t', 'ext4', '-b', '1024', '-m', '0.00', '/dev/fake1']
	# Attempt 3: bare defaults, no mirrored parameters at all.
	assert calls[2] == ['mkfs', '-t', 'ext4', '/dev/fake1']


def test_write_partition_info_applies_mirrored_params(monkeypatch):
	seen = {}

	def fake_target(image, partition_name):
		return '/dev/fake1', None

	def fake_run_cmd(command, **kwargs):
		return ['']

	def fake_mkfs(base_command, param_args, target_partition, fs_type):
		seen['base'] = list(base_command)
		seen['params'] = list(param_args)
		seen['target'] = target_partition
		return True

	monkeypatch.setattr(hpcp, 'get_target_partition', fake_target)
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', fake_run_cmd)
	monkeypatch.setattr(hpcp, '_run_mkfs_with_fallback', fake_mkfs)
	monkeypatch.setattr(hpcp, 'MIRROR_FS_PARAMS', True)
	monkeypatch.setitem(hpcp._FS_MKFS_BUILDERS, 'ext4', lambda p: ['-b', '1024'])

	infos = {'2': {'partition_guid_code': '', 'unique_partition_guid': '', 'partition_name': '',
				   'partition_attrs': '', 'fs_type': 'ext4', 'fs_uuid': '', 'fs_label': 'BOOTFS',
				   'size': 0, 'fs_params': {'block_size': 1024}}}
	hpcp.write_partition_info('/dev/fakeimg', infos, '2')

	assert seen['params'] == ['-b', '1024']
	assert seen['target'] == '/dev/fake1'
	assert seen['base'][:3] == ['mkfs', '-t', 'ext4']
	assert '/dev/fake1' not in seen['base']


def test_write_partition_info_skips_mirroring_when_disabled(monkeypatch):
	seen = {}

	def fake_mkfs(base_command, param_args, target_partition, fs_type):
		seen['params'] = list(param_args)
		return True

	monkeypatch.setattr(hpcp, 'get_target_partition', lambda image, name: ('/dev/fake1', None))
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: [''])
	monkeypatch.setattr(hpcp, '_run_mkfs_with_fallback', fake_mkfs)
	monkeypatch.setattr(hpcp, 'MIRROR_FS_PARAMS', False)
	monkeypatch.setitem(hpcp._FS_MKFS_BUILDERS, 'ext4', lambda p: ['-b', '1024'])

	infos = {'2': {'partition_guid_code': '', 'unique_partition_guid': '', 'partition_name': '',
				   'partition_attrs': '', 'fs_type': 'ext4', 'fs_uuid': '', 'fs_label': '',
				   'size': 0, 'fs_params': {'block_size': 1024}}}
	hpcp.write_partition_info('/dev/fakeimg', infos, '2')

	assert seen['params'] == []


def _partition_info_stub(fs_type, fs_uuid, partition='2'):
	return {partition: {'partition_guid_code': '', 'unique_partition_guid': '', 'partition_name': '',
						'partition_attrs': '', 'fs_type': fs_type, 'fs_uuid': fs_uuid, 'fs_label': '',
						'size': 0, 'fs_params': {}}}


@pytest.mark.parametrize('fs_type', ['ext2', 'ext3', 'ext4'])
def test_write_partition_info_fscks_ext_before_delayed_uuid(monkeypatch, fs_type):
	# tune2fs -U on a metadata_csum filesystem (default ext4) refuses unless
	# e2fsck -f has just run. UUID is delayed until after the copy so the live
	# source and new dest do not share a UUID while both are mounted, which
	# dirties the superblock - so the delayed pair must be e2fsck then tune2fs.
	target = '/dev/loop0p2'
	uuid = '9a7908e4-8af1-4be2-b7a0-83536e09ecc2'
	monkeypatch.setattr(hpcp, 'get_target_partition', lambda image, name: (target, None))
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: [''])
	monkeypatch.setattr(hpcp, '_run_mkfs_with_fallback', lambda *a, **k: True)

	delayed = hpcp.write_partition_info('/dev/fakeimg', _partition_info_stub(fs_type, uuid), '2')

	assert delayed[0] == ['e2fsck', '-f', '-y', target]
	assert delayed[1] == ['tune2fs', '-U', uuid, target]


def test_write_partition_info_does_not_fsck_ext_when_uuid_is_empty(monkeypatch):
	monkeypatch.setattr(hpcp, 'get_target_partition', lambda image, name: ('/dev/loop0p2', None))
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: [''])
	monkeypatch.setattr(hpcp, '_run_mkfs_with_fallback', lambda *a, **k: True)

	delayed = hpcp.write_partition_info('/dev/fakeimg', _partition_info_stub('ext4', ''), '2')

	assert delayed == []
	assert not any(cmd and cmd[0] == 'e2fsck' for cmd in delayed)


_BTRFS_UUID = '3df5b1c5-933f-45e2-8b15-b4c94ef5aa14'


def _write_btrfs_partition_info(monkeypatch, temp_fsid):
	"""write_partition_info for a btrfs partition with a UUID and label; returns (mkfs argv, delayed commands)."""
	seen = []
	monkeypatch.setattr(hpcp, '_btrfs_temp_fsid_supported', lambda: temp_fsid)
	monkeypatch.setattr(hpcp, 'get_target_partition', lambda image, name: ('/dev/loop0p2', None))
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: [''])
	monkeypatch.setattr(hpcp, '_run_mkfs_with_fallback', lambda base, params, target, fs_type: seen.append(list(base)) or True)
	infos = _partition_info_stub('btrfs', _BTRFS_UUID)
	infos['2']['fs_label'] = 'DATA'
	delayed = hpcp.write_partition_info('/dev/fakeimg', infos, '2')
	return seen[0], delayed


def test_write_partition_info_mirrors_the_btrfs_uuid_at_mkfs_with_temp_fsid(monkeypatch, capsys):
	command, delayed = _write_btrfs_partition_info(monkeypatch, True)
	assert command == ['mkfs.btrfs', '-f', '-L', 'DATA', '-U', _BTRFS_UUID]
	assert delayed == []
	assert 'temp_fsid' not in capsys.readouterr().err


def test_write_partition_info_gives_btrfs_a_new_uuid_without_temp_fsid(monkeypatch, capsys):
	"""Without temp_fsid the kernel cannot mount the copy next to the mounted source with one UUID, and btrfstune -U
	refuses a UUID an attached device carries: the copy gets a new UUID and a warning says how to set the source's."""
	monkeypatch.setattr(hpcp, 'ERRORS', [])
	command, delayed = _write_btrfs_partition_info(monkeypatch, False)
	assert command == ['mkfs.btrfs', '-f', '-L', 'DATA']
	assert delayed == []
	err = capsys.readouterr().err
	assert 'Warning: this kernel cannot mount two btrfs filesystems with one UUID (no temp_fsid support)' in err
	assert '/dev/loop0p2' in err and f'set {_BTRFS_UUID} with btrfstune -U once no attached device carries {_BTRFS_UUID}' in err
	# A degrade, not a failure: printed, never recorded as an error (eprint would make the run exit non-zero).
	assert hpcp.ERRORS == []


@pytest.mark.parametrize('fs_type,made', [('ext4', ['mkfs', '-t', 'ext4']), ('xfs', ['mkfs.xfs', '-f']), ('btrfs', ['mkfs.btrfs', '-f']),
	('jfs', ['mkfs.jfs', '-q']), ('reiserfs', ['mkfs.reiserfs', '-q']), ('iso9660', None)])
@pytest.mark.parametrize('wipefs', [True, False], ids=['wipefs', 'no-wipefs'])
def test_write_partition_info_erases_an_old_filesystem_before_mkfs(monkeypatch, fs_type, made, wipefs):
	"""'sgdisk --clear' leaves what a partition held. To 10.05 mkfs.xfs and mkfs.btrfs refused it on a second -dd, and the run
	mounted the old filesystem and copied over its files; so it did where any mkfs failed, and for a type hpcp makes none of."""
	steps = []
	monkeypatch.setattr(hpcp, 'ERRORS', [])
	monkeypatch.setattr(hpcp, 'check_path', lambda tool: wipefs if tool == 'wipefs' else True)
	monkeypatch.setattr(hpcp, 'get_target_partition', lambda image, name: ('/dev/loop0p2', None))
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: steps.append(list(command)) or [''])
	monkeypatch.setattr(hpcp, '_run_mkfs_with_fallback', lambda base, params, target, fs_type: steps.append(list(base) + [target]) or True)
	hpcp.write_partition_info('/dev/fakeimg', _partition_info_stub(fs_type, ''), '2')
	assert steps == ([['wipefs', '--all', '/dev/loop0p2']] if wipefs else []) + ([made + ['/dev/loop0p2']] if made else [])


def test_btrfs_temp_fsid_supported_checks_the_sysfs_feature(monkeypatch, tmp_path):
	"""The static feature file exists when the kernel has temp-fsid (it reads 0, like rmdir_subvol)."""
	assert hpcp._BTRFS_TEMP_FSID_FEATURE == '/sys/fs/btrfs/features/temp_fsid'
	feature = tmp_path / 'temp_fsid'
	monkeypatch.setattr(hpcp, '_BTRFS_TEMP_FSID_FEATURE', str(feature))
	assert hpcp._btrfs_temp_fsid_supported() is False
	feature.write_text('0\n')
	assert hpcp._btrfs_temp_fsid_supported() is True


def test_e2fsck_exit_1_is_not_a_task_error(monkeypatch):
	# e2fsck uses a bitmask: 1 = errors corrected, 2 = reboot recommended.
	# A live-system clone almost always needs journal replay, so treating 1 as
	# "Task return code error" would still fail the clone after we fsck so
	# tune2fs -U can run.
	class Task:
		def __init__(self, command, returncode):
			self.command = command
			self.returncode = returncode
			self.stdout = []
			self.stderr = []

	saved_errors = list(hpcp.ERRORS)
	hpcp.ERRORS.clear()
	command = ['e2fsck', '-f', '-y', '/dev/loop0p2']
	monkeypatch.setattr(hpcp, '_binPaths', {'e2fsck': '/sbin/e2fsck'})
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', lambda commands, **kwargs: [Task(commands[0], 1)])
	try:
		hpcp.run_commands_in_multicmd_with_path_check([command], strict=False)
		assert hpcp.ERRORS == []
	finally:
		hpcp.ERRORS.clear()
		hpcp.ERRORS.extend(saved_errors)


def test_e2fsck_exit_4_is_still_a_task_error(monkeypatch):
	class Task:
		def __init__(self, command, returncode):
			self.command = command
			self.returncode = returncode
			self.stdout = []
			self.stderr = []

	saved_errors = list(hpcp.ERRORS)
	hpcp.ERRORS.clear()
	command = ['e2fsck', '-f', '-y', '/dev/loop0p2']
	monkeypatch.setattr(hpcp, '_binPaths', {'e2fsck': '/sbin/e2fsck'})
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', lambda commands, **kwargs: [Task(commands[0], 4)])
	try:
		hpcp.run_commands_in_multicmd_with_path_check([command], strict=False)
		assert any(err.startswith('Task return code error:') for err in hpcp.ERRORS)
	finally:
		hpcp.ERRORS.clear()
		hpcp.ERRORS.extend(saved_errors)


class _RunnerTask:
	def __init__(self, command, returncode, stdout=(), stderr=()):
		self.command = command
		self.returncode = returncode
		self.stdout = list(stdout)
		self.stderr = list(stderr)


def _runner_errors(monkeypatch, task, **kwargs):
	"""Run one command through the runner with multiCMD answering `task`; return what it recorded as errors."""
	saved_errors = list(hpcp.ERRORS)
	hpcp.ERRORS.clear()
	monkeypatch.setattr(hpcp, '_binPaths', {'true': '/bin/true'})
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', lambda commands, **kw: [task])
	try:
		hpcp.run_commands_in_multicmd_with_path_check([['true']], quiet=True, **kwargs)
		return list(hpcp.ERRORS)
	finally:
		hpcp.ERRORS.clear()
		hpcp.ERRORS.extend(saved_errors)


def test_runner_survives_a_timeout_with_empty_stderr(monkeypatch):
	# exit 124 from the tool itself (timeout(1)) leaves no multiCMD message: stderr[-1] raised IndexError
	errors = _runner_errors(monkeypatch, _RunnerTask(['true'], 124))
	assert len(errors) == 1 and errors[0].startswith('Task return code error:')


def test_runner_still_names_multicmd_timeouts(monkeypatch):
	errors = _runner_errors(monkeypatch, _RunnerTask(['true'], 124, stderr=['Timeout!']), timeout=5)
	assert len(errors) == 1 and errors[0].startswith('Command timeout:')


def test_runner_names_a_timeout_whatever_the_tool_prints_while_it_is_interrupted(monkeypatch):
	# multiCMD appends 'Timeout!' and then sends SIGINT: a tool's reply to SIGINT (dd prints its record counts) lands after it
	errors = _runner_errors(monkeypatch, _RunnerTask(['true'], 124, stderr=['Timeout!', 'interrupted']), timeout=5)
	assert len(errors) == 1 and errors[0].startswith('Command timeout:')


@pytest.mark.skipif(os.name != 'posix', reason='runs sh')
def test_runner_names_a_real_timeout_of_a_tool_that_answers_sigint(monkeypatch):
	saved_errors = list(hpcp.ERRORS)
	hpcp.ERRORS.clear()
	monkeypatch.setattr(hpcp, '_binPaths', {'sh': shutil.which('sh')})
	try:
		hpcp.run_command_in_multicmd_with_path_check(
			['sh', '-c', 'trap "echo interrupted >&2; exit 130" INT; while :; do sleep 0.1; done'], timeout=1, quiet=True)
		assert len(hpcp.ERRORS) == 1 and hpcp.ERRORS[0].startswith('Command timeout:')
	finally:
		hpcp.ERRORS.clear()
		hpcp.ERRORS.extend(saved_errors)


@pytest.fixture
def _fresh_check_path(monkeypatch):
	monkeypatch.setattr(hpcp, '_binPaths', {})
	monkeypatch.setattr(hpcp, '_badOverrides', {})
	hpcp.check_path.cache_clear()
	yield
	hpcp.check_path.cache_clear()


@pytest.mark.skipif(os.name != 'posix', reason='executable bits')
def test_check_path_uses_a_tool_path_override_that_runs(exec_dir, monkeypatch, _fresh_check_path):
	good = _fake_tool(exec_dir, 'mytool', 'exit 0\n')
	monkeypatch.setenv('HPCPTESTTOOL_PATH', good)
	assert hpcp.check_path('hpcptesttool') is True
	assert hpcp._binPaths['hpcptesttool'] == good


@pytest.mark.skipif(os.name != 'posix', reason='executable bits')
def test_check_path_accepts_a_bare_command_name_override(monkeypatch, _fresh_check_path):
	# MKFS_PATH=mke2fs, CP_PATH=gcp: a name multiCMD finds on PATH worked in 9.78
	monkeypatch.setenv('HPCPTESTTOOL_PATH', 'true')
	assert hpcp.check_path('hpcptesttool') is True
	assert hpcp._binPaths['hpcptesttool'] == shutil.which('true')
	assert hpcp._badOverrides == {}


@pytest.mark.skipif(os.name != 'posix', reason='executable bits')
def test_check_path_ignores_a_bad_override_silently(tmp_path, monkeypatch, capsys, _fresh_check_path):
	(tmp_path / 'data').write_text('x')
	os.chmod(str(tmp_path / 'data'), 0o644)
	for name, bad in (('typo', str(tmp_path / 'nope')), ('dir', str(tmp_path)), ('noexec', str(tmp_path / 'data'))):
		tool = 'hpcptest' + name
		monkeypatch.setenv(tool.upper() + '_PATH', bad)
		# not an executable: not used, not found elsewhere, and nothing printed (this runs at import)
		assert hpcp.check_path(tool) is False
		assert tool not in hpcp._binPaths
		assert hpcp._badOverrides[tool] == bad
	assert capsys.readouterr().err == ''


@pytest.mark.skipif(os.name != 'posix', reason='executable bits')
def test_check_path_falls_back_to_path_when_the_override_is_bad(tmp_path, monkeypatch, capsys, _fresh_check_path):
	monkeypatch.setenv('TRUE_PATH', str(tmp_path / 'nope'))
	assert hpcp.check_path('true') is True
	assert hpcp._binPaths['true'] == shutil.which('true')


def test_importing_hpcp_prints_nothing_for_a_directory_in_mount_path(tmp_path):
	env = dict(os.environ, MOUNT_PATH=str(tmp_path), CP_PATH=str(tmp_path), DD_PATH='/nonexistent/dd')
	result = subprocess.run([sys.executable, '-c', 'import sys; sys.path.insert(0, %r); import hpcp' % os.path.dirname(os.path.abspath(hpcp.__file__))],
		env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
	assert result.returncode == 0 and result.stderr == ''


_DUMPE2FS_OUTPUT = """dumpe2fs 1.47.2 (1-Jan-2025)
Filesystem volume name:   BOOTFS
Last mounted on:          /tmp/tmp.BJpz2N4pR0
Filesystem UUID:          d0bac943-fd97-4462-bc04-0ba9a3097027
Filesystem magic number:  0xEF53
Filesystem revision #:    1 (dynamic)
Filesystem features:      has_journal ext_attr resize_inode orphan_file filetype extent flex_bg sparse_super large_file huge_file dir_nlink extra_isize
Filesystem flags:         signed_directory_hash
Default mount options:    user_xattr acl
Filesystem state:         clean
Inode count:              32768
Block count:              524288
Reserved block count:     0
Free blocks:              501204
Free inodes:              32754
First block:              1
Block size:               1024
Fragment size:            1024
Blocks per group:         8192
Inode size:               128
""".splitlines()


def test_probe_ext_parses_geometry_and_features(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _DUMPE2FS_OUTPUT)
	params = hpcp._probe_ext('/dev/fake2')
	assert params['block_size'] == 1024
	assert params['inode_size'] == 128
	assert params['inode_count'] == 32768
	assert params['block_count'] == 524288
	assert params['reserved_block_count'] == 0
	assert 'has_journal' in params['features']
	assert '64bit' not in params['features']
	assert 'metadata_csum' not in params['features']


def test_build_ext_mirrors_geometry():
	args = hpcp._build_ext({'block_size': 1024, 'inode_size': 128})
	assert args[:4] == ['-b', '1024', '-I', '128']


def test_build_ext_negates_absent_curated_features(monkeypatch):
	monkeypatch.setattr(hpcp, '_ext_mkfs_probe_features', lambda names: None)
	args = hpcp._build_ext({'features': ['has_journal', 'extent']})
	features = args[args.index('-O') + 1].split(',')
	# Present features are emitted plain...
	assert 'has_journal' in features
	assert 'extent' in features
	# ...and every curated feature the source lacks is explicitly negated,
	# because a plain -O list is merged with the mke2fs.conf defaults.
	assert '^64bit' in features
	assert '^metadata_csum' in features
	assert '^dir_index' in features


def test_build_ext_filters_runtime_state_features(monkeypatch):
	monkeypatch.setattr(hpcp, '_ext_mkfs_probe_features', lambda names: None)
	args = hpcp._build_ext({'features': ['has_journal', 'needs_recovery', 'journal_dev']})
	features = args[args.index('-O') + 1].split(',')
	assert 'needs_recovery' not in features
	assert 'journal_dev' not in features
	assert '^needs_recovery' not in features


def test_build_ext_drops_feature_names_unknown_to_mke2fs(monkeypatch):
	# Pins the 1.45.6 failure: mke2fs rejects the entire -O list if it
	# contains even one name it does not know, including a negation of a
	# feature the source never had (^orphan_file / ^fast_commit). Those
	# names must be dropped so geometry and the remaining features still
	# make it onto the destination.
	monkeypatch.setattr(hpcp, '_EXT_MKFS_FEATURE_KNOWN', {'orphan_file': False, 'fast_commit': False})
	monkeypatch.setattr(hpcp, '_ext_mkfs_probe_features', lambda names: None)
	args = hpcp._build_ext({'features': ['has_journal', 'extent', 'orphan_file']})
	features = args[args.index('-O') + 1].split(',')
	assert 'has_journal' in features
	assert 'extent' in features
	assert '^64bit' in features
	assert 'orphan_file' not in features
	assert '^orphan_file' not in features
	assert '^fast_commit' not in features


def test_build_ext_omits_dash_o_when_all_features_unknown(monkeypatch):
	monkeypatch.setattr(hpcp, '_ext_mkfs_probe_features', lambda names: hpcp._EXT_MKFS_FEATURE_KNOWN.update((n, False) for n in names))
	args = hpcp._build_ext({'features': ['has_journal'], 'block_size': 4096})
	assert '-O' not in args
	assert args[:2] == ['-b', '4096']


@pytest.fixture(autouse=True)
def _own_mke2fs_verdicts(monkeypatch):
	"""Each test starts with no cached mke2fs verdict and leaves none of its fakes to later tests."""
	monkeypatch.setattr(hpcp, '_EXT_MKFS_FEATURE_KNOWN', {})


def test_ext_mkfs_probe_fails_open_when_it_cannot_run(monkeypatch):
	def fake_run(commands, **kwargs):
		raise RuntimeError('mkfs missing')
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', fake_run)
	hpcp._ext_mkfs_probe_features(['orphan_file', 'has_journal'])
	assert hpcp._EXT_MKFS_FEATURE_KNOWN == {'orphan_file': True, 'has_journal': True}


def _fake_tool(directory, name, body):
	path = os.path.join(str(directory), name)
	with open(path, 'w', encoding='utf-8') as f:
		f.write('#!/bin/sh\n' + body)
	os.chmod(path, 0o755)
	return path


def _translated_mkfs(directory):
	"""A mkfs that answers in German unless the C locale reaches it, knows only has_journal, and notes
	each device it is given in $HPCP_TEST_DEVICES."""
	return _fake_tool(directory, 'mkfs', (
		'printf "%s\\n" "$7" >> "$HPCP_TEST_DEVICES"\n'
		'[ "$6" = has_journal ] && exit 0\n'
		'if [ "$LC_ALL" = C ]; then echo "Invalid filesystem option set: $6" >&2\n'
		'else echo "Ungueltige Dateisystemoptionen gesetzt: $6" >&2; fi\n'
		'exit 1\n'))


@pytest.mark.skipif(os.name != 'posix', reason='runs a shell script as mkfs')
def test_ext_mkfs_probe_makes_no_file_and_reads_the_c_locale(tmp_path, exec_dir, monkeypatch):
	# e2fsprogs 1.45.x-1.46.2 (EL8, Debian 11, Ubuntu 20.04) create the regular file they are given before they
	# parse -O: the probe ran them on /hpcp-ext-feature-probe and left that file in /. 1.46.5 and 1.47 do not.
	# The verdict reads mke2fs's message, which a translated locale changes.
	devices = tmp_path / 'devices'
	monkeypatch.setenv('HPCP_TEST_DEVICES', str(devices))
	monkeypatch.setenv('LC_ALL', 'de_DE.UTF-8')
	monkeypatch.setitem(hpcp._binPaths, 'mkfs', _translated_mkfs(exec_dir))
	hpcp._ext_mkfs_probe_features(['nosuch_a', 'has_journal', 'nosuch_b'])
	assert hpcp._EXT_MKFS_FEATURE_KNOWN == {'nosuch_a': False, 'has_journal': True, 'nosuch_b': False}
	# the whole list (rejected), then one run per name
	assert devices.read_text().splitlines() == [os.devnull] * 4


@pytest.mark.skipif(os.name != 'posix', reason='runs a shell script as mkfs')
def test_ext_mkfs_probe_is_one_run_when_every_name_parses(tmp_path, exec_dir, monkeypatch):
	# hpcp asks about some forty names and mke2fs knows nearly all of them: one spawn, not forty.
	devices = tmp_path / 'devices'
	monkeypatch.setenv('HPCP_TEST_DEVICES', str(devices))
	monkeypatch.setitem(hpcp._binPaths, 'mkfs', _fake_tool(exec_dir, 'mkfs', (
		'printf "%s\\n" "$6" >> "$HPCP_TEST_DEVICES"\nexit 0\n')))
	hpcp._ext_mkfs_probe_features(['has_journal', 'extent', 'has_journal', '64bit'])
	assert hpcp._EXT_MKFS_FEATURE_KNOWN == {'has_journal': True, 'extent': True, '64bit': True}
	assert devices.read_text().splitlines() == ['has_journal,extent,64bit']
	hpcp._ext_mkfs_probe_features(['extent', '64bit'])
	assert len(devices.read_text().splitlines()) == 1


@pytest.mark.skipif(os.name != 'posix', reason='runs a shell script as mkfs')
def test_ext_mkfs_verdict_is_only_the_exact_rejection_of_our_list(tmp_path, exec_dir, monkeypatch):
	# mke2fs reads mke2fs.conf before -O, and a feature the floppy stanza lists that this e2fsprogs does not
	# know ends the run with the same words: 'Invalid filesystem option set: nosuch_x'. Every name asked
	# about would have been judged unknown (and dropped from the -O list) by the bare substring. A run that
	# fails after -O parsed (on /dev/null with MKE2FS_CONFIG=/dev/null, a later step) still knows the name.
	monkeypatch.setitem(hpcp._binPaths, 'mkfs', _fake_tool(exec_dir, 'mkfs', (
		'[ "$MKE2FS_CONFIG" = /dev/null ] || { echo "Invalid filesystem option set: nosuch_x" >&2; exit 1; }\n'
		'case "$6" in *nosuch*) echo "Invalid filesystem option set: $6" >&2; exit 1;; esac\n'
		'echo "mkfs.ext4: Device size reported to be zero." >&2\nexit 1\n')))
	hpcp._ext_mkfs_probe_features(['has_journal', 'nosuch', 'extent'])
	assert hpcp._EXT_MKFS_FEATURE_KNOWN == {'has_journal': True, 'nosuch': False, 'extent': True}


@pytest.mark.skipif(
	shutil.which('mkfs') is None or shutil.which('mkfs.ext4') is None,
	reason='mkfs or mkfs.ext4 not available (mkfs -t ext4 runs mkfs.ext4)')
def test_ext_mkfs_verdict_survives_a_floppy_stanza_with_a_bad_feature(tmp_path, monkeypatch):
	# The real mke2fs, told by MKE2FS_CONFIG that floppies have a feature it has never heard of.
	conf = tmp_path / 'mke2fs.conf'
	conf.write_text('[fs_types]\n\tfloppy = {\n\t\tfeatures = nosuch_x\n\t}\n')
	monkeypatch.setenv('MKE2FS_CONFIG', str(conf))
	hpcp._ext_mkfs_probe_features(['has_journal', 'nosuch_hpcp_feature_xyz', 'extent'])
	assert hpcp._EXT_MKFS_FEATURE_KNOWN == {'has_journal': True, 'nosuch_hpcp_feature_xyz': False, 'extent': True}


@pytest.mark.skipif(os.name != 'posix', reason='runs a shell script as mkfs')
def test_ext_mkfs_probe_starts_no_env_whatever_env_path_says(tmp_path, exec_dir, monkeypatch):
	# The probe sets LC_ALL and MKE2FS_CONFIG through multiCMD, so no env program is started; ENV_PATH is a
	# common name (a dotenv file) and means nothing to it.
	monkeypatch.setenv('HPCP_TEST_DEVICES', str(tmp_path / 'devices'))
	monkeypatch.setenv('ENV_PATH', str(tmp_path / '.env'))
	monkeypatch.setitem(hpcp._binPaths, 'mkfs', _translated_mkfs(exec_dir))
	hpcp._ext_mkfs_probe_features(['nosuch_hpcp_feature'])
	assert hpcp._EXT_MKFS_FEATURE_KNOWN == {'nosuch_hpcp_feature': False}


@pytest.mark.skipif(
	shutil.which('mkfs') is None or shutil.which('mkfs.ext4') is None,
	reason='mkfs or mkfs.ext4 not available (mkfs -t ext4 runs mkfs.ext4)')
def test_ext_mkfs_probe_matches_real_mke2fs():
	hpcp._ext_mkfs_probe_features(['has_journal', 'nosuch_hpcp_feature_xyz'])
	assert hpcp._EXT_MKFS_FEATURE_KNOWN == {'has_journal': True, 'nosuch_hpcp_feature_xyz': False}


@pytest.mark.skipif(
	shutil.which('mkfs') is None or shutil.which('mkfs.ext4') is None,
	reason='mkfs or mkfs.ext4 not available (mkfs -t ext4 runs mkfs.ext4)')
def test_build_ext_emitted_dash_o_is_accepted_by_local_mke2fs():
	# The 1.45.6 failure: a source without orphan_file/fast_commit still
	# emitted ^orphan_file,^fast_commit, and mke2fs rejected the whole -O
	# list. Whatever we emit now must parse on this host.
	args = hpcp._build_ext({
		'features': [
			'has_journal', 'ext_attr', 'resize_inode', 'dir_index', 'filetype',
			'extent', '64bit', 'flex_bg', 'sparse_super', 'large_file',
			'huge_file', 'dir_nlink', 'extra_isize', 'metadata_csum',
		],
	})
	assert '-O' in args
	option_set = args[args.index('-O') + 1]
	mkfs = hpcp._binPaths.get('mkfs', shutil.which('mkfs') or 'mkfs')
	result = subprocess.run(
		[mkfs, '-t', 'ext4', '-n', '-F', '-O', option_set, os.devnull, '256'],
		capture_output=True, text=True, env=dict(os.environ, LC_ALL='C'))
	assert 'Invalid filesystem option set' not in (result.stderr or '')
	assert 'Invalid filesystem option set' not in (result.stdout or '')


def test_build_ext_mirrors_inode_ratio_not_absolute_count():
	# 524288 blocks * 1024 bytes / 32768 inodes = 16384 bytes per inode
	args = hpcp._build_ext({'block_size': 1024, 'block_count': 524288, 'inode_count': 32768})
	assert args[args.index('-i') + 1] == '16384'
	assert '-N' not in args


def test_build_ext_mirrors_reserved_percentage():
	args = hpcp._build_ext({'block_count': 524288, 'reserved_block_count': 0})
	assert args[args.index('-m') + 1] == '0.00'
	args = hpcp._build_ext({'block_count': 200000, 'reserved_block_count': 10000})
	assert args[args.index('-m') + 1] == '5.00'


def test_ext_registered_for_all_three_types():
	for fs_type in ('ext2', 'ext3', 'ext4'):
		assert hpcp._FS_PARAM_PROBES[fs_type] is hpcp._probe_ext
		assert hpcp._FS_MKFS_BUILDERS[fs_type] is hpcp._build_ext


_XFS_INFO_OUTPUT = """meta-data=/dev/loop8p3           isize=1024   agcount=4, agsize=40127 blks
         =                       sectsz=512   attr=2, projid32bit=1
         =                       crc=1        finobt=1, sparse=1, rmapbt=1
         =                       reflink=0    bigtime=1 inobtcount=1 nrext64=1
         =                       exchange=0   metadir=0
data     =                       bsize=4096   blocks=160507, imaxpct=25
         =                       sunit=0      swidth=0 blks
naming   =version 2              bsize=8192   ascii-ci=0, ftype=1, parent=0
log      =internal log           bsize=4096   blocks=16384, version=2
         =                       sectsz=512   sunit=0 blks, lazy-count=1
realtime =none                   extsz=4096   blocks=0, rtextents=0
""".splitlines()


def _fake_xfs_tools(monkeypatch, namespace=True):
	"""xfs_info as xfsprogs 4.5 (EL7) has it: nothing for a device, the geometry from the probe in a mount namespace
	(unshare) when that works. Returns the argvs run, and in .envs the extra_env of each."""
	class Calls(list):
		envs = None
	calls = Calls()
	calls.envs = []

	def fake(argv, **kwargs):
		calls.append(argv)
		calls.envs.append(kwargs.get('extra_env'))
		if argv[0] == 'unshare' and namespace:
			return list(_XFS_INFO_OUTPUT)
		return []

	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', fake)
	monkeypatch.setattr(hpcp, 'check_path', lambda tool: True)
	return calls


def test_probe_xfs_reads_a_filesystem_xfs_info_will_only_read_mounted_in_a_mount_namespace(monkeypatch):
	calls = _fake_xfs_tools(monkeypatch)
	params = hpcp._probe_xfs('/dev/fake3')
	assert params['meta-data']['isize'] == '1024'
	assert len(calls) == 2 and calls[0] == ['xfs_info', '/dev/fake3']
	mount_point = calls[1][-1]
	assert calls[1] == ['unshare', '-m', 'sh', '-c', hpcp._XFS_NAMESPACE_PROBE, 'sh',
		hpcp._bin('mount'), hpcp._bin('xfs_info'), '/dev/fake3', mount_point]
	# the device and the directory are arguments, never pasted into the script
	assert '/dev/fake3' not in hpcp._XFS_NAMESPACE_PROBE and mount_point not in hpcp._XFS_NAMESPACE_PROBE
	assert 'ro,nouuid,norecovery' in hpcp._XFS_NAMESPACE_PROBE and '--make-rprivate' in hpcp._XFS_NAMESPACE_PROBE
	assert not os.path.exists(mount_point)
	# xfs_info translates its section names: both runs, the namespace one too, are in the C locale
	assert calls.envs == [hpcp._C_LOCALE, hpcp._C_LOCALE]


def test_probe_xfs_runs_the_tools_hpcp_finds(monkeypatch):
	calls = _fake_xfs_tools(monkeypatch)
	monkeypatch.setitem(hpcp._binPaths, 'mount', '/opt/x/mount')
	monkeypatch.setitem(hpcp._binPaths, 'xfs_info', '/opt/x/xfs_info')
	hpcp._probe_xfs('/dev/fake3')
	assert calls[1][6:8] == ['/opt/x/mount', '/opt/x/xfs_info']


def test_probe_xfs_mounts_nothing_without_xfs_info(monkeypatch):
	calls = _fake_xfs_tools(monkeypatch)
	monkeypatch.setattr(hpcp, 'check_path', lambda tool: False)
	assert hpcp._probe_xfs('/dev/fake3') == {}
	assert calls == [['xfs_info', '/dev/fake3']]


def test_probe_xfs_mounts_nothing_when_xfs_info_prints(monkeypatch):
	"""xfs_info of a newer xfsprogs reads the device itself: no namespace, no temp directory."""
	calls = []

	def fake(argv, **kwargs):
		calls.append(argv)
		return list(_XFS_INFO_OUTPUT)

	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', fake)
	monkeypatch.setattr(hpcp, 'check_path', lambda tool: True)
	assert hpcp._probe_xfs('/dev/fake3')['data']['bsize'] == '4096'
	assert calls == [['xfs_info', '/dev/fake3']]


def test_probe_xfs_gives_nothing_when_the_namespace_or_the_mount_is_refused(monkeypatch):
	calls = _fake_xfs_tools(monkeypatch, namespace=False)
	assert hpcp._probe_xfs('/dev/fake3') == {}
	assert not os.path.exists(calls[1][-1])


def test_probe_xfs_gives_nothing_without_unshare(tmp_path, monkeypatch, capsys):
	"""The real runner with no unshare to find: the existing degrade, {}."""
	monkeypatch.setattr(hpcp, 'check_path', lambda tool: tool != 'unshare')
	monkeypatch.setitem(hpcp._binPaths, 'xfs_info', '/bin/true')
	monkeypatch.delitem(hpcp._binPaths, 'unshare', raising=False)
	monkeypatch.setenv('PATH', str(tmp_path))
	scratch = tmp_path / 'scratch'
	scratch.mkdir()
	monkeypatch.setattr(tempfile, 'tempdir', str(scratch))
	assert hpcp._probe_xfs(str(tmp_path / 'nodevice')) == {}
	assert 'unshare' in capsys.readouterr().err
	assert os.listdir(str(scratch)) == []
	hpcp.ERRORS.clear()


def test_probe_xfs_leaves_nothing_when_interrupted(monkeypatch):
	"""Ctrl-C while the namespace probe runs: the kernel takes the mount, the directory goes."""
	calls = _fake_xfs_tools(monkeypatch)
	inner = hpcp.run_command_in_multicmd_with_path_check

	def interrupt(argv, **kwargs):
		if argv[0] == 'unshare':
			calls.append(argv)
			raise KeyboardInterrupt
		return inner(argv, **kwargs)

	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', interrupt)
	with pytest.raises(KeyboardInterrupt):
		hpcp._probe_xfs('/dev/fake3')
	assert not os.path.exists(calls[-1][-1])


def test_probe_xfs_parses_sections(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _XFS_INFO_OUTPUT)
	params = hpcp._probe_xfs('/dev/fake3')
	assert params['meta-data']['isize'] == '1024'
	assert params['meta-data']['sectsz'] == '512'
	assert params['meta-data']['reflink'] == '0'
	assert params['meta-data']['crc'] == '1'
	# bsize appears in three sections; each must land in its own bucket.
	assert params['data']['bsize'] == '4096'
	assert params['naming']['bsize'] == '8192'
	assert params['log']['bsize'] == '4096'
	assert params['data']['imaxpct'] == '25'


def test_build_xfs_mirrors_geometry_and_features(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _XFS_INFO_OUTPUT)
	args = hpcp._build_xfs(hpcp._probe_xfs('/dev/fake3'))
	assert args[args.index('-b') + 1] == 'size=4096'
	assert args[args.index('-s') + 1] == 'size=512'
	assert args[args.index('-i') + 1] == 'size=1024,sparse=1,projid32bit=1,nrext64=1,maxpct=25'
	assert args[args.index('-n') + 1] == 'size=8192,ftype=1'
	assert args[args.index('-m') + 1] == 'crc=1,finobt=1,rmapbt=1,reflink=0,bigtime=1,inobtcount=1'


def test_build_xfs_omits_size_dependent_params(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _XFS_INFO_OUTPUT)
	args = hpcp._build_xfs(hpcp._probe_xfs('/dev/fake3'))
	joined = ' '.join(args)
	# Log size and agcount scale with filesystem size and must never be mirrored.
	assert 'agcount' not in joined
	assert 'logdev' not in joined
	assert '-l' not in args


def test_build_xfs_skips_missing_keys():
	args = hpcp._build_xfs({'data': {'bsize': '4096'}})
	assert args == ['-b', 'size=4096']


def test_xfs_registered():
	assert hpcp._FS_PARAM_PROBES['xfs'] is hpcp._probe_xfs
	assert hpcp._FS_MKFS_BUILDERS['xfs'] is hpcp._build_xfs


_BTRFS_SUPER_OUTPUT = """superblock: bytenr=65536, device=/dev/fake4
---------------------------------------------------------
csum_type		0 (crc32c)
csum_size		4
bytenr			65536
flags			0x1
			( WRITTEN )
magic			_BHRfS_M [match]
label			ROOTFS
sectorsize		4096
nodesize		4096
leafsize (deprecated)	4096
stripesize		4096
num_devices		1
compat_flags		0x0
compat_ro_flags		0x3
			( FREE_SPACE_TREE |
			  FREE_SPACE_TREE_VALID )
incompat_flags		0x341
			( MIXED_BACKREF |
			  EXTENDED_IREF |
			  SKINNY_METADATA |
			  NO_HOLES )
""".splitlines()


def test_probe_btrfs_parses_super(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _BTRFS_SUPER_OUTPUT)
	params = hpcp._probe_btrfs('/dev/fake4')
	assert params['nodesize'] == 4096
	assert params['sectorsize'] == 4096
	assert params['csum_type'] == 'crc32c'
	assert 'NO_HOLES' in params['incompat_flags']
	assert 'EXTENDED_IREF' in params['incompat_flags']
	assert 'FREE_SPACE_TREE' in params['compat_ro_flags']
	# The WRITTEN flag belongs to `flags`, not to the feature flag blocks.
	assert 'WRITTEN' not in params['incompat_flags']
	assert 'WRITTEN' not in params['compat_ro_flags']


def test_build_btrfs_mirrors_geometry_and_features(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _BTRFS_SUPER_OUTPUT)
	monkeypatch.setattr(hpcp, '_btrfs_mkfs_features', lambda: hpcp._BTRFS_CURATED_FEATURES)
	params = hpcp._probe_btrfs('/dev/fake4')
	args = hpcp._build_btrfs(params)
	assert args[args.index('-n') + 1] == '4096'
	assert args[args.index('-s') + 1] == '4096'
	# The default is not named: mkfs.btrfs 4.9 (CentOS 7) knows no --csum and rejects every option with it.
	assert '--csum' not in args
	assert hpcp._build_btrfs(dict(params, csum_type='xxhash64'))[4:6] == ['--csum', 'xxhash64']
	features = args[args.index('-O') + 1].split(',')
	assert 'no-holes' in features
	assert 'extref' in features
	assert 'skinny-metadata' in features
	assert 'free-space-tree' in features
	# Absent curated features are negated so mkfs defaults cannot reintroduce them.
	assert '^raid56' in features
	assert '^block-group-tree' in features
	# Unmappable / non-creation flags are dropped entirely.
	assert 'MIXED_BACKREF' not in features
	assert 'FREE_SPACE_TREE_VALID' not in features


def test_build_btrfs_negates_features_when_source_has_none_mappable():
	args = hpcp._build_btrfs({'incompat_flags': ['MIXED_BACKREF'], 'compat_ro_flags': []})
	features = args[args.index('-O') + 1].split(',')
	assert all(f.startswith('^') for f in features)


# What `mkfs.btrfs -O list-all` of btrfs-progs 4.9.1 (CentOS 7) prints, all of it on stderr.
_BTRFS_49_LIST = '''Filesystem features available:
mixed-bg            - mixed data and metadata block groups (0x4, compat=2.6.37, safe=2.6.37)
extref              - increased hardlink limit per file to 65536 (0x40, compat=3.7, safe=3.12, default=3.12)
raid56              - raid56 extended format (0x80, compat=3.9)
skinny-metadata     - reduced-size metadata extent refs (0x100, compat=3.10, safe=3.18, default=3.18)
no-holes            - no explicit hole extents for files (0x200, compat=3.14, safe=4.0)
'''


@pytest.mark.skipif(os.name != 'posix', reason='runs a shell script as mkfs.btrfs')
def test_an_old_mkfs_btrfs_gets_only_what_it_knows(tmp_path, exec_dir, monkeypatch, capsys):
	"""mkfs.btrfs 4.9 stands in: it lists its features and rejects --csum and a feature it does not know. To 10.05 both
	mirrored attempts failed there and the clone got the defaults, nodesize and all (5.4 to 6.5.1 lost the features alone)."""
	calls = tmp_path / 'calls'
	monkeypatch.setattr(hpcp, 'ERRORS', [])
	monkeypatch.setenv('HPCP_TEST_CALLS', str(calls))
	monkeypatch.setenv('HPCP_TEST_LIST', _BTRFS_49_LIST)
	monkeypatch.setitem(hpcp._binPaths, 'mkfs.btrfs', _fake_tool(exec_dir, 'mkfs.btrfs', (
		'[ "$*" = "-O list-all" ] && { printf "%s" "$HPCP_TEST_LIST" >&2; exit 0; }\n'
		'echo "$*" >> "$HPCP_TEST_CALLS"\n'
		'while [ $# -gt 0 ]; do\n'
		'case $1 in\n'
		'--csum) echo "mkfs.btrfs: unrecognized option \'--csum\'" >&2; exit 1;;\n'
		'-O) for name in $(echo "$2" | tr , " "); do printf "%s" "$HPCP_TEST_LIST" | grep -q "^${name#^} " ||\n'
		'{ echo "ERROR: unrecognized filesystem feature \'$name\'" >&2; exit 1; }; done;;\n'
		'esac\n'
		'shift\n'
		'done\n')))
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: _BTRFS_SUPER_OUTPUT)
	args = hpcp.build_mkfs_params('btrfs', hpcp._probe_btrfs('/dev/fake4'))
	assert hpcp._run_mkfs_with_fallback(['mkfs.btrfs', '-f'], args, '/dev/fake5', 'btrfs')
	assert calls.read_text().splitlines() == ['-f -n 4096 -s 4096 -O extref,no-holes,skinny-metadata,^mixed-bg,^raid56 /dev/fake5']
	err = capsys.readouterr().err
	assert 'mkfs.btrfs does not recognise -O feature(s), dropping: free-space-tree, ^block-group-tree, ^raid1c34, ^squota, ^zoned' in err
	assert hpcp.ERRORS == []


def test_btrfs_features_are_kept_where_mkfs_btrfs_gives_no_list(monkeypatch):
	monkeypatch.setattr(hpcp.multiCMD, 'run_commands', lambda commands, **kwargs: [_FakeTask(1, ['mkfs.btrfs: not found'])])
	assert set(hpcp._btrfs_mkfs_features()) == set(hpcp._BTRFS_CURATED_FEATURES)


@pytest.mark.skipif(shutil.which('mkfs.btrfs') is None, reason='mkfs.btrfs not available')
def test_build_btrfs_options_are_accepted_by_the_local_mkfs_btrfs(tmp_path, monkeypatch):
	# btrfs-progs 6.2 (Debian 12): ^squota is unknown to it, and all of -O went with that name.
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: _BTRFS_SUPER_OUTPUT)
	args = hpcp._build_btrfs(hpcp._probe_btrfs('/dev/fake4'))
	image = tmp_path / 'btrfs.img'
	with open(str(image), 'wb') as f:
		f.truncate(256 << 20)
	done = subprocess.run([shutil.which('mkfs.btrfs'), '-f'] + args + [str(image)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
	assert '-O' in args and done.returncode == 0, done.stdout


def test_btrfs_registered():
	assert hpcp._FS_PARAM_PROBES['btrfs'] is hpcp._probe_btrfs
	assert hpcp._FS_MKFS_BUILDERS['btrfs'] is hpcp._build_btrfs


_BLKID_P_FAT32_OUTPUT = """DEVNAME=/dev/loop8p1
LABEL_FATBOOT=ESP
LABEL=ESP
UUID=A4D7-1D90
VERSION=FAT32
FSBLOCKSIZE=512
BLOCK_SIZE=512
TYPE=vfat
USAGE=filesystem
PART_ENTRY_TYPE=c12a7328-f81f-11d2-ba4b-00a0c93ec93b
""".splitlines()

_FSCK_FAT_OUTPUT = """fsck.fat 4.2 (2021-01-31)
Checking we can access the last sector of the filesystem
Boot sector contents:
System ID "mkfs.fat"
Media byte 0xf8 (hard disk)
       512 bytes per logical sector
       512 bytes per cluster
        32 reserved sectors
First FAT starts at byte 16384 (sector 32)
         2 FATs, 32 bit entries
   2097152 bytes per FAT (= 4096 sectors)
""".splitlines()


def _fake_fat_runner(command, **kwargs):
	return _BLKID_P_FAT32_OUTPUT if command[0] == 'blkid' else _FSCK_FAT_OUTPUT


def test_probe_vfat_reads_fat_width_and_geometry(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', _fake_fat_runner)
	params = hpcp._probe_vfat('/dev/fake1')
	assert params['fat_bits'] == 32
	assert params['sector_size'] == 512
	assert params['cluster_size'] == 512
	assert params['reserved_sectors'] == 32
	assert params['fat_count'] == 2


def test_build_vfat_forces_source_fat_width(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', _fake_fat_runner)
	args = hpcp._build_vfat(hpcp._probe_vfat('/dev/fake1'))
	# Without -F 32 mkfs.vfat picks FAT16 for a partition this size.
	assert args[args.index('-F') + 1] == '32'
	assert args[args.index('-S') + 1] == '512'
	assert args[args.index('-s') + 1] == '1'
	assert args[args.index('-f') + 1] == '2'
	assert args[args.index('-R') + 1] == '32'


def test_build_vfat_computes_sectors_per_cluster():
	args = hpcp._build_vfat({'sector_size': 512, 'cluster_size': 8192})
	assert args[args.index('-s') + 1] == '16'


def test_build_vfat_skips_bad_fat_width():
	assert '-F' not in hpcp._build_vfat({'fat_bits': 64, 'sector_size': 512})


def test_vfat_registered_for_all_fat_aliases():
	for fs_type in ('vfat', 'fat', 'fat12', 'fat16', 'fat32', 'msdos'):
		assert hpcp._FS_PARAM_PROBES[fs_type] is hpcp._probe_vfat
		assert hpcp._FS_MKFS_BUILDERS[fs_type] is hpcp._build_vfat


def test_dead_fat_width_branches_removed():
	# The old -F 16 / -F 12 branches keyed on blkid TYPE could never fire and
	# would now conflict with the probed width.
	import inspect
	src = inspect.getsource(hpcp.write_partition_info)
	assert "'-F', '16'" not in src
	assert "'-F', '12'" not in src


_NTFSINFO_OUTPUT = """Volume Information
	Name of device: /dev/fake5
	Device state: 11
	Volume Name: NT
	Volume State: 1
	Volume Version: 3.1
	Sector Size: 512
	Cluster Size: 8192
	Index Block Size: 4096
	Volume Size in Clusters: 25599
""".splitlines()

_DUMP_EXFAT_OUTPUT = """exfatprogs version : 1.2.9
-------------- Dump Boot sector region --------------
Volume Length(sectors):                  409600
FAT Offset(sector offset):               2048
FAT Length(sectors):                     13
Cluster Heap Offset (sector offset):     4096
Cluster Count:                           1584
Root Cluster (cluster offset):           4
Volume Serial:                           0xebe5bdee
Bytes per Sector:                        512
Sectors per Cluster:                     256

---------------- Show the statistics ----------------
Cluster size:                            131072
""".splitlines()

_DUMP_F2FS_OUTPUT = """Info: Debug level = 1
Info: superblock features = 4 : extra_attr
Info: superblock encrypt level = 0, salt = 00000000000000000000000000000000
magic                         		[0xf2f52010 : 4076150800]
major_ver                     		[0x       1 : 1]
volum_name                    		[F2]
log_sectorsize                		[0x       9 : 9]
log_sectors_per_block         		[0x       3 : 3]
log_blocksize                 		[0x       c : 12]
log_blocks_per_seg            		[0x       9 : 9]
segs_per_sec                  		[0x       2 : 2]
secs_per_zone                 		[0x       1 : 1]
block_count                   		[0x   12c00 : 76800]
""".splitlines()


def test_probe_ntfs_reads_cluster_and_sector_size(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _NTFSINFO_OUTPUT)
	params = hpcp._probe_ntfs('/dev/fake5')
	assert params['cluster_size'] == 8192
	assert params['sector_size'] == 512


def test_build_ntfs():
	args = hpcp._build_ntfs({'cluster_size': 8192, 'sector_size': 512})
	assert args == ['-c', '8192', '-s', '512']


def test_probe_exfat_reads_geometry(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _DUMP_EXFAT_OUTPUT)
	params = hpcp._probe_exfat('/dev/fake6')
	assert params['sector_size'] == 512
	assert params['cluster_size'] == 131072


def test_build_exfat():
	args = hpcp._build_exfat({'sector_size': 512, 'cluster_size': 131072})
	assert args == ['-s', '512', '-c', '131072']


def test_probe_f2fs_reads_geometry_and_features(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _DUMP_F2FS_OUTPUT)
	params = hpcp._probe_f2fs('/dev/fake7')
	assert params['log_sectorsize'] == 9
	assert params['segs_per_sec'] == 2
	assert params['secs_per_zone'] == 1
	assert params['features'] == ['extra_attr']


def test_build_f2fs_converts_log_sector_size(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _DUMP_F2FS_OUTPUT)
	args = hpcp._build_f2fs(hpcp._probe_f2fs('/dev/fake7'))
	assert args[args.index('-w') + 1] == '512'
	assert args[args.index('-s') + 1] == '2'
	assert args[args.index('-z') + 1] == '1'
	assert args[args.index('-O') + 1] == 'extra_attr'


def test_probe_f2fs_handles_no_features(monkeypatch):
	no_features = ['Info: superblock features = 0 : ', 'log_sectorsize                \t\t[0x       9 : 9]']
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: no_features)
	params = hpcp._probe_f2fs('/dev/fake7')
	assert params['features'] == []
	assert '-O' not in hpcp._build_f2fs(params)


def test_build_f2fs_translates_quota_ino_to_quota():
	args = hpcp._build_f2fs({'features': ['quota_ino']})
	assert args[args.index('-O') + 1] == 'quota'


def test_build_f2fs_drops_unrecognised_feature_but_keeps_geometry(capsys):
	params = {
		'log_sectorsize': 9,
		'segs_per_sec': 2,
		'secs_per_zone': 1,
		'features': ['extra_attr', 'some_future_feature'],
	}
	args = hpcp._build_f2fs(params)
	assert args[args.index('-w') + 1] == '512'
	assert args[args.index('-s') + 1] == '2'
	assert args[args.index('-z') + 1] == '1'
	assert args[args.index('-O') + 1] == 'extra_attr'
	assert 'some_future_feature' not in args
	assert 'some_future_feature' in capsys.readouterr().err


def test_build_f2fs_omits_dash_o_when_all_features_dropped():
	args = hpcp._build_f2fs({'features': ['some_future_feature']})
	assert '-O' not in args


def test_ntfs_exfat_f2fs_registered():
	for fs_type, probe, builder in (('ntfs', hpcp._probe_ntfs, hpcp._build_ntfs),
									('exfat', hpcp._probe_exfat, hpcp._build_exfat),
									('f2fs', hpcp._probe_f2fs, hpcp._build_f2fs)):
		assert hpcp._FS_PARAM_PROBES[fs_type] is probe
		assert hpcp._FS_MKFS_BUILDERS[fs_type] is builder


_UDFINFO_OUTPUT = """filename=/dev/fake8
label=UD
uuid=6aa09dfa158beac7
lvid=UD
vid=UD
blocksize=512
udfrev=2.01
integrity=closed
blocks=409600
usedblocks=103
""".splitlines()

_DEBUGREISERFS_OUTPUT = """debugreiserfs 3.6.27
Filesystem state: consistent
Reiserfs super block in block 16 on 0x0 of format 3.6 with standard journal
Count of blocks on the device: 76800
Blocksize: 4096
Hash function used to sort names: "r5"
sb_version: 2
""".splitlines()


def test_probe_udf_reads_blocksize_and_revision(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _UDFINFO_OUTPUT)
	params = hpcp._probe_udf('/dev/fake8')
	assert params['block_size'] == 512
	assert params['udfrev'] == '2.01'


def test_build_udf():
	args = hpcp._build_udf({'block_size': 512, 'udfrev': '2.01'})
	assert args == ['--blocksize=512', '--udfrev=2.01']


def test_probe_reiserfs_reads_blocksize_format_and_hash(monkeypatch):
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
						lambda command, **kwargs: _DEBUGREISERFS_OUTPUT)
	params = hpcp._probe_reiserfs('/dev/fake9')
	assert params['block_size'] == 4096
	assert params['fs_format'] == '3.6'
	assert params['hash_function'] == 'r5'


def test_build_reiserfs():
	args = hpcp._build_reiserfs({'block_size': 4096, 'fs_format': '3.6', 'hash_function': 'r5'})
	assert args == ['-b', '4096', '--format', '3.6', '-h', 'r5']


def test_udf_reiserfs_registered():
	assert hpcp._FS_PARAM_PROBES['udf'] is hpcp._probe_udf
	assert hpcp._FS_MKFS_BUILDERS['udf'] is hpcp._build_udf
	assert hpcp._FS_PARAM_PROBES['reiserfs'] is hpcp._probe_reiserfs
	assert hpcp._FS_MKFS_BUILDERS['reiserfs'] is hpcp._build_reiserfs


def _write_superblock(path, offset, payload):
	with open(path, 'wb') as f:
		f.write(b'\0' * offset)
		f.write(payload)
		f.write(b'\0' * 512)


def test_probe_hfsplus_reads_block_size():
	# HFS+ volume header lives at byte 1024: 'H+' signature, blockSize at +40 big-endian.
	header = bytearray(64)
	struct.pack_into('>H', header, 0, 0x482B)
	struct.pack_into('>H', header, 2, 4)
	struct.pack_into('>I', header, 40, 8192)
	with tempfile.NamedTemporaryFile(suffix='.img', delete=False) as tmp:
		path = tmp.name
	try:
		_write_superblock(path, 1024, bytes(header))
		assert hpcp._probe_hfsplus(path) == {'block_size': 8192}
	finally:
		os.unlink(path)


def test_probe_hfsplus_rejects_foreign_signature():
	with tempfile.NamedTemporaryFile(suffix='.img', delete=False) as tmp:
		path = tmp.name
	try:
		_write_superblock(path, 1024, b'\0' * 64)
		assert hpcp._probe_hfsplus(path) == {}
	finally:
		os.unlink(path)


def test_build_hfsplus():
	assert hpcp._build_hfsplus({'block_size': 8192}) == ['-b', '8192']


def test_probe_minix_detects_version_and_name_length():
	# v1/v2 magic sits at 1024+16; v3 magic at 1024+24.
	cases = ((0x137F, 16, 1, 14), (0x138F, 16, 1, 30), (0x2468, 16, 2, 14),
			 (0x2478, 16, 2, 30), (0x4D5A, 24, 3, 60))
	for magic, offset, expected_version, expected_namelen in cases:
		sb = bytearray(64)
		struct.pack_into('<H', sb, offset, magic)
		with tempfile.NamedTemporaryFile(suffix='.img', delete=False) as tmp:
			path = tmp.name
		try:
			_write_superblock(path, 1024, bytes(sb))
			params = hpcp._probe_minix(path)
			assert params['fs_version'] == expected_version
			assert params['name_length'] == expected_namelen
		finally:
			os.unlink(path)


def test_build_minix_versions():
	assert hpcp._build_minix({'fs_version': 3, 'name_length': 60}) == ['-3']
	assert hpcp._build_minix({'fs_version': 2, 'name_length': 30}) == ['-2', '-n', '30']
	assert hpcp._build_minix({'fs_version': 1, 'name_length': 14}) == ['-1', '-n', '14']


def test_hfsplus_minix_registered():
	assert hpcp._FS_PARAM_PROBES['hfsplus'] is hpcp._probe_hfsplus
	assert hpcp._FS_PARAM_PROBES['hfs'] is hpcp._probe_hfsplus
	assert hpcp._FS_MKFS_BUILDERS['hfsplus'] is hpcp._build_hfsplus
	assert hpcp._FS_PARAM_PROBES['minix'] is hpcp._probe_minix
	assert hpcp._FS_MKFS_BUILDERS['minix'] is hpcp._build_minix


_ROUNDTRIP_TOOLS = ('losetup', 'sgdisk', 'mkfs.vfat', 'mkfs.ext4', 'mkfs.xfs',
					'blkid', 'dumpe2fs', 'xfs_info', 'fsck.fat', 'truncate',
					'mount', 'umount', 'udevadm')

requires_root_and_tools = pytest.mark.skipif(
	os.geteuid() != 0 or any(shutil.which(t) is None for t in _ROUNDTRIP_TOOLS),
	reason='dd round-trip test needs root and losetup/sgdisk/mkfs tools')


def _run(*command):
	return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def _partition_params(image, index, fs_type):
	loop = _run('losetup', '--partscan', '--find', '--show', '--read-only', image).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
		return hpcp.probe_fs_params(f'{loop}p{index}', fs_type)
	finally:
		subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)


def _partition_uuid(image, index):
	loop = _run('losetup', '--partscan', '--find', '--show', '--read-only', image).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
		return _run('blkid', '-s', 'UUID', '-o', 'value', f'{loop}p{index}').strip()
	finally:
		subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)


def _detach_loops_for_image(image):
	"""Detach every loop device still backed by `image`.

	hpcp.py used to leave its own read-only *source* loop attached after it
	returned; that leak is fixed now (see
	test_dd_does_not_leak_the_source_loop_device), but this stays as a safety
	net so a test that fails partway through still cannot accumulate attached
	loop devices on the host. Scoped strictly to this image's own backing file
	(via `losetup -j`), so unrelated loop devices - e.g. this host's
	snap-package loops - are never touched.
	"""
	try:
		output = _run('losetup', '-j', image)
	except subprocess.CalledProcessError:
		return
	for line in output.splitlines():
		device = line.partition(':')[0].strip()
		if device:
			subprocess.run(['losetup', '-d', device], check=False, capture_output=True)


def _run_hpcp_dd(extra_args, src, dest, timeout=900):
	"""Run `hpcp.py -dd [extra_args] src dest` and fail loudly if it crashes.

	A successful -dd run exits 0: hpcp's dd path deliberately ends by raising
	RuntimeError("Exiting after dd mode.") internally, but hpcp() catches
	that itself, eprints a message with no colon in it (so it is not counted
	as an error), and returns get_rc_from_error() == 0 - confirmed empirically
	by running a successful -dd here and inspecting its actual exit code
	before writing this assertion. A crash leaves a returncode that get_rc_from_error()
	maps away from 0, so asserting on it directly surfaces hpcp's own
	stdout/stderr in the pytest failure instead of a bare, opaque KeyError
	from a later probe of a destination that never got a filesystem.
	"""
	hpcp_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hpcp.py')
	open(dest, 'wb').close()
	result = subprocess.run([sys.executable, hpcp_py, '-dd', *extra_args, src, dest],
							 stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
	assert result.returncode == 0, (
		f"hpcp.py -dd {' '.join(extra_args)} {src} {dest} exited {result.returncode}\n"
		f"--- hpcp stdout ---\n{result.stdout}\n--- hpcp stderr ---\n{result.stderr}"
	)
	return result


def _build_three_partition_source(tmp_path):
	"""Build the shared 1400 MiB / three-partition source image.

	A 260 MiB FAT32 ESP (a size at which mkfs.vfat would otherwise pick
	FAT16), a 512 MiB ext4 built the way an older distro would, and an xfs
	with non-default inode and directory geometry. Used by both the positive
	round-trip test and the -nfp negative control so their source layouts
	can never drift apart. Single, whole-disk partition layouts are covered
	separately by test_dd_clones_a_single_partition_spanning_the_whole_disk.
	"""
	src = str(tmp_path / 'src.img')
	_run('truncate', '-s', '1400M', src)
	_run('sgdisk', '--clear',
		 '--new=1:0:+260M', '--typecode=1:ef00', '--change-name=1:EFI System',
		 '--new=2:0:+512M', '--typecode=2:8300', '--change-name=2:boot',
		 '--new=3:0:0', '--typecode=3:8300', '--change-name=3:root', src)

	loop = _run('losetup', '--partscan', '--find', '--show', src).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
		# Deliberately non-default: a FAT32 ESP small enough that mkfs.vfat would
		# otherwise pick FAT16, an ext4 built the way an older distro would, and
		# an xfs with non-default inode and directory geometry.
		_run('mkfs.vfat', '-F', '32', '-n', 'ESP', f'{loop}p1')
		_run('mkfs.ext4', '-q', '-F', '-b', '1024', '-I', '128',
			 *_ext4_without('metadata_csum', '64bit', 'dir_index'), '-m', '0', '-L', 'BOOTFS', f'{loop}p2')
		_run('mkfs.xfs', '-q', '-f', '-i', 'size=1024', '-n', 'size=8192',
			 *_xfs_no_reflink(), '-L', 'ROOTFS', f'{loop}p3')
		for index in (1, 2, 3):
			mount_point = str(tmp_path / f'mnt{index}')
			os.makedirs(mount_point, exist_ok=True)
			_run('mount', f'{loop}p{index}', mount_point)
			try:
				os.makedirs(os.path.join(mount_point, 'dir'), exist_ok=True)
				with open(os.path.join(mount_point, 'dir', f'file{index}.txt'), 'w') as f:
					f.write(f'hello-{index}\n')
			finally:
				_run('umount', mount_point)
	finally:
		subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)
	return src


def _mkfs_takes(*argv):
	"""True when argv, a mkfs command, runs on a scratch image: e2fsprogs 1.42 and xfsprogs 4.5 (EL7) stop at an
	option they do not know."""
	with tempfile.NamedTemporaryFile() as image:
		image.truncate(512 << 20)
		return subprocess.run(list(argv) + [image.name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def _ext4_without(*features):
	"""mkfs.ext4 arguments that turn features off, leaving out those this mke2fs does not know."""
	known = ['^' + feature for feature in features if _mkfs_takes('mkfs.ext4', '-n', '-q', '-F', '-O', '^' + feature)]
	return ['-O', ','.join(known)] if known else []


def _xfs_no_reflink():
	"""mkfs.xfs arguments that turn reflink off, none when this mkfs.xfs has no reflink."""
	return ['-m', 'reflink=0'] if _mkfs_takes('mkfs.xfs', '-N', '-f', '-m', 'reflink=0') else []


@requires_root_and_tools
def test_dd_roundtrip_preserves_source_fs_params(tmp_path):
	src = _build_three_partition_source(tmp_path)
	dest = str(tmp_path / 'dest.img')

	try:
		src_fat = _partition_params(src, 1, 'vfat')
		src_ext = _partition_params(src, 2, 'ext4')
		src_xfs = _partition_params(src, 3, 'xfs')

		_run_hpcp_dd([], src, dest)

		dest_fat = _partition_params(dest, 1, 'vfat')
		dest_ext = _partition_params(dest, 2, 'ext4')
		dest_xfs = _partition_params(dest, 3, 'xfs')

		# The ESP must stay FAT32; plain mkfs.vfat picks FAT16 at this size.
		assert dest_fat['fat_bits'] == src_fat['fat_bits'] == 32
		assert dest_fat['cluster_size'] == src_fat['cluster_size']

		assert dest_ext['block_size'] == src_ext['block_size'] == 1024
		assert dest_ext['inode_size'] == src_ext['inode_size'] == 128
		assert dest_ext['reserved_block_count'] == 0
		assert sorted(dest_ext['features']) == sorted(src_ext['features'])
		for absent in ('64bit', 'metadata_csum', 'dir_index'):
			assert absent not in dest_ext['features']

		assert dest_xfs['meta-data']['isize'] == src_xfs['meta-data']['isize'] == '1024'
		assert dest_xfs['naming']['bsize'] == src_xfs['naming']['bsize'] == '8192'
		# xfs_info of xfsprogs 4.5 (EL7) knows no reflink: none there means off.
		assert dest_xfs['meta-data'].get('reflink', '0') == src_xfs['meta-data'].get('reflink', '0') == '0'
	finally:
		# hpcp -dd leaves its own read-only source loop attached; see
		# _detach_loops_for_image's docstring.
		_detach_loops_for_image(src)


@requires_root_and_tools
def test_dd_roundtrip_uses_defaults_with_no_fs_param_mirror(tmp_path):
	# Reuses the same three-partition layout as the positive test, so the two
	# differ only in the -nfp flag and nothing else can explain a difference
	# in the result.
	src = _build_three_partition_source(tmp_path)
	dest = str(tmp_path / 'dest.img')

	try:
		src_ext = _partition_params(src, 2, 'ext4')
		assert src_ext['block_size'] == 1024

		_run_hpcp_dd(['-nfp'], src, dest)

		dest_ext = _partition_params(dest, 2, 'ext4')
		# -nfp restores today's behaviour: mkfs defaults, not the source's 1 KiB blocks.
		assert dest_ext['block_size'] == 4096
	finally:
		# hpcp -dd leaves its own read-only source loop attached; see
		# _detach_loops_for_image's docstring.
		_detach_loops_for_image(src)


def test_version_and_date_have_their_form():
	# The release commit sets both: only their form is checked (a fixed date broke 9.85's own suite, a fixed version 10.09's).
	import datetime
	import re
	assert re.fullmatch(r'\d+\.\d\d', hpcp.version)
	assert hpcp.__version__ == hpcp.version
	assert re.fullmatch(r'\d{4}-\d{2}-\d{2}', hpcp.COMMIT_DATE)
	datetime.datetime.strptime(hpcp.COMMIT_DATE, '%Y-%m-%d')


#%% -- Pre-existing -dd defects found while building the mirroring feature --
# These three bugs predate filesystem parameter mirroring: they reproduce on
# the commit this branch forked from, with none of the mirroring code present.


def test_validate_dd_source_path_registers_loop_in_empty_caller_list(monkeypatch, tmp_path):
	image = tmp_path / 'src.img'
	image.write_bytes(b'\0' * 1024)
	monkeypatch.setattr(hpcp, 'create_loop_device', lambda path, read_only=False: '/dev/fakeloop9')

	caller_loops = []
	dd_src = hpcp.validate_dd_source_path([str(image)], loop_devices=caller_loops)

	assert dd_src == '/dev/fakeloop9'
	# An empty list is falsy, so `if not loop_devices:` used to rebind the
	# parameter to a fresh local list. The caller's list never learned about the
	# source loop, so clean_up() could not detach it and every -dd run leaked one.
	assert caller_loops == ['/dev/fakeloop9']


def test_validate_dd_source_path_appends_to_populated_caller_list(monkeypatch, tmp_path):
	image = tmp_path / 'src.img'
	image.write_bytes(b'\0' * 1024)
	monkeypatch.setattr(hpcp, 'create_loop_device', lambda path, read_only=False: '/dev/fakeloop9')

	caller_loops = ['/dev/preexisting0']
	hpcp.validate_dd_source_path([str(image)], loop_devices=caller_loops)

	# A populated list was always truthy, which is why only the first loop leaked.
	assert caller_loops == ['/dev/preexisting0', '/dev/fakeloop9']


def test_write_partition_info_returns_list_when_partition_missing(monkeypatch):
	monkeypatch.setattr(hpcp, 'get_target_partition', lambda image, name: ('', None))
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: [''])

	infos = {'1': {'partition_guid_code': '', 'unique_partition_guid': '', 'partition_name': '',
				   'partition_attrs': '', 'fs_type': 'ext4', 'fs_uuid': '', 'fs_label': '',
				   'size': 0, 'fs_params': {}}}
	result = hpcp.write_partition_info('/dev/fakeimg', infos, '1')

	# Every caller does `delayed_commands.extend(write_partition_info(...))`, so
	# a bare `return` here turned a handled "partition not found" into
	# TypeError: 'NoneType' object is not iterable.
	assert result == []


def _build_single_partition_source(tmp_path):
	"""Build a 700 MiB image whose single partition spans the whole disk.

	This is the layout that used to be impossible to clone: with one partition
	the destination was sized at partition + 1 MiB, which the 1 MiB start
	alignment consumed entirely, leaving nothing for GPT's backup header.
	"""
	src = str(tmp_path / 'src.img')
	_run('truncate', '-s', '700M', src)
	_run('sgdisk', '--clear', '--new=1:0:0', '--typecode=1:8300', '--change-name=1:root', src)

	loop = _run('losetup', '--partscan', '--find', '--show', src).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
		# metadata_csum without metadata_csum_seed is the layout that makes
		# delayed tune2fs -U refuse unless e2fsck -f ran after the copy.
		_run('mkfs.ext4', '-q', '-F', '-b', '1024', '-I', '128',
			 *_ext4_without('metadata_csum_seed'), '-L', 'ROOTFS', f'{loop}p1')
		mount_point = str(tmp_path / 'mnt1')
		os.makedirs(mount_point, exist_ok=True)
		_run('mount', f'{loop}p1', mount_point)
		try:
			os.makedirs(os.path.join(mount_point, 'dir'), exist_ok=True)
			with open(os.path.join(mount_point, 'dir', 'file1.txt'), 'w') as f:
				f.write('hello-single\n')
		finally:
			_run('umount', mount_point)
	finally:
		subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)
	return src


@requires_root_and_tools
def test_dd_clones_a_single_partition_spanning_the_whole_disk(tmp_path):
	src = _build_single_partition_source(tmp_path)
	dest = str(tmp_path / 'dest.img')

	try:
		src_ext = _partition_params(src, 1, 'ext4')
		src_uuid = _partition_uuid(src, 1)
		assert src_ext['block_size'] == 1024
		assert src_uuid

		_run_hpcp_dd([], src, dest)

		dest_ext = _partition_params(dest, 1, 'ext4')
		assert dest_ext['block_size'] == src_ext['block_size'] == 1024
		assert dest_ext['inode_size'] == src_ext['inode_size'] == 128
		assert _partition_uuid(dest, 1) == src_uuid
	finally:
		_detach_loops_for_image(src)
		_detach_loops_for_image(dest)


@requires_root_and_tools
def test_dd_honors_dis_as_dest_image_size(tmp_path):
	# -dd used to print "Currently not supporting dest_image_size" and ignore
	# -dis. For an image-file destination, -dis should pad the clone to the
	# requested size so the result can be written onto a larger disk.
	src = _build_single_partition_source(tmp_path)
	dest = str(tmp_path / 'dest.img')
	requested = 900 * 1024 * 1024
	try:
		result = _run_hpcp_dd(['-dis', '900MiB'], src, dest)
		assert os.path.getsize(dest) == requested
		# The clone must still be a usable ext4 volume at the original UUID.
		assert _partition_uuid(dest, 1)
		assert 'dest_image_size in dd mode' not in (result.stderr or '')
	finally:
		_detach_loops_for_image(src)
		_detach_loops_for_image(dest)


@requires_root_and_tools
def test_dd_does_not_leak_the_source_loop_device(tmp_path):
	src = _build_single_partition_source(tmp_path)
	dest = str(tmp_path / 'dest.img')

	try:
		_run_hpcp_dd([], src, dest)
		# hpcp must detach its own read-only source loop before returning.
		assert subprocess.run(['losetup', '-j', src], capture_output=True, text=True).stdout.strip() == ''
		assert subprocess.run(['losetup', '-j', dest], capture_output=True, text=True).stdout.strip() == ''
	finally:
		_detach_loops_for_image(src)
		_detach_loops_for_image(dest)


@requires_root_and_tools
def test_dd_copies_awkward_labels_and_gpt_names_exactly(tmp_path):
	"""Spec Part 1 for -dd: a source whose GPT names hold an apostrophe, double and trailing spaces and non-ASCII
	characters, and whose ext4 label is non-ASCII with a space and '=', is copied with exactly those values."""
	name1, name2, label = "it's a  name ", 'Ünïcode ✓', 'röot =x'
	src = str(tmp_path / 'src.img')
	_run('truncate', '-s', '200M', src)
	_run('sgdisk', '--clear', '--new=1:0:+64M', '--typecode=1:ef00', f'--change-name=1:{name1}',
		'--new=2:0:0', '--typecode=2:8300', f'--change-name=2:{name2}', src)
	loop = _run('losetup', '--partscan', '--find', '--show', src).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
		_run('mkfs.vfat', '-F', '32', '-n', 'ESP', f'{loop}p1')
		_run('mkfs.ext4', '-q', '-F', '-L', label, f'{loop}p2')
	finally:
		subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)
	dest = str(tmp_path / 'dest.img')
	try:
		_run_hpcp_dd([], src, dest)
		# From the image: sgdisk on the loop device makes udev re-read the table, and the partition nodes vanish for a moment.
		assert f"Partition name: '{name1}'" in _run('sgdisk', '-i', '1', dest)
		assert f"Partition name: '{name2}'" in _run('sgdisk', '-i', '2', dest)
		loop = _run('losetup', '--partscan', '--find', '--show', '--read-only', dest).strip()
		try:
			subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
			assert _run('e2label', f'{loop}p2').rstrip('\n') == label
		finally:
			subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)
	finally:
		_detach_loops_for_image(src)
		_detach_loops_for_image(dest)


@requires_root_and_tools
@pytest.mark.skipif(shutil.which('mkfs.btrfs') is None or shutil.which('btrfstune') is None,
	reason='btrfs dd round trip needs mkfs.btrfs and btrfstune')
def test_dd_copies_a_btrfs_partition_with_the_source_uuid_and_label(tmp_path):
	"""A btrfs partition is copied file by file with the source's label. With temp_fsid the copy is made with the
	source's UUID (mkfs.btrfs -U) and still mounts next to the mounted source; without it the copy gets a new UUID and a
	warning (btrfstune -U refuses a UUID the attached source carries)."""
	src = str(tmp_path / 'src.img')
	_run('truncate', '-s', '400M', src)
	_run('sgdisk', '--clear', '--new=1:0:0', '--typecode=1:8300', '--change-name=1:data', src)
	loop = _run('losetup', '--partscan', '--find', '--show', src).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
		_run('mkfs.btrfs', '-q', '-f', '-L', 'BTRLABEL', f'{loop}p1')
		mount_point = str(tmp_path / 'mnt1')
		os.makedirs(mount_point, exist_ok=True)
		_run('mount', f'{loop}p1', mount_point)
		try:
			with open(os.path.join(mount_point, 'file1.txt'), 'w') as f:
				f.write('hello-btrfs\n')
		finally:
			_run('umount', mount_point)
		src_uuid = _run('blkid', '-p', '-s', 'UUID', '-o', 'value', f'{loop}p1').strip()
		src_label = _run('blkid', '-p', '-s', 'LABEL', '-o', 'value', f'{loop}p1').strip()
	finally:
		subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)
	assert src_uuid and src_label == 'BTRLABEL'
	temp_fsid = hpcp._btrfs_temp_fsid_supported()
	dest = str(tmp_path / 'dest.img')
	try:
		result = _run_hpcp_dd([], src, dest)
		assert 'using dd for copying' not in result.stderr + result.stdout
		assert ('no temp_fsid support' in result.stderr) is not temp_fsid
		loop = _run('losetup', '--partscan', '--find', '--show', '--read-only', dest).strip()
		try:
			subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
			dest_uuid = _run('blkid', '-p', '-s', 'UUID', '-o', 'value', f'{loop}p1').strip()
			assert (dest_uuid == src_uuid) is temp_fsid and dest_uuid
			assert _run('blkid', '-p', '-s', 'LABEL', '-o', 'value', f'{loop}p1').strip() == src_label
			mount_point = str(tmp_path / 'dest-mnt')
			os.makedirs(mount_point, exist_ok=True)
			_run('mount', '-o', 'ro', f'{loop}p1', mount_point)
			try:
				with open(os.path.join(mount_point, 'file1.txt')) as f:
					assert f.read() == 'hello-btrfs\n'
			finally:
				_run('umount', mount_point)
		finally:
			subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)
	finally:
		_detach_loops_for_image(src)
		_detach_loops_for_image(dest)


@contextlib.contextmanager
def _first_partition(image, mount_point, *options):
	"""image's first partition mounted at mount_point (mount's options)."""
	loop = _run('losetup', '--partscan', '--find', '--show', image).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
		_run('mount', *options, f'{loop}p1', mount_point)
		try:
			yield
		finally:
			_run('umount', mount_point)
	finally:
		_run('losetup', '-d', loop)


@requires_root_and_tools
@pytest.mark.parametrize('second_mkfs', ['works', 'fails'])
@pytest.mark.parametrize('fs_type', ['ext4', 'xfs', 'btrfs', 'jfs', 'reiserfs'])
def test_a_second_dd_leaves_nothing_of_the_first(tmp_path, fs_type, second_mkfs):
	"""The same image written twice, a file of the source renamed in between. To 10.05 mkfs.xfs and mkfs.btrfs refused the
	partition that held the first copy, the run copied into that and ended 187, and the image held both files; so did an
	ext4 whose mkfs failed. Where no filesystem is made the partition is copied with dd, as on a new disk (and 187 stays).
	mkfs.jfs and mkfs.reiserfs asked whether to go on and got no answer: every -dd of one ended 187."""
	if shutil.which(f'mkfs.{fs_type}') is None or subprocess.run(['modprobe', fs_type], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
		pytest.skip(f'needs mkfs.{fs_type} and a kernel that mounts it')
	src, dest, mounted = str(tmp_path / 'src.img'), str(tmp_path / 'dest.img'), str(tmp_path / 'mounted')
	os.makedirs(mounted)
	_run('truncate', '-s', '400M', src)
	_run('sgdisk', '--clear', '--new=1:0:0', '--typecode=1:8300', src)
	loop = _run('losetup', '--partscan', '--find', '--show', src).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
		_run(f'mkfs.{fs_type}', '-q', *{'ext4': ['-F'], 'xfs': ['-f'], 'btrfs': ['-f']}.get(fs_type, []), f'{loop}p1')
	finally:
		_run('losetup', '-d', loop)
	hpcp_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hpcp.py')
	try:
		for name in ('first', 'second'):
			with _first_partition(src, mounted):
				if name == 'second':
					os.rename(os.path.join(mounted, 'first'), os.path.join(mounted, 'second'))
				with open(os.path.join(mounted, name), 'w') as f:
					f.write(name)
			fails = name == 'second' and second_mkfs == 'fails'
			env = dict(os.environ)
			if fails:
				env['MKFS_PATH' if fs_type == 'ext4' else f'MKFS.{fs_type.upper()}_PATH'] = shutil.which('false')
			done = subprocess.run([sys.executable, hpcp_py, '-dd', src, dest], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
				stderr=subprocess.STDOUT, env=env, timeout=900)
			output = done.stdout.decode('utf-8', 'replace')
			assert ('Create fs error' in output) is fails and (done.returncode == 0) is not fails, output
			with _first_partition(dest, mounted, '-o', 'ro,nouuid' if fs_type == 'xfs' else 'ro'):
				assert sorted(set(os.listdir(mounted)) - {'lost+found'}) == [name], output
				with open(os.path.join(mounted, name)) as f:
					assert f.read() == name
	finally:
		_detach_loops_for_image(src)
		_detach_loops_for_image(dest)


@requires_root_and_tools
def test_dd_of_a_disk_a_legacy_bios_starts(tmp_path):
	"""Boot code in the first 440 bytes, a BIOS-boot partition, an unformatted one, swap and an ext4. To 10.05 the clone ended
	128, had no boot code (so it did not start) and held what lay in the source's swap."""
	src, dest = str(tmp_path / 'src.img'), str(tmp_path / 'dest.img')
	code, second, plain, swapped = os.urandom(440), os.urandom(1 << 20), os.urandom(3 << 20), os.urandom(4096)
	_run('truncate', '-s', '400M', src)
	_run('sgdisk', '--clear', '--new=1:2048:+1M', '--typecode=1:ef02', '--new=2:0:+3M', '--typecode=2:8300', '--new=3:0:+40M', '--typecode=3:8200',
		'--new=4:0:0', '--typecode=4:8300', src)
	def starts(image):
		return {number: int(_run('sgdisk', '--info=%d' % number, image).partition('First sector: ')[2].split()[0]) * 512 for number in (1, 2, 3, 4)}
	at = starts(src)
	loop = _run('losetup', '--partscan', '--find', '--show', src).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
		_run('mkswap', '-L', 'SWAPPED', f'{loop}p3')
		_run('mkfs.ext4', '-q', '-F', f'{loop}p4')
	finally:
		_run('losetup', '-d', loop)
	with open(src, 'r+b') as f:
		for offset, data in ((0, code), (at[1], second), (at[2], plain), (at[3] + (1 << 20), swapped)):
			f.seek(offset)
			f.write(data)
	def identity(image):
		loop = _run('losetup', '--partscan', '--find', '--show', '--read-only', image).strip()
		try:
			subprocess.run(['udevadm', 'settle'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
			return [_run('blkid', '-p', '-s', name, '-o', 'value', f'{loop}p3').strip() for name in ('TYPE', 'UUID', 'LABEL')]
		finally:
			_run('losetup', '-d', loop)
	try:
		output = _run_hpcp_dd([], src, dest)
		assert 'Partition 3 is swap: made new' in output.stdout and 'grub-install' not in output.stderr
		landed = starts(dest)
		assert landed[1] == at[1]
		with open(dest, 'rb') as f:
			assert f.read(440) == code
			for number, data in ((1, second), (2, plain)):
				f.seek(landed[number])
				assert f.read(len(data)) == data
			f.seek(0)
			assert swapped not in f.read()
		assert identity(dest) == identity(src) and identity(dest)[0::2] == ['swap', 'SWAPPED']
	finally:
		_detach_loops_for_image(src)
		_detach_loops_for_image(dest)


@requires_root_and_tools
def test_a_ctrl_c_during_a_mkfs_leaves_nothing_attached(tmp_path, exec_dir):
	src, dest, reached = _build_single_partition_source(tmp_path), str(tmp_path / 'dest.img'), tmp_path / 'reached'
	hpcp_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hpcp.py')
	slow = _fake_tool(exec_dir, 'slow-mkfs', 'case " $* " in *" -n "*) exit 0;; esac\n: > "$HPCP_TEST_REACHED"\nexec sleep 60\n')  # (-n: asked for names)
	try:
		task = subprocess.Popen([sys.executable, hpcp_py, '-dd', src, dest], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
			env=dict(os.environ, MKFS_PATH=slow, HPCP_TEST_REACHED=str(reached)))
		for _ in range(600):
			if reached.exists() or task.poll() is not None:
				break
			time.sleep(0.1)
		task.send_signal(signal.SIGINT)
		output = task.communicate(timeout=60)[0].decode('utf-8', 'replace')
		assert reached.exists() and task.returncode == 130, output
		assert [_run('losetup', '-j', image).strip() for image in (src, dest)] == ['', ''], output
	finally:
		_detach_loops_for_image(src)
		_detach_loops_for_image(dest)


def _losetup_takes_a_sector_size():
	return shutil.which('losetup') is not None and '--sector-size' in subprocess.run(['losetup', '--help'], stdout=subprocess.PIPE).stdout.decode()


@requires_root_and_tools
@pytest.mark.skipif(not _losetup_takes_a_sector_size(), reason='needs losetup --sector-size')
def test_dd_between_disks_of_other_sector_sizes_keeps_the_partitions_sizes(tmp_path):
	"""A disk with 4096-byte sectors to an image, and that image to another such disk: 150 MiB of data in a partition of 300 MiB,
	which an eighth of it does not hold."""
	images = {name: str(tmp_path / (name + '.img')) for name in ('source', 'middle', 'target')}
	mounted = str(tmp_path / 'mounted')
	os.makedirs(mounted)
	loops = []
	def attach(image):
		loops.append(_run('losetup', '--sector-size', '4096', '--partscan', '--find', '--show', image).strip())
		subprocess.run(['udevadm', 'settle'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
		return loops[-1]
	def size(disk):
		return int(_run('sgdisk', '--info=1', disk).partition('Partition size: ')[2].split()[0])
	def check(partition):
		# Behind an `sgdisk --info` (size()) the partition table is read anew, and the kernel takes the partition away for up to 10 ms (6 of 200 tries, without
		# hpcp; `udevadm settle` can return before it starts): a mount that fails is tried again, for 5 s at the most.
		for _ in range(50):
			done = subprocess.run(['mount', '-o', 'ro', partition, mounted], capture_output=True, text=True)
			if done.returncode == 0:
				break
			time.sleep(0.1)
		assert done.returncode == 0, done.stderr
		try:
			assert os.path.getsize(os.path.join(mounted, 'data')) == 150 << 20
		finally:
			_run('umount', mounted)
	try:
		_run('truncate', '-s', '320M', images['source'])
		_run('truncate', '-s', '400M', images['target'])
		disk = attach(images['source'])
		_run('sgdisk', '--clear', '--new=1:0:+300M', '--typecode=1:8300', disk)
		subprocess.run(['udevadm', 'settle'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
		_run('mkfs.ext4', '-q', '-F', disk + 'p1')
		_run('mount', disk + 'p1', mounted)
		try:
			with open(os.path.join(mounted, 'data'), 'wb') as f:
				f.write(os.urandom(1 << 20) * 150)
		finally:
			_run('umount', mounted)
		_run_hpcp_dd([], disk, images['middle'])
		assert size(images['middle']) * 512 == size(disk) * 4096 == 300 << 20
		target = attach(images['target'])
		hpcp_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hpcp.py')
		done = subprocess.run([sys.executable, hpcp_py, '-dd', images['middle'], target], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
		assert done.returncode == 0, done.stdout.decode('utf-8', 'replace')
		assert size(target) * 4096 == 300 << 20
		check(target + 'p1')
		with _first_partition(images['middle'], mounted, '-o', 'ro'):
			assert os.path.getsize(os.path.join(mounted, 'data')) == 150 << 20
	finally:
		for loop in loops:
			subprocess.run(['losetup', '-d', loop], check=False)
		for image in images.values():
			_detach_loops_for_image(image)


@requires_root_and_tools
@pytest.mark.skipif(shutil.which('mkfs.btrfs') is None, reason='needs mkfs.btrfs')
def test_dd_carries_the_subvolumes_of_a_live_btrfs(tmp_path):
	"""openSUSE's layout, its root filesystem mounted: the default subvolume is a snapshot's, with @/home beside it, and one
	snapshot is read-only. To 10.05 the clone held the default one's files alone, as its top, with exit 0. Twice onto one image."""
	src, dest, mounted, live = [str(tmp_path / name) for name in ('src.img', 'dest.img', 'mounted', 'live')]
	os.makedirs(mounted)
	os.makedirs(live)
	paths = ['@', '@/home', '@/.snapshots', '@/.snapshots/1/snapshot', '@/.snapshots/2/snapshot']
	content = {'@/home/h': 'h', '@/.snapshots/1/snapshot/r': 'r', '@/.snapshots/2/snapshot/r': 'r'}
	def subvolumes(*options):
		return [line.partition(' path ')[2] for line in _run('btrfs', 'subvolume', 'list', *options, mounted).splitlines()]
	_run('truncate', '-s', '1G', src)
	_run('sgdisk', '--clear', '--new=1:0:0', '--typecode=1:8300', src)
	loop = _run('losetup', '--partscan', '--find', '--show', src).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
		_run('mkfs.btrfs', '-q', '-f', f'{loop}p1')
		_run('mount', f'{loop}p1', mounted)
		try:
			for path in paths[:4]:
				os.makedirs(os.path.dirname(os.path.join(mounted, path)), exist_ok=True)
				_run('btrfs', 'subvolume', 'create', os.path.join(mounted, path))
			for path in ('@/home/h', '@/.snapshots/1/snapshot/r'):
				with open(os.path.join(mounted, path), 'w') as f:
					f.write(content[path])
			os.chmod(os.path.join(mounted, '@/home'), 0o751)
			os.makedirs(os.path.join(mounted, '@/.snapshots/2'))
			root = os.path.join(mounted, paths[3])
			_run('btrfs', 'subvolume', 'snapshot', '-r', root, os.path.join(mounted, paths[4]))
			_run('btrfs', 'subvolume', 'set-default', _run('btrfs', 'inspect-internal', 'rootid', root).strip(), mounted)
		finally:
			_run('umount', mounted)
		_run('mount', f'{loop}p1', live)
		try:
			hpcp_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hpcp.py')
			for again in (False, True):
				if again:  # (onto the clone as it is, with its subvolumes: _run_hpcp_dd empties the image first)
					done = subprocess.run([sys.executable, hpcp_py, '-dd', loop, dest], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
					assert done.returncode == 0, done.stdout.decode('utf-8', 'replace')
				else:
					_run_hpcp_dd([], loop, dest)
				with _first_partition(dest, mounted, '-o', 'ro,subvolid=5'):
					assert sorted(subvolumes()) == sorted(paths)
					assert paths[4] in subvolumes('-r') and '@/home' not in subvolumes('-r')
					found = [os.path.join(directory, name) for directory, _, names in os.walk(mounted) for name in names]
					assert sorted(os.path.relpath(path, mounted) for path in found) == sorted(content)
					for path in found:
						with open(path) as f:
							assert f.read() == content[os.path.relpath(path, mounted)]
					assert os.stat(os.path.join(mounted, '@/home')).st_mode & 0o7777 == 0o751
				with _first_partition(dest, mounted, '-o', 'ro'):
					assert os.listdir(mounted) == ['r']
				with _first_partition(dest, mounted, '-o', 'ro,subvol=@/home'):
					assert os.listdir(mounted) == ['h']
		finally:
			_run('umount', live)
	finally:
		_run('losetup', '-d', loop)
		_detach_loops_for_image(dest)


@requires_root_and_tools
@pytest.mark.parametrize('fs_type', ['ext4', 'xfs'])
def test_dd_clones_a_disk_whose_partition_is_mounted_read_write(tmp_path, fs_type):
	"""The documented -dd use: cloning a live system disk, its partitions mounted read-write. The kernel refuses a
	read-only mount of such a partition ('would change RO state'), so -dd mounts it as it is live."""
	if shutil.which(f'mkfs.{fs_type}') is None:
		pytest.skip(f'needs mkfs.{fs_type}')
	src = str(tmp_path / 'disk.img')
	dest = str(tmp_path / 'dest.img')
	live = str(tmp_path / 'live')
	os.makedirs(live)
	_run('truncate', '-s', '400M', src)
	_run('sgdisk', '--clear', '--new=1:0:0', '--typecode=1:8300', src)
	loop = _run('losetup', '--partscan', '--find', '--show', src).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
		_run(f'mkfs.{fs_type}', '-q', '-f' if fs_type == 'xfs' else '-F', f'{loop}p1')
		_run('mount', f'{loop}p1', live)
		try:
			with open(os.path.join(live, 'file1.txt'), 'w') as f:
				f.write('live\n')
			_run_hpcp_dd([], loop, dest)
		finally:
			_run('umount', live)
	finally:
		subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)
		_detach_loops_for_image(dest)
	check = str(tmp_path / 'check')
	os.makedirs(check)
	loop = _run('losetup', '--partscan', '--find', '--show', '--read-only', dest).strip()
	try:
		subprocess.run(['udevadm', 'settle'], check=False, capture_output=True)
		_run('mount', '-o', 'ro,nouuid' if fs_type == 'xfs' else 'ro', f'{loop}p1', check)
		try:
			with open(os.path.join(check, 'file1.txt')) as f:
				assert f.read() == 'live\n'
		finally:
			_run('umount', check)
	finally:
		subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)
		_detach_loops_for_image(dest)


@requires_root_and_tools
@pytest.mark.skipif(shutil.which('unshare') is None or shutil.which('xfs_io') is None, reason='needs unshare and xfs_io')
def test_probe_xfs_in_a_mount_namespace_leaves_a_dirty_log_to_the_next_mount(tmp_path, monkeypatch):
	"""The probe mounts norecovery. Nothing may keep its superblock after it: the next mount shares a live one, and then
	no log recovery runs and what only the log holds is missing (xfsprogs 4.5 on EL7 takes this route for every xfs)."""
	image = tmp_path / 'xfs.img'
	with open(str(image), 'wb') as f:
		f.truncate(300 << 20)
	loop = _run('losetup', '--find', '--show', str(image)).strip()
	live, after = str(tmp_path / 'live'), str(tmp_path / 'after')
	os.makedirs(live)
	os.makedirs(after)
	try:
		_run('mkfs.xfs', '-q', '-f', loop)
		_run('mount', loop, live)
		for number in range(8):
			os.makedirs(os.path.join(live, f'd{number}'))
		_run('sync')
		open(os.path.join(live, 'after-sync'), 'w').close()
		_run('xfs_io', '-x', '-c', 'shutdown', live)
		_run('umount', live)
		real = hpcp.run_command_in_multicmd_with_path_check
		monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check',
			lambda argv, **kwargs: [] if argv[0] == 'xfs_info' else real(argv, **kwargs))
		scratch = tmp_path / 'scratch'
		scratch.mkdir()
		monkeypatch.setattr(tempfile, 'tempdir', str(scratch))
		params = hpcp._probe_xfs(loop)
		monkeypatch.setattr(tempfile, 'tempdir', None)
		assert params['data']['bsize'] and params['meta-data']['isize']
		assert os.listdir(str(scratch)) == []
		with open('/proc/self/mounts') as mounts:
			assert loop not in mounts.read()
		_run('mount', '-o', 'ro,nouuid', loop, after)
		try:
			assert {f'd{number}' for number in range(8)} <= set(os.listdir(after))
		finally:
			_run('umount', after)
	finally:
		subprocess.run(['umount', live], capture_output=True)
		subprocess.run(['losetup', '-d', loop], capture_output=True)
