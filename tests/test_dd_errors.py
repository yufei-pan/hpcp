"""Exercise recursive DD error handling without attaching real block devices."""
import os

import pytest


@pytest.mark.parametrize('max_workers', [1, 2])
@pytest.mark.parametrize('fail_copy', [True, False])
def test_dd_propagates_partition_copy_status(
	tmp_path, hpcp_mod, reset_hpcp_globals, require_linux, monkeypatch,
	max_workers, fail_copy,
):
	# The copy itself and cp failures are real. Only disk setup/mounting is simulated.
	roots = []
	cleaned = []
	real_run = hpcp_mod.run_command_in_multicmd_with_path_check

	def mount_dir():
		path = tmp_path / ('mount' + str(len(roots)))
		path.mkdir()
		roots.append(path)
		if len(roots) % 2 == 1:
			(path / 'sub').mkdir()
			(path / 'sub' / 'data.txt').write_text('partition data')
		return str(path)

	def run(command, **kwargs):
		if command[0] == 'mount':
			return []
		return real_run(command, **kwargs)

	monkeypatch.setattr(hpcp_mod, 'validate_dd_source_path', lambda *a, **k: '/dev/fake-source')
	monkeypatch.setattr(hpcp_mod, 'create_dd_dest_part_table', lambda *a, **k: (
		{'/dev/fake-source': {}, '1': {'size': 4096}, '2': {'size': 4096}}, [], None,
	))
	monkeypatch.setattr(hpcp_mod, 'get_partitions', lambda device: [device + '1', device + '2'])
	monkeypatch.setattr(hpcp_mod.os, 'geteuid', lambda: 0)
	monkeypatch.setattr(hpcp_mod, '_mount_directory', lambda mounts: mounts.append(mount_dir()) or mounts[-1])
	monkeypatch.setattr(hpcp_mod.os.path, 'ismount', lambda path: any(str(p) == str(path).rstrip(os.sep) for p in roots))
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', run)
	monkeypatch.setattr(hpcp_mod, 'clean_up', lambda mounts, *a: cleaned.append(list(mounts)))
	rc = hpcp_mod.hpcp(
		['/dev/fake-source'], dest_image=str(tmp_path / 'dest.img'), dd=True,
		single_thread=max_workers == 1, max_workers=max_workers,
		no_directory_sync=True, no_create_dir=fail_copy,
	)
	assert cleaned[-1] == [str(p) for p in roots]
	if fail_copy:
		assert rc != 0
		assert len(roots) == 2  # Stop before copying the second partition.
		assert not (roots[1] / 'sub' / 'data.txt').exists()
	else:
		assert rc == 0
		assert len(roots) == 4
		assert (roots[1] / 'sub' / 'data.txt').read_text() == 'partition data'
		assert (roots[3] / 'sub' / 'data.txt').read_text() == 'partition data'


def test_dd_partition_copy_status_ignores_errors_recorded_before_it(
	tmp_path, hpcp_mod, reset_hpcp_globals, require_linux, monkeypatch,
):
	"""Review C6: an error the outer -dd setup recorded (an NTFS UUID that cannot be set) must not make the first
	partition's copy look failed; it stays in the run's result."""
	roots = []
	real_run = hpcp_mod.run_command_in_multicmd_with_path_check

	def mount_dir():
		path = tmp_path / ('mount' + str(len(roots)))
		path.mkdir()
		roots.append(path)
		if len(roots) % 2 == 1:
			(path / 'data.txt').write_text('partition data')
		return str(path)

	def run(command, **kwargs):
		if command[0] == 'mount':
			return []
		return real_run(command, **kwargs)

	def part_table(*args, **kwargs):
		hpcp_mod.eprint('Cannot set fs uuid for ntfs: Skipping.')
		return {'/dev/fake-source': {}, '1': {'size': 4096}, '2': {'size': 4096}}, [], None

	monkeypatch.setattr(hpcp_mod, 'validate_dd_source_path', lambda *a, **k: '/dev/fake-source')
	monkeypatch.setattr(hpcp_mod, 'create_dd_dest_part_table', part_table)
	monkeypatch.setattr(hpcp_mod, 'get_partitions', lambda device: [device + '1', device + '2'])
	monkeypatch.setattr(hpcp_mod.os, 'geteuid', lambda: 0)
	monkeypatch.setattr(hpcp_mod, '_mount_directory', lambda mounts: mounts.append(mount_dir()) or mounts[-1])
	monkeypatch.setattr(hpcp_mod.os.path, 'ismount', lambda path: any(str(p) == str(path).rstrip(os.sep) for p in roots))
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', run)
	monkeypatch.setattr(hpcp_mod, 'clean_up', lambda *a: None)
	rc = hpcp_mod.hpcp(['/dev/fake-source'], dest_image=str(tmp_path / 'dest.img'), dd=True,
		single_thread=True, max_workers=1, no_directory_sync=True)
	assert len(roots) == 4
	assert (roots[3] / 'data.txt').read_text() == 'partition data'
	assert rc == 152


@pytest.mark.parametrize('link_tracking', [False, True])
def test_dd_mounts_xfs_partitions_with_nouuid(tmp_path, hpcp_mod, reset_hpcp_globals, require_linux, monkeypatch, capsys, link_tracking):
	"""A -dd source that is an image of a disk whose xfs is mounted (the live node it was taken from) has that UUID.
	The source is only read, so it is mounted read-only (ultrareview: a read-write nouuid mount wrote to a clone)."""
	roots = []
	mounts = []
	real_run = hpcp_mod.run_command_in_multicmd_with_path_check

	def mount_dir():
		path = tmp_path / ('mount' + str(len(roots)))
		path.mkdir()
		roots.append(path)
		if len(roots) % 2 == 1:
			(path / 'data.txt').write_text('partition data')
		return str(path)

	def run(command, **kwargs):
		if command[0] == 'mount':
			mounts.append(list(command))
			return []
		return real_run(command, **kwargs)

	monkeypatch.setattr(hpcp_mod, 'validate_dd_source_path', lambda *a, **k: '/dev/fake-source')
	monkeypatch.setattr(hpcp_mod, 'create_dd_dest_part_table', lambda *a, **k: ({'/dev/fake-source': {}, '1': {'size': 4096}}, [], None))
	monkeypatch.setattr(hpcp_mod, 'get_partitions', lambda device: [device + '1'])
	monkeypatch.setattr(hpcp_mod, '_probe_fs_type', lambda device: 'xfs')
	monkeypatch.setattr(hpcp_mod.os, 'geteuid', lambda: 0)
	monkeypatch.setattr(hpcp_mod, '_mount_directory', lambda mounts: mounts.append(mount_dir()) or mounts[-1])
	monkeypatch.setattr(hpcp_mod.os.path, 'ismount', lambda path: any(str(p) == str(path).rstrip(os.sep) for p in roots))
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', run)
	monkeypatch.setattr(hpcp_mod, 'clean_up', lambda *a: None)
	assert hpcp_mod.hpcp(['/dev/fake-source'], dest_image=str(tmp_path / 'dest.img'), dd=True,
		single_thread=True, max_workers=1, no_directory_sync=True, link_tracking=link_tracking) == 0
	assert [command[:3] for command in mounts] == [['mount', '-o', 'ro,nouuid'], ['mount', '-o', 'nouuid']]
	# Review of eaee294: -lt does not apply to a partition's copy (a tracked target could lie outside it); say so.
	assert ('-lt is ignored with -dd' in capsys.readouterr().err) is link_tracking


@pytest.mark.parametrize('fs_type, options', [('ext4', 'ro'), ('btrfs', 'ro,subvolid=5'), ('xfs', 'ro,nouuid')])
def test_dd_source_mount_command_is_read_only(hpcp_mod, monkeypatch, fs_type, options):
	monkeypatch.setattr(hpcp_mod, '_probe_fs_type', lambda device: fs_type)
	assert hpcp_mod._dd_source_mount_command('/dev/sdb1', '/mnt/x', entries=[]) == ['mount', '-o', options, '/dev/sdb1', '/mnt/x']


@pytest.mark.parametrize('super_options, expected', [(['rw'], ['mount', '/dev/sdb1', '/mnt/x']), (['ro'], ['mount', '-o', 'ro,nouuid', '/dev/sdb1', '/mnt/x'])])
def test_dd_source_mount_of_a_live_partition_keeps_its_read_only_state(hpcp_mod, monkeypatch, super_options, expected):
	"""A mounted source (a live system disk) shares its filesystem: a mount that would change its ro state fails."""
	monkeypatch.setattr(hpcp_mod, '_probe_fs_type', lambda device: 'xfs')
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (8, 17))
	entries = [{'devnum': (8, 17), 'source': '/dev/sdb1', 'root': '/', 'mount_point': '/', 'options': ['rw'], 'super_options': super_options}]
	assert hpcp_mod._dd_source_mount_command('/dev/sdb1', '/mnt/x', entries=entries) == expected
	# A btrfs also from its top, whichever subvolume is mounted.
	monkeypatch.setattr(hpcp_mod, '_probe_fs_type', lambda device: 'btrfs')
	options = 'subvolid=5' if super_options == ['rw'] else 'ro,subvolid=5'
	assert hpcp_mod._dd_source_mount_command('/dev/sdb1', '/mnt/x', entries=entries) == ['mount', '-o', options, '/dev/sdb1', '/mnt/x']


@pytest.mark.parametrize('fs_type, code, copied', [('swap', 0, []), ('', 0, ['1']), ('ext4', 128, ['1'])], ids=['swap', 'no-filesystem', 'ext4'])
def test_dd_ends_0_where_a_partition_has_nothing_to_mount(tmp_path, hpcp_mod, reset_hpcp_globals, require_linux, monkeypatch, capsys, fs_type, code, copied):
	"""A clone of any disk with a swap, a BIOS-boot or an unformatted partition ended 128, for the mount that cannot work there,
	and the source's swap was copied over the new one. A filesystem that does not mount is still an error."""
	real_run = hpcp_mod.run_command_in_multicmd_with_path_check
	def run(command, **kwargs):
		assert fs_type != 'swap'
		return real_run(['false'] if command[0] == 'mount' else command, **kwargs)
	dd = []
	monkeypatch.setattr(hpcp_mod, 'validate_dd_source_path', lambda *a, **k: '/dev/fake-source')
	monkeypatch.setattr(hpcp_mod, 'create_dd_dest_part_table', lambda *a, **k: ({'/dev/fake-source': {}, '1': {'size': 4096, 'fs_type': fs_type}}, [], None))
	monkeypatch.setattr(hpcp_mod, 'get_partitions', lambda device: [device + '1'])
	monkeypatch.setattr(hpcp_mod, '_probe_fs_type', lambda device: fs_type)
	monkeypatch.setattr(hpcp_mod, 'dd_partition', lambda src, dest, partition, *a: dd.append(partition))
	monkeypatch.setattr(hpcp_mod, 'is_device', lambda path: False)
	monkeypatch.setattr(hpcp_mod.os, 'geteuid', lambda: 0)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', run)
	left = []
	monkeypatch.setattr(hpcp_mod, 'clean_up', lambda mount_points, *a: left.extend(mount_points))
	assert hpcp_mod.hpcp(['/dev/fake-source'], dest_image=str(tmp_path / 'dest.img'), dd=True, single_thread=True, max_workers=1) == code
	assert dd == copied and left == []  # (the cleanup's umount of a directory that was never mounted ends 32)
	assert ('Partition 1 is swap: made new' in capsys.readouterr().out) is (fs_type == 'swap')


def _table(hpcp_mod, monkeypatch, partitions, source_sectors=512, dest_sectors=512, starts=(2048,), made=None):
	"""create_partition_table onto an image that a stand-in attaches: the sgdisk commands it runs."""
	commands, starts = [], iter(starts)
	def run(command, **kwargs):
		commands.append(command[1:-1])
		return [str(next(starts))] if command[1] == '--first-aligned-in-largest' else []
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', run)
	monkeypatch.setattr(hpcp_mod, 'create_loop_device', lambda image, held: os.devnull)
	monkeypatch.setattr(hpcp_mod, '_logical_block_size', lambda fd, unknown=4096: dest_sectors)
	monkeypatch.setattr(hpcp_mod, 'write_partition_info', made or (lambda *args: []))
	monkeypatch.setattr(hpcp_mod, '_write_area', lambda target, payload, offset, length: commands.append(['boot code', target, payload, offset, length]))
	infos = dict(partitions, **{'/dev/source': {'disk_identifier': 'x', 'sector_size': source_sectors}})
	hpcp_mod.create_partition_table('/nowhere/hpcp-test.img', infos, list(partitions) + ['/dev/source'])
	return commands


@pytest.mark.parametrize('source_sectors, dest_sectors, size, start, end', [(4096, 512, 8 << 20, 2048, 2048 + 16384 - 1), (512, 4096, 8 << 20, 256, 256 + 2048 - 1),
	(512, 512, 8 << 20, 2048, 2048 + 16384 - 1), (512, 4096, (8 << 20) + 512, 256, 256 + 2048)])
def test_a_clone_s_partitions_are_counted_in_its_own_sectors(hpcp_mod, reset_hpcp_globals, monkeypatch, source_sectors, dest_sectors, size, start, end):
	"""The size in bytes was divided by the source's sector size: an image of a disk with 4096-byte sectors got partitions an
	eighth the size, and such a disk as the destination ones of eight times it. A size that ends inside a sector takes all of it."""
	commands = _table(hpcp_mod, monkeypatch, {'1': {'size': size}}, source_sectors, dest_sectors, [start])
	assert ['--new=1:%d:%d' % (start, end)] in commands


@pytest.mark.parametrize('start, type_guid, warned', [(2048, '21686148-6449-6E6F-744E-656564454649', False), (4096, '21686148-6449-6E6F-744E-656564454649', True),
	(4096, '0FC63DAF-8483-4772-8E79-3D69D8477DE4', False)], ids=['in-place', 'moved', 'other-type'])
def test_a_clone_gets_the_boot_code_and_a_word_where_it_cannot_work(hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, start, type_guid, warned):
	"""The first 440 bytes were never copied, so a clone of a disk that a legacy BIOS starts did not start. GRUB's hold the sector
	of its second part, which lies in the BIOS-boot partition."""
	commands = _table(hpcp_mod, monkeypatch, {'1': {'size': 1 << 20, 'partition_guid_code': type_guid, 'first_sector': 2048}}, starts=[start])
	table = [command[0] for command in commands]
	assert ['boot code', '/nowhere/hpcp-test.img', '/dev/source', 0, 440] in commands and table.index('--clear') < table.index('boot code')
	assert ('Warning: the BIOS-boot partition 1 starts at sector 4096 on the copy, not 2048' in capsys.readouterr().err) is warned


@pytest.mark.parametrize('ended', [KeyboardInterrupt, OSError])
def test_a_table_that_is_not_finished_leaves_no_loop_device(hpcp_mod, reset_hpcp_globals, monkeypatch, ended):
	"""A Ctrl-C during a mkfs left the image attached: 'Disk in use' for the next run, and its space kept when it was removed."""
	detached = []
	def made(*args):
		raise ended()
	monkeypatch.setattr(hpcp_mod, 'detach_loop_device', detached.append)
	with pytest.raises(ended):
		_table(hpcp_mod, monkeypatch, {'1': {'size': 1 << 20}}, made=made)
	assert detached == [os.devnull]


@pytest.fixture(autouse=True)
def _a_plain_directory_stands_for_a_subvolume(hpcp_mod, monkeypatch):
	monkeypatch.setattr(hpcp_mod, '_is_btrfs_subvolume', lambda path: os.path.isdir(path) and os.path.basename(path) != 'plain')


class _Btrfs:
	"""A stand-in for the btrfs program on two plain directories: the source's subvolumes ({path: read-only}) in ID order from 256
	on, its default one, and the ones that are made (create is a mkdir, whose parent must be there)."""
	def __init__(self, source, subvolumes, default=''):
		self.source, self.subvolumes, self.default, self.made, self.commands = str(source), subvolumes, default, [], []
		for path in sorted(subvolumes, key=len):
			os.makedirs(os.path.join(self.source, path))

	def __call__(self, command, **kwargs):
		command = list(command)
		if command[0] != 'btrfs':
			return []
		self.commands.append(command[1:])
		listed = ['ID %d gen 9 top level 5 path %s' % (256 + index, path) for index, path in enumerate(self.subvolumes)]
		if command[1:3] == ['subvolume', 'list']:
			assert command[-1] == self.source
			return [line for line, read_only in zip(listed, self.subvolumes.values()) if read_only or '-r' not in command]
		if command[1:3] == ['subvolume', 'create']:
			os.mkdir(command[3])
			self.made.append(command[3])
			return []
		if command[1:3] == ['subvolume', 'get-default']:
			return [listed[list(self.subvolumes).index(self.default)] if self.default else 'ID 5 (FS_TREE)']
		if command[1:3] == ['inspect-internal', 'rootid']:
			return [str(300 + self.made.index(command[3]))]
		if command[1:3] == ['property', 'get']:
			return ['ro=true' if self.subvolumes[os.path.relpath(command[3], self.source)] else 'ro=false']
		return []


@pytest.mark.parametrize('default', ['', '@/.snapshots/1/snapshot'], ids=['top', 'snapshot'])
def test_the_subvolumes_of_a_btrfs_are_made_before_its_copy(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, default):
	"""To 10.05 -dd made plain directories of them, which no subvol= mounts, and copied only what the default one showed."""
	source, dest = tmp_path / 'source', tmp_path / 'dest'
	source.mkdir()
	dest.mkdir()
	# (listed by ID: a parent can be younger than what lies in it)
	btrfs = _Btrfs(source, {'@/home': False, '@/.snapshots/1/snapshot': False, '@/.snapshots': False, '@/.snapshots/2/snapshot': True, '@': False,
		'two  words': True}, default)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', btrfs)
	assert hpcp_mod._make_btrfs_subvolumes(str(source), str(dest)) == [str(dest / '@/.snapshots/2/snapshot'), str(dest / 'two  words')]
	assert btrfs.made == [str(dest / path) for path in ('@', 'two  words', '@/home', '@/.snapshots', '@/.snapshots/1/snapshot', '@/.snapshots/2/snapshot')]
	assert [command for command in btrfs.commands if command[1] == 'set-default'] == ([['subvolume', 'set-default', '304', str(dest)]] if default else [])
	assert hpcp_mod.ERRORS == []


@pytest.mark.parametrize('left_out', ['.snapshots', '.snapshots/'])
def test_a_subvolume_left_out_or_not_found_is_not_made(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, left_out):
	source, dest = tmp_path / 'source', tmp_path / 'dest'
	source.mkdir()
	dest.mkdir()
	btrfs = _Btrfs(source, {'@': False, '@/.snapshots': False, '@/.snapshots/1/snapshot': True, 'gone': False}, '@/.snapshots/1/snapshot')
	os.rmdir(str(source / 'gone'))
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', btrfs)
	assert hpcp_mod._make_btrfs_subvolumes(str(source), str(dest), hpcp_mod.format_exclude([left_out])) == []
	assert btrfs.made == [str(dest / '@')]
	err = capsys.readouterr().err
	assert "that btrfs lists as 'gone' is not there" in err and 'the default subvolume @/.snapshots/1/snapshot is not made on the copy' in err
	assert hpcp_mod.get_rc_from_error() == 181


def test_a_subvolume_s_line_names_only_a_subvolume_of_the_source(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	'''What the list names is taken only where it is a subvolume and lies in the source: a line break in a name splits its line.'''
	source, dest, here = tmp_path / 'source', tmp_path / 'dest', tmp_path / 'here'
	for directory in (source, dest, here):
		directory.mkdir()
	btrfs = _Btrfs(source, {'@': True, 'home': False})
	os.symlink(str(here), str(source / 'link'))
	(source / 'plain').mkdir()
	def run(command, **kwargs):
		more = ['Q path %s' % path for path in (here, '../here', 'link', '@/../../here', 'plain', 'home')] if list(command)[1:3] == ['subvolume', 'list'] else []
		return btrfs(command, **kwargs) + more
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', run)
	assert hpcp_mod._make_btrfs_subvolumes(str(source), str(dest)) == [str(dest / '@')]
	assert btrfs.made == [str(dest / '@'), str(dest / 'home')] and capsys.readouterr().err.count('is not there by that name') == 5


@pytest.mark.parametrize('fs_type, mounts, fails, made, set_read_only, exclude', [('btrfs', True, False, 2, 1, None), ('btrfs', True, True, 2, 0, None), ('btrfs', False, False, 0, 0, None),
	('ext4', True, False, 0, 0, None), ('btrfs', True, False, 1, 0, ['/snapshot'])], ids=['btrfs', 'failed-copy', 'bind-mount', 'ext4', 'left-out'])
def test_dd_makes_subvolumes_of_a_btrfs_alone(tmp_path, hpcp_mod, reset_hpcp_globals, require_linux, monkeypatch, fs_type, mounts, fails, made, set_read_only, exclude):
	"""Before the copy, and the read-only ones read-only after one that worked. A source that only a bind mount of its live mount
	shows is not seen from its top: nothing is made there, and the run says so (181). No other filesystem runs a btrfs command."""
	roots, mounted = [], set()
	def mount_dir():
		roots.append(tmp_path / ('mount%d' % len(roots)))
		roots[-1].mkdir()
		return str(roots[-1])
	btrfs = _Btrfs(tmp_path / 'mount0', {'home': False, 'snapshot': True})
	os.rename(str(tmp_path / 'mount0'), str(tmp_path / 'held'))
	def run(command, **kwargs):
		if command[0] == 'mount' and (mounts or '--bind' in command or len(roots) > 1 and command[-1] == str(roots[1])):
			mounted.add(command[-1])
			if command[-1] == str(roots[0]):
				for name in ('home', 'snapshot'):
					os.mkdir(str(roots[0] / name))
		return btrfs(command, **kwargs)
	monkeypatch.setattr(hpcp_mod, 'validate_dd_source_path', lambda *a, **k: '/dev/fake-source')
	monkeypatch.setattr(hpcp_mod, 'create_dd_dest_part_table', lambda *a, **k: ({'/dev/fake-source': {}, '1': {'size': 4096, 'fs_type': fs_type}}, [], None))
	monkeypatch.setattr(hpcp_mod, 'get_partitions', lambda device: [device + '1'])
	monkeypatch.setattr(hpcp_mod, '_probe_fs_type', lambda device: fs_type)
	monkeypatch.setattr(hpcp_mod, 'is_device', lambda path: True)
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (0, 0))
	monkeypatch.setattr(hpcp_mod, '_live_mount', lambda devnum, entries, device: ('/live', False))
	monkeypatch.setattr(hpcp_mod.os, 'geteuid', lambda: 0)
	monkeypatch.setattr(hpcp_mod, '_mount_directory', lambda mounts: mount_dir())
	monkeypatch.setattr(hpcp_mod.os.path, 'ismount', lambda path: str(path).rstrip(os.sep) in mounted)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', run)
	monkeypatch.setattr(hpcp_mod, 'clean_up', lambda *a: None)
	real = hpcp_mod.hpcp
	seen = []
	def nested(src, *args, **kwargs):
		if src == ['/dev/fake-source']:
			return real(src, *args, **kwargs)
		assert kwargs['sparse'] is True  # (-S is the partition's copy's too)
		seen.append((len(btrfs.made), [command for command in btrfs.commands if command[:2] == ['property', 'set']]))
		return 190 if fails else 0
	monkeypatch.setattr(hpcp_mod, 'hpcp', nested)
	rc = hpcp_mod.hpcp(['/dev/fake-source'], dest_image=str(tmp_path / 'dest.img'), dd=True, single_thread=True, max_workers=1, sparse=True, exclude=exclude)
	assert seen == [(made, [])] and rc == (181 if fails or not mounts else 0)
	assert [command for command in btrfs.commands if command[:2] == ['property', 'set']] == [['property', 'set', str(roots[1] / 'snapshot'), 'ro', 'true']] * set_read_only
	assert fs_type == 'btrfs' and mounts or not btrfs.commands
