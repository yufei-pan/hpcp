import contextlib
import errno
import multiprocessing.util
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import pytest

from conftest import folds_case, skip_unless_apart


T0 = 1700000000  # whole even second (FAT keeps 2 s mtimes)


def _write(path, data=b'x', mtime=T0):
	path = str(path)
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, 'wb') as f:
		f.write(data if isinstance(data, bytes) else data.encode('utf-8', 'surrogateescape'))
	os.utime(path, (mtime, mtime))
	return path


_A, _B, _C, _D = 'a' * 64, 'b' * 64, 'c' * 64, 'd' * 64


def _disk_meta():
	return {'format': 'hpcp-diff', 'format_version': 2, 'layout': 'disk', 'patch_id': 'abc', 'volume': '1/1',
		'sections': [('part1', 'part1', 'part1.changes.tsv'), ('part3', 'part3', 'part3.changes.tsv')],
		'raws': [('part2', 'raw/part2.img', _A, _B, 1048576), ('mbr', 'raw/mbr-bootcode.bin', _C, _D, 440)],
		'disk': 'disk.tsv'}


def test_manifest_v2_round_trips_raw_and_disk_entries(tmp_path, hpcp_mod):
	meta = _disk_meta()
	path = tmp_path / 'manifest'
	hpcp_mod.write_manifest(str(path), meta)
	got = hpcp_mod.read_manifest(str(path))
	assert got['layout'] == 'disk' and got['format_version'] == '2' and got['disk'] == 'disk.tsv'
	assert got['sections'] == meta['sections']
	assert got['raws'] == meta['raws']


_DISK_HEAD = 'format\thpcp-diff\nformat_version\t2\nlayout\tdisk\ndisk\tdisk.tsv\n'


@pytest.mark.parametrize('line', [
	f'raw\tpart2\traw/../x\t{_A}\t{_B}\t1',
	f'raw\tpart2\tpart2.img\t{_A}\t{_B}\t1',
	f'raw\tswap\traw/x.img\t{_A}\t{_B}\t1',
	f'raw\tpart0\traw/x.img\t{_A}\t{_B}\t1',
	f'raw\tpart2\traw/x.img\tzz\t{_B}\t1',
	f'raw\tpart2\traw/x.img\t{_A}\t{_B}\t-1',
	f'raw\tpart2\traw/x.img\t{_A}\t{_B}\t\u00b2',
	'section\tpart1\tother\tpart1.changes.tsv',
	'section\tpart1\tpart1\tchanges.tsv',
	'section\troot\t.\tchanges.tsv',
	'raws\tx',
	f'raw\tpart2\traw/a.img\t{_A}\t{_B}\t1\nraw\tpart2\traw/b.img\t{_A}\t{_B}\t1',
	'section\tpart1\tpart1\tpart1.changes.tsv\nsection\tpart1\tpart1\tpart1.changes.tsv',
])
def test_disk_manifest_rejects_bad_entries(tmp_path, hpcp_mod, line):
	path = tmp_path / 'manifest'
	path.write_text(_DISK_HEAD + line + '\n', encoding='utf-8')
	with pytest.raises(RuntimeError, match='Patch format error'):
		hpcp_mod.read_manifest(str(path))


def test_raw_and_disk_entries_need_layout_disk(tmp_path, hpcp_mod):
	path = tmp_path / 'manifest'
	path.write_text(f'format\thpcp-diff\nformat_version\t2\nraw\tpart2\traw/p.img\t{_A}\t{_B}\t1\n')
	with pytest.raises(RuntimeError, match='layout disk'):
		hpcp_mod.read_manifest(str(path))
	path.write_text('format\thpcp-diff\nformat_version\t1\nlayout\tdisk\ndisk\tdisk.tsv\n')
	with pytest.raises(RuntimeError, match='format version 1'):
		hpcp_mod.read_manifest(str(path))
	path.write_text('format\thpcp-diff\nformat_version\t2\nlayout\tdisk\n')
	with pytest.raises(RuntimeError, match='disk table'):
		hpcp_mod.read_manifest(str(path))


def test_single_filesystem_patches_still_write_format_version_1(hpcp_mod):
	assert hpcp_mod.make_patch_meta([], 'n', 'b', 'root')['format_version'] == 1


def test_disk_tsv_round_trip(tmp_path, hpcp_mod):
	R = hpcp_mod.DiskRow
	rows = [
		R('disk', '-', 'guid', 'G-OLD', 'G-NEW'),
		R('disk', '-', 'sector_size', '512', '512'),
		R('part', '1', 'name', 'EFI\tSystem', 'EFI System 2'),
		R('part', '3', 'fs_label', 'root', 'root2'),
		R('part', '12', 'kind', 'raw', 'raw'),
	]
	path = tmp_path / 'disk.tsv'
	hpcp_mod.write_disk_tsv(str(path), rows)
	assert path.read_text().splitlines()[0] == '#hpcp-disk\t1'
	assert hpcp_mod.read_disk_tsv(str(path)) == rows


@pytest.mark.parametrize('body', [
	'part\t1\tcolour\ta\tb\n',
	'part\t0\tname\ta\tb\n',
	'disk\t1\tguid\ta\tb\n',
	'disk\t-\tname\ta\tb\n',
	'part\t1\tname\ta\n',
	'part\t1\tname\ta\\q\tb\n',
	'part\t\u00b2\tname\ta\tb\n',
	'part\t\u0663\tname\ta\tb\n',
])
def test_disk_tsv_rejects_bad_rows(tmp_path, hpcp_mod, body):
	path = tmp_path / 'disk.tsv'
	path.write_text('#hpcp-disk\t1\n' + body, encoding='utf-8')
	with pytest.raises(RuntimeError, match='Patch format error'):
		hpcp_mod.read_disk_tsv(str(path))
	path.write_text('#hpcp-disk\t\u00b2\n', encoding='utf-8')
	with pytest.raises(RuntimeError, match='Patch format error'):
		hpcp_mod.read_disk_tsv(str(path))
	path.write_text('#hpcp-disk\t2\n')
	with pytest.raises(RuntimeError, match='newer'):
		hpcp_mod.read_disk_tsv(str(path))


def _part(**overrides):
	part = {'type_guid': '0FC63DAF-8483-4772-8E79-3D69D8477DE4', 'unique_guid': 'U1', 'name': 'root', 'attrs': '0000000000000000',
		'size': 41943040, 'fs_type': 'ext4', 'fs_uuid': 'F1', 'fs_label': 'root', 'fs_params': 'block_size=4096', 'device': '/dev/x3'}
	part.update(overrides)
	return part


def _layout(parts, guid='DISK-GUID', sector_size=512):
	return {'disk': {'guid': guid, 'sector_size': sector_size, 'size': 100 << 20}, 'parts': parts}


def test_partition_devices_use_kernel_numbers(tmp_path, hpcp_mod, monkeypatch):
	"""Review Focus 1: loop0p1 and loop0p11 must not be confused by name suffix.

	Only the disk's own sysfs children count: a partitioned md array built on the disk's
	partitions (md127p1, also partition 1) is a descendant lsblk lists, not a partition of the disk.
	"""
	names = {'loop0p1': '1', 'loop0p11': '11', 'loop0p2': '2'}
	for name, number in names.items():
		(tmp_path / 'loop0' / name).mkdir(parents=True)
		(tmp_path / 'loop0' / name / 'partition').write_text(number + '\n')
	(tmp_path / 'loop0' / 'holders' / 'md127').mkdir(parents=True)
	(tmp_path / 'loop0' / 'queue').mkdir()
	(tmp_path / 'md127' / 'md127p1').mkdir(parents=True)
	(tmp_path / 'md127' / 'md127p1' / 'partition').write_text('1\n')
	(tmp_path / 'md127p1').mkdir()
	(tmp_path / 'md127p1' / 'partition').write_text('1\n')
	# A symlinked child (bdi, subsystem, device) is never a partition of the disk.
	os.symlink(str(tmp_path / 'md127' / 'md127p1'), str(tmp_path / 'loop0' / 'md127p1'))
	monkeypatch.setattr(hpcp_mod, 'get_partitions', lambda disk: ['/dev/loop0p1', '/dev/md127p1', '/dev/loop0p11', '/dev/loop0p2'])
	got = hpcp_mod._partition_devices('/dev/loop0', sys_block_path=str(tmp_path))
	assert got == {1: '/dev/loop0p1', 11: '/dev/loop0p11', 2: '/dev/loop0p2'}


def test_partition_devices_map_kernel_names_with_a_bang_to_dev_subdirectories(tmp_path, hpcp_mod):
	"""sysfs spells the '/' of a kernel name as '!': a cciss disk is cciss!c0d0 there and /dev/cciss/c0d0 in
	/dev, its partitions cciss!c0d0p1 and /dev/cciss/c0d0p1."""
	for name, number in {'cciss!c0d0p1': '1', 'cciss!c0d0p2': '2'}.items():
		(tmp_path / 'cciss!c0d0' / name).mkdir(parents=True)
		(tmp_path / 'cciss!c0d0' / name / 'partition').write_text(number + '\n')
	(tmp_path / 'cciss!c0d0' / 'queue').mkdir()
	got = hpcp_mod._partition_devices('/dev/cciss/c0d0', sys_block_path=str(tmp_path))
	assert got == {1: '/dev/cciss/c0d0p1', 2: '/dev/cciss/c0d0p2'}
	assert hpcp_mod._sysfs_block_name('/dev/cciss/c0d0p1') == 'cciss!c0d0p1'
	assert hpcp_mod._sysfs_block_name('/dev/sda1') == 'sda1'
	# A holder of a cciss partition is found under its sysfs name too (the in-use check must not fail open).
	(tmp_path / 'cciss!c0d0p1' / 'holders' / 'dm-0').mkdir(parents=True)
	(tmp_path / 'cciss!c0d0p2' / 'holders').mkdir(parents=True)
	check = lambda device: hpcp_mod._partition_in_use(device, (104, 1), [], set(), str(tmp_path))
	assert check('/dev/cciss/c0d0p1') == 'held by another device'
	assert check('/dev/cciss/c0d0p2') == ''


def test_compare_disk_layouts_identical(hpcp_mod):
	old = _layout({1: _part(fs_type='vfat', type_guid=hpcp_mod._ESP_TYPE_GUID), 3: _part()})
	problems, rows = hpcp_mod.compare_disk_layouts(old, old)
	assert problems == []
	fields = {(row.kind, row.number, row.field) for row in rows}
	assert ('disk', '-', 'guid') in fields and ('part', '3', 'fs_label') in fields and ('part', '1', 'kind') in fields
	assert all(row.old == row.new for row in rows)


@pytest.mark.parametrize('new_parts, sector_size, expected', [
	({1: _part(), 3: _part()}, 512, 'partition numbers'),
	({1: _part(type_guid='OTHER')}, 512, 'type_guid'),
	({1: _part(fs_type='xfs')}, 512, 'fs_type'),
	({1: _part()}, 4096, 'sector size'),
	({1: _part(fs_type='', size=2048)}, 512, 'raw area'),
])
def test_compare_disk_layouts_refusals(hpcp_mod, new_parts, sector_size, expected):
	old = _layout({1: _part(fs_type='' if expected == 'raw area' else 'ext4', size=1024)}, sector_size=512)
	new = _layout(new_parts, sector_size=sector_size)
	problems, _ = hpcp_mod.compare_disk_layouts(old, new)
	assert any(expected in problem for problem in problems), problems


def test_compare_disk_layouts_allows_filesystem_size_and_identity_changes(hpcp_mod):
	old = _layout({3: _part(size=1 << 30)})
	new = _layout({3: _part(size=2 << 30, fs_label='root2', unique_guid='U2')}, guid='DISK2')
	problems, rows = hpcp_mod.compare_disk_layouts(old, new, kinds={3: 'fs'})
	assert problems == []
	changed = {(row.number, row.field): (row.old, row.new) for row in rows if row.old != row.new}
	assert changed == {('-', 'guid'): ('DISK-GUID', 'DISK2'), ('3', 'size'): (str(1 << 30), str(2 << 30)),
		('3', 'fs_label'): ('root', 'root2'), ('3', 'unique_guid'): ('U1', 'U2')}


def test_match_target_layout(hpcp_mod):
	base = _layout({1: _part(fs_type='', size=1048576), 3: _part()})
	_, rows = hpcp_mod.compare_disk_layouts(base, base, kinds={1: 'raw', 3: 'fs'})
	assert hpcp_mod.match_target_layout(rows, _layout({1: _part(fs_type='', size=1048576), 3: _part(size=8 << 30, fs_uuid='NODE')})) == []
	assert any('size' in p for p in hpcp_mod.match_target_layout(rows, _layout({1: _part(fs_type='', size=2097152), 3: _part()})))
	assert any('fs_type' in p for p in hpcp_mod.match_target_layout(rows, _layout({1: _part(fs_type='', size=1048576), 3: _part(fs_type='xfs')})))
	assert any('partition numbers' in p for p in hpcp_mod.match_target_layout(rows, _layout({3: _part()})))
	assert any('sector size' in p for p in hpcp_mod.match_target_layout(rows, _layout({1: _part(fs_type='', size=1048576), 3: _part()}, sector_size=4096)))


def test_settle_partitions_waits_for_late_nodes(tmp_path, hpcp_mod, monkeypatch):
	nodes = {}
	for number in (1, 2):
		nodes[number] = str(tmp_path / f'p{number}')
		(tmp_path / f'p{number}').write_text('')
	calls = []
	def fake(disk):
		calls.append(disk)
		return dict(nodes) if len(calls) > 3 else {1: nodes[1]}
	monkeypatch.setattr(hpcp_mod, '_partition_devices', fake)
	monkeypatch.setattr(hpcp_mod, 'check_path', lambda name: False)
	assert hpcp_mod._settle_partitions('/dev/x', [1, 2]) == nodes
	assert len(calls) == 4


def test_settle_partitions_gives_up(hpcp_mod, monkeypatch):
	monkeypatch.setattr(hpcp_mod, '_partition_devices', lambda disk: {})
	monkeypatch.setattr(hpcp_mod, 'check_path', lambda name: False)
	with pytest.raises(RuntimeError, match=r'Disk layout mismatch.*\[2\]'):
		hpcp_mod._settle_partitions('/dev/x', [2], timeout=0.3)


def _fake_blkid_pttype(monkeypatch, hpcp_mod, pttype_lines, calls=None):
	"""Answer `blkid -p ... PTTYPE` with pttype_lines (and record a failure like blkid's exit 2 when empty)."""
	def fake(argv, **kwargs):
		if calls is not None:
			calls.append(list(argv))
		assert argv[:2] == ['blkid', '-p'] and 'PTTYPE' in argv, argv
		if not pttype_lines:
			hpcp_mod.ERRORS.append('Task return code error: blkid exited 2')
		return list(pttype_lines)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', fake)


_NO_TABLE = ('blkid found no partition table on {0} (if it is a GPT disk, stale whole-disk signatures may hide it: '
	'check `wipefs -n {0}`)')


@pytest.mark.parametrize('lines, found', [(['dos'], 'dos'), ([], None), (['PMBR'], 'PMBR')])
def test_read_disk_layout_refuses_a_disk_without_gpt(hpcp_mod, reset_hpcp_globals, monkeypatch, lines, found):
	"""sgdisk reads an MBR disk as if it were GPT; a GPT identity change would then convert it.

	blkid also finds no partition table when its probe is ambivalent (stale whole-disk RAID or
	filesystem signatures next to a GPT): the message says what was found, not that there is no GPT."""
	_fake_blkid_pttype(monkeypatch, hpcp_mod, lines)
	def must_not_read(device):
		raise AssertionError('the GPT was read before the partition table type was checked')
	must_not_read.cache_clear = lambda: None
	monkeypatch.setattr(hpcp_mod, 'get_partition_infos', must_not_read)
	for kwargs, name in (({}, '/dev/x'), ({'name': '/images/new.img'}, '/images/new.img')):
		reason = _NO_TABLE.format(name) if found is None else f'{name} has no GPT partition table (found {found})'
		with pytest.raises(RuntimeError, match='^' + re.escape(f'Disk layout mismatch: {reason}; disk patches support GPT disks only') + '$'):
			hpcp_mod.read_disk_layout('/dev/x', **kwargs)
	assert hpcp_mod.ERRORS == []


def test_fs_params_text_ignores_device_paths(hpcp_mod):
	"""xfs_info names the device it read ('meta-data=/dev/loop3p3'); old and new always differ there."""
	def xfs(device):
		return {'meta-data': {'meta-data': device, 'isize': '512', 'agcount': '4'}, 'data': {'bsize': '4096', 'blocks': '10240'},
			'naming': {'version': '2', 'bsize': '4096'}}
	text = hpcp_mod._fs_params_text(xfs('/dev/loop3p3'))
	assert text == hpcp_mod._fs_params_text(xfs('/dev/loop9p3'))
	assert '/dev/' not in text and 'isize' in text and 'bsize' in text
	assert hpcp_mod._fs_params_text({'device': '/dev/sda1', 'block_size': 4096}) == 'block_size=4096'


def test_fs_params_text_ignores_ext_runtime_features(hpcp_mod):
	"""A live or dirty ext4 reports needs_recovery / orphan_present; they are state, not mkfs parameters."""
	clean = {'features': ['has_journal', 'ext_attr', 'extent', 'metadata_csum'], 'block_size': 4096, 'inode_size': 256}
	dirty = dict(clean, features=['has_journal', 'ext_attr', 'needs_recovery', 'extent', 'orphan_present', 'metadata_csum'])
	assert hpcp_mod._fs_params_text(dirty) == hpcp_mod._fs_params_text(clean)
	assert 'needs_recovery' not in hpcp_mod._fs_params_text(dirty)
	assert hpcp_mod._fs_params_text(dict(clean, features=['has_journal'])) != hpcp_mod._fs_params_text(clean)
	assert hpcp_mod._fs_params_text({}) == hpcp_mod._fs_params_text(None) == ''


def test_read_disk_layout_settles_once_and_probes_each_partition_once(hpcp_mod, monkeypatch):
	"""A node udev is still re-adding would be probed as empty: settle once, after the GPT read (each sgdisk run makes
	udev re-read the partition table), with the node wait; the GPT read runs no blkid of its own, and each partition
	gets one probe on its settled device."""
	calls = []
	monkeypatch.setattr(hpcp_mod, '_partition_table_type', lambda device: calls.append('pttype') or 'gpt')
	monkeypatch.setattr(hpcp_mod, '_udev_settle', lambda: calls.append('settle'))

	def infos(device, identity=True):
		calls.append(('infos', identity))
		return {'x': {'disk_identifier': 'G', 'sector_size': 512, 'size': 1 << 20},
			'1': {'partition_guid_code': 'T', 'unique_partition_guid': 'U', 'partition_name': 'n', 'partition_attrs': '0', 'size': 1 << 20}}

	infos.cache_clear = lambda: None
	monkeypatch.setattr(hpcp_mod, 'get_partition_infos', infos)
	monkeypatch.setattr(hpcp_mod, '_settle_partitions', lambda disk, numbers, timeout=10: calls.append('nodes') or {1: '/dev/x1'})
	monkeypatch.setattr(hpcp_mod, '_probe_identity', lambda device: calls.append(('probe', device)) or ('ext4', 'u', 'l'))
	monkeypatch.setattr(hpcp_mod, 'probe_fs_params', lambda device, fs_type: calls.append(('params', device)) or {})
	monkeypatch.setattr(hpcp_mod, 'MIRROR_FS_PARAMS', True)
	layout = hpcp_mod.read_disk_layout('/dev/x')
	assert calls == ['pttype', ('infos', False), 'nodes', ('probe', '/dev/x1'), ('params', '/dev/x1')]
	assert layout['parts'][1]['fs_label'] == 'l' and layout['parts'][1]['device'] == '/dev/x1'
	del calls[:]
	hpcp_mod.read_disk_layout('/dev/x', pttype='gpt', fs_params=False)
	assert calls == [('infos', False), 'nodes', ('probe', '/dev/x1')]


def test_get_partition_details_without_identity_runs_only_sgdisk(hpcp_mod, reset_hpcp_globals, monkeypatch):
	commands = []

	def fake(argv, **kwargs):
		commands.append(argv[0])
		return ["Partition name: 'n'"] if argv[0] == 'sgdisk' else []

	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', fake)
	monkeypatch.setattr(hpcp_mod, 'get_target_partition', lambda device, partition: (_ for _ in ()).throw(AssertionError('not called')))
	hpcp_mod.get_partition_details.cache_clear()
	try:
		details = hpcp_mod.get_partition_details('/dev/x', '1', 512, identity=False)
	finally:
		hpcp_mod.get_partition_details.cache_clear()
	assert commands == ['sgdisk'] and details['partition_name'] == 'n' and details['fs_type'] == ''


def test_partition_table_type_is_quiet(hpcp_mod, reset_hpcp_globals, monkeypatch):
	_fake_blkid_pttype(monkeypatch, hpcp_mod, ['gpt\n'])
	assert hpcp_mod._partition_table_type('/dev/x') == 'gpt'
	_fake_blkid_pttype(monkeypatch, hpcp_mod, [])
	assert hpcp_mod._partition_table_type('/dev/x') == ''
	assert hpcp_mod.ERRORS == []


def test_disk_apply_to_a_target_without_a_partition_table(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""No partition table at all is a wrong target (Invalid arguments); an MBR disk is a layout mismatch."""
	meta = {'layout': 'disk', 'disk': 'disk.tsv', 'sections': [], 'raws': []}
	monkeypatch.setattr(hpcp_mod, '_load_patch', lambda roots, names=None: (meta, [], list(roots)))
	monkeypatch.setattr(hpcp_mod, '_patch_file', lambda volume_root, name: name)
	monkeypatch.setattr(hpcp_mod, 'read_disk_tsv', lambda path: [])
	monkeypatch.setattr(hpcp_mod, '_refuse_if_image_in_use', lambda image: None)
	monkeypatch.setattr(hpcp_mod, '_attach_disk', lambda path, ro, loops: '/dev/fake')
	target = tmp_path / 'fs.img'
	target.write_bytes(b'')
	_fake_blkid_pttype(monkeypatch, hpcp_mod, [])
	with pytest.raises(RuntimeError, match='^' + re.escape(f'Invalid arguments: {_NO_TABLE.format(target)}; '
			'a disk patch needs a whole GPT disk (block device or disk image)') + '$'):
		hpcp_mod.apply_disk_patch(['/vol'], str(target), [], [])
	_fake_blkid_pttype(monkeypatch, hpcp_mod, ['dos'])
	with pytest.raises(RuntimeError, match='^' + re.escape(f'Disk layout mismatch: {target} has no GPT partition table (found dos)')):
		hpcp_mod.apply_disk_patch(['/vol'], str(target), [], [])


# number: (kind, fs_type, size) of the golden layout _make_golden builds.
_GOLDEN_KINDS = {1: ('fs', 'vfat', 32 << 20), 2: ('raw', '', 1 << 20), 3: ('fs', 'ext4', 40 << 20), 4: ('swap', 'swap', 8 << 20)}


def _hand_made_disk_patch(hpcp_mod, tmp_path, monkeypatch, sections=(), raws=(), kinds=None, open_target=False):
	"""A disk patch volume written by hand (a directory, no image) and the target layout it matches.

	sections are (name, [ChangeRow]); raws are manifest raw entries. Unless open_target, opening
	the target fails the test: these patches must be refused before the target is touched.
	"""
	kinds = kinds or _GOLDEN_KINDS
	volume = tmp_path / 'vol'
	diff_dir = volume / '.hpcp_diff'
	diff_dir.mkdir(parents=True)
	R = hpcp_mod.DiskRow
	disk_rows = [R('disk', '-', 'guid', 'G', 'G'), R('disk', '-', 'sector_size', '512', '512')]
	parts = {}
	for number, (kind, fs_type, size) in sorted(kinds.items()):
		values = {'kind': kind, 'type_guid': f'T{number}', 'unique_guid': f'U{number}', 'name': f'n{number}', 'attrs': '0',
			'size': str(size), 'fs_type': fs_type, 'fs_uuid': '', 'fs_label': '', 'fs_params': ''}
		disk_rows += [R('part', str(number), field, values[field], values[field]) for field in hpcp_mod._PART_FIELDS]
		parts[number] = dict(values, size=size, device=f'/dev/fake{number}')
	hpcp_mod.write_disk_tsv(str(diff_dir / 'disk.tsv'), disk_rows)
	for name, rows in sections:
		hpcp_mod.write_changes(str(diff_dir / f'{name}.changes.tsv'), rows)
	meta = {'format': 'hpcp-diff', 'format_version': 2, 'layout': 'disk', 'patch_id': 'p', 'volume': '1/1',
		'hash_algo': hpcp_mod._hash_algo_name(), 'hash_size': 65536, 'full_hash': 0, 'disk': 'disk.tsv',
		'sections': [(name, name, f'{name}.changes.tsv') for name, _ in sections], 'raws': list(raws)}
	hpcp_mod.write_manifest(str(diff_dir / 'manifest'), meta)
	if not open_target:
		def must_not_open(*args, **kwargs):
			raise AssertionError('the target was opened before the patch was checked')
		monkeypatch.setattr(hpcp_mod, '_attach_disk', must_not_open)
		monkeypatch.setattr(hpcp_mod, '_refuse_if_image_in_use', must_not_open)
	return str(volume), {'disk': {'guid': 'G', 'sector_size': 512, 'size': 96 << 20}, 'parts': parts}


def _one_row(hpcp_mod):
	return [hpcp_mod.ChangeRow('A', 'a.txt', '-', f'f:1:{T0}000000000:100644:0:0:-:-')]


@pytest.mark.parametrize('section, raw, message', [
	(None, ('mbr', 'raw/mbr-bootcode.bin', _C, _D, 512), 'raw area mbr is 512 bytes; the MBR boot code area is 440 bytes'),
	(None, ('part1', 'raw/part1.img', _A, _B, 32 << 20), 'raw area part1 is for partition 1, which the disk table records as fs, not a raw area'),
	(None, ('part4', 'raw/part4.img', _A, _B, 8 << 20), 'raw area part4 is for partition 4, which the disk table records as swap, not a raw area'),
	(None, ('part2', 'raw/part2.img', _A, _B, 2 << 20), 'raw area part2 is 2097152 bytes; the disk table records 1048576 for partition 2'),
	(None, ('part9', 'raw/part9.img', _A, _B, 1 << 20), 'raw area part9 is for partition 9, which the disk table does not list'),
	('part2', None, 'section part2 is for partition 2, which the disk table records as raw, not a filesystem'),
	('part4', None, 'section part4 is for partition 4, which the disk table records as swap, not a filesystem'),
	('part7', None, 'section part7 is for partition 7, which the disk table does not list'),
])
def test_disk_manifest_entries_must_match_the_disk_table(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, section, raw, message):
	"""Patch images are untrusted: a 512-byte mbr entry would write past the boot code into the partition table,
	and an entry for the wrong kind of partition was a KeyError traceback."""
	volume, _ = _hand_made_disk_patch(hpcp_mod, tmp_path, monkeypatch, sections=[(section, _one_row(hpcp_mod))] if section else (),
		raws=[raw] if raw else ())
	with pytest.raises(RuntimeError, match='^Patch format error: ' + re.escape(message) + '$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])


def test_disk_table_kind_must_not_change(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	volume, _ = _hand_made_disk_patch(hpcp_mod, tmp_path, monkeypatch)
	path = os.path.join(volume, '.hpcp_diff', 'disk.tsv')
	rows = [row._replace(old='raw') if (row.number, row.field) == ('3', 'kind') else row for row in hpcp_mod.read_disk_tsv(path)]
	hpcp_mod.write_disk_tsv(path, rows)
	with pytest.raises(RuntimeError, match=r'^Patch format error: the disk table changes the kind of partition 3 \(raw -> fs\)$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])


def test_in_use_raw_partition_is_refused_before_it_is_hashed(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""A live LVM PV (hundreds of GB) must not be read in full only to be refused."""
	raws = [('part2', 'raw/part2.img', _A, _B, 1 << 20), ('mbr', 'raw/mbr-bootcode.bin', _C, _D, 440)]
	volume, layout = _hand_made_disk_patch(hpcp_mod, tmp_path, monkeypatch, raws=raws, open_target=True)
	payload = os.path.join(volume, 'raw', 'part2.img')
	os.makedirs(os.path.dirname(payload))
	with open(payload, 'wb') as f:
		f.truncate(1 << 20)
	monkeypatch.setattr(hpcp_mod, '_refuse_if_image_in_use', lambda image: None)
	monkeypatch.setattr(hpcp_mod, '_attach_disk', lambda path, ro, loops: '/dev/fake')
	monkeypatch.setattr(hpcp_mod, '_partition_table_type', lambda device: 'gpt')
	read_with = []
	monkeypatch.setattr(hpcp_mod, 'read_disk_layout', lambda disk, name=None, **kwargs: read_with.append(kwargs) or layout)
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda: [])
	monkeypatch.setattr(hpcp_mod, '_swap_devices', lambda: set())
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (7, 0))
	monkeypatch.setattr(hpcp_mod, '_partition_in_use', lambda device, devnum, entries, swaps: 'held by another device' if device == '/dev/fake2' else '')
	hashed = []
	# The disk's boot code is already new (skip); the area on the partition still holds the old bytes.
	answers = {'/dev/fake': _D, '/dev/fake2': _A, payload: _B}
	monkeypatch.setattr(hpcp_mod, '_hash_area', lambda path, offset=0, length=None, direct=False: hashed.append(path) or answers[path])
	# Not "its raw area changes": unread, the area may already hold the new content (a live re-run).
	with pytest.raises(RuntimeError, match='^' + re.escape('Disk in use: partition 2 is held by another device; this patch carries its raw area, '
			'which cannot be checked or written while it is in use; apply the patch offline (an offline apply skips it if it is already done)') + '$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert hashed == []
	# nothing in an apply reads the mkfs parameters, and on EL7 probing them mounts each xfs partition
	assert read_with and all(kwargs.get('fs_params') is False for kwargs in read_with)


def test_several_in_use_raw_partitions_and_other_refusals_share_one_message(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	kinds = {1: ('fs', 'vfat', 32 << 20), 2: ('raw', '', 1 << 20), 5: ('raw', '', 1 << 20)}
	raws = [('part2', 'raw/part2.img', _A, _B, 1 << 20), ('part5', 'raw/part5.img', _A, _B, 1 << 20)]
	volume, layout = _hand_made_disk_patch(hpcp_mod, tmp_path, monkeypatch, raws=raws, kinds=kinds, open_target=True)
	# The patch also renames partition 1, which is mounted.
	path = os.path.join(volume, '.hpcp_diff', 'disk.tsv')
	rows = [row._replace(new='ESP') if (row.number, row.field) == ('1', 'name') else row for row in hpcp_mod.read_disk_tsv(path)]
	hpcp_mod.write_disk_tsv(path, rows)
	monkeypatch.setattr(hpcp_mod, '_refuse_if_image_in_use', lambda image: None)
	monkeypatch.setattr(hpcp_mod, '_attach_disk', lambda path, ro, loops: '/dev/fake')
	monkeypatch.setattr(hpcp_mod, '_partition_table_type', lambda device: 'gpt')
	monkeypatch.setattr(hpcp_mod, 'read_disk_layout', lambda disk, name=None, **kwargs: layout)
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda: [])
	monkeypatch.setattr(hpcp_mod, '_swap_devices', lambda: set())
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (7, 0))
	busy = {'/dev/fake1': 'mounted at /boot/efi', '/dev/fake2': 'held by another device', '/dev/fake5': 'active swap'}
	monkeypatch.setattr(hpcp_mod, '_partition_in_use', lambda device, devnum, entries, swaps: busy.get(device, ''))
	hashed = []
	monkeypatch.setattr(hpcp_mod, '_hash_area', lambda path, offset=0, length=None, direct=False: hashed.append(path) or _A)
	with pytest.raises(RuntimeError, match='^' + re.escape('Disk in use: partition 1 is mounted at /boot/efi and its name changes; '
			'partition 2 is held by another device; this patch carries its raw area, which cannot be checked or written while it is in use; '
			'partition 5 is active swap; this patch carries its raw area, which cannot be checked or written while it is in use; '
			'apply the patch offline (an offline apply skips each one that is already done)') + '$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert hashed == []


# ---- root + loop fixtures (GPT disk images) ----

_DISK_TOOLS = ('losetup', 'sgdisk', 'mkfs.vfat', 'mkfs.ext4', 'mkswap', 'mount', 'umount', 'lsblk', 'blkid', 'e2label')
requires_root_and_disk_tools = pytest.mark.skipif(
	os.name == 'nt' or os.geteuid() != 0 or any(shutil.which(tool) is None for tool in _DISK_TOOLS),
	reason='disk patch tests need root and losetup/sgdisk/mkfs.vfat/mkfs.ext4/mkswap/mount/lsblk/blkid/e2label')


def _run(*argv):
	result = subprocess.run([str(arg) for arg in argv], capture_output=True)
	if result.returncode:
		raise RuntimeError(f"{argv} rc={result.returncode}: {result.stderr!r}")


@contextlib.contextmanager
def _attached(image, read_only=False):
	argv = ['losetup', '--partscan', '--find', '--show'] + (['--read-only'] if read_only else []) + [str(image)]
	loop = subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()
	try:
		# The kernel (--partscan) and udev (re-read after a close-write) can both rescan the table, briefly removing and
		# re-adding the partition nodes. Every sgdisk run, even a read, makes udev do it once more: read the table first,
		# then let udev go quiet, then wait for every GPT partition.
		listing = subprocess.run(['sgdisk', '-p', loop], capture_output=True, text=True).stdout.splitlines()
		if shutil.which('udevadm'):
			subprocess.run(['udevadm', 'settle'], capture_output=True)
		wanted = [line.split()[0] for line in listing if len(line.split()) > 3 and line.split()[0].isdigit()] or ['1']
		for _ in range(100):
			if all(os.path.exists(f'{loop}p{number}') for number in wanted):
				break
			time.sleep(0.1)
		yield loop
	finally:
		subprocess.run(['losetup', '-d', loop], capture_output=True)


@contextlib.contextmanager
def _mounted(device, fstype=None, options=None):
	mount_point = tempfile.mkdtemp()
	_run(*(['mount'] + (['-t', fstype] if fstype else []) + (['-o', options] if options else []) + [device, mount_point]))
	try:
		yield mount_point
	finally:
		_run('umount', mount_point)
		os.rmdir(mount_point)


def _make_golden(path):
	"""96 MiB GPT disk: p1 ESP (vfat), p2 BIOS boot (raw bytes), p3 root (ext4, label root), p4 swap."""
	with open(str(path), 'wb') as f:
		f.truncate(96 << 20)
	_run('sgdisk', '-n1:2048:+32M', '-t1:EF00', '-c1:ESP', '-n2:0:+1M', '-t2:EF02', '-c2:bios',
		'-n3:0:+40M', '-t3:8300', '-c3:root', '-n4:0:+8M', '-t4:8200', '-c4:swap', path)
	with _attached(path) as loop:
		_run('mkfs.vfat', loop + 'p1')
		_run('mkfs.ext4', '-q', '-F', '-L', 'root', loop + 'p3')
		_run('mkswap', '-L', 'swap', loop + 'p4')
		with open(loop + 'p2', 'r+b') as f:
			f.write(b'GRUBCORE' * 128)
		with _mounted(loop + 'p1') as esp:
			_write(os.path.join(esp, 'EFI', 'BOOT', 'grubx64.efi'), b'old-efi')
		with _mounted(loop + 'p3') as root:
			_write(os.path.join(root, 'etc', 'os-release'), b'v1')
			_write(os.path.join(root, 'etc', 'keep.conf'), b'same')
			_write(os.path.join(root, 'etc', 'obsolete.conf'), b'gone soon')
			os.makedirs(os.path.join(root, 'mnt'))
	with open(str(path), 'r+b') as f:
		f.write(b'\xeb\x63OLD-BOOTCODE')


def _make_newer(old, new, label='root2', raw=True, mbr=True, gpt_name='ESP-v2', files=True, extra_partition=False):
	"""Copy old to new, then change what is asked: files on p1/p3, p2 bytes, p3 label, p1 GPT name, MBR boot code."""
	shutil.copyfile(str(old), str(new))
	if gpt_name:
		_run('sgdisk', f'-c1:{gpt_name}', new)
	if extra_partition:
		_run('sgdisk', '-n5:0:+4M', '-t5:8300', '-c5:extra', new)
	with _attached(new) as loop:
		if files:
			with _mounted(loop + 'p1') as esp:
				_write(os.path.join(esp, 'EFI', 'BOOT', 'grubx64.efi'), b'new-efi-binary')
			with _mounted(loop + 'p3') as root:
				_write(os.path.join(root, 'etc', 'os-release'), b'v2')
				_write(os.path.join(root, 'usr', 'bin', 'tool'), b'added')
				os.unlink(os.path.join(root, 'etc', 'obsolete.conf'))
		if raw:
			with open(loop + 'p2', 'r+b') as f:
				f.write(b'GRUBCOR2' * 128)
		if label:
			_run('e2label', loop + 'p3', label)
	if mbr:
		with open(str(new), 'r+b') as f:
			f.write(b'\xeb\x63NEW-BOOTCODE')


@contextlib.contextmanager
def _session(hpcp_mod):
	mount_points, loop_devices = [], []
	try:
		yield mount_points, loop_devices
	finally:
		hpcp_mod.clean_up(mount_points, loop_devices)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_a_fresh_loop_disk_reads_the_same_ten_times(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Review Focus 5: one settle per read must not bring back the udev re-read race 9.67 fixed: attach, read at once,
	repeatedly; the counts show one PTTYPE probe, one settle and one blkid per partition per read."""
	image = tmp_path / 'golden.img'
	_make_golden(image)
	commands = []
	real = hpcp_mod.run_command_in_multicmd_with_path_check

	def counting(argv, **kwargs):
		commands.append(list(argv))
		return real(argv, **kwargs)

	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', counting)
	first = None
	for _ in range(10):
		with _session(hpcp_mod) as (mount_points, loop_devices):
			disk = hpcp_mod._attach_disk(str(image), True, loop_devices)
			del commands[:]
			layout = hpcp_mod.read_disk_layout(disk)
			stripped = {number: {key: value for key, value in part.items() if key != 'device'} for number, part in layout['parts'].items()}
			first = first or stripped
			assert stripped == first
			assert sum(1 for argv in commands if 'PTTYPE' in argv) == 1
			assert sum(1 for argv in commands if argv[:2] == ['udevadm', 'settle']) == 1
			assert sum(1 for argv in commands if argv[:4] == ['blkid', '-p', '-o', 'udev']) == len(layout['parts'])
	assert first[3]['fs_label'] == 'root' and first[1]['fs_type'] == 'vfat'


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_read_disk_layout_of_a_gpt_image(tmp_path, hpcp_mod, reset_hpcp_globals):
	image = tmp_path / 'golden.img'
	_make_golden(image)
	with _attached(image, read_only=True) as loop:
		layout = hpcp_mod.read_disk_layout(loop)
	parts = layout['parts']
	assert sorted(parts) == [1, 2, 3, 4]
	assert layout['disk']['sector_size'] == 512 and layout['disk']['guid']
	assert (parts[1]['fs_type'], parts[1]['name'], parts[1]['type_guid'].upper()) == ('vfat', 'ESP', hpcp_mod._ESP_TYPE_GUID)
	assert parts[2]['fs_type'] == '' and parts[2]['size'] == 1 << 20
	assert (parts[3]['fs_type'], parts[3]['fs_label']) == ('ext4', 'root')
	assert (parts[4]['fs_type'], parts[4]['fs_label']) == ('swap', 'swap')
	assert parts[3]['device'] == loop + 'p3'
	assert [hpcp_mod._default_kind(parts[n]) for n in (1, 2, 3, 4)] == ['fs', 'raw', 'fs', 'swap']
	# blkid finding nothing on the BIOS boot partition is an answer, not an error.
	assert hpcp_mod.ERRORS == []


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_read_disk_layout_sees_a_label_changed_a_moment_ago(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""blkid's cache may serve a value it read under 2 s ago; the verify step must see the disk."""
	image = tmp_path / 'golden.img'
	_make_golden(image)
	with _attached(image) as loop:
		assert hpcp_mod.read_disk_layout(loop)['parts'][3]['fs_label'] == 'root'
		_run('e2label', loop + 'p3', 'fresh')
		assert hpcp_mod.read_disk_layout(loop)['parts'][3]['fs_label'] == 'fresh'


import hashlib as _hashlib


def _sha(data):
	return _hashlib.sha256(data).hexdigest()


def test_hash_area_ranges_and_short_files(tmp_path, hpcp_mod):
	path = tmp_path / 'disk'
	path.write_bytes(b'0123456789' * 1000)
	assert hpcp_mod._hash_area(str(path)) == _sha(b'0123456789' * 1000)
	assert hpcp_mod._hash_area(str(path), 10, 5) == _sha(b'01234')
	with pytest.raises(OSError):
		hpcp_mod._hash_area(str(path), 9990, 20)


def test_copy_and_write_area_keep_bytes_outside_the_range(tmp_path, hpcp_mod):
	source = tmp_path / 'source'
	source.write_bytes(b'N' * 440 + b'SIGNATURE' + b'\x55\xaa')
	payload = tmp_path / 'payload'
	assert hpcp_mod._copy_area(str(source), str(payload), 0, 440) == _sha(b'N' * 440)
	target = tmp_path / 'target'
	target.write_bytes(b'O' * 440 + b'KEEPTHIS!' + b'\x55\xaa')
	hpcp_mod._write_area(str(target), str(payload), 0, 440)
	assert target.read_bytes() == b'N' * 440 + b'KEEPTHIS!' + b'\x55\xaa'
	with pytest.raises(OSError):
		hpcp_mod._write_area(str(target), str(payload), 0, 441)


def test_raw_payload_rejects_damaged_or_escaping_files(tmp_path, hpcp_mod):
	"""Review Focus 4: a payload whose bytes do not hash to the recorded value is never used."""
	data = b'GRUBCOR2' * 128
	v1, v2 = tmp_path / 'v1', tmp_path / 'v2'
	_write(v1 / 'raw' / 'part2.img', b'GRUBCOR2' * 127 + b'BITROT!!')
	_write(v2 / 'raw' / 'part2.img', data)
	assert hpcp_mod._raw_payload([str(v1), str(v2)], 'raw/part2.img', _sha(data), len(data)) == str(v2 / 'raw' / 'part2.img')
	assert hpcp_mod._raw_payload([str(v1)], 'raw/part2.img', _sha(data), len(data)) is None
	outside = tmp_path / 'outside'
	_write(outside / 'part2.img', data)
	v3 = tmp_path / 'v3'
	v3.mkdir()
	os.symlink(str(outside), str(v3 / 'raw'))
	assert hpcp_mod._raw_payload([str(v3)], 'raw/part2.img', _sha(data), len(data)) is None


def test_plan_raw_actions(hpcp_mod):
	"""Review Focus 5: an area already holding the new content is skipped on a re-run."""
	assert hpcp_mod._plan_raw(_A, _B, _B) == 'skip'
	assert hpcp_mod._plan_raw(_A, _B, _A) == 'apply'
	assert hpcp_mod._plan_raw(_A, _B, _C) == 'conflict'


_MOUNTINFO = '\n'.join([
	'36 25 8:3 / / rw,relatime shared:1 - ext4 /dev/sda3 rw',
	'37 36 8:1 / /boot/efi rw,relatime shared:2 - vfat /dev/sda1 rw',
	'38 36 8:3 /srv /mnt/bind rw,relatime shared:1 - ext4 /dev/sda3 rw',
	'39 36 8:5 / /mnt/with\\040space ro,relatime - ext4 /dev/sda5 ro',
	'40 36 0:50 / /btr rw,relatime - btrfs /dev/sda6 rw',
]) + '\n'


def test_mountinfo_parsing_and_live_mounts(tmp_path, hpcp_mod):
	path = tmp_path / 'mountinfo'
	path.write_text(_MOUNTINFO)
	entries = hpcp_mod._mountinfo_entries(str(path))
	assert len(entries) == 5
	assert entries[3]['mount_point'] == '/mnt/with space' and entries[3]['devnum'] == (8, 5)
	assert hpcp_mod._live_mount((8, 3), entries) == ('/', False)
	assert hpcp_mod._live_mount((8, 5), entries) == ('/mnt/with space', True)
	assert hpcp_mod._live_mount((8, 9), entries) == (None, False)
	# btrfs reports an anonymous device number; the source path still identifies it
	assert hpcp_mod._live_mount((8, 6), entries, '/dev/sda6') == ('/btr', False)
	assert hpcp_mod._mountinfo_entries(str(tmp_path / 'missing')) == []


def test_partition_in_use_reasons(tmp_path, hpcp_mod):
	mountinfo = tmp_path / 'mountinfo'
	mountinfo.write_text(_MOUNTINFO)
	swaps = tmp_path / 'swaps'
	swaps.write_text('Filename\tType\tSize\tUsed\tPriority\n/dev/sda4 partition 8388604 0 -2\n')
	sys_block = tmp_path / 'sys'
	(sys_block / 'sda7' / 'holders' / 'dm-0').mkdir(parents=True)
	(sys_block / 'sda8' / 'holders').mkdir(parents=True)
	entries = hpcp_mod._mountinfo_entries(str(mountinfo))
	swap_set = hpcp_mod._swap_devices(str(swaps))
	assert swap_set == {os.path.realpath('/dev/sda4')}
	check = lambda device, devnum: hpcp_mod._partition_in_use(device, devnum, entries, swap_set, str(sys_block))
	assert check('/dev/sda1', (8, 1)) == 'mounted'
	assert check('/dev/sda4', (8, 4)) == 'active swap'
	assert check('/dev/sda7', (8, 7)) == 'held by another device'
	assert check('/dev/sda8', (8, 8)) == ''


def test_malformed_mountinfo_line_is_skipped_not_fatal(tmp_path, hpcp_mod):
	"""One bad line must not drop the mounts listed after it (the in-use check would fail open)."""
	path = tmp_path / 'mountinfo'
	path.write_text('\n'.join([
		'36 25 8:3 / / rw,relatime shared:1 - ext4 /dev/sda3 rw',
		'41 36 X:Y / /bad rw - ext4 /dev/sdz rw',
		'39 36 8:5 / /mnt/with\\040space ro,relatime - ext4 /dev/sda5 ro',
	]) + '\n')
	entries = hpcp_mod._mountinfo_entries(str(path))
	assert [entry['mount_point'] for entry in entries] == ['/', '/mnt/with space']
	assert hpcp_mod._live_mount((8, 5), entries) == ('/mnt/with space', True)


def test_fs_identity_commands_match_dd_mode_uuid_commands(hpcp_mod):
	"""dd mode's delayed UUID commands now come from this table; the argv must not change."""
	dev, u = '/dev/x1', '1234-ABCD'
	cmd = hpcp_mod._fs_identity_commands
	assert cmd('ext4', dev, uuid=u) == [['e2fsck', '-f', '-y', dev], ['tune2fs', '-U', u, dev]]
	assert cmd('xfs', dev, uuid=u) == [['xfs_admin', '-U', u, dev]]
	assert cmd('exfat', dev, uuid=u) == [['exfatlabel', '-i', dev, '0x1234ABCD']]
	assert cmd('udf', dev, uuid=u) == [['udflabel', '--uuid', u, dev]]
	assert cmd('jfs', dev, uuid=u) == [['jfs_tune', '-U', u, dev]]
	assert cmd('reiserfs', dev, uuid=u) == [['reiserfstune', '-u', u, dev]]
	assert cmd('swap', dev, uuid=u) == [['swaplabel', '-U', u, dev]]


def test_fs_identity_commands_labels_and_unsupported(hpcp_mod):
	dev = '/dev/x1'
	cmd = hpcp_mod._fs_identity_commands
	assert cmd('ext4', dev, label='root2') == [['e2label', dev, 'root2']]
	assert cmd('xfs', dev, label='') == [['xfs_admin', '-L', '--', dev]]
	assert cmd('vfat', dev, uuid='ab12-cd34', label='ESP') == [[hpcp_mod._FAT_SERIAL_WRITER, dev, 'ab12-cd34'], ['fatlabel', dev, 'ESP']]
	assert cmd('swap', dev, label='swap2') == [['swaplabel', '-L', 'swap2', dev]]
	assert cmd('ntfs', dev, label='DATA') == [['ntfslabel', dev, 'DATA']]
	assert cmd('ntfs', dev, uuid='X') is None
	assert cmd('minix', dev, label='x') is None
	assert cmd('ext4', dev) == []


def test_gpt_identity_commands(hpcp_mod):
	assert hpcp_mod._gpt_identity_commands('/dev/sda', 2, unique_guid='G', name='', attrs='8000000000000000') == [
		['sgdisk', '--partition-guid=2:G', '/dev/sda'],
		['sgdisk', '--change-name=2:', '/dev/sda'],
		['sgdisk', '--attributes=2:=:8000000000000000', '/dev/sda']]
	assert hpcp_mod._gpt_identity_commands('/dev/sda', disk_guid='D') == [['sgdisk', '--disk-guid=D', '/dev/sda']]


def _identity_rows(hpcp_mod, **changes):
	"""disk.tsv rows for partitions 1 (fs, vfat), 2 (raw) and 3 (fs, ext4) with the given (number, field) -> (old, new)."""
	R = hpcp_mod.DiskRow
	rows = [R('disk', '-', 'guid', 'D1', changes.get('disk_guid', 'D1')), R('disk', '-', 'sector_size', '512', '512')]
	for number, kind, fs_type in (('1', 'fs', 'vfat'), ('2', 'raw', ''), ('3', 'fs', 'ext4')):
		rows.append(R('part', number, 'kind', kind, kind))
		rows.append(R('part', number, 'fs_type', fs_type, fs_type))
		for field in ('unique_guid', 'name', 'attrs', 'fs_uuid', 'fs_label'):
			old, new = changes.get(f'p{number}_{field}', ('v', 'v'))
			rows.append(R('part', number, field, old, new))
	return rows


def _target(**current):
	parts = {}
	for number, fs_type in ((1, 'vfat'), (2, ''), (3, 'ext4')):
		parts[number] = {'unique_guid': 'v', 'name': 'v', 'attrs': 'v', 'fs_uuid': 'v', 'fs_label': 'v', 'fs_type': fs_type, 'device': f'/dev/x{number}'}
		for key, value in current.items():
			if key.startswith(f'p{number}_'):
				parts[number][key[3:]] = value
	return {'disk': {'guid': current.get('disk_guid', 'D1')}, 'parts': parts}


def test_plan_identity_applies_changes_and_refuses_in_use_partitions(hpcp_mod):
	rows = _identity_rows(hpcp_mod, p3_fs_label=('v', 'root2'), p1_name=('v', 'ESP2'), disk_guid='D2')
	changes, refusals, warnings = hpcp_mod._plan_identity(rows, _target(), {1: '', 2: '', 3: ''})
	assert {(c.number, c.field, c.new) for c in changes} == {(3, 'fs_label', 'root2'), (1, 'name', 'ESP2'), (None, 'guid', 'D2')}
	assert refusals == [] and warnings == []
	_, refusals, _ = hpcp_mod._plan_identity(rows, _target(), {1: '', 2: '', 3: 'mounted'})
	assert refusals == ['partition 3 is mounted and its fs_label changes']


def test_plan_identity_warns_when_target_differs_from_base(hpcp_mod):
	"""Review Focus 3: a node-specific value is a warning, and the new value is still set."""
	rows = _identity_rows(hpcp_mod, p3_fs_uuid=('v', 'NEW-UUID'))
	changes, refusals, warnings = hpcp_mod._plan_identity(rows, _target(p3_fs_uuid='NODE-UUID'), {})
	assert [(c.number, c.field, c.current, c.new) for c in changes] == [(3, 'fs_uuid', 'NODE-UUID', 'NEW-UUID')]
	assert refusals == [] and len(warnings) == 1 and 'NODE-UUID' in warnings[0]


def test_plan_identity_skips_values_already_new(hpcp_mod):
	"""Review Focus 5: a re-run after an interruption changes nothing that is already set."""
	rows = _identity_rows(hpcp_mod, p3_fs_label=('v', 'root2'), disk_guid='D2')
	changes, _, warnings = hpcp_mod._plan_identity(rows, _target(p3_fs_label='root2', disk_guid='D2'), {3: 'mounted'})
	assert changes == [] and warnings == []


def test_plan_identity_ignores_filesystem_fields_of_raw_areas(hpcp_mod):
	rows = _identity_rows(hpcp_mod, p2_fs_uuid=('v', 'LVM-PV'), p2_name=('v', 'bios2'))
	changes, _, _ = hpcp_mod._plan_identity(rows, _target(), {})
	assert [(c.number, c.field) for c in changes] == [(2, 'name')]


def test_identity_command_list_groups_and_flags_unsupported(hpcp_mod):
	IC = hpcp_mod.IdentityChange
	layout = {'disk': {}, 'parts': {1: {'fs_type': 'ntfs', 'device': '/dev/x1'}, 3: {'fs_type': 'ext4', 'device': '/dev/x3'}}}
	changes = [IC(None, 'guid', 'D1', 'D2'), IC(3, 'fs_label', 'root', 'root2'), IC(3, 'name', 'root', 'root-v2'),
		IC(1, 'fs_uuid', 'A', 'B')]
	commands, unsupported = hpcp_mod._identity_command_list(changes, layout, '/dev/x')
	assert commands == [['e2label', '/dev/x3', 'root2'], ['sgdisk', '--disk-guid=D2', '/dev/x'], ['sgdisk', '--change-name=3:root-v2', '/dev/x']]
	assert [(number, fields) for number, fields, _ in unsupported] == [(1, ('fs_uuid',))]


class _FakeStdin:
	def __init__(self, tty):
		self._tty = tty

	def isatty(self):
		return self._tty

	def close(self):
		pass


def _two_sections(hpcp_mod, tmp_path):
	"""Two partition-like trees with one modified file each; targets have a local edit on that file."""
	hpcp_mod.HASH_SIZE = 65536
	plans_input = []
	for name, filename in (('part1', 'efi.bin'), ('part3', 'os-release')):
		new, base, target = tmp_path / f'{name}-new', tmp_path / f'{name}-base', tmp_path / f'{name}-target'
		_write(new / filename, f'{name} new content')
		_write(base / filename, f'{name} old')
		shutil.copytree(str(base), str(target), symlinks=True)
		_write(target / filename, f'{name} local edit')
		new_map, base_map = hpcp_mod.build_root_maps(str(new), str(base), max_workers=1)
		rows = hpcp_mod.compute_changes(new_map, base_map, max_workers=1)
		volume = tmp_path / 'vol'
		shutil.copytree(str(new), str(volume / name))
		plans_input.append((name, rows, [str(volume / name)], str(target), filename))
	return plans_input


def test_permissionless_filesystems_are_content_only(hpcp_mod):
	"""Two separate classes: ntfs3 / ntfs-3g keep no POSIX metadata but look names up by exact case;
	hfsplus keeps owner, group and mode on disk but looks names up case-insensitively."""
	content_only = ('vfat', 'fat', 'fat12', 'fat16', 'fat32', 'msdos', 'exfat', 'ntfs', 'ntfs3')
	assert [hpcp_mod._has_posix_metadata(t) for t in content_only] == [False] * len(content_only)
	assert [hpcp_mod._has_posix_metadata(t) for t in ('hfs', 'hfsplus', 'ext4', 'xfs', 'btrfs', '')] == [True] * 6
	folded = ('vfat', 'fat', 'fat12', 'fat16', 'fat32', 'msdos', 'exfat', 'hfs', 'hfsplus')
	assert [hpcp_mod._has_case_insensitive_names(t) for t in folded] == [True] * len(folded)
	assert [hpcp_mod._has_case_insensitive_names(t) for t in ('ntfs', 'ntfs3', 'ext4', 'xfs', 'btrfs', '')] == [False] * 6
	eq = hpcp_mod.states_equal
	base = 'f:10:1717000000000000000:100755:0:0:aaaa:1234'
	assert eq(base, 'f:10:1717000000000000000:100700:1000:1000:aaaa:5678', metadata=False)
	assert not eq(base, 'f:10:1717000000000000000:100700:0:0:aaaa:1234')
	assert not eq(base, 'f:11:1717000000000000000:100755:0:0:aaaa:1234', metadata=False)
	assert not eq(base, 'f:10:1717000000000000000:100755:0:0:bbbb:1234', metadata=False)
	assert not eq(base, 'f:10:1717000100000000000:100755:0:0:aaaa:1234', metadata=False)
	assert eq('d:40755:0:0:-', 'd:40700:1000:0:9999', metadata=False)
	assert not eq('d:40755:0:0:-', base, metadata=False) and not eq('?', '?', metadata=False)


def test_content_only_section_round_trip(tmp_path, usual_umask, hpcp_mod, reset_hpcp_globals):
	"""Mode-only differences make no rows; apply writes content and times but no mode; verify ignores modes."""
	hpcp_mod.HASH_SIZE = 65536
	new, base, volume, target = (tmp_path / name for name in ('new', 'base', 'vol', 'target'))
	for tree in (new, base):
		_write(tree / 'EFI' / 'BOOT' / 'same.efi', 'same')
		_write(tree / 'EFI' / 'BOOT' / 'grubx64.efi', 'old')
	_write(new / 'EFI' / 'BOOT' / 'grubx64.efi', 'new content')
	for name in ('a.efi', 'b.efi'):
		_write(new / 'EFI' / 'vendor' / name, name)
	for path in (new, new / 'EFI', new / 'EFI' / 'BOOT', new / 'EFI' / 'vendor'):
		os.chmod(str(path), 0o700)
	for path in (new / 'EFI' / 'BOOT' / 'same.efi', new / 'EFI' / 'vendor' / 'a.efi', new / 'EFI' / 'vendor' / 'b.efi'):
		os.chmod(str(path), 0o600)
	new_map, base_map = hpcp_mod.build_root_maps(str(new), str(base), max_workers=1)
	assert len(hpcp_mod.compute_changes(new_map, base_map, max_workers=1)) == 8
	rows = hpcp_mod.compute_changes(new_map, base_map, max_workers=1, metadata=False)
	assert {(row.op, row.path) for row in rows} == {('M', 'EFI/BOOT/grubx64.efi'), ('A', 'EFI/vendor/'),
		('A', 'EFI/vendor/a.efi'), ('A', 'EFI/vendor/b.efi')}
	shutil.copytree(str(new), str(volume))
	shutil.copytree(str(base), str(target))
	os.chmod(str(target / 'EFI' / 'BOOT' / 'grubx64.efi'), 0o640)
	assert any(check.action == 'conflict' for check in hpcp_mod.check_patch_target(rows, str(target)))
	plan = hpcp_mod._plan_section('part1', rows, [str(volume)], str(target), True, False, 2, metadata=False)
	assert [check.action for check in plan.checks] == ['apply'] * 4
	summary = hpcp_mod._apply_section(plan, 2, False, False, True)
	assert summary['failed'] == 0 and summary['added'] == 3 and hpcp_mod.ERRORS == []
	for rel, data in (('EFI/BOOT/grubx64.efi', 'new content'), ('EFI/vendor/a.efi', 'a.efi'), ('EFI/vendor/b.efi', 'b.efi')):
		path = target / rel
		assert path.read_text() == data and os.stat(str(path)).st_mtime == T0
		# Modes are the target's own, not the payload's 0600 (or 0700 for the new directory).
		assert stat.S_IMODE(os.stat(str(path)).st_mode) != 0o600
	umask = os.umask(0o022)
	os.umask(umask)
	assert stat.S_IMODE(os.stat(str(target / 'EFI' / 'vendor')).st_mode) == 0o777 & ~umask
	assert hpcp_mod._verify_rows(rows, str(target), metadata=False) == 0
	assert hpcp_mod._verify_rows(rows, str(target)) > 0


def _patch_row(hpcp_mod, op, path):
	state = 'd:40755:0:0:-' if path.endswith('/') else f'f:1:{T0}000000000:100644:0:0:-:-'
	return hpcp_mod.ChangeRow(op, path, '-' if op == 'A' else state, '-' if op == 'D' else state)


def test_directory_delete_matches_children_case_insensitively_on_case_insensitive_targets(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""A FAT target keeps its old spelling when a case-only rename made no row; a later patch that deletes
	the directory names its children in the new spelling, which must not count as unlisted entries."""
	hpcp_mod.HASH_SIZE = 65536
	target = tmp_path / 'target'
	_write(target / 'EFI' / 'old' / 'Grub.CFG', 'cfg')
	_write(target / 'EFI' / 'old' / 'sub' / 'X.efi', 'x')
	R = hpcp_mod.ChangeRow
	directory, file = 'd:40755:0:0:-', f'f:3:{T0}000000000:100644:0:0:-:-'
	rows = [R('D', 'EFI/old/', directory, '-'), R('D', 'EFI/old/grub.cfg', file, '-'),
		R('D', 'EFI/old/SUB/', directory, '-'), R('D', 'EFI/old/SUB/x.efi', file, '-')]
	def directory_check(**kwargs):
		(check,) = [check for check in hpcp_mod.check_patch_target(rows, str(target), metadata=False, **kwargs) if check.row.path == 'EFI/old/']
		return check.action, check.reason
	assert directory_check(case_insensitive=True) == ('apply', '')
	assert directory_check() == ('conflict', 'directory holds entries the patch does not delete')
	plan = hpcp_mod._plan_section('part1', rows, [str(tmp_path / 'vol')], str(target), True, False, 1, metadata=False, case_insensitive=True)
	assert [check.action for check in plan.checks if check.row.path == 'EFI/old/'] == ['apply']
	# An entry the patch does not delete is still one, whatever its case.
	_write(target / 'EFI' / 'old' / 'Extra.efi', 'e')
	assert directory_check(case_insensitive=True) == ('conflict', 'directory holds entries the patch does not delete')


def test_sections_share_one_conflict_prompt(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	sections = _two_sections(hpcp_mod, tmp_path)
	plans = [hpcp_mod._plan_section(name, rows, roots, target, True, False, 1) for name, rows, roots, target, _ in sections]
	monkeypatch.setattr(sys, 'stdin', _FakeStdin(False))
	with pytest.raises(RuntimeError, match='Patch conflict: 2 conflicting path'):
		hpcp_mod._resolve_section_conflicts(plans, False)
	out = capsys.readouterr().out
	assert "[part1] M 'efi.bin'" in out and "[part3] M 'os-release'" in out
	calls = []
	monkeypatch.setattr(sys, 'stdin', _FakeStdin(True))
	monkeypatch.setattr(hpcp_mod.multiCMD, 'input_with_timeout_and_countdown', lambda timeout, prompt='': calls.append(prompt) or 'y')
	hpcp_mod._resolve_section_conflicts(plans, False, extra_lines=[('raw part2: content differs', 'raw part2: content differs')])
	assert len(calls) == 1
	assert 'Warning: forcing raw part2' in capsys.readouterr().err
	for plan in plans:
		hpcp_mod._preflight_section(plan)
	summaries = [hpcp_mod._apply_section(plan, 1, False, False, True) for plan in plans]
	assert [s['forced'] for s in summaries] == [1, 1] and all(s['failed'] == 0 for s in summaries)
	for name, _, _, target, filename in sections:
		assert open(os.path.join(target, filename)).read() == f'{name} new content'


def test_load_patch_returns_sections_and_single_filesystem_loader_refuses_disk_patches(tmp_path, hpcp_mod, reset_hpcp_globals):
	R = hpcp_mod.ChangeRow
	volume = tmp_path / 'vol'
	diff_dir = volume / '.hpcp_diff'
	diff_dir.mkdir(parents=True)
	rows = [R('A', 'a.txt', '-', 'f:1:1:100644:0:0:-:-')]
	hpcp_mod.write_changes(str(diff_dir / 'part1.changes.tsv'), rows)
	hpcp_mod.write_disk_tsv(str(diff_dir / 'disk.tsv'), [])
	meta = dict(_disk_meta(), patch_id='p1', sections=[('part1', 'part1', 'part1.changes.tsv')], raws=[])
	hpcp_mod.write_manifest(str(diff_dir / 'manifest'), meta)
	got_meta, sections, roots = hpcp_mod._load_patch([str(volume)])
	assert got_meta['layout'] == 'disk' and sections == [('part1', 'part1', rows)] and roots == [str(volume)]
	with pytest.raises(RuntimeError, match='disk patches'):
		hpcp_mod.load_patch_volumes([str(volume)])


def test_section_volume_roots_drop_a_symlinked_section_directory(tmp_path, hpcp_mod):
	outside = tmp_path / 'outside'
	_write(outside / 'a.txt', 'hello')
	row = hpcp_mod.ChangeRow('A', 'a.txt', '-', 'f:5:1:100644:0:0:-:-')
	bad = tmp_path / 'bad'
	bad.mkdir()
	os.symlink(str(outside), str(bad / 'part1'))
	good = tmp_path / 'good'
	_write(good / 'part1' / 'a.txt', 'hello')
	roots = hpcp_mod._section_volume_roots([str(bad)], 'part1')
	assert roots == [] and hpcp_mod._payload_source(roots, row) is None
	roots = hpcp_mod._section_volume_roots([str(bad), str(good)], 'part1')
	assert roots == [str(good / 'part1')] and hpcp_mod._payload_source(roots, row) == str(good / 'part1' / 'a.txt')
	assert hpcp_mod._section_volume_roots([str(bad)], '.') == [str(bad)]


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_disk_patch_generation_records_sections_raw_and_identity(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new)
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(new)], [str(old)], out, mount_points, loop_devices, max_workers=1) == out
	with _session(hpcp_mod) as (mount_points, loop_devices):
		root = hpcp_mod._mount_single_fs_image(out, True, mount_points, loop_devices)
		meta = hpcp_mod.read_manifest(os.path.join(root, '.hpcp_diff', 'manifest'))
		assert (meta['layout'], meta['format_version']) == ('disk', '3')
		assert all(hpcp_mod._full_marked(row.new) for row in hpcp_mod.read_changes(os.path.join(root, '.hpcp_diff', 'part1.changes.tsv')) if row.new.startswith('f:'))
		assert [section[0] for section in meta['sections']] == ['part1', 'part3']
		assert sorted(raw[0] for raw in meta['raws']) == ['mbr', 'part2']
		rows = hpcp_mod.read_disk_tsv(os.path.join(root, '.hpcp_diff', 'disk.tsv'))
		changed = {(row.number, row.field): (row.old, row.new) for row in rows if row.old != row.new}
		assert changed[('3', 'fs_label')] == ('root', 'root2') and changed[('1', 'name')] == ('ESP', 'ESP-v2')
		part3 = hpcp_mod.read_changes(os.path.join(root, '.hpcp_diff', 'part3.changes.tsv'))
		assert {(r.op, r.path) for r in part3} >= {('M', 'etc/os-release'), ('A', 'usr/bin/tool'), ('D', 'etc/obsolete.conf')}
		assert not any(r.path.startswith('lost+found') for r in part3)
		with open(os.path.join(root, 'part3', 'etc', 'os-release'), 'rb') as f:
			assert f.read() == b'v2'
		with open(os.path.join(root, 'raw', 'part2.img'), 'rb') as f:
			assert f.read(16) == b'GRUBCOR2GRUBCOR2'


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_disk_patch_generation_without_differences_creates_nothing(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', tmp_path / 'patch.img'
	_make_golden(old)
	shutil.copyfile(str(old), str(new))
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(new)], [str(old)], str(out), mount_points, loop_devices, max_workers=1) is None
	assert not out.exists()


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_disk_patch_generation_refuses_layout_changes(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', tmp_path / 'patch.img'
	_make_golden(old)
	_make_newer(old, new, extra_partition=True)
	with _session(hpcp_mod) as (mount_points, loop_devices):
		with pytest.raises(RuntimeError, match='Disk layout mismatch'):
			hpcp_mod.process_get_disk_diff_image([str(new)], [str(old)], str(out), mount_points, loop_devices, max_workers=1)
	assert not out.exists()


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_live_partition_hides_nested_mounts(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Review Focus 2: a filesystem mounted below a live partition stays out of that partition's section."""
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new, label=None, raw=False, mbr=False, gpt_name=None)
	with _attached(new, read_only=False) as loop:
		with _mounted(loop + 'p3') as live_root:
			nested = os.path.join(live_root, 'mnt')
			_run('mount', '-t', 'tmpfs', 'tmpfs', nested)
			try:
				_write(os.path.join(nested, 'leak.txt'), b'must not appear')
				with _session(hpcp_mod) as (mount_points, loop_devices):
					hpcp_mod.process_get_disk_diff_image([loop], [str(old)], out, mount_points, loop_devices, max_workers=1)
			finally:
				subprocess.run(['umount', nested], capture_output=True)
	with _session(hpcp_mod) as (mount_points, loop_devices):
		root = hpcp_mod._mount_single_fs_image(out, True, mount_points, loop_devices)
		part3 = hpcp_mod.read_changes(os.path.join(root, '.hpcp_diff', 'part3.changes.tsv'))
	paths = {row.path for row in part3}
	assert 'mnt/leak.txt' not in paths and 'mnt/' not in paths
	assert ('M', 'etc/os-release') in {(row.op, row.path) for row in part3}


def _mounts_under(prefix):
	with open('/proc/self/mountinfo') as f:
		return [line for line in f if prefix in line.split()[4]]


def _read_part3_patch(hpcp_mod, out, section='part3'):
	with _session(hpcp_mod) as (mount_points, loop_devices):
		root = hpcp_mod._mount_single_fs_image(out, True, mount_points, loop_devices)
		meta = hpcp_mod.read_manifest(os.path.join(root, '.hpcp_diff', 'manifest'))
		rows = hpcp_mod.read_changes(os.path.join(root, '.hpcp_diff', f'{section}.changes.tsv'))
	return meta, rows


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.parametrize('live_side', ['new', 'old'])
def test_live_partition_with_temp_dirs_on_the_live_filesystem(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, live_side):
	"""Binds of a live filesystem onto a directory of that same filesystem are real mounts and stay out of the patch."""
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new, label=None, raw=False, mbr=False, gpt_name=None)
	live_image = new if live_side == 'new' else old
	# Fix multiprocessing's own temp dir (the forkserver socket, Python 3.14's default start method) under the real
	# /tmp now: made later it would land in the patched tempdir below, and the forkserver outliving the pool would hold that mount.
	multiprocessing.util.get_temp_dir()
	with _attached(live_image, read_only=False) as loop:
		with _mounted(loop + 'p3') as live_root:
			temp_dir = os.path.join(live_root, 'tmpdir')
			os.makedirs(temp_dir)
			monkeypatch.setattr(tempfile, 'tempdir', temp_dir)
			with _session(hpcp_mod) as (mount_points, loop_devices):
				args = ([loop], [str(old)]) if live_side == 'new' else ([str(new)], [loop])
				assert hpcp_mod.process_get_disk_diff_image(args[0], args[1], out, mount_points, loop_devices, max_workers=1) == out
			assert _mounts_under(temp_dir) == []
			monkeypatch.setattr(tempfile, 'tempdir', None)
	meta, part3 = _read_part3_patch(hpcp_mod, out)
	assert 'part3' in [section[0] for section in meta['sections']]
	assert 'part3' not in [raw[0] for raw in meta['raws']]
	assert ('M', 'etc/os-release') in {(row.op, row.path) for row in part3}
	# tmpdir/ itself exists on the live side only; nothing below it (this run's mount-point dirs) may appear.
	assert [row.path for row in part3 if row.path.startswith('tmpdir') and row.path != 'tmpdir/'] == []


@contextlib.contextmanager
def _another_namespace():
	"""The pid of a process in a mount namespace that follows this one's mounts and unmounts, as a PrivateTmp service's
	does (chronyd on EL7). Newer unshare makes the new namespace private unless told otherwise; older has no such option."""
	known = '--propagation' in subprocess.run(['unshare', '--help'], capture_output=True, text=True).stdout
	holder = subprocess.Popen(['unshare', '-m'] + (['--propagation', 'unchanged'] if known else [])
		+ ['sh', '-c', 'mount --make-rslave / && echo ready && exec sleep 600'], stdout=subprocess.PIPE, universal_newlines=True)
	try:
		assert holder.stdout.readline().strip() == 'ready'
		yield holder.pid
	finally:
		holder.kill()
		holder.wait()
		holder.stdout.close()


def _namespace_mounts(pid, prefix):
	with open(f'/proc/{pid}/mountinfo') as f:
		return [line.split()[4] for line in f if line.split()[4].startswith(prefix)]


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.skipif(shutil.which('unshare') is None, reason='needs unshare')
def test_a_diff_with_temp_dirs_on_a_live_filesystem_leaves_nothing_in_another_namespace(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	"""A mount made after a bind of the live filesystem also lands inside the bind's copy in another namespace. Taken
	off bind first, that copy still has a child, so the unmount does not reach it: on 3.10 (EL7) the copy stays for good,
	rmdir of its directory fails with EBUSY, and the filesystem and its loop device stay held."""
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new, label=None, raw=False, mbr=False, gpt_name=None)
	multiprocessing.util.get_temp_dir()
	with _another_namespace() as pid:
		with _attached(new, read_only=False) as loop:
			with _mounted(loop + 'p3') as live_root:
				temp_dir = os.path.join(live_root, 'tmpdir')
				os.makedirs(temp_dir)
				monkeypatch.setattr(tempfile, 'tempdir', temp_dir)
				with _session(hpcp_mod) as (mount_points, loop_devices):
					assert hpcp_mod.process_get_disk_diff_image([loop], [str(old)], out, mount_points, loop_devices, max_workers=1) == out
				assert 'Failed to remove mount point' not in capsys.readouterr().err
				assert _namespace_mounts(pid, temp_dir) == []
				assert os.listdir(temp_dir) == []
				monkeypatch.setattr(tempfile, 'tempdir', None)
		assert _namespace_mounts(pid, live_root) == []


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.skipif(shutil.which('unshare') is None, reason='needs unshare')
@pytest.mark.parametrize('esp', [False, True], ids=['plain', 'esp-first'])
def test_an_apply_with_temp_dirs_on_a_live_filesystem_leaves_nothing_in_another_namespace(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, esp):
	"""As for a diff, with the sections: partition 1 is live, so it is a bind, and partition 2 is mounted after it. The
	apply takes the sections off itself, in the opposite order to their mounts (1, 2), whatever order it applied them in.
	Plain, the apply order is the mount order (1, 2), so releasing in apply order leaves the bind. With partition 1 an ESP,
	which is applied last, the apply order is (2, 1), so releasing in reverse apply order leaves it. Releasing in mount order
	fails both. Run on EL7, every wrong form fails at least one of the two."""
	base, golden, target = tmp_path / 'base.img', tmp_path / 'golden.img', tmp_path / 'target.img'
	with open(str(base), 'wb') as f:
		f.truncate(96 << 20)
	_run('sgdisk', '-n1:2048:+40M', *(['-t1:EF00'] if esp else []), '-n2:0:+40M', base)
	with _attached(base) as loop:
		_run('mkfs.ext4', '-q', '-F', loop + 'p1')
		_run('mkfs.ext4', '-q', '-F', loop + 'p2')
	shutil.copyfile(str(base), str(golden))
	shutil.copyfile(str(base), str(target))
	with _attached(golden) as loop:
		for number in (1, 2):
			with _mounted(f'{loop}p{number}') as root:
				with open(os.path.join(root, 'new-file'), 'w') as f:
					f.write('new')
	patch = str(tmp_path / 'patch.img')
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(golden)], [str(base)], patch, mount_points, loop_devices, max_workers=1) == patch
	multiprocessing.util.get_temp_dir()
	with _another_namespace() as pid:
		with _attached(target) as loop:
			with _mounted(loop + 'p1') as live_root:
				temp_dir = os.path.join(live_root, 'tmpdir')
				os.makedirs(temp_dir)
				monkeypatch.setattr(tempfile, 'tempdir', temp_dir)
				assert _apply(hpcp_mod, patch, loop)['failed'] == 0
				assert _namespace_mounts(pid, temp_dir) == []
				assert os.listdir(temp_dir) == []
				monkeypatch.setattr(tempfile, 'tempdir', None)
				assert os.path.exists(os.path.join(live_root, 'new-file'))
		assert _namespace_mounts(pid, live_root) == []


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_an_apply_onto_a_live_filesystem_writes_that_filesystem_before_it_lets_go(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""A target someone else mounted is only bound by the apply, and taking the bind off writes nothing: the apply asks the
	kernel (syncfs) for the filesystem it patched, while its bind is still there."""
	base, golden, target = tmp_path / 'base.img', tmp_path / 'golden.img', tmp_path / 'target.img'
	with open(str(base), 'wb') as f:
		f.truncate(64 << 20)
	_run('sgdisk', '-n1:2048:+40M', base)
	with _attached(base) as loop:
		_run('mkfs.ext4', '-q', '-F', loop + 'p1')
	shutil.copyfile(str(base), str(golden))
	shutil.copyfile(str(base), str(target))
	with _attached(golden) as loop:
		with _mounted(loop + 'p1') as root:
			with open(os.path.join(root, 'new-file'), 'w') as f:
				f.write('new')
	patch = str(tmp_path / 'patch.img')
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(golden)], [str(base)], patch, mount_points, loop_devices, max_workers=1) == patch
	flushed = []
	real_syncfs = hpcp_mod._syncfs
	with _attached(target) as loop:
		with _mounted(loop + 'p1') as live_root:
			def spy(path):
				flushed.append((os.path.ismount(path), os.stat(path).st_dev == os.stat(live_root).st_dev))
				real_syncfs(path)
			monkeypatch.setattr(hpcp_mod, '_syncfs', spy)
			assert _apply(hpcp_mod, patch, loop)['failed'] == 0
			assert os.path.exists(os.path.join(live_root, 'new-file'))
	assert flushed == [(True, True)]


def test_clean_up_takes_the_last_mount_off_first(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	calls = []
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda argv, **kwargs: calls.append(argv) or [])
	monkeypatch.setattr(hpcp_mod, '_is_mount_point', lambda path: False)
	mounts = [str(tmp_path / name) for name in ('first', 'second', 'third')]
	for mount in mounts:
		os.mkdir(mount)
	remaining = list(mounts)
	hpcp_mod.clean_up(remaining, [])
	assert [argv[1] for argv in calls if argv[0] == 'umount'] == mounts[::-1]
	assert remaining == [] and os.listdir(str(tmp_path)) == []


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_input_disk_image_on_a_live_partition_stays_out_of_the_patch(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""/root/golden-v1.img on the golden's live root must not become an A row installed on every node."""
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new, label=None, raw=False, mbr=False, gpt_name=None)
	with _attached(new) as loop:
		with _mounted(loop + 'p3') as live_root:
			inside = os.path.join(live_root, 'root', 'golden-v1.img')
			os.makedirs(os.path.dirname(inside))
			_run('cp', '--sparse=always', old, inside)
			with _session(hpcp_mod) as (mount_points, loop_devices):
				assert hpcp_mod.process_get_disk_diff_image([loop], [inside], out, mount_points, loop_devices, max_workers=1) == out
	_, part3 = _read_part3_patch(hpcp_mod, out)
	paths = {row.path for row in part3}
	assert 'root/golden-v1.img' not in paths
	assert 'root/' in paths and ('M', 'etc/os-release') in {(row.op, row.path) for row in part3}


def _mount_entry(mount_point, root='/', devnum=(8, 3), source='/dev/sda3'):
	return {'mount_point': mount_point, 'root': root, 'devnum': devnum, 'source': source, 'fstype': 'btrfs',
		'options': ['rw'], 'super_options': ['rw']}


@pytest.mark.parametrize('own_root, live, paths, expected', [
	# Fedora: subvolume /root mounted at /, hpcp's own mount shows the top level.
	('/', [('/', '/root')], ['/nx/golden-v1.img', '/nx/tmp/tmpab'], {'/root/nx/golden-v1.img', '/root/nx/tmp/tmpab'}),
	# hpcp's own mount shows subvolume /root itself (a default subvolume set to it).
	('/root', [('/', '/root')], ['/nx/golden-v1.img'], {'/nx/golden-v1.img'}),
	# A bind of a subdirectory; a path outside every live mount of the device maps to nothing.
	('/', [('/nx-srv', '/data')], ['/nx-srv/x.img', '/nx-elsewhere/y.img'], {'/data/x.img'}),
	# The whole filesystem live (the case before 9.72).
	('/', [('/nx-live', '/')], ['/nx-live/a.img'], {'/a.img'}),
	# A live path outside what hpcp's own mount shows.
	('/home', [('/', '/root')], ['/nx/x.img'], set()),
	# Review Focus 3: this run's own temp mount of the same device is no live mount to map through.
	('/', [('/nx-run/tmpzz', '/')], ['/nx-run/tmpzz', '/nx-run/tmpzz/a.img'], set()),
])
def test_live_excludes_map_paths_through_mount_roots(hpcp_mod, monkeypatch, own_root, live, paths, expected):
	"""Spec Part 1 item 2: a path below a live mount M showing root R is R + its path below M in the filesystem's own
	terms; it is excluded relative to the root hpcp's own mount shows. Paths are under /nx* (nonexistent), so
	realpath leaves them as they are."""
	import glob as _glob
	own = '/nx-own'
	entries = ([_mount_entry(own, own_root)] + [_mount_entry(point, root) for point, root in live]
		+ [_mount_entry('/nx-other', '/', devnum=(7, 1), source='/dev/loop1')])
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (8, 3))
	assert hpcp_mod._live_excludes(own, '/dev/sda3', paths, entries) == {_glob.escape(path) for path in expected}


def test_live_excludes_maps_a_path_through_the_bind_that_holds_it(hpcp_mod, monkeypatch):
	"""D live whole at /nx-d and D:/a bound at /nx-d/b: the image under the bind is D:/a/golden.img only; D:/b/golden.img
	(a shadowed, real file) is not it."""
	import glob as _glob
	entries = [_mount_entry('/nx-own'), _mount_entry('/nx-d'), _mount_entry('/nx-d/b', '/a')]
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (8, 3))
	assert hpcp_mod._live_excludes('/nx-own', '/dev/sda3', ['/nx-d/b/golden.img'], entries) == {_glob.escape('/a/golden.img')}


def test_live_excludes_ignores_a_path_held_by_another_devices_mount(hpcp_mod, monkeypatch):
	"""D live at /nx-root with another device mounted at /nx-root/srv/images: an image there is not on D."""
	entries = [_mount_entry('/nx-own'), _mount_entry('/nx-root'),
		_mount_entry('/nx-root/srv/images', devnum=(7, 1), source='/dev/loop1')]
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (8, 3))
	assert hpcp_mod._live_excludes('/nx-own', '/dev/sda3', ['/nx-root/srv/images/golden.img'], entries) == set()


def test_live_excludes_without_an_own_mount_entry_is_empty(hpcp_mod, monkeypatch):
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (8, 3))
	assert hpcp_mod._live_excludes('/nx-not-mounted', '/dev/sda3', ['/nx/a.img'], [_mount_entry('/', '/root')]) == set()


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.skipif(shutil.which('mkfs.btrfs') is None or shutil.which('btrfs') is None, reason='needs btrfs-progs')
def test_input_disk_image_under_a_live_btrfs_subvolume_stays_out_of_the_patch(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Spec Part 1 item 2: a Fedora-style root (btrfs subvolume 'root' mounted live) holding the old golden image and
	this run's temp directories: none of them lands in the patch."""
	if not hpcp_mod._btrfs_temp_fsid_supported():
		pytest.skip('mounting the old copy next to the live one (same fsid) needs btrfs temp_fsid (kernel 6.7+)')
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	with open(str(old), 'wb') as f:
		f.truncate(320 << 20)
	_run('sgdisk', '-n1:2048:+300M', '-t1:8300', '-c1:root', old)
	with _attached(old) as loop:
		_run('mkfs.btrfs', '-q', '-f', loop + 'p1')
		with _mounted(loop + 'p1') as top:
			_run('btrfs', 'subvolume', 'create', os.path.join(top, 'root'))
			_write(os.path.join(top, 'root', 'etc', 'os-release'), b'v1')
	shutil.copyfile(str(old), str(new))
	with _attached(new) as loop:
		with _mounted(loop + 'p1', options='subvol=root') as live_root:
			_write(os.path.join(live_root, 'etc', 'os-release'), b'v2')
			inside = os.path.join(live_root, 'root', 'golden-v1.img')
			os.makedirs(os.path.dirname(inside))
			_run('cp', '--sparse=always', old, inside)
			temp_dir = os.path.join(live_root, 'tmp')
			os.makedirs(temp_dir)
			monkeypatch.setattr(tempfile, 'tempdir', temp_dir)
			with _session(hpcp_mod) as (mount_points, loop_devices):
				assert hpcp_mod.process_get_disk_diff_image([loop], [inside], out, mount_points, loop_devices, max_workers=1) == out
			monkeypatch.setattr(tempfile, 'tempdir', None)
	_, part1 = _read_part3_patch(hpcp_mod, out, section='part1')
	paths = {row.path for row in part1}
	assert ('M', 'root/etc/os-release') in {(row.op, row.path) for row in part1}
	assert 'root/root/golden-v1.img' not in paths
	assert [path for path in paths if path.startswith('root/tmp/') and path != 'root/tmp/'] == []


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_disk_patch_exclude_patterns_are_rooted_in_each_partition(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Spec Part 1: '/var/log/*' applies to the root partition, '/EFI/x/*' to the ESP, and '*/tmp/*' to tmp/ inside a
	partition only (it used to match the temporary mount path and exclude every partition)."""
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new, label=None, raw=False, mbr=False, gpt_name=None)
	with _attached(new) as loop:
		with _mounted(loop + 'p3') as root:
			_write(os.path.join(root, 'var', 'log', 'syslog'), b'noise')
			_write(os.path.join(root, 'tmp', 'scratch'), b'scratch')
		with _mounted(loop + 'p1') as esp:
			_write(os.path.join(esp, 'EFI', 'x', 'skip.efi'), b'skip')
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(new)], [str(old)], out, mount_points, loop_devices,
			exclude=frozenset(['/var/log/*', '/EFI/x/*', '*/tmp/*']), max_workers=1) == out
	_, part3 = _read_part3_patch(hpcp_mod, out)
	_, part1 = _read_part3_patch(hpcp_mod, out, section='part1')
	paths3, paths1 = {row.path for row in part3}, {row.path for row in part1}
	assert 'var/log/' in paths3 and 'var/log/syslog' not in paths3
	assert 'tmp/' in paths3 and 'tmp/scratch' not in paths3
	assert ('M', 'etc/os-release') in {(row.op, row.path) for row in part3}
	assert 'EFI/x/' in paths1 and 'EFI/x/skip.efi' not in paths1
	assert any(path.endswith('grubx64.efi') for path in paths1)


def test_unmountable_filesystem_is_compared_as_raw_with_a_warning(tmp_path, hpcp_mod, monkeypatch, capsys):
	new, old, out = _fake_disk_paths(tmp_path)
	device = '/dev/none'
	parts = {1: _part(number=1, device=device, fs_type='ext4')}
	layout = _layout(parts)
	monkeypatch.setattr(hpcp_mod, '_attach_disk', lambda path, ro, loops: path)
	monkeypatch.setattr(hpcp_mod, 'read_disk_layout', lambda disk, name=None, **kwargs: layout)
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda: [])
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda *a: None)
	monkeypatch.setattr(hpcp_mod, '_hash_area', lambda *a: 'h')
	monkeypatch.setattr(hpcp_mod, '_swap_devices', lambda: set())
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (7, 0))
	monkeypatch.setattr(hpcp_mod, '_partition_in_use', lambda device, devnum, entries, swaps: '')
	assert hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1) is None
	assert 'partition 1 (ext4) could not be mounted on the new and old side; comparing it as a raw area' in capsys.readouterr().err


def _fake_disk_paths(tmp_path):
	"""(new disk, old disk, patch output) under tmp_path for stubbed generations: a stub that regresses can create or
	mount something only there, never under a real directory such as /x."""
	return str(tmp_path / 'new.img'), str(tmp_path / 'old.img'), str(tmp_path / 'out.img')


def _fake_generation(hpcp_mod, monkeypatch, tmp_path, new_parts, old_parts, in_use=None):
	"""Stub the disk side of process_get_disk_diff_image for the disks of _fake_disk_paths(tmp_path).

	Raw areas hash to their device path (so old and new always differ); returns the list of
	hashed devices. in_use maps a partition device to _partition_in_use's answer.
	"""
	new, old, _ = _fake_disk_paths(tmp_path)
	layouts = {new: _layout(new_parts), old: _layout(old_parts)}
	monkeypatch.setattr(hpcp_mod, '_attach_disk', lambda path, ro, loops: path)
	monkeypatch.setattr(hpcp_mod, 'read_disk_layout', lambda disk, name=None, **kwargs: layouts[disk])
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda: [])
	monkeypatch.setattr(hpcp_mod, '_swap_devices', lambda: set())
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (7, 0))
	monkeypatch.setattr(hpcp_mod, '_partition_in_use', lambda device, devnum, entries, swaps: (in_use or {}).get(device, ''))
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda *a: None)
	def must_not_build(*args, **kwargs):
		raise AssertionError('a stubbed generation must not create a patch image')
	monkeypatch.setattr(hpcp_mod, '_claim_volume_names', must_not_build)
	monkeypatch.setattr(hpcp_mod, 'create_image', must_not_build)
	hashed = []
	monkeypatch.setattr(hpcp_mod, '_hash_area', lambda path, offset=0, length=None: hashed.append(path) or path)
	return hashed


@pytest.mark.parametrize('busy, side', [('/dev/new2', 'new'), ('/dev/old2', 'old')])
def test_in_use_raw_area_is_refused_before_anything_is_hashed(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, busy, side):
	"""An LVM PV holding the live root would be hashed and copied in full, then fail as changed."""
	new_parts = {2: _part(fs_type='', size=1 << 20, device='/dev/new2'), 4: _part(fs_type='swap', device='/dev/new4')}
	old_parts = {2: _part(fs_type='', size=1 << 20, device='/dev/old2'), 4: _part(fs_type='swap', device='/dev/old4')}
	new, old, out = _fake_disk_paths(tmp_path)
	disk = {'new': new, 'old': old}[side]
	hashed = _fake_generation(hpcp_mod, monkeypatch, tmp_path, new_parts, old_parts, in_use={busy: 'held by another device'})
	with pytest.raises(RuntimeError, match=rf'^Disk in use: partition 2 of {re.escape(disk)} is held by another device; a raw area cannot be copied while it is in use'):
		hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1)
	assert hashed == []


def test_active_swap_and_unchanged_raw_areas_are_not_refused(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Swap is identity-only, so an active swap partition never blocks generation."""
	new_parts = {4: _part(fs_type='swap', device='/dev/new4')}
	old_parts = {4: _part(fs_type='swap', device='/dev/old4')}
	new, old, out = _fake_disk_paths(tmp_path)
	_fake_generation(hpcp_mod, monkeypatch, tmp_path, new_parts, old_parts, in_use={'/dev/new4': 'active swap', '/dev/old4': 'active swap'})
	monkeypatch.setattr(hpcp_mod, '_hash_area', lambda *a, **k: 'same')
	assert hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1) is None


def test_unmountable_in_use_filesystem_is_refused_as_a_raw_area(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	new_parts = {1: _part(fs_type='ext4', device='/dev/new1')}
	old_parts = {1: _part(fs_type='ext4', device='/dev/old1')}
	new, old, out = _fake_disk_paths(tmp_path)
	hashed = _fake_generation(hpcp_mod, monkeypatch, tmp_path, new_parts, old_parts, in_use={'/dev/new1': 'held by another device'})
	with pytest.raises(RuntimeError, match=rf'^Disk in use: partition 1 of {re.escape(new)} is held by another device'):
		hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1)
	assert hashed == []


def test_raw_area_too_large_for_one_volume_suggests_a_dis_that_passes(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	"""The suggested -dis is a whole number of MiB the -dis parser reads back, and it is large enough."""
	size = (1 << 30) + 12345 * 512
	new, old, out = _fake_disk_paths(tmp_path)
	hashed = _fake_generation(hpcp_mod, monkeypatch, tmp_path, {2: _part(fs_type='', size=size, device='/dev/new2')},
		{2: _part(fs_type='', size=size, device='/dev/old2')})
	with pytest.raises(RuntimeError, match=r'must fit in one patch volume') as error:
		hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1, dest_image_size=256 << 20)
	match = re.search(r'use -dis (\d+)MiB or larger$', str(error.value))
	assert match, str(error.value)
	suggested = hpcp_mod.format_bytes(f'{match.group(1)}MiB', to_int=True)
	assert suggested == int(match.group(1)) << 20
	count, volume_size = hpcp_mod._plan_dest_images(size + 440, suggested)
	assert count == 1 or size <= hpcp_mod._volume_room(volume_size)
	# One MiB less would not always do: the suggestion is rounded up, never down.
	assert hpcp_mod._volume_room(hpcp_mod._align_up(suggested - (1 << 20))) < size
	# The refusal comes right after the raw hashes, before the change summary is printed or any volume is created.
	assert 'Disk changes:' not in capsys.readouterr().out
	assert '/dev/new2' in hashed


def test_raw_areas_are_stored_before_section_payloads_largest_first(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Section payloads fill the first volume first; a large raw area stored after them could fail to fit late."""
	parts = lambda side: {1: _part(fs_type='vfat', device=f'/dev/{side}1'), 2: _part(fs_type='', size=1 << 20, device=f'/dev/{side}2'),
		5: _part(fs_type='', size=4 << 20, device=f'/dev/{side}5')}
	new, old, _ = _fake_disk_paths(tmp_path)
	_fake_generation(hpcp_mod, monkeypatch, tmp_path, parts('new'), parts('old'))
	calls = []
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: str(tmp_path / device[5:]) + os.sep)
	monkeypatch.setattr(hpcp_mod, '_release_mount', lambda mount_point, mount_points: None)
	monkeypatch.setattr(hpcp_mod, '_live_mount', lambda *args: (None, False))
	monkeypatch.setattr(hpcp_mod, '_partition_changes', lambda *args, **kwargs: _one_row(hpcp_mod))
	monkeypatch.setattr(hpcp_mod, '_claim_volume_names', lambda output, count: [output])
	monkeypatch.setattr(hpcp_mod, 'create_image', lambda *args, **kwargs: [str(tmp_path / 'vol')])
	monkeypatch.setattr(hpcp_mod, '_build_payload', lambda rows, new_root, roots, *args, **kwargs: calls.append(('payload', new_root)))
	monkeypatch.setattr(hpcp_mod, '_store_raw', lambda roots, raw_file, device, size, new_sha: calls.append(('raw', raw_file)))
	monkeypatch.setattr(hpcp_mod, 'write_disk_patch_metadata', lambda *args: calls.append(('metadata',)))
	monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
	out = str(tmp_path / 'patch.img')
	assert hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1) == out
	assert calls == [('raw', 'raw/part5.img'), ('raw', 'raw/part2.img'), ('raw', 'raw/mbr-bootcode.bin'),
		('payload', str(tmp_path / 'new1') + os.sep), ('metadata',)]


def test_disk_generation_passes_each_sections_scan_to_its_payload(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Each section's compute_changes scan reaches that section's _build_payload (Spec Part 3 item 4)."""
	parts = lambda side: {1: _part(fs_type='vfat', device=f'/dev/{side}1'), 3: _part(fs_type='ext4', device=f'/dev/{side}3')}
	_fake_generation(hpcp_mod, monkeypatch, tmp_path, parts('new'), parts('old'))
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: str(tmp_path / device[5:]) + os.sep)
	monkeypatch.setattr(hpcp_mod, '_release_mount', lambda mount_point, mount_points: None)
	monkeypatch.setattr(hpcp_mod, '_live_mount', lambda *args: (None, False))
	def changes(new_root, *args, scan=None, **kwargs):
		scan['marker'] = new_root
		return _one_row(hpcp_mod)
	monkeypatch.setattr(hpcp_mod, '_partition_changes', changes)
	monkeypatch.setattr(hpcp_mod, '_claim_volume_names', lambda output, count: [output])
	monkeypatch.setattr(hpcp_mod, 'create_image', lambda *args, **kwargs: [str(tmp_path / 'vol')])
	seen = []
	monkeypatch.setattr(hpcp_mod, '_build_payload', lambda rows, new_root, roots, *args, **kwargs: seen.append((new_root, kwargs['scan']['marker'])))
	monkeypatch.setattr(hpcp_mod, '_store_raw', lambda *args: None)
	monkeypatch.setattr(hpcp_mod, 'write_disk_patch_metadata', lambda *args: None)
	monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
	new, old, out = _fake_disk_paths(tmp_path)
	assert hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1) == out
	assert seen == [(root, root) for root in (str(tmp_path / 'new1') + os.sep, str(tmp_path / 'new3') + os.sep)]


@pytest.mark.parametrize('listed, failed', [('new1', 'old'), ('live1', 'new and old')], ids=['the-first-again', 'the-mounted-one'])
def test_a_btrfs_mounted_twice_as_one_filesystem_is_not_taken_for_the_other_disk(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, listed, failed):
	"""Two disks whose btrfs has one UUID: Linux 6.1 mostly refuses the second mount, and 2 times in 6 showed the first
	filesystem again: 10.05 said 'No differences' of two disks that differ. Or both show a btrfs with their UUID that is mounted here.
	sysfs stands for the kernel's list of the devices of the mounted filesystem (listed), one directory for both mounts."""
	parts = lambda side: {1: _part(fs_type='btrfs', device=f'/dev/{side}1')}
	new, old, out = _fake_disk_paths(tmp_path)
	_fake_generation(hpcp_mod, monkeypatch, tmp_path, parts('new'), parts('old'))
	monkeypatch.setattr(hpcp_mod, '_BTRFS_SYSFS', str(tmp_path / 'sys'), raising=False)
	monkeypatch.setattr(hpcp_mod, '_btrfs_temp_fsid_supported', lambda: False)
	(tmp_path / 'sys' / 'F1' / 'devices' / listed).mkdir(parents=True)
	released = []
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: str(tmp_path) + os.sep)
	monkeypatch.setattr(hpcp_mod, '_release_mount', lambda mount_point, mount_points: released.append(mount_point))
	monkeypatch.setattr(hpcp_mod, '_partition_changes', lambda *args, **kwargs: pytest.fail('compared with itself'))
	monkeypatch.setattr(hpcp_mod, '_hash_area', lambda *a: 'h')
	assert hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1) is None
	assert f'partition 1 (btrfs) could not be mounted on the {failed} side; comparing it as a raw area' in capsys.readouterr().err
	assert released == [str(tmp_path) + os.sep] * 2


@pytest.mark.parametrize('fs_type, new_shows, old_shows, warned', [('btrfs', '/@', '/@', True), ('btrfs', '/', '/@', True), ('btrfs', '/', '/', False),
	('ext4', '/', '/', False)])
def test_disk_generation_says_that_it_compares_one_subvolume_of_a_btrfs(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, fs_type,
		new_shows, old_shows, warned):
	"""openSUSE's default subvolume is the root filesystem's, with /home and /var beside it: a patch left out what changed there
	without a word. The mount table says which one is shown, so no btrfs program has to be there."""
	parts = lambda side: {1: _part(fs_type=fs_type, device=f'/dev/{side}1')}
	_fake_generation(hpcp_mod, monkeypatch, tmp_path, parts('new'), parts('old'))
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: device[5:] + os.sep)
	monkeypatch.setattr(hpcp_mod, '_release_mount', lambda mount_point, mount_points: None)
	monkeypatch.setattr(hpcp_mod, '_partition_changes', lambda *args, **kwargs: [])
	monkeypatch.setattr(hpcp_mod, '_hash_area', lambda *a: 'h')
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda *args: [{'mount_point': os.path.realpath(name), 'root': root, 'fstype': fs_type}
		for name, root in (('new1', new_shows), ('old1', old_shows))])
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: pytest.fail('asked %s' % command))
	new, old, out = _fake_disk_paths(tmp_path)
	assert hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1) is None
	assert ('Warning: partition 1 (btrfs) is compared from the subvolume' in capsys.readouterr().err) is warned
	assert hpcp_mod.ERRORS == []


@pytest.mark.parametrize('fs_type, expected', [
	# Names are compared by exact case in every section: a case-only rename is a D + A pair.
	# FAT, NTFS: content only.
	('vfat', {('M', 'changed.txt')} | {('D', 'Docs/'), ('D', 'Docs/readme.txt'), ('A', 'DOCS/'), ('A', 'DOCS/readme.txt')}),
	('ntfs', {('M', 'changed.txt')} | {('D', 'Docs/'), ('D', 'Docs/readme.txt'), ('A', 'DOCS/'), ('A', 'DOCS/readme.txt')}),
	('ntfs3', {('M', 'changed.txt')} | {('D', 'Docs/'), ('D', 'Docs/readme.txt'), ('A', 'DOCS/'), ('A', 'DOCS/readme.txt')}),
	# HFS+ keeps modes on disk, so a chmod is a change.
	('hfsplus', {('M', 'changed.txt'), ('M', 'tool.sh')} | {('D', 'Docs/'), ('D', 'Docs/readme.txt'), ('A', 'DOCS/'), ('A', 'DOCS/readme.txt')}),
])
def test_generation_classifies_sections_by_filesystem_type(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, fs_type, expected):
	hpcp_mod.HASH_SIZE = 65536
	new, old = tmp_path / 'new1', tmp_path / 'old1'
	_write(old / 'Docs' / 'readme.txt', 'same')
	_write(new / 'DOCS' / 'readme.txt', 'same')
	_write(old / 'changed.txt', 'old')
	_write(new / 'changed.txt', 'new content')
	for tree, mode in ((old, 0o644), (new, 0o755)):
		os.chmod(_write(tree / 'tool.sh', 'run'), mode)
	parts = lambda side: {1: _part(fs_type=fs_type, device=f'/dev/{side}1')}
	new, old, _ = _fake_disk_paths(tmp_path)
	_fake_generation(hpcp_mod, monkeypatch, tmp_path, parts('new'), parts('old'))
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: str(tmp_path / device[5:]) + os.sep)
	monkeypatch.setattr(hpcp_mod, '_release_mount', lambda mount_point, mount_points: None)
	monkeypatch.setattr(hpcp_mod, '_live_mount', lambda *args: (None, False))
	monkeypatch.setattr(hpcp_mod, '_claim_volume_names', lambda output, count: [output])
	monkeypatch.setattr(hpcp_mod, 'create_image', lambda *args, **kwargs: [str(tmp_path / 'vol')])
	sections = []
	monkeypatch.setattr(hpcp_mod, '_build_payload', lambda rows, new_root, roots, *args, **kwargs: sections.append({(row.op, row.path) for row in rows}))
	monkeypatch.setattr(hpcp_mod, '_store_raw', lambda *args: None)
	monkeypatch.setattr(hpcp_mod, 'write_disk_patch_metadata', lambda *args: None)
	monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
	out = str(tmp_path / 'patch.img')
	assert hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], max_workers=1) == out
	assert sections == [expected]


@pytest.mark.parametrize('fs_type', ['vfat', 'exfat', 'hfsplus', 'ntfs', 'ext4'])
def test_case_only_rename_rows_pass_the_disk_patch_checks(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, fs_type):
	"""A delete of EFI/BOOT/x.efi and an add of EFI/Boot/x.efi is an ordinary case-only rename: no refusal before the
	target is opened, whatever the section's filesystem."""
	rows = [_patch_row(hpcp_mod, 'D', 'EFI/BOOT/x.efi'), _patch_row(hpcp_mod, 'A', 'EFI/Boot/x.efi')]
	volume, _ = _hand_made_disk_patch(hpcp_mod, tmp_path, monkeypatch, sections=[('part1', rows)], kinds={1: ('fs', fs_type, 32 << 20)})
	with pytest.raises(AssertionError, match='the target was opened before the patch was checked'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])


def test_generation_pairs_names_by_exact_case_in_every_section(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""A case-only rename is a delete plus an add, for content-only (FAT) and POSIX sections alike."""
	hpcp_mod.HASH_SIZE = 65536
	new, base = tmp_path / 'new', tmp_path / 'base'
	_write(base / 'EFI' / 'BOOT' / 'bootx64.efi', 'shim')
	_write(new / 'EFI' / 'Boot' / 'BOOTX64.EFI', 'shim')
	for metadata in (True, False):
		rows = hpcp_mod._partition_changes(str(new), str(base), [], [], None, False, 1, False, metadata=metadata)
		assert {(row.op, row.path) for row in rows} == {('D', 'EFI/BOOT/'), ('D', 'EFI/BOOT/bootx64.efi'),
			('A', 'EFI/Boot/'), ('A', 'EFI/Boot/BOOTX64.EFI')}


def test_spelled_on_disk_reads_the_targets_own_spelling(tmp_path, hpcp_mod):
	_write(tmp_path / 'EFI' / 'Boot' / 'BOOTX64.EFI', 'x')
	listings = {}
	assert hpcp_mod._spelled_on_disk(str(tmp_path), 'efi/BOOT/bootx64.efi', listings) == 'EFI/Boot/BOOTX64.EFI'
	assert hpcp_mod._spelled_on_disk(str(tmp_path), 'EFI/missing', listings) is None


def _spelling_rows(hpcp_mod, target, vol):
	state = hpcp_mod.get_entry_state
	R = hpcp_mod.ChangeRow
	return [R('D', 'EFI/BOOT/x.efi', state(str(target / 'EFI' / 'BOOT' / 'x.efi')), '-'),
		R('A', 'EFI/Boot/x.efi', '-', state(str(vol / 'EFI' / 'Boot' / 'x.efi')))]


def _spelling_actions(hpcp_mod, rows, target, case_insensitive):
	checks = hpcp_mod.check_patch_target(rows, str(target), case_insensitive=case_insensitive)
	return {check.row.path: (check.action, check.reason) for check in checks}


def test_case_insensitive_planning_writes_where_a_differently_spelled_name_is_deleted(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""On FAT the add of EFI/Boot/x.efi finds the old file under the other spelling. When the target agrees (the
	A name is missing, or is the very entry the D row removes), the delete removes that name first, so the add
	counts as absent: a write, not an 'already exists' conflict."""
	hpcp_mod.HASH_SIZE = 65536
	vol = tmp_path / 'vol'
	_write(vol / 'EFI' / 'Boot' / 'x.efi', 'new content')
	missing = tmp_path / 'missing'
	_write(missing / 'EFI' / 'BOOT' / 'x.efi', 'old')
	aliased = tmp_path / 'aliased'
	_write(aliased / 'EFI' / 'BOOT' / 'x.efi', 'old')
	if not folds_case(aliased):  # a case-insensitive filesystem (macOS's APFS) finds EFI/Boot/x.efi itself
		os.makedirs(str(aliased / 'EFI' / 'Boot'))
		os.link(str(aliased / 'EFI' / 'BOOT' / 'x.efi'), str(aliased / 'EFI' / 'Boot' / 'x.efi'))
	for target in (missing, aliased):
		rows = _spelling_rows(hpcp_mod, target, vol)
		assert _spelling_actions(hpcp_mod, rows, target, True) == {'EFI/BOOT/x.efi': ('apply', ''), 'EFI/Boot/x.efi': ('apply', '')}
	rows = _spelling_rows(hpcp_mod, missing, vol)
	assert _spelling_actions(hpcp_mod, rows, aliased, False)['EFI/Boot/x.efi'] == ('conflict', 'already exists on target')


def test_fold_equal_names_the_filesystem_keeps_apart_are_not_treated_as_removed(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""The fold may equate names the kernel keeps distinct (iocharset=utf8, exFAT upcase tables). A D row on one
	must not make a locally modified, distinct entry on the other count as absent."""
	hpcp_mod.HASH_SIZE = 65536
	skip_unless_apart(tmp_path, ('BOOT', 'Boot'))
	target, vol = tmp_path / 'target', tmp_path / 'vol'
	_write(target / 'EFI' / 'BOOT' / 'x.efi', 'old')
	_write(target / 'EFI' / 'Boot' / 'x.efi', 'locally modified')
	_write(vol / 'EFI' / 'Boot' / 'x.efi', 'new content')
	rows = _spelling_rows(hpcp_mod, target, vol)
	assert _spelling_actions(hpcp_mod, rows, target, True) == {'EFI/BOOT/x.efi': ('apply', ''),
		'EFI/Boot/x.efi': ('conflict', 'already exists on target')}


def test_spelled_on_disk_prefers_the_exact_component(tmp_path, hpcp_mod):
	skip_unless_apart(tmp_path, ('BOOT', 'Boot'))
	for name in ('BOOT', 'Boot', 'boot'):
		_write(tmp_path / 'EFI' / name / 'x.efi', name)
	for _ in range(5):
		assert hpcp_mod._spelled_on_disk(str(tmp_path), 'EFI/Boot/x.efi', {}) == 'EFI/Boot/x.efi'
		assert hpcp_mod._spelled_on_disk(str(tmp_path), 'EFI/BOOT', {}) == 'EFI/BOOT'


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.parametrize('new_content', [True, False])
def test_case_only_rename_under_a_parent_the_node_spells_differently_applies_once(tmp_path, hpcp_mod, reset_hpcp_globals, new_content):
	"""A 9.67 node keeps EFI/BOOT while the golden spells EFI/Boot. D EFI/Boot/grubx64.efi + A EFI/Boot/GRUBX64.EFI
	renames only the file: the run applies, and a re-run sees it done (both rows skipped) however the node spells the parent."""
	hpcp_mod.HASH_SIZE = 65536
	image, vol = tmp_path / 'esp.img', tmp_path / 'vol'
	with open(str(image), 'wb') as f:
		f.truncate(32 << 20)
	_run('mkfs.vfat', str(image))
	with _mounted(str(image)) as root:
		_write(os.path.join(root, 'EFI', 'BOOT', 'grubx64.efi'), 'old-binary')
		state = hpcp_mod.get_entry_state
		old = state(os.path.join(root, 'EFI', 'BOOT', 'grubx64.efi'))
		_write(vol / 'EFI' / 'Boot' / 'GRUBX64.EFI', 'new-binary' if new_content else 'old-binary')
		R = hpcp_mod.ChangeRow
		rows = [R('D', 'EFI/Boot/grubx64.efi', old, '-'), R('A', 'EFI/Boot/GRUBX64.EFI', '-', state(str(vol / 'EFI' / 'Boot' / 'GRUBX64.EFI')))]

		def run():
			plan = hpcp_mod._plan_section('part1', rows, [str(vol)], root, True, False, 1, metadata=False, case_insensitive=True)
			actions = [check.action for check in plan.checks]
			return actions, hpcp_mod._apply_section(plan, 1, False, False, True)

		actions, summary = run()
		assert actions == ['apply', 'apply'] and summary['failed'] == 0 and (summary['deleted'], summary['added']) == (1, 1)
		with open(os.path.join(root, 'EFI', 'BOOT', 'GRUBX64.EFI'), 'rb') as f:
			assert f.read() == (b'new-binary' if new_content else b'old-binary')
		actions, summary = run()
		assert actions == ['skip', 'skip'] and summary['failed'] == 0 and (summary['deleted'], summary['added'], summary['modified']) == (0, 0, 0)
	assert hpcp_mod.ERRORS == []


def test_hfsx_is_case_sensitive(tmp_path, hpcp_mod, monkeypatch):
	device = tmp_path / 'hfs.img'
	device.write_bytes(b'\0' * 1024 + b'HX' + b'\0' * 510)
	assert hpcp_mod._is_hfsx(str(device)) is True
	device.write_bytes(b'\0' * 1024 + b'H+' + b'\0' * 510)
	assert hpcp_mod._is_hfsx(str(device)) is False
	assert hpcp_mod._is_hfsx(str(tmp_path / 'missing')) is False
	monkeypatch.setattr(hpcp_mod, '_is_hfsx', lambda device: device == '/dev/hfsx')
	assert hpcp_mod._has_case_insensitive_names('hfsplus', '/dev/hfsx') is False
	assert hpcp_mod._has_case_insensitive_names('hfsplus', '/dev/hfsplus') is True
	assert hpcp_mod._has_case_insensitive_names('hfsplus') is True
	assert hpcp_mod._has_case_insensitive_names('vfat', '/dev/hfsx') is True
	assert hpcp_mod._has_case_insensitive_names('ext4', '/dev/hfsx') is False


def test_hfsx_header_is_read_only_from_a_device_node(tmp_path, hpcp_mod, monkeypatch):
	"""Final review M4: a mount source such as 'none' is not a path; opening it would read a file of that name in the
	working directory."""
	monkeypatch.chdir(str(tmp_path))
	(tmp_path / 'none').write_bytes(b'\0' * 1024 + b'HX' + b'\0' * 510)
	assert hpcp_mod._has_case_insensitive_names('hfsplus', 'none') is True
	assert hpcp_mod._has_case_insensitive_names('hfsplus', str(tmp_path / 'none')) is True


@pytest.mark.skipif(shutil.which('mkfs.hfsplus') is None, reason='needs mkfs.hfsplus')
def test_hfsx_made_by_mkfs_is_case_sensitive(tmp_path, hpcp_mod):
	for flags, hfsx in (([], False), (['-s'], True)):
		image = tmp_path / f'hfs{len(flags)}.img'
		with open(str(image), 'wb') as f:
			f.truncate(32 << 20)
		subprocess.run(['mkfs.hfsplus'] + flags + [str(image)], check=True, stdout=subprocess.DEVNULL)
		assert hpcp_mod._is_hfsx(str(image)) is hfsx


@pytest.mark.parametrize('fs_type, metadata, case_insensitive', [('vfat', False, True), ('exfat', False, True), ('ntfs', False, False),
	('hfsplus', True, True), ('ext4', True, False)])
def test_disk_apply_plans_each_section_by_filesystem_class(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, fs_type, metadata, case_insensitive):
	volume, layout = _hand_made_disk_patch(hpcp_mod, tmp_path, monkeypatch, sections=[('part1', _one_row(hpcp_mod))],
		kinds={1: ('fs', fs_type, 32 << 20)}, open_target=True)
	target_root = tmp_path / 'target'
	target_root.mkdir()
	monkeypatch.setattr(hpcp_mod, '_refuse_if_image_in_use', lambda image: None)
	monkeypatch.setattr(hpcp_mod, '_attach_disk', lambda path, ro, loops: '/dev/fake')
	monkeypatch.setattr(hpcp_mod, '_partition_table_type', lambda device: 'gpt')
	monkeypatch.setattr(hpcp_mod, 'read_disk_layout', lambda disk, name=None, **kwargs: layout)
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda: [])
	monkeypatch.setattr(hpcp_mod, '_swap_devices', lambda: set())
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (7, 0))
	monkeypatch.setattr(hpcp_mod, '_partition_in_use', lambda device, devnum, entries, swaps: '')
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: str(target_root) + os.sep)
	planned = []
	class Planned(Exception):
		pass
	def stop(plans, force, extra_lines=()):
		planned.extend(plans)
		raise Planned()
	monkeypatch.setattr(hpcp_mod, '_preflight_section', lambda plan: stop([plan], False))
	with pytest.raises(Planned):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert [(plan.name, plan.metadata, plan.case_insensitive) for plan in planned] == [('part1', metadata, case_insensitive)]


def _cross_section_disk_patch(hpcp_mod, tmp_path, monkeypatch, delete_in, payload=True):
	"""Part1's filesystem shows inside part3's at m (faked mounts), and part3 holds y -> m/x. One section deletes the
	file (x/f in part1, y/f in part3) the other skips as already present. Returns (volume, part1's root)."""
	hpcp_mod.HASH_SIZE = 65536
	root3 = tmp_path / 'part3-root'
	root1 = root3 / 'm'
	_write(root1 / 'x' / 'f', 'moved')
	os.symlink(os.path.join('m', 'x'), str(root3 / 'y'))
	state = hpcp_mod.get_entry_state(str(root1 / 'x' / 'f'))
	R = hpcp_mod.ChangeRow
	if delete_in == 'part3':
		sections = [('part1', [R('A', 'x/f', '-', state)]), ('part3', [R('D', 'y/f', state, '-')])]
	else:
		sections = [('part1', [R('D', 'x/f', state, '-')]), ('part3', [R('A', 'y/f', '-', state)])]
	volume, layout = _hand_made_disk_patch(hpcp_mod, tmp_path, monkeypatch, sections=sections,
		kinds={1: ('fs', 'ext4', 32 << 20), 3: ('fs', 'ext4', 40 << 20)}, open_target=True)
	for name, rows in sections:
		for row in rows:
			if row.op == 'A' and payload:
				_write(os.path.join(volume, name, row.path), 'moved')
	roots = {'/dev/fake1': str(root1) + os.sep, '/dev/fake3': str(root3) + os.sep}
	monkeypatch.setattr(hpcp_mod, '_refuse_if_image_in_use', lambda image: None)
	monkeypatch.setattr(hpcp_mod, '_attach_disk', lambda path, ro, loops: '/dev/fake')
	monkeypatch.setattr(hpcp_mod, '_partition_table_type', lambda device: 'gpt')
	monkeypatch.setattr(hpcp_mod, 'read_disk_layout', lambda disk, name=None, **kwargs: layout)
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda: [])
	monkeypatch.setattr(hpcp_mod, '_swap_devices', lambda: set())
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (7, 0))
	monkeypatch.setattr(hpcp_mod, '_partition_in_use', lambda device, devnum, entries, swaps: '')
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: roots[device])
	monkeypatch.setattr(hpcp_mod, '_settle_partitions', lambda disk, numbers, timeout=10: None)
	return volume, root1


@pytest.mark.parametrize('delete_in', ['part3', 'part1'])
def test_skipped_write_a_delete_in_another_section_took_away_is_restored(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch,
		delete_in):
	"""Final review C1, disk sections: a delete in one section removes the file the other skipped as already present;
	after every section ran, the skipped write is restored from its own section's payload, under its own root, and
	the delete, verified again, fails (a contradictory patch stays loud), stopping raw areas and identity changes."""
	volume, root1 = _cross_section_disk_patch(hpcp_mod, tmp_path, monkeypatch, delete_in)
	summary = hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	added_in = 'part1' if delete_in == 'part3' else 'part3'
	deleted = 'y/f' if delete_in == 'part3' else 'x/f'
	assert (summary['sections'][delete_in]['deleted'], summary['sections'][added_in]['restored']) == (1, 1)
	assert summary['sections'][added_in]['skipped'] == 0
	assert summary['sections'][delete_in]['failed'] == 1 and summary['failed'] == 1
	assert (root1 / 'x' / 'f').read_text() == 'moved'
	assert hpcp_mod.ERRORS[0].startswith(f'Patch verify error: D {deleted}: expected -')
	assert hpcp_mod.ERRORS[1] == (f'Patch verify error: stopping: section {delete_in} failed; raw areas, boot code and '
		'identity changes were not applied; fix the cause and re-run') and len(hpcp_mod.ERRORS) == 2


def test_failed_restore_across_sections_stops_raw_areas_and_identity(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Every section applied, but a restore after them fails (its payload is missing): like a failed section, it stops
	the raw areas, boot code and identity changes."""
	volume, root1 = _cross_section_disk_patch(hpcp_mod, tmp_path, monkeypatch, 'part3', payload=False)
	summary = hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert summary['sections']['part1']['restored'] == 1 and summary['sections']['part1']['failed'] == 1
	assert summary['failed'] == 1
	assert any(error.startswith('Incomplete patch: payload for x/f') for error in hpcp_mod.ERRORS)
	assert 'Patch verify error: stopping: section part1 failed; raw areas, boot code and identity changes were not applied; ' \
		'fix the cause and re-run' in hpcp_mod.ERRORS



def _make_patch(hpcp_mod, tmp_path, **newer):
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new, **newer)
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(new)], [str(old)], out, mount_points, loop_devices, max_workers=1) == out
	return old, new, out


def _apply(hpcp_mod, patch, target, force=False):
	with _session(hpcp_mod) as (mount_points, loop_devices):
		volume = hpcp_mod._mount_single_fs_image(patch, True, mount_points, loop_devices)
		return hpcp_mod.apply_disk_patch([volume], str(target), mount_points, loop_devices, force=force, max_workers=1)


def _no_differences(hpcp_mod, tmp_path, new, target):
	with _session(hpcp_mod) as (mount_points, loop_devices):
		return hpcp_mod.process_get_disk_diff_image([str(new)], [str(target)], str(tmp_path / 'check.img'),
			mount_points, loop_devices, max_workers=1) is None


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_disk_apply_round_trip_and_rerun(tmp_path, hpcp_mod, reset_hpcp_globals, capsys):
	"""Success criterion + Review Focus 5."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	summary = _apply(hpcp_mod, patch, target)
	assert summary['failed'] == 0 and summary['raw_written'] == 2 and summary['identity_changed'] == 2
	assert hpcp_mod.ERRORS == []
	out = capsys.readouterr().out
	assert 'Section part3:' in out and 'Disk patch summary:' in out and ', added ' in out
	assert _no_differences(hpcp_mod, tmp_path, new, target)
	again = _apply(hpcp_mod, patch, target)
	assert again['failed'] == 0 and again['raw_written'] == 0 and again['identity_changed'] == 0
	assert all(s['added'] + s['modified'] + s['deleted'] == 0 for s in again['sections'].values())


def _add_esp_file(image, rel, data):
	with _attached(image) as loop:
		with _mounted(loop + 'p1') as esp:
			_write(os.path.join(esp, rel), data)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_esp_live_mounted_with_umask_gives_content_only_rows(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""FAT modes come from mount options: the live golden's ESP (umask=0077) against an image ESP hpcp
	mounts with defaults must not make a mode-only row, and the patch must apply and verify offline."""
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new)
	with _attached(new) as loop:
		with _mounted(loop + 'p1', options='umask=0077') as esp:
			assert stat.S_IMODE(os.stat(os.path.join(esp, 'EFI', 'BOOT', 'grubx64.efi')).st_mode) == 0o700
			with _session(hpcp_mod) as (mount_points, loop_devices):
				assert hpcp_mod.process_get_disk_diff_image([loop], [str(old)], out, mount_points, loop_devices, max_workers=1) == out
	assert hpcp_mod.ERRORS == []
	_, part1 = _read_part3_patch(hpcp_mod, out, 'part1')
	assert {(row.op, row.path) for row in part1} == {('M', 'EFI/BOOT/grubx64.efi')}
	_, part3 = _read_part3_patch(hpcp_mod, out)
	assert ('M', 'etc/os-release') in {(row.op, row.path) for row in part3}
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	summary = _apply(hpcp_mod, out, target)
	assert summary['failed'] == 0 and hpcp_mod.ERRORS == []
	assert summary['sections']['part1']['modified'] == 1
	assert _no_differences(hpcp_mod, tmp_path, new, target)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_offline_patch_applies_to_an_esp_live_mounted_with_umask(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""An offline-generated patch (ESP modes 0755) against a node whose ESP is live at umask=0077:
	no conflict for content the patch expects, no prompt without a tty, content applied and verified."""
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new, label=None, raw=False, mbr=False, gpt_name=None)
	_add_esp_file(new, 'EFI/vendor/shim.efi', b'shim')
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(new)], [str(old)], out, mount_points, loop_devices, max_workers=1) == out
	_, part1 = _read_part3_patch(hpcp_mod, out, 'part1')
	assert {(row.op, row.path) for row in part1} == {('M', 'EFI/BOOT/grubx64.efi'), ('A', 'EFI/vendor/'), ('A', 'EFI/vendor/shim.efi')}
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	monkeypatch.setattr(sys, 'stdin', _FakeStdin(False))
	with _attached(target) as loop:
		with _mounted(loop + 'p1', options='umask=0077') as esp:
			summary = _apply(hpcp_mod, out, loop)
			assert summary['failed'] == 0 and summary['forced'] == 0 and hpcp_mod.ERRORS == []
			assert summary['sections']['part1']['modified'] == 1 and summary['sections']['part1']['added'] == 2
			efi = os.path.join(esp, 'EFI', 'BOOT', 'grubx64.efi')
			with open(efi, 'rb') as f:
				assert f.read() == b'new-efi-binary'
			assert os.stat(efi).st_mtime == T0
			with open(os.path.join(esp, 'EFI', 'vendor', 'shim.efi'), 'rb') as f:
				assert f.read() == b'shim'
			# A re-run finds everything already done.
			again = _apply(hpcp_mod, out, loop)
			assert again['failed'] == 0 and again['sections']['part1']['skipped'] == 3
	assert _no_differences(hpcp_mod, tmp_path, new, target)


def _rename_on_esp(image, renames):
	"""Rename ESP entries; vfat ignores a rename to a name that differs only by case, so go through a temporary name."""
	with _attached(image) as loop:
		with _mounted(loop + 'p1') as esp:
			for old_rel, new_rel in renames:
				temporary = os.path.join(esp, 'hpcp-rename.tmp')
				os.rename(os.path.join(esp, old_rel), temporary)
				os.rename(temporary, os.path.join(esp, new_rel))
			return sorted(os.path.relpath(os.path.join(top, name), esp) for top, dirs, files in os.walk(esp) for name in dirs + files)


def _esp_files(image):
	with _attached(image, read_only=True) as loop:
		with _mounted(loop + 'p1', options='ro') as esp:
			result = {}
			for top, _, files in os.walk(esp):
				for name in files:
					with open(os.path.join(top, name), 'rb') as f:
						result[os.path.relpath(os.path.join(top, name), esp)] = f.read()
			return result


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_esp_case_only_rename_applies_with_the_new_spelling(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""EFI/BOOT -> EFI/Boot (and two file renames by case) is a delete plus an add per entry. On the node's vfat ESP,
	matched case-insensitively, the deletes run and the adds write the new spelling; a re-run skips every row."""
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_add_esp_file(old, 'EFI/BOOT/bootx64.efi', b'shim-v1')
	_make_newer(old, new, label=None, raw=False, mbr=False, gpt_name=None)
	listing = _rename_on_esp(new, [('EFI/BOOT', 'EFI/Boot'), ('EFI/Boot/bootx64.efi', 'EFI/Boot/BOOTX64.EFI'),
		('EFI/Boot/grubx64.efi', 'EFI/Boot/GRUBX64.efi')])
	assert listing == ['EFI', 'EFI/Boot', 'EFI/Boot/BOOTX64.EFI', 'EFI/Boot/GRUBX64.efi']
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(new)], [str(old)], out, mount_points, loop_devices, max_workers=1) == out
	_, part1 = _read_part3_patch(hpcp_mod, out, 'part1')
	assert {(row.op, row.path) for row in part1} == {('D', 'EFI/BOOT/'), ('D', 'EFI/BOOT/bootx64.efi'), ('D', 'EFI/BOOT/grubx64.efi'),
		('A', 'EFI/Boot/'), ('A', 'EFI/Boot/BOOTX64.EFI'), ('A', 'EFI/Boot/GRUBX64.efi')}
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	summary = _apply(hpcp_mod, out, target)
	assert summary['failed'] == 0 and hpcp_mod.ERRORS == []
	assert summary['sections']['part1'] == {'deleted': 3, 'added': 3, 'modified': 0, 'skipped': 0, 'restored': 0, 'forced': 0, 'failed': 0}
	assert _esp_files(target) == {'EFI/Boot/BOOTX64.EFI': b'shim-v1', 'EFI/Boot/GRUBX64.efi': b'new-efi-binary'}
	again = _apply(hpcp_mod, out, target)
	assert again['failed'] == 0 and again['sections']['part1']['skipped'] == 6
	assert _no_differences(hpcp_mod, tmp_path, new, target)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_hand_made_case_only_rename_with_new_content_applies_on_the_esp(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""A patch that deletes EFI/BOOT/grubx64.efi and adds EFI/Boot/grubx64.efi with new content (older hpcp, or written
	by hand): on the vfat ESP the add is planned as a write after the delete, not an 'already exists' conflict."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	with _attached(patch) as loop:
		with _mounted(loop) as root:
			changes = os.path.join(root, '.hpcp_diff', 'part1.changes.tsv')
			(row,) = hpcp_mod.read_changes(changes)
			assert (row.op, row.path) == ('M', 'EFI/BOOT/grubx64.efi')
			R = hpcp_mod.ChangeRow
			hpcp_mod.write_changes(changes, [R('D', row.path, row.old, '-'), R('A', 'EFI/Boot/grubx64.efi', '-', row.new)])
			# The patch volume is case-sensitive: the add's payload lives under its own spelling.
			os.makedirs(os.path.join(root, 'part1', 'EFI', 'Boot'))
			os.rename(os.path.join(root, 'part1', 'EFI', 'BOOT', 'grubx64.efi'), os.path.join(root, 'part1', 'EFI', 'Boot', 'grubx64.efi'))
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	summary = _apply(hpcp_mod, patch, target)
	assert summary['failed'] == 0 and hpcp_mod.ERRORS == []
	assert (summary['sections']['part1']['deleted'], summary['sections']['part1']['added']) == (1, 1)
	files = {name.lower(): data for name, data in _esp_files(target).items()}
	assert files['efi/boot/grubx64.efi'] == b'new-efi-binary'


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_failed_section_stops_before_esp_raw_boot_code_and_identity(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	"""A root section that fails (an I/O error, say) must not be followed by the ESP, raw areas, boot code or identity changes."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	real_apply_section, real_copy = hpcp_mod._apply_section, hpcp_mod._copy_payload
	applied = []
	def recorded(plan, *args):
		applied.append(plan.name)
		return real_apply_section(plan, *args)
	def failing(src, *args):
		# (A real failure since 10.09: a step waits for what is not there, not for a count.)
		if src.endswith('/usr/bin/tool'):
			raise OSError(errno.EIO, os.strerror(errno.EIO))
		real_copy(src, *args)
	monkeypatch.setattr(hpcp_mod, '_apply_section', recorded)
	monkeypatch.setattr(hpcp_mod, '_copy_payload', failing)
	capsys.readouterr()
	summary = _apply(hpcp_mod, patch, target)
	assert applied == ['part3']
	assert summary['failed'] == 1 and summary['raw_written'] == 0 and summary['identity_changed'] == 0
	assert list(summary['sections']) == ['part3']
	captured = capsys.readouterr()
	assert 'Section part3:' in captured.out and 'Section part1:' not in captured.out and 'Disk patch summary:' in captured.out
	stop = [error for error in hpcp_mod.ERRORS if 'section part3 failed' in error]
	assert len(stop) == 1 and stop[0].startswith('Patch verify error: ') and stop[0] in captured.err
	assert 'other sections, raw areas, boot code and identity changes were not applied' in stop[0]
	with open(str(target), 'rb') as f:
		assert f.read(14) == b'\xeb\x63OLD-BOOTCODE'
	with _attached(target, read_only=True) as loop:
		layout = hpcp_mod.read_disk_layout(loop)
		assert layout['parts'][1]['name'] == 'ESP' and layout['parts'][3]['fs_label'] == 'root'
		with open(loop + 'p2', 'rb') as f:
			assert f.read(8) == b'GRUBCORE'
		with _mounted(loop + 'p1', options='ro') as esp:
			with open(os.path.join(esp, 'EFI', 'BOOT', 'grubx64.efi'), 'rb') as f:
				assert f.read() == b'old-efi'
	# Once the cause is fixed, a re-run completes the patch.
	monkeypatch.setattr(hpcp_mod, '_copy_payload', real_copy)
	hpcp_mod.ERRORS.clear()
	again = _apply(hpcp_mod, patch, target)
	assert again['failed'] == 0 and again['raw_written'] == 2 and again['identity_changed'] == 2 and hpcp_mod.ERRORS == []
	assert _no_differences(hpcp_mod, tmp_path, new, target)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.parametrize('failure', ['error', 'silent'])
def test_failed_raw_write_stops_before_boot_code_and_identity(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, failure):
	"""A raw partition area that cannot be written (the BIOS boot core image) must not be followed by MBR boot
	code pointing at it, or by identity changes. Nor must one written without an error that does not hold the
	new content when read back (silent): each raw write is verified before the next step."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	real_write_area = hpcp_mod._write_area
	attempted = []
	def failing(device, payload, offset, length):
		attempted.append(device)
		# Partition 2 (/dev/loopNp2), not a whole disk that happens to be /dev/loop2.
		if re.search(r'\dp2$', device):
			if failure == 'silent':
				return None
			raise OSError(errno.EIO, 'simulated write failure')
		return real_write_area(device, payload, offset, length)
	monkeypatch.setattr(hpcp_mod, '_write_area', failing)
	capsys.readouterr()
	summary = _apply(hpcp_mod, patch, target)
	assert len(attempted) == 1 and re.search(r'\dp2$', attempted[0])
	assert summary['failed'] == 1 and summary['raw_written'] == 0 and summary['identity_changed'] == 0
	assert sorted(summary['sections']) == ['part1', 'part3'] and all(s['failed'] == 0 for s in summary['sections'].values())
	captured = capsys.readouterr()
	assert 'Section part3:' in captured.out and 'Disk patch summary:' in captured.out
	reason = '[Errno 5] simulated write failure' if failure == 'error' else 'does not hold the new content after writing'
	assert [error for error in hpcp_mod.ERRORS if error.startswith('Raw area error: ')] == [
		f'Raw area error: part2: {reason}',
		'Raw area error: stopping: raw area part2 could not be written; later raw areas, the boot code and identity changes '
		'were not applied; fix the cause and re-run']
	assert len(hpcp_mod.ERRORS) == 2
	with open(str(target), 'rb') as f:
		assert f.read(14) == b'\xeb\x63OLD-BOOTCODE'
	with _attached(target, read_only=True) as loop:
		layout = hpcp_mod.read_disk_layout(loop)
		assert layout['parts'][1]['name'] == 'ESP' and layout['parts'][3]['fs_label'] == 'root'
		with open(loop + 'p2', 'rb') as f:
			assert f.read(8) == b'GRUBCORE'
	# Once the cause is fixed, a re-run completes the patch.
	monkeypatch.setattr(hpcp_mod, '_write_area', real_write_area)
	hpcp_mod.ERRORS.clear()
	again = _apply(hpcp_mod, patch, target)
	assert again['failed'] == 0 and again['raw_written'] == 2 and again['identity_changed'] == 2 and hpcp_mod.ERRORS == []
	assert _no_differences(hpcp_mod, tmp_path, new, target)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_boot_code_not_read_back_after_writing_stops_identity_changes(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	"""The MBR boot code is read back right after its write too: one that does not hold the new content stops the
	identity changes, as a failed write does."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	real_write_area = hpcp_mod._write_area
	attempted = []
	def dropping_boot_code(device, payload, offset, length):
		attempted.append(length)
		if length == hpcp_mod._MBR_BOOTCODE_SIZE:
			return None
		return real_write_area(device, payload, offset, length)
	monkeypatch.setattr(hpcp_mod, '_write_area', dropping_boot_code)
	capsys.readouterr()
	summary = _apply(hpcp_mod, patch, target)
	assert attempted == [1 << 20, hpcp_mod._MBR_BOOTCODE_SIZE]
	assert summary['failed'] == 1 and summary['raw_written'] == 1 and summary['identity_changed'] == 0
	assert 'Disk patch summary:' in capsys.readouterr().out
	assert hpcp_mod.ERRORS == [
		'Raw area error: mbr: does not hold the new content after writing',
		'Raw area error: stopping: raw area mbr could not be written; the identity changes were not applied; fix the cause and re-run']
	with open(str(target), 'rb') as f:
		assert f.read(14) == b'\xeb\x63OLD-BOOTCODE'
	with _attached(target, read_only=True) as loop:
		layout = hpcp_mod.read_disk_layout(loop)
		assert layout['parts'][1]['name'] == 'ESP' and layout['parts'][3]['fs_label'] == 'root'
		with open(loop + 'p2', 'rb') as f:
			assert f.read(8) == b'GRUBCOR2'
	monkeypatch.setattr(hpcp_mod, '_write_area', real_write_area)
	hpcp_mod.ERRORS.clear()
	again = _apply(hpcp_mod, patch, target)
	assert again['failed'] == 0 and again['raw_written'] == 1 and again['raw_skipped'] == 1 and again['identity_changed'] == 2
	assert hpcp_mod.ERRORS == [] and _no_differences(hpcp_mod, tmp_path, new, target)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_disk_apply_refuses_a_different_layout(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	_run('sgdisk', '-n5:0:+4M', '-t5:8300', target)
	before = _sha(target.read_bytes())
	with pytest.raises(RuntimeError, match='Disk layout mismatch'):
		_apply(hpcp_mod, patch, target)
	assert _sha(target.read_bytes()) == before


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_disk_apply_refuses_mbr_and_partitionless_targets(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	fs_image = tmp_path / 'fs.img'
	with open(str(fs_image), 'wb') as f:
		f.truncate(16 << 20)
	_run('mkfs.ext4', '-q', '-F', fs_image)
	with pytest.raises(RuntimeError, match='^' + re.escape(f'Invalid arguments: {_NO_TABLE.format(fs_image)}; a disk patch needs a whole GPT disk')):
		_apply(hpcp_mod, patch, fs_image)
	# Generation names the disk image it was given, not the loop device it is read through.
	with _session(hpcp_mod) as (mount_points, loop_devices):
		with pytest.raises(RuntimeError, match='^' + re.escape(f'Disk layout mismatch: {_NO_TABLE.format(fs_image)}; disk patches support GPT disks only') + '$'):
			hpcp_mod.process_get_disk_diff_image([str(new)], [str(fs_image)], str(tmp_path / 'x.img'), mount_points, loop_devices, max_workers=1)
	# sgdisk would read this MBR disk as GPT, and the GPT name change would convert it.
	mbr_image = tmp_path / 'mbr.img'
	shutil.copyfile(str(old), str(mbr_image))
	_run('sgdisk', '--gpttombr=1:2:3:4', mbr_image)
	before = _sha(mbr_image.read_bytes())
	with pytest.raises(RuntimeError, match=r'Disk layout mismatch: .* has no GPT partition table \(found dos\)'):
		_apply(hpcp_mod, patch, mbr_image)
	assert _sha(mbr_image.read_bytes()) == before
	with _session(hpcp_mod) as (mount_points, loop_devices):
		with pytest.raises(RuntimeError, match='^' + re.escape(f'Disk layout mismatch: {mbr_image} has no GPT partition table (found dos)')):
			hpcp_mod.process_get_disk_diff_image([str(new)], [str(mbr_image)], str(tmp_path / 'x.img'), mount_points, loop_devices, max_workers=1)
	assert not (tmp_path / 'x.img').exists()


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_live_disk_identity_change_on_a_mounted_partition_is_refused(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	with _attached(target) as loop:
		with _mounted(loop + 'p3') as live_root:
			with pytest.raises(RuntimeError, match='Disk in use: .*partition 3 is mounted'):
				_apply(hpcp_mod, patch, loop)
			with open(os.path.join(live_root, 'etc', 'os-release'), 'rb') as f:
				assert f.read() == b'v1'


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_live_disk_files_apply_through_the_live_mount(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, patch = _make_patch(hpcp_mod, tmp_path, label=None, raw=False, mbr=False, gpt_name=None)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	with _attached(target) as loop:
		with _mounted(loop + 'p3') as live_root:
			summary = _apply(hpcp_mod, patch, loop)
			assert summary['failed'] == 0
			with open(os.path.join(live_root, 'etc', 'os-release'), 'rb') as f:
				assert f.read() == b'v2'
			assert os.path.ismount(live_root)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_image_target_attached_and_mounted_elsewhere_is_refused(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	with _attached(target) as loop:
		with _mounted(loop + 'p1'):
			with pytest.raises(RuntimeError, match='Disk in use'):
				_apply(hpcp_mod, patch, target)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_damaged_raw_payload_is_refused_before_anything_is_written(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""A payload of the right size with damaged content is refused after the sections are mounted read-write (mounting
	may touch a filesystem's own superblock) but before anything is written: the partition tables, the raw area and
	every filesystem's files are unchanged."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	with _attached(patch) as loop:
		with _mounted(loop) as root:
			with open(os.path.join(root, 'raw', 'part2.img'), 'r+b') as f:
				f.write(b'BITROT!!')
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	def tree(root):
		found = {}
		for directory, _, names in os.walk(root):
			for name in names:
				path = os.path.join(directory, name)
				with open(path, 'rb') as f:
					found[os.path.relpath(path, root)] = _sha(f.read())
		return found
	def state():
		data = target.read_bytes()
		trees = []
		with _attached(target, read_only=True) as loop:
			for part in ('p1', 'p3'):
				with _mounted(loop + part, options='ro') as root:
					trees.append(tree(root))
		return (_sha(data[:1 << 20]), _sha(data[-(1 << 20):]), _sha(data[67584 * 512:67584 * 512 + (1 << 20)]), trees)
	before = state()
	with pytest.raises(RuntimeError, match='Incomplete patch: raw payload'):
		_apply(hpcp_mod, patch, target)
	assert state() == before


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_image_target_attached_but_unmounted_is_refused(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	before = _sha(target.read_bytes())
	with _attached(target) as loop:
		with pytest.raises(RuntimeError, match='Disk in use: .* is attached as ' + loop):
			_apply(hpcp_mod, patch, target)
	assert _sha(target.read_bytes()) == before


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_symlinked_block_device_target_resolves_to_the_device(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	with _attached(target) as loop:
		link = tmp_path / 'by-id-link'
		os.symlink(loop, str(link))
		with _session(hpcp_mod) as (mount_points, loop_devices):
			disk = hpcp_mod._attach_disk(hpcp_mod._followed(str(link)), False, loop_devices)  # (as process_load_diff_image names it)
			assert disk == os.path.realpath(loop)
			assert sorted(hpcp_mod.read_disk_layout(disk)['parts']) == [1, 2, 3, 4]
		with _session(hpcp_mod) as (mount_points, loop_devices):
			assert hpcp_mod.process_load_diff_image([patch], [], [str(link)], None, mount_points, loop_devices, max_workers=1)['failed'] == 0


def test_read_write_mount_of_xfs_uses_nouuid(hpcp_mod, reset_hpcp_globals, monkeypatch):
	calls = []
	monkeypatch.setattr(hpcp_mod, '_probe_fs_type', lambda device: 'xfs')
	monkeypatch.setattr(hpcp_mod, '_live_mount', lambda *a: (None, False))
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (7, 1))
	monkeypatch.setattr(hpcp_mod, '_is_mount_point', lambda path: True)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda argv, **kw: calls.append(list(argv)))
	mount_points = []
	try:
		assert hpcp_mod._mount_partition('/dev/fake1', False, mount_points) is not None
	finally:
		for path in mount_points:
			hpcp_mod._remove_mount_directory(path)
	assert calls[0][:3] == ['mount', '-o', 'nouuid'] and calls[0][3] == '/dev/fake1'


def test_validate_dd_diff_arguments(tmp_path, hpcp_mod):
	v = hpcp_mod._validate_diff_args
	assert v('out.img', None, False, ['/dev/sdb'], None, ['old.img'], None, dd=True) == ('out.img', ['/dev/sdb'])
	existing = tmp_path / 'new.img'
	existing.write_bytes(b'')
	assert v(str(existing), None, False, [], None, ['old.img'], None, dd=True) == ('auto', [str(existing)])
	for kwargs, message in (
		(dict(src_path=['a', 'b'], dest_paths=['old.img']), 'exactly one new disk'),
		(dict(src_path=['a'], dest_paths=[]), 'exactly one old disk'),
		(dict(src_path=['a'], dest_paths=['old.img'], dest_image='x.img'), 'no -si / -di'),
	):
		with pytest.raises(RuntimeError, match=message):
			v('auto', None, False, kwargs['src_path'], None, kwargs['dest_paths'], kwargs.get('dest_image'), dd=True)
	assert v(None, ['p.img'], False, [], None, ['/dev/sdb'], None, dd=True) == (None, [])


def test_patch_layout_reads_the_manifest(tmp_path, hpcp_mod):
	volume = tmp_path / 'vol'
	(volume / '.hpcp_diff').mkdir(parents=True)
	assert hpcp_mod._patch_layout([str(volume)]) == 'root'
	hpcp_mod.write_manifest(str(volume / '.hpcp_diff' / 'manifest'), _disk_meta())
	assert hpcp_mod._patch_layout([str(volume)]) == 'disk'


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_hpcp_cli_generates_and_applies_a_disk_patch(tmp_path, hpcp_mod, reset_hpcp_globals):
	old, new, out = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'p.img')
	_make_golden(old)
	_make_newer(old, new)
	assert hpcp_mod.hpcp([str(new)], dest_paths=[str(old)], get_diff_image=out, dd=True, max_workers=1) == 0
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	assert hpcp_mod.hpcp([], dest_paths=[str(target)], load_diff_image=[out], max_workers=1) == 0
	assert _no_differences(hpcp_mod, tmp_path, new, target)
	assert hpcp_mod.hpcp([], dest_paths=[str(tmp_path)], load_diff_image=[out], max_workers=1) == 241


def test_fat_states_tolerate_timezone_shaped_mtime_offsets(hpcp_mod):
	"""Review Focus 3 (group A), FAT only (B1 decision 1): a FAT time read under two timezone settings differs by whole
	15-minute steps (at most 24 h); with the same size and hash that is the same file. Any other offset, another hash,
	exFAT / NTFS (content-only but no tolerance) and comparisons without hashes still count the difference."""
	eq = hpcp_mod.states_equal
	t = 1717000000 * 10**9

	def state(mtime_ns, digest='aaaa'):
		return f'f:10:{mtime_ns}:100755:0:0:{digest}:-'

	hour = 3600 * 10**9
	fat = dict(metadata=False, tz_tolerant=True)
	assert eq(state(t), state(t + 2 * hour), **fat)
	assert eq(state(t), state(t - 5 * hour - 30 * 60 * 10**9), **fat)
	assert eq(state(t), state(t + 2 * hour + 10**9), **fat)
	assert not eq(state(t), state(t + 7 * 60 * 10**9), **fat)
	assert not eq(state(t), state(t + 25 * hour), **fat)
	assert not eq(state(t), state(t + 2 * hour, 'bbbb'), **fat)
	assert not eq(state(t), state(t + 2 * hour), metadata=False)
	assert not eq(state(t), state(t + 2 * hour))
	assert not eq(state(t), state(t + 2 * hour), compare_hash=False, **fat)
	assert not eq(state(t, '-'), state(t + 2 * hour, '-'), **fat)


def test_timezone_tolerance_needs_a_hash_of_the_whole_file(hpcp_mod, reset_hpcp_globals):
	"""Final review I2 (group A): past HASH_SIZE only a file's tail is hashed, so a head edit with a timezone-shaped
	offset would pass. The offset is tolerated only when the hash covers the whole file: size at most HASH_SIZE,
	a full-hash mark ('F'), or full_hash."""
	eq = hpcp_mod.states_equal
	hpcp_mod.HASH_SIZE = 16
	t = 1717000000 * 10**9
	hour = 3600 * 10**9

	def state(size, mtime_ns, digest='aaaa'):
		return f'f:{size}:{mtime_ns}:100644:0:0:{digest}:-'

	fat = dict(metadata=False, tz_tolerant=True)
	assert eq(state(16, t), state(16, t + hour), **fat)
	assert not eq(state(17, t), state(17, t + hour), **fat)
	assert eq(state(17, t), state(17, t + hour), full_hash=True, **fat)
	assert eq(state(17, t, 'Faaaa'), state(17, t + hour, 'Faaaa'), **fat)
	assert eq(state(17, t), state(17, t + 10**9), **fat)


@pytest.mark.parametrize('full_hash', [False, True])
def test_head_edit_with_a_timezone_shaped_offset_is_a_conflict(tmp_path, hpcp_mod, reset_hpcp_globals, full_hash):
	"""The reviewer's probe, scaled down: a file larger than the hash window that the node edited in its head (same
	size) and whose mtime moved by an hour is a conflict for a D and an M row on a content-only target, not a
	delete or an overwrite of the node's edit."""
	hpcp_mod.HASH_SIZE = 4096
	base, target = tmp_path / 'base', tmp_path / 'target'
	body = b'h' * 4096 + b't' * 4096
	for name in ('gone', 'changed'):
		_write(base / name, body)
		_write(target / name, b'EDIT' + body[4:], mtime=T0 + 3600)
	state = lambda path: hpcp_mod.get_entry_state(str(path), full_hash=full_hash)
	R = hpcp_mod.ChangeRow
	rows = [R('D', 'gone', state(base / 'gone'), '-'),
		R('M', 'changed', state(base / 'changed'), state(base / 'changed').replace(f':{T0}000000000:', f':{T0 + 7200}000000000:'))]
	checks = hpcp_mod.check_patch_target(rows, str(target), full_hash=full_hash, metadata=False, tz_tolerant=True)
	assert [(check.row.path, check.action) for check in checks] == [('gone', 'conflict'), ('changed', 'conflict')]

def test_marked_states_hash_the_whole_file(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""get_entry_state(mark_full=True) hashes the whole file and marks it 'F' (unless full_hash already hashes every file
	in full); _full_marked recognises it."""
	hpcp_mod.HASH_SIZE = 16
	path = tmp_path / 'f'
	path.write_bytes(b'head' + b'x' * 60)
	marked = hpcp_mod.get_entry_state(str(path), mark_full=True)
	digest = marked.split(':')[6]
	assert digest == 'F' + hpcp_mod.hash_file.__wrapped__(str(path), 64, True)
	assert hpcp_mod._full_marked(marked) and not hpcp_mod._full_marked(hpcp_mod.get_entry_state(str(path)))
	assert hpcp_mod.get_entry_state(str(path), full_hash=True, mark_full=True).split(':')[6] == digest[1:]
	assert not hpcp_mod._full_marked('d:40755:0:0:-') and not hpcp_mod._full_marked('-')


def test_marked_rows_compare_the_node_file_hashed_in_full(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Spec Part 3 item 3: rows whose states carry the mark compare the node's file hashed in full: on a FAT section a
	timezone-shifted identical copy is already done, a head edit (same size, tail unchanged) is a conflict, and verify
	of an identical copy passes."""
	hpcp_mod.HASH_SIZE = 4096
	base, target = tmp_path / 'base', tmp_path / 'target'
	body = b'h' * 4096 + b't' * 4096
	_write(base / 'same', body)
	_write(base / 'edited', body)
	_write(target / 'same', body, mtime=T0 + 3600)
	_write(target / 'edited', b'EDIT' + body[4:], mtime=T0 + 3600)
	state = lambda path: hpcp_mod.get_entry_state(str(path), mark_full=True)
	R = hpcp_mod.ChangeRow
	rows = [R('A', 'same', '-', state(base / 'same')), R('D', 'edited', state(base / 'edited'), '-')]
	checks = hpcp_mod.check_patch_target(rows, str(target), metadata=False, tz_tolerant=True)
	assert [(check.row.path, check.action) for check in checks] == [('same', 'skip'), ('edited', 'conflict')]
	assert hpcp_mod._verify_rows([rows[0]], str(target), metadata=False, tz_tolerant=True) == 0


def test_fat_attributes_are_none_off_fat(tmp_path, hpcp_mod):
	path = tmp_path / 'f'
	path.write_text('x')
	assert hpcp_mod._fat_attributes(str(path)) is None
	assert hpcp_mod._fat_attributes(str(tmp_path / 'missing')) is None


@pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='needs os.mkfifo')
def test_fat_attributes_do_not_open_a_fifo(tmp_path, hpcp_mod):
	fifo = tmp_path / 'fifo'
	os.mkfifo(str(fifo))
	assert hpcp_mod._fat_attributes(str(fifo)) is None


def test_exclusive_refusals_name_busy_partitions(hpcp_mod, monkeypatch):
	opened = []
	real_open = os.open

	def fake_open(path, flags, *args):
		opened.append((path, bool(flags & os.O_EXCL)))
		if path == '/dev/fake2':
			raise OSError(errno.EBUSY, 'Device or resource busy')
		return real_open(os.devnull, os.O_RDONLY)

	monkeypatch.setattr(hpcp_mod.os, 'open', fake_open)
	refusals = hpcp_mod._exclusive_refusals({1: '/dev/fake1', 2: '/dev/fake2'})
	monkeypatch.undo()
	assert refusals == ['partition 2 is mounted, active swap or held (LVM, md, dm), in this or another mount namespace']
	assert opened == [('/dev/fake1', True), ('/dev/fake2', True)]


def test_write_phase_devices(hpcp_mod):
	"""Every raw partition with an entry is written or checked; whether its area is already done is only known after
	hashing, and the exclusive check runs before any hash."""
	IC = hpcp_mod.IdentityChange
	layout = {'parts': {1: {'device': '/dev/p1'}, 2: {'device': '/dev/p2'}, 3: {'device': '/dev/p3'}, 4: {'device': '/dev/p4'}}}
	raws = [('part2', 'raw/part2.img', 'a', 'b', 1), ('part4', 'raw/part4.img', 'a', 'b', 1), ('mbr', 'raw/mbr-bootcode.bin', 'c', 'd', 440)]
	changes = [IC(3, 'fs_label', 'a', 'b'), IC(1, 'name', 'x', 'y'), IC(None, 'guid', 'g', 'h')]
	assert hpcp_mod._write_phase_devices(raws, changes, layout, set()) == {2: '/dev/p2', 3: '/dev/p3', 4: '/dev/p4'}
	assert hpcp_mod._write_phase_devices([], [IC(3, 'fs_label', 'a', 'b')], layout, {(3, 'fs_label')}) == {}

@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_partition_held_by_another_process_is_refused_up_front(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Spec Part 2 item 1: partition 2 (its raw area changes) is held O_EXCL by another process, which hpcp's own
	mount-table check cannot see: refused before anything changes."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	before = _sha(target.read_bytes())
	with _attached(target) as loop:
		holder = subprocess.Popen([sys.executable, '-c',
			'import os, sys, time; fd = os.open(sys.argv[1], os.O_RDONLY | os.O_EXCL); print("held", flush=True); time.sleep(60)',
			loop + 'p2'], stdout=subprocess.PIPE, universal_newlines=True)
		try:
			assert holder.stdout.readline().strip() == 'held'
			with pytest.raises(RuntimeError, match='^' + re.escape('Disk in use: partition 2 is mounted, active swap or held (LVM, md, dm), '
					'in this or another mount namespace; nothing applied')):
				_apply(hpcp_mod, patch, loop)
		finally:
			holder.kill()
			holder.wait()
	assert _sha(target.read_bytes()) == before


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.skipif(shutil.which('unshare') is None, reason='needs unshare')
def test_partition_mounted_in_another_namespace_is_refused_up_front(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Partition 3 (its label changes) is mounted only inside another mount namespace: hpcp's mountinfo does not list
	it, but the kernel refuses the exclusive open, so the apply is refused before anything changes."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	mount_point = tmp_path / 'elsewhere'
	mount_point.mkdir()
	with _attached(target) as loop:
		child = subprocess.Popen(['unshare', '-m', '--propagation', 'private', 'sh', '-c',
			'mount "$1" "$2" && echo ready && exec sleep 60', 'sh', loop + 'p3', str(mount_point)],
			stdout=subprocess.PIPE, universal_newlines=True)
		try:
			assert child.stdout.readline().strip() == 'ready'
			assert not os.path.ismount(str(mount_point))
			with pytest.raises(RuntimeError, match=r'^Disk in use: partition 3 is mounted, active swap or held'):
				_apply(hpcp_mod, patch, loop)
		finally:
			child.kill()
			child.wait()


def _lock_comes_free(device, seconds=3.0):
	"""flock -n of device succeeds within seconds. udev takes a shared lock on a disk while it handles the change event
	that closing a write open of it sends, so the lock can stay busy a moment after the hold lets it go; a lock the hold
	kept would stay busy throughout."""
	deadline = time.monotonic() + seconds
	while subprocess.run(['flock', '-n', device, 'true']).returncode != 0:
		if time.monotonic() > deadline:
			return False
		time.sleep(0.05)
	return True


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_write_phase_holds_partitions_and_locks_the_disk(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Spec Part 2 item 2: during the raw writes the disk is flock'ed (flock -n fails) and the written partition is
	held exclusively (another O_EXCL open, as mount would make, fails); afterwards both are free again and the patch
	applied."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	seen = {}
	real_write_area = hpcp_mod._write_area

	def write_area(device, payload, offset, length):
		real_write_area(device, payload, offset, length)
		if device.endswith('p2'):
			seen['flock'] = subprocess.run(['flock', '-n', device[:-2], 'true']).returncode
			try:
				os.close(os.open(device, os.O_RDONLY | os.O_EXCL))
				seen['excl'] = 0
			except OSError as e:
				seen['excl'] = e.errno

	monkeypatch.setattr(hpcp_mod, '_write_area', write_area)
	with _attached(target) as loop:
		summary = _apply(hpcp_mod, patch, loop)
		assert _lock_comes_free(loop)
		os.close(os.open(loop + 'p2', os.O_RDONLY | os.O_EXCL))
	assert summary['failed'] == 0 and summary['raw_written'] == 2
	assert seen['flock'] != 0 and seen['excl'] == errno.EBUSY


_WRITE_PHASE_STOPPED = ('; the write phase stopped there: the raw areas, boot code and identity changes not yet done were '
	'not applied; fix the cause and re-run')


def _identity_on_disk(hpcp_mod, loop):
	"""(p2's first 1024 bytes, the MBR boot code's first 14 bytes, p3's UUID and label, p1's GPT name) of loop."""
	with open(loop + 'p2', 'rb') as f:
		raw = f.read(1024)
	with open(loop, 'rb') as f:
		boot = f.read(14)
	layout = hpcp_mod.read_disk_layout(loop)
	return raw, boot, layout['parts'][3]['fs_uuid'], layout['parts'][3]['fs_label'], layout['parts'][1]['name']


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.parametrize('failing', ['p2', 'p3'])
def test_a_hold_lost_before_the_write_phase_stops_raw_areas_and_identity(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, failing):
	"""Something took a written partition after the up-front check (simulated): raw areas, boot code and identity
	changes are not applied, the apply fails loudly (Disk in use), and a re-run can finish. p3: partition 2 was
	already held when partition 3 failed; its hold and the disk lock are released too."""
	old, new, patch = _make_patch(hpcp_mod, tmp_path)
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	calls = []
	real_exclusive_open = hpcp_mod._exclusive_open

	def exclusive_open(device):
		calls.append(device)
		# The up-front check opens p2 and p3 first; the hold opens them again, p2 first.
		if len(calls) > 2 and device.endswith(failing):
			raise OSError(errno.EBUSY, 'Device or resource busy')
		return real_exclusive_open(device)

	monkeypatch.setattr(hpcp_mod, '_exclusive_open', exclusive_open)
	with _attached(target) as loop:
		before = _identity_on_disk(hpcp_mod, loop)
		summary = _apply(hpcp_mod, patch, loop)
		assert _lock_comes_free(loop)
		for device in (loop + 'p2', loop + 'p3'):
			os.close(os.open(device, os.O_RDONLY | os.O_EXCL))
		assert _identity_on_disk(hpcp_mod, loop) == before
		assert summary['failed'] >= 1 and summary['raw_written'] == 0 and summary['identity_changed'] == 0
		assert f'Disk in use: {loop}{failing} could not be held (Device or resource busy)' + _WRITE_PHASE_STOPPED in hpcp_mod.ERRORS
		monkeypatch.undo()
		error_count = len(hpcp_mod.ERRORS)
		rerun = _apply(hpcp_mod, patch, loop)
		assert hpcp_mod.ERRORS[error_count:] == []
		assert rerun['failed'] == 0 and rerun['raw_written'] == 2 and rerun['identity_changed'] == 2
		assert _identity_on_disk(hpcp_mod, loop) == (b'GRUBCOR2' * 128, b'\xeb\x63NEW-BOOTCODE', before[2], 'root2', 'ESP-v2')


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_a_hold_not_taken_again_after_a_dropped_command_stops_the_write_phase(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Fix round 1: e2fsck (in _TOOLS_NEEDING_EXCLUSIVE) runs with partition 3's hold dropped. When the hold cannot be
	taken again, the identity commands after it do not run, the apply fails (Disk in use) without counting the identity
	changes, and a re-run finishes them."""
	old, new, patch = tmp_path / 'old.img', tmp_path / 'new.img', str(tmp_path / 'patch.img')
	_make_golden(old)
	_make_newer(old, new)
	with _attached(new) as loop:
		# tune2fs -U on a metadata_csum filesystem wants a freshly checked one.
		_run('e2fsck', '-f', '-y', loop + 'p3')
		_run('tune2fs', '-U', _FULL_UUID, loop + 'p3')
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(new)], [str(old)], patch, mount_points, loop_devices, max_workers=1) == patch
	target = tmp_path / 'node.img'
	shutil.copyfile(str(old), str(target))
	opened, ran = [], []
	real_exclusive_open = hpcp_mod._exclusive_open
	real_run = hpcp_mod.run_command_in_multicmd_with_path_check

	def exclusive_open(device):
		opened.append(device)
		# p3 is opened by the up-front check, then by the hold; the third open is the re-take after e2fsck.
		if device.endswith('p3') and opened.count(device) == 3:
			raise OSError(errno.EBUSY, 'Device or resource busy')
		return real_exclusive_open(device)

	def run(command, *args, **kwargs):
		ran.append(list(command) if isinstance(command, list) else command)
		return real_run(command, *args, **kwargs)

	monkeypatch.setattr(hpcp_mod, '_exclusive_open', exclusive_open)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', run)
	with _attached(target) as loop:
		before = _identity_on_disk(hpcp_mod, loop)
		summary = _apply(hpcp_mod, patch, loop)
		assert ['e2fsck', '-f', '-y', loop + 'p3'] in ran
		assert not [command for command in ran if isinstance(command, list) and (command[:2] == ['tune2fs', '-U']
			or command[0] == 'e2label' or command[0] == 'sgdisk' and any(arg.startswith('--change-name') for arg in command))]
		assert _lock_comes_free(loop)
		os.close(os.open(loop + 'p3', os.O_RDONLY | os.O_EXCL))
		# The raw areas and the boot code were written before the identity commands; the identity is unchanged.
		assert _identity_on_disk(hpcp_mod, loop)[2:] == before[2:]
		assert summary['failed'] >= 1 and summary['raw_written'] == 2 and summary['identity_changed'] == 0
		assert (f'Disk in use: {loop}p3 could not be held again after e2fsck (Device or resource busy)' + _WRITE_PHASE_STOPPED
			in hpcp_mod.ERRORS)
		monkeypatch.undo()
		error_count = len(hpcp_mod.ERRORS)
		rerun = _apply(hpcp_mod, patch, loop)
		assert hpcp_mod.ERRORS[error_count:] == []
		assert rerun['failed'] == 0 and rerun['raw_written'] == 0 and rerun['raw_skipped'] == 2 and rerun['identity_changed'] == 3
		assert _identity_on_disk(hpcp_mod, loop) == (b'GRUBCOR2' * 128, b'\xeb\x63NEW-BOOTCODE', _FULL_UUID, 'root2', 'ESP-v2')


@pytest.mark.skipif(os.name == 'nt', reason='flock is POSIX')
def test_disk_write_hold_unlocks_when_the_reread_raises(tmp_path, hpcp_mod, monkeypatch):
	"""Fix round 1: the disk descriptor, and so its lock, is closed even when re-reading the partition table raises."""
	import fcntl
	disk = tmp_path / 'disk'
	disk.write_bytes(b'')

	def reread(disk_fd, path):
		raise RuntimeError('partx went away')

	monkeypatch.setattr(hpcp_mod, '_reread_partition_table', reread)
	with pytest.raises(RuntimeError, match='partx went away'):
		with hpcp_mod._disk_write_hold(str(disk), []):
			pass
	with open(str(disk), 'rb') as f:
		fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.skipif(os.name == 'nt' or shutil.which('flock') is None, reason='needs flock(1)')
def test_disk_write_hold_does_not_reread_a_disk_it_could_not_lock(tmp_path, hpcp_mod, monkeypatch):
	"""Final review M1: while another process holds `flock -x` on the disk, the hold fails and the partition table is
	not re-read on the way out (BLKRRPART / partx on a disk another tool locked is what the lock forbids)."""
	disk = tmp_path / 'disk'
	disk.write_bytes(b'')
	rereads = []
	monkeypatch.setattr(hpcp_mod, '_reread_partition_table', lambda disk_fd, path: rereads.append(path))
	# The holder keeps the lock until its stdin closes.
	holder = subprocess.Popen(['flock', '-x', str(disk), '-c', 'echo locked; exec cat'], stdin=subprocess.PIPE,
		stdout=subprocess.PIPE)
	try:
		assert holder.stdout.readline() == b'locked\n'
		with pytest.raises(hpcp_mod.DiskHoldError, match='cannot lock'):
			with hpcp_mod._disk_write_hold(str(disk), [], timeout=0.3):
				pass
	finally:
		holder.stdin.close()
		try:
			holder.wait(timeout=10)
		except subprocess.TimeoutExpired:
			holder.kill()
			holder.wait()
		holder.stdout.close()
	assert rereads == []
	with hpcp_mod._disk_write_hold(str(disk), [], timeout=0.3):
		pass
	assert rereads == [str(disk)]


@pytest.mark.skipif(os.name == 'nt', reason='flock is POSIX')
def test_disk_write_hold_reports_a_disk_it_cannot_open(tmp_path, hpcp_mod):
	"""Fix round 1: a disk that cannot be opened is a DiskHoldError, which stops the write phase like a lost hold."""
	missing = str(tmp_path / 'missing')
	with pytest.raises(hpcp_mod.DiskHoldError) as caught:
		with hpcp_mod._disk_write_hold(missing, []):
			pass
	assert caught.value.errno == errno.ENOENT and caught.value.strerror == f'cannot open {missing} (No such file or directory)'


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_disk_write_hold_releases_on_an_error_inside(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Review Focus 3: an exception inside the hold still releases the partition holds and the disk lock."""
	old = tmp_path / 'old.img'
	_make_golden(old)
	with _attached(old) as loop:
		with pytest.raises(ValueError):
			with hpcp_mod._disk_write_hold(loop, [loop + 'p2', loop + 'p3']) as holds:
				assert set(holds) == {loop + 'p2', loop + 'p3'}
				assert subprocess.run(['flock', '-n', loop, 'true']).returncode != 0
				raise ValueError('boom')
		assert _lock_comes_free(loop)
		for device in (loop + 'p2', loop + 'p3'):
			os.close(os.open(device, os.O_RDONLY | os.O_EXCL))


def _fat_boot_sector(fat32, sector_size=512, reserved=32, backup=6, signature=0x29, serial=0x11223344):
	"""A boot sector as far as the volume ID needs it, with a 0xEE filler that shows any stray write."""
	sector = bytearray(b'\xee' * sector_size)
	struct.pack_into('<H', sector, 11, sector_size)
	struct.pack_into('<H', sector, 14, reserved)
	struct.pack_into('<H', sector, 22, 0 if fat32 else 200)
	if fat32:
		struct.pack_into('<H', sector, 50, backup)
	sector[66 if fat32 else 38] = signature
	struct.pack_into('<I', sector, 67 if fat32 else 39, serial)
	return sector


def _fat_image(path, sector, backup_at=None):
	image = bytearray(1 << 16)
	image[:len(sector)] = sector
	if backup_at is not None:
		image[backup_at:backup_at + len(sector)] = sector
	path.write_bytes(bytes(image))
	return image


@pytest.mark.parametrize('uuid', ['ABCD-1234', 'abcd-1234', 'ABCD1234'])
def test_fat_serial_writes_the_fat16_boot_sector(tmp_path, hpcp_mod, reset_hpcp_globals, uuid):
	"""blkid shows the four bytes highest first, so ABCD-1234 is 34 12 CD AB; nothing else in the image moves."""
	image = tmp_path / 'fat.img'
	expected = _fat_image(image, _fat_boot_sector(False))
	hpcp_mod._write_fat_serial(str(image), uuid)
	expected[39:43] = bytes.fromhex('3412CDAB')
	assert image.read_bytes() == bytes(expected)
	assert hpcp_mod.ERRORS == []


@pytest.mark.parametrize('fat32', [False, True], ids=['fat16', 'fat32'])
def test_fat_serial_writes_after_either_extended_boot_signature(tmp_path, hpcp_mod, reset_hpcp_globals, fat32):
	"""0x28 (OS/2, DOS 4.0) marks the volume ID field as well as 0x29."""
	image = tmp_path / 'fat.img'
	expected = _fat_image(image, _fat_boot_sector(fat32, signature=0x28), backup_at=6 * 512 if fat32 else None)
	hpcp_mod._write_fat_serial(str(image), 'ABCD-1234')
	offset = 67 if fat32 else 39
	expected[offset:offset + 4] = bytes.fromhex('3412CDAB')
	if fat32:
		expected[6 * 512 + offset:6 * 512 + offset + 4] = bytes.fromhex('3412CDAB')
	assert image.read_bytes() == bytes(expected)
	assert hpcp_mod.ERRORS == []


@pytest.mark.parametrize('sector_size', [512, 4096])
def test_fat_serial_writes_fat32_and_its_backup_boot_sector(tmp_path, hpcp_mod, reset_hpcp_globals, sector_size):
	"""fsck.fat reports a backup boot sector that differs from the first."""
	image = tmp_path / 'fat.img'
	backup_at = 6 * sector_size
	expected = _fat_image(image, _fat_boot_sector(True, sector_size=sector_size), backup_at=backup_at)
	hpcp_mod._write_fat_serial(str(image), 'ABCD-1234')
	expected[67:71] = bytes.fromhex('3412CDAB')
	expected[backup_at + 67:backup_at + 71] = bytes.fromhex('3412CDAB')
	assert image.read_bytes() == bytes(expected)
	assert hpcp_mod.ERRORS == []


@pytest.mark.parametrize('backup', [0, 32, 0xffff], ids=['none', 'past-the-reserved-sectors', 'unset'])
def test_fat_serial_leaves_what_is_no_backup_boot_sector_alone(tmp_path, hpcp_mod, reset_hpcp_globals, backup):
	image = tmp_path / 'fat.img'
	expected = _fat_image(image, _fat_boot_sector(True, backup=backup))
	hpcp_mod._write_fat_serial(str(image), 'ABCD-1234')
	expected[67:71] = bytes.fromhex('3412CDAB')
	assert image.read_bytes() == bytes(expected)
	assert hpcp_mod.ERRORS == []


@pytest.mark.parametrize('kwargs, uuid, words', [
	# DOS 3.x boot code starts where a later boot sector keeps the volume ID.
	({'signature': 0}, 'ABCD-1234', 'no volume ID field'),
	({}, 'ABCD-123', 'not a FAT volume ID'),
	({}, 'ABCD-123G', 'not a FAT volume ID'),
	({}, '11111111-2222-3333-4444-555555555555', 'not a FAT volume ID'),
], ids=['no-signature', 'short', 'not-hex', 'a-long-uuid'])
def test_fat_serial_that_cannot_be_written_writes_nothing_and_says_why(tmp_path, hpcp_mod, reset_hpcp_globals, capsys, kwargs, uuid, words):
	image = tmp_path / 'fat.img'
	before = bytes(_fat_image(image, _fat_boot_sector(False, **kwargs)))
	hpcp_mod._write_fat_serial(str(image), uuid)
	assert image.read_bytes() == before
	assert words in capsys.readouterr().err
	assert len(hpcp_mod.ERRORS) == 1


def test_fat_serial_on_a_device_it_cannot_open_says_why(tmp_path, hpcp_mod, reset_hpcp_globals, capsys):
	hpcp_mod._write_fat_serial(str(tmp_path / 'nosuch'), 'ABCD-1234')
	assert 'nosuch' in capsys.readouterr().err
	assert len(hpcp_mod.ERRORS) == 1


def test_identity_commands_run_the_fat_serial_writer_in_process(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""A hold stays in place: the writer is hpcp itself, whose own O_EXCL descriptor does not keep it out."""
	calls, ran = [], []
	monkeypatch.setattr(hpcp_mod, '_write_fat_serial', lambda device, uuid: calls.append((device, uuid)))
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda argv, **kwargs: ran.append(argv))
	commands = hpcp_mod._fs_identity_commands('vfat', '/dev/x1', uuid='ABCD-1234', label='ESP')
	hpcp_mod._run_identity_commands(commands, {'/dev/x1': 99})
	assert calls == [('/dev/x1', 'ABCD-1234')]
	assert ran == [['fatlabel', '/dev/x1', 'ESP']]


@pytest.mark.parametrize('fat_bits', ['12', '16', '32'])
@pytest.mark.skipif(shutil.which('mkfs.vfat') is None or shutil.which('blkid') is None or shutil.which('fsck.fat') is None,
	reason='needs mkfs.vfat, fsck.fat and blkid')
def test_fat_serial_reads_back_through_blkid_and_passes_fsck(tmp_path, hpcp_mod, reset_hpcp_globals, fat_bits):
	"""On a filesystem real tools made, for each FAT width: blkid sees the new ID and fsck.fat finds nothing new to
	report, the backup boot sector of FAT32 included."""
	image = tmp_path / 'fat.img'
	with open(str(image), 'wb') as f:
		f.truncate({'12': 8, '16': 32, '32': 64}[fat_bits] << 20)
	_run('mkfs.vfat', '-F', fat_bits, '-n', 'OLD', image)
	# Against the fresh filesystem: fsck.fat 3.0.20 can have something to say about what its own mkfs.vfat made.
	check = lambda: subprocess.run(['fsck.fat', '-n', str(image)], capture_output=True, text=True)
	before = check()
	hpcp_mod._write_fat_serial(str(image), 'ABCD-1234')
	assert hpcp_mod._probe_identity(str(image))[:2] == ('vfat', 'ABCD-1234')
	after = check()
	assert (after.returncode, after.stdout) == (before.returncode, before.stdout)
	assert hpcp_mod.ERRORS == []


_FULL_UUID = '11111111-2222-3333-4444-555555555555'
# (fs_type, mkfs argv, identity tool, UUID as blkid shows it, label); None is left alone (hpcp sets only the label of
# f2fs and ntfs).
_IDENTITY_TOOL_CASES = [
	('ext4', ['mkfs.ext4', '-q', '-F'], 'tune2fs', _FULL_UUID, 'newlabel'),
	('xfs', ['mkfs.xfs', '-q', '-f'], 'xfs_admin', _FULL_UUID, 'newlabel'),
	('vfat', ['mkfs.vfat'], 'fatlabel', 'ABCD-1234', 'NEWLABEL'),
	('btrfs', ['mkfs.btrfs', '-q', '-f'], 'btrfstune', _FULL_UUID, 'newlabel'),
	('exfat', ['mkfs.exfat'], 'exfatlabel', None, 'newlabel'),
	('exfat', ['mkfs.exfat'], 'exfatlabel', 'ABCD-1234', None),
	('swap', ['mkswap'], 'swaplabel', _FULL_UUID, 'newlabel'),
	('udf', ['mkudffs'], 'udflabel', '0123456789abcdef', 'newlabel'),
	('f2fs', ['mkfs.f2fs', '-f'], 'f2fslabel', None, 'newlabel'),
	('jfs', ['mkfs.jfs', '-q'], 'jfs_tune', _FULL_UUID, 'newlabel'),
	('reiserfs', ['mkfs.reiserfs', '-q', '-f'], 'reiserfstune', _FULL_UUID, 'newlabel'),
	('ntfs', ['mkfs.ntfs', '-Q', '-F'], 'ntfslabel', None, 'newlabel'),
]


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.parametrize('fs_type, mkfs, tool, uuid, label', _IDENTITY_TOOL_CASES)
def test_identity_tools_work_while_the_partition_is_held(tmp_path, hpcp_mod, reset_hpcp_globals, fs_type, mkfs, tool, uuid, label):
	"""Spec Part 2 item 2: every identity tool hpcp runs sets the UUID and label of a partition hpcp holds
	exclusively on a locked disk (a tool that cannot is listed in _TOOLS_NEEDING_EXCLUSIVE and runs with the hold
	dropped for its command). Skipped when the filesystem's tools are not installed."""
	if shutil.which(mkfs[0]) is None or shutil.which(tool) is None:
		pytest.skip(f'needs {mkfs[0]} and {tool}')
	image = tmp_path / 'disk.img'
	with open(str(image), 'wb') as f:
		f.truncate(400 << 20)
	_run('sgdisk', '-n1:2048:+300M', image)
	with _attached(image) as loop:
		part = loop + 'p1'
		_run(*(mkfs + [part]))
		commands = hpcp_mod._fs_identity_commands(fs_type, part, uuid=uuid, label=label)
		if commands is None:
			pytest.skip(f'hpcp sets no identity on {fs_type}')
		with hpcp_mod._disk_write_hold(loop, [part]) as holds:
			hpcp_mod._run_identity_commands(commands, holds)
		hpcp_mod._settle_partitions(loop, [1])
		found = subprocess.run(['blkid', '-p', '-o', 'export', part], capture_output=True, text=True).stdout
	assert uuid is None or f'UUID={uuid}' in found
	assert label is None or f'LABEL={label}' in found
	# Every command succeeded, not only the ones whose result blkid shows: ext4's filesystem check runs first.
	assert hpcp_mod.ERRORS == []


requires_root_loop = pytest.mark.skipif(os.name == 'nt' or os.geteuid() != 0 or shutil.which('losetup') is None,
	reason='needs root and losetup')


@contextlib.contextmanager
def _plain_loop(image, sector_size=512):
	argv = ['losetup', '--find', '--show'] + (['--sector-size', str(sector_size)] if sector_size != 512 else []) + [str(image)]
	loop = subprocess.run(argv, check=True, capture_output=True, text=True).stdout.strip()
	try:
		yield loop
	finally:
		subprocess.run(['losetup', '-d', loop], capture_output=True)


@requires_root_loop
@pytest.mark.root
@pytest.mark.loop
def test_direct_read_back_sees_the_device_not_the_cache(tmp_path, hpcp_mod):
	"""Spec Part 2 item 3: after a write through the loop device, the backing file is changed underneath; the direct
	read hashes what the device now holds (a buffered read may still return the cached page)."""
	image = tmp_path / 'disk.img'
	with open(str(image), 'wb') as f:
		f.truncate(8 << 20)
	payload = tmp_path / 'payload'
	payload.write_bytes(b'A' * 8192)
	with _plain_loop(image) as loop:
		hpcp_mod._write_area(loop, str(payload), 4096, 8192)
		assert hpcp_mod._hash_area(loop, 4096, 8192, direct=True) == _sha(b'A' * 8192)
		with open(str(image), 'r+b') as f:
			f.seek(4096)
			f.write(b'B' * 8192)
			f.flush()
			os.fsync(f.fileno())
		assert hpcp_mod._hash_area(loop, 4096, 8192, direct=True) == _sha(b'B' * 8192)


@requires_root_loop
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.parametrize('sector_size', [512, 4096])
def test_direct_read_of_the_boot_code_on_any_sector_size(tmp_path, hpcp_mod, sector_size):
	"""Review Focus 5: the 440-byte boot code is read as its enclosing logical block and cut back to 440 bytes; an
	area ending short of a whole read chunk is hashed exactly."""
	if sector_size != 512 and '--sector-size' not in subprocess.run(['losetup', '--help'], capture_output=True, text=True).stdout:
		pytest.skip('this losetup has no --sector-size (util-linux 2.23.2 on EL7)')
	image = tmp_path / 'disk.img'
	data = bytes(range(256)) * (5 << 12)
	image.write_bytes(data)
	with _plain_loop(image, sector_size) as loop:
		assert hpcp_mod._hash_area(loop, 0, 440, direct=True) == _sha(data[:440])
		assert hpcp_mod._hash_area(loop, 1000, 777, direct=True) == _sha(data[1000:1777])
		length = (5 << 20) - 3 * 4096
		assert hpcp_mod._hash_area(loop, 4096, length, direct=True) == _sha(data[4096:4096 + length])


def test_direct_read_falls_back_when_o_direct_is_refused(tmp_path, hpcp_mod, monkeypatch):
	"""Where O_DIRECT is refused (EINVAL), the cached pages are dropped and the area is read normally."""
	path = tmp_path / 'file'
	path.write_bytes(b'0123456789' * 1000)
	dropped = []
	real_open = os.open

	def refusing_open(name, flags, *args):
		if flags & getattr(os, 'O_DIRECT', 0):
			raise OSError(errno.EINVAL, 'Invalid argument')
		return real_open(name, flags, *args)

	monkeypatch.setattr(os, 'open', refusing_open)
	monkeypatch.setattr(hpcp_mod, '_drop_cached_pages', lambda name: dropped.append(name))
	assert hpcp_mod._hash_area(str(path), 10, 5, direct=True) == _sha(b'01234')
	assert dropped == [str(path)]


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_fat_section_files_are_hashed_in_full_and_tolerate_a_timezone_shift(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Spec Part 3: the golden changes a 256 KiB ESP file. Its rows carry the full-hash mark and the patch is format 3;
	the root section's rows are unmarked. A node whose copy of the old file is identical but an hour later (another
	timezone) applies; a node whose copy differs in its head (same size, same tail) is a conflict."""
	hpcp_mod.HASH_SIZE = 65536  # the CLI's -hs default: the 256 KiB file is past the tail window
	old, new = tmp_path / 'old.img', tmp_path / 'new.img'
	_make_golden(old)
	big = bytes(range(256)) * 1024
	with _attached(old) as loop, _mounted(loop + 'p1') as esp:
		_write(os.path.join(esp, 'EFI', 'BOOT', 'shim.efi'), big)
	shutil.copyfile(str(old), str(new))
	with _attached(new) as loop:
		with _mounted(loop + 'p1') as esp:
			_write(os.path.join(esp, 'EFI', 'BOOT', 'shim.efi'), big[:-4] + b'NEW!')
		with _mounted(loop + 'p3') as root:
			_write(os.path.join(root, 'etc', 'os-release'), b'v2')
	patch = str(tmp_path / 'patch.img')
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(new)], [str(old)], patch, mount_points, loop_devices, max_workers=1) == patch
	# A session of its own: the generating session's devices still hold the patch image and show its state before the write.
	with _session(hpcp_mod) as (mount_points, loop_devices):
		volume = hpcp_mod._mount_single_fs_image(patch, True, mount_points, loop_devices)
		meta = hpcp_mod.read_manifest(os.path.join(volume, hpcp_mod.DIFF_DIR_NAME, 'manifest'))
		esp_rows = hpcp_mod.read_changes(os.path.join(volume, hpcp_mod.DIFF_DIR_NAME, 'part1.changes.tsv'))
		root_rows = hpcp_mod.read_changes(os.path.join(volume, hpcp_mod.DIFF_DIR_NAME, 'part3.changes.tsv'))
	assert meta['format_version'] == '3'
	assert all(hpcp_mod._full_marked(row.new) for row in esp_rows if row.new.startswith('f:'))
	assert not any(hpcp_mod._full_marked(row.new) for row in root_rows)
	for name, head, expect_conflict in (('shifted.img', b'', False), ('edited.img', b'EDIT', True)):
		target = tmp_path / name
		shutil.copyfile(str(old), str(target))
		with _attached(target) as loop, _mounted(loop + 'p1') as esp:
			shim = os.path.join(esp, 'EFI', 'BOOT', 'shim.efi')
			if head:
				with open(shim, 'r+b') as f:
					f.write(head)
			stat_result = os.stat(shim)
			os.utime(shim, (stat_result.st_atime + 3600, stat_result.st_mtime + 3600))
		if expect_conflict:
			with pytest.raises(RuntimeError, match='^Patch conflict'):
				_apply(hpcp_mod, patch, target)
		else:
			summary = _apply(hpcp_mod, patch, target)
			assert summary['failed'] == 0 and summary['sections']['part1']['modified'] >= 1


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_single_filesystem_generation_marks_rows_under_a_fat_mount(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Spec Part 3 item 1: diffing a tree with a vfat filesystem mounted below its root marks only the rows under it."""
	hpcp_mod.HASH_SIZE = 16
	esp_image = tmp_path / 'esp.img'
	with open(str(esp_image), 'wb') as f:
		f.truncate(32 << 20)
	_run('mkfs.vfat', esp_image)
	new, base = tmp_path / 'new', tmp_path / 'base'
	_write(os.path.join(str(new), 'etc', 'conf'), b'new-conf-' * 8)
	_write(os.path.join(str(base), 'etc', 'conf'), b'old-conf-' * 8)
	os.makedirs(os.path.join(str(new), 'boot', 'efi'))
	_write(os.path.join(str(base), 'boot', 'efi', 'EFI', 'x.efi'), b'old-efi-' * 8)
	with _plain_loop(esp_image) as loop, _mounted(loop, 'vfat') as esp_mount:
		subprocess.run(['mount', '--bind', esp_mount, os.path.join(str(new), 'boot', 'efi')], check=True)
		try:
			_write(os.path.join(str(new), 'boot', 'efi', 'EFI', 'x.efi'), b'new-efi-' * 8)
			entries = hpcp_mod._mountinfo_entries()
			new_map, base_map = hpcp_mod.build_root_maps(str(new), str(base), max_workers=1)
			fat = hpcp_mod._paths_on_fat(new_map.values(), str(new), entries) | hpcp_mod._paths_on_fat(base_map.values(), str(base), entries)
			rows = hpcp_mod.compute_changes(new_map, base_map, max_workers=1, fat_paths=fat)
		finally:
			subprocess.run(['umount', os.path.join(str(new), 'boot', 'efi')], check=False)
	by_path = {row.path: row for row in rows}
	assert hpcp_mod._full_marked(by_path['boot/efi/EFI/x.efi'].new) and hpcp_mod._full_marked(by_path['boot/efi/EFI/x.efi'].old)
	assert not hpcp_mod._full_marked(by_path['etc/conf'].new)


def test_udev_decode_restores_the_exact_bytes(hpcp_mod):
	"""Review Focus 1: blkid -o udev writes unsafe bytes as \\xNN (a space, a backslash, bytes that are not UTF-8);
	multiCMD decodes undecodable output bytes to the same escape. Both decode to the original bytes."""
	dec = hpcp_mod._udev_decode
	assert dec('röot\\x20=x') == 'röot =x'
	assert dec('a\\x5cb') == 'a\\b'
	assert dec('x\\x5cx41') == 'x\\x41'
	assert dec('a\\xffb') == 'a\udcffb'
	assert dec('') == ''
	assert dec('plain') == 'plain'


def test_stubbed_generation_tests_use_no_real_directory():
	"""The /x/out hazard: a stub that regressed once let a test create and mount /x/out on the real filesystem."""
	with open(__file__, encoding='utf-8') as f:
		assert ("'" + '/x' + '/') not in f.read()


def test_probe_identity_falls_back_to_the_plain_uuid(hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""A blkid that prints ID_FS_UUID without ID_FS_UUID_ENC still gives the UUID (get_partition_details reads identity
	only through _probe_identity)."""
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check',
		lambda argv, **kwargs: ['ID_FS_UUID=ABCD-1234', 'ID_FS_TYPE=vfat'])
	assert hpcp_mod._probe_identity('/dev/x1') == ('vfat', 'ABCD-1234', '')


def test_lsblk_disk_rows_refuses_empty_output(hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda argv, **kwargs: ['', '  '])
	with pytest.raises(RuntimeError, match=r'^Disk error: lsblk printed nothing for /dev/sdz$'):
		hpcp_mod._lsblk_disk_rows('/dev/sdz', 'NAME,SIZE')


def test_lsblk_disk_rows_settles_udev_before_listing(hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Review: sgdisk --info / a GPT write just before (a read-write open) makes udev remove and re-add the partition
	nodes a few ms later; an unsettled lsblk missed the partition or its type, and -dd then copied it with dd."""
	calls = []
	monkeypatch.setattr(hpcp_mod, '_udev_settle', lambda: calls.append('settle'))
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda argv, **kwargs: calls.append(argv[0]) or [
		'NAME="/dev/sdz" SIZE="100" KNAME="/dev/sdz" PKNAME="" TYPE="disk"',
		'NAME="/dev/sdz1" SIZE="50" KNAME="/dev/sdz1" PKNAME="/dev/sdz" TYPE="part"'])
	assert hpcp_mod._lsblk_disk_rows('/dev/sdz', 'NAME,SIZE') == (['/dev/sdz', '100'], [['/dev/sdz1', '50']])
	assert calls == ['settle', 'lsblk']


def test_probe_identity_reads_the_encoded_udev_values(hpcp_mod, reset_hpcp_globals, monkeypatch):
	output = ['ID_FS_UUID=9134403a-3b3f', 'ID_FS_UUID_ENC=9134403a-3b3f', 'ID_FS_UUID_SUB=sub',
		'ID_FS_LABEL=röot_=x', 'ID_FS_LABEL_ENC=röot\\x20=x', 'ID_FS_LABEL_FATBOOT=BOOT', 'ID_FS_TYPE=ext4',
		'ID_FS_USAGE=filesystem']
	calls = []

	def fake(argv, **kwargs):
		calls.append(argv)
		return output

	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', fake)
	assert hpcp_mod._probe_identity('/dev/x1') == ('ext4', '9134403a-3b3f', 'röot =x')
	assert calls == [['blkid', '-p', '-o', 'udev', '/dev/x1']]
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda argv, **kwargs: [])
	assert hpcp_mod._probe_identity('/dev/x2') == ('', '', '')


@pytest.mark.parametrize('enc, raw, label', [
	# blkid keeps an *_ENC value in a 265-byte buffer: a long one is cut, at times mid-escape.
	('a' * 258 + '\\x2', 'a' * 258 + ' and the rest', 'a' * 258 + ' and the rest'),
	# A value ending in a partial escape was cut, however short it reads.
	('a\\x20b\\', 'a b c', 'a b c'),
	('a\\x20b\\x', 'a b c', 'a b c'),
	('a\\x20b\\x4', 'a b c', 'a b c'),
	# 261 bytes or more, in fewer characters (UTF-8 is kept as it is), may have been cut too.
	('ü' * 131, 'ü' * 140, 'ü' * 140),
	# The raw line holds the label's own backslashes as they are; multiCMD escapes only bytes that are not UTF-8.
	('a' * 258 + '\\x5', 'a' * 258 + ' \\x41\\xff', 'a' * 258 + ' \\x41\udcff'),
], ids=['long-mid-escape', 'ends-in-backslash', 'ends-in-x', 'ends-in-x-digit', 'long-in-bytes', 'raw-backslashes'])
def test_probe_identity_reads_a_cut_label_raw(hpcp_mod, reset_hpcp_globals, monkeypatch, enc, raw, label):
	calls = []

	def fake(argv, **kwargs):
		calls.append(argv)
		if '-o' in argv and argv[argv.index('-o') + 1] == 'value':
			return [raw]
		return ['ID_FS_UUID_ENC=u1', 'ID_FS_LABEL_ENC=' + enc, 'ID_FS_TYPE=f2fs']

	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', fake)
	assert hpcp_mod._probe_identity('/dev/x1') == ('f2fs', 'u1', label)
	assert calls == [['blkid', '-p', '-o', 'udev', '/dev/x1'], ['blkid', '-p', '-o', 'value', '-s', 'LABEL', '/dev/x1']]


def test_probe_identity_reads_a_whole_label_from_udev_alone(hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""A 260-character ENC value that ends in a whole escape was not cut: no second probe."""
	calls = []
	enc = 'a' * 250 + 'b\\x5cx\\x20'
	assert len(enc) == 260
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check',
		lambda argv, **kwargs: calls.append(argv) or ['ID_FS_LABEL_ENC=' + enc, 'ID_FS_TYPE=f2fs'])
	assert hpcp_mod._probe_identity('/dev/x1') == ('f2fs', '', 'a' * 250 + 'b\\x ')
	assert len(calls) == 1


def _fake_btrfs_probe(monkeypatch, hpcp_mod, enc, tool_output, have_tool=True):
	"""blkid finds btrfs with label enc; `btrfs filesystem label` prints tool_output. Returns the list of argvs run."""
	calls = []

	def fake(argv, **kwargs):
		calls.append(argv)
		if argv[0] == 'btrfs':
			if not tool_output:
				# what run_command_in_multicmd_with_path_check does for a tool that exits non-zero
				hpcp_mod.ERRORS.append("Task return code error: Command '['btrfs', 'filesystem', 'label']' failed with return code 1.")
			return tool_output
		if '-o' in argv and argv[argv.index('-o') + 1] == 'value':
			return ['from blkid raw']
		return ['ID_FS_UUID_ENC=u1', 'ID_FS_LABEL_ENC=' + enc, 'ID_FS_TYPE=btrfs']

	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', fake)
	monkeypatch.setattr(hpcp_mod, 'check_path', lambda tool: have_tool)
	return calls


def test_probe_identity_reads_a_btrfs_label_with_the_btrfs_tool(hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""blkid 2.23.2 (EL7) cuts a label at 127 bytes, and then trims what is left, so its length does not show the cut."""
	label = 'a' * 120 + ' \\x41 ' + 'b' * 100 + '\\xff'
	calls = _fake_btrfs_probe(monkeypatch, hpcp_mod, 'a' * 120, [label])
	assert hpcp_mod._probe_identity('/dev/x1') == ('btrfs', 'u1', 'a' * 120 + ' \\x41 ' + 'b' * 100 + '\udcff')
	assert calls == [['blkid', '-p', '-o', 'udev', '/dev/x1'], ['btrfs', 'filesystem', 'label', '/dev/x1']]


def test_probe_identity_runs_no_label_tool_for_no_label(hpcp_mod, reset_hpcp_globals, monkeypatch):
	calls = _fake_btrfs_probe(monkeypatch, hpcp_mod, '', ['never'])
	assert hpcp_mod._probe_identity('/dev/x1') == ('btrfs', 'u1', '')
	assert len(calls) == 1


@pytest.mark.parametrize('have_tool, output', [(True, []), (True, ['']), (False, ['never'])], ids=['failed', 'printed-nothing', 'no-tool'])
def test_probe_identity_keeps_blkids_btrfs_label_when_the_tool_gives_none(hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, have_tool, output):
	"""A disk can be read on a system without btrfs-progs, or with a device the tool cannot open: blkid still answers."""
	_fake_btrfs_probe(monkeypatch, hpcp_mod, 'short\\x20label', output, have_tool=have_tool)
	assert hpcp_mod._probe_identity('/dev/x1') == ('btrfs', 'u1', 'short label')
	assert capsys.readouterr().err == ''
	assert hpcp_mod.ERRORS == []


def test_probe_identity_reads_a_cut_btrfs_label_from_the_tool_alone(hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""The raw blkid probe is for a cut label no tool answered for: a tool's label is whole."""
	calls = _fake_btrfs_probe(monkeypatch, hpcp_mod, 'a' * 258 + '\\x2', ['the tool label'])
	assert hpcp_mod._probe_identity('/dev/x1')[2] == 'the tool label'
	assert calls == [['blkid', '-p', '-o', 'udev', '/dev/x1'], ['btrfs', 'filesystem', 'label', '/dev/x1']]


def test_probe_identity_falls_back_to_the_raw_probe_for_a_cut_btrfs_label(hpcp_mod, reset_hpcp_globals, monkeypatch):
	_fake_btrfs_probe(monkeypatch, hpcp_mod, 'a' * 258 + '\\x2', [], have_tool=False)
	assert hpcp_mod._probe_identity('/dev/x1')[2] == 'from blkid raw'


@pytest.mark.skipif(shutil.which('mkfs.btrfs') is None or shutil.which('blkid') is None, reason='needs mkfs.btrfs and blkid')
def test_probe_identity_reads_a_long_btrfs_label_exactly(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""A 249-byte btrfs label of spaces and backslashes needs more than blkid's 265-byte ENC buffer (libblkid trims
	a label's trailing whitespace on every path, so it ends in a letter)."""
	label = ('a b\\x41 ' * 40)[:249]
	image = tmp_path / 'btrfs.img'
	with open(str(image), 'wb') as f:
		f.truncate(128 << 20)
	_run('mkfs.btrfs', '-q', '-f', '-L', label, image)
	assert hpcp_mod._probe_identity(str(image))[2] == label


@pytest.mark.skipif(shutil.which('mkfs.btrfs') is None or shutil.which('btrfs') is None or shutil.which('blkid') is None, reason='needs btrfs-progs and blkid')
@pytest.mark.parametrize('label', ['b' * 200, 'a' * 124 + '  ' + 'c' * 40, 'ü' * 100], ids=['long', 'space-where-blkid-cuts', 'multibyte'])
def test_probe_identity_reads_a_btrfs_label_past_127_bytes(tmp_path, hpcp_mod, reset_hpcp_globals, label):
	image = tmp_path / 'btrfs.img'
	with open(str(image), 'wb') as f:
		f.truncate(128 << 20)
	_run('mkfs.btrfs', '-q', '-f', '-L', label, image)
	assert hpcp_mod._probe_identity(str(image))[2] == label


@pytest.mark.skipif(shutil.which('mkfs.ntfs') is None or shutil.which('ntfslabel') is None or shutil.which('blkid') is None, reason='needs ntfsprogs and blkid')
@pytest.mark.parametrize('label', ['n' * 128, 'ü' * 100], ids=['longest', 'multibyte'])
def test_probe_identity_reads_an_ntfs_label_past_127_bytes(tmp_path, hpcp_mod, reset_hpcp_globals, label):
	image = tmp_path / 'ntfs.img'
	with open(str(image), 'wb') as f:
		f.truncate(32 << 20)
	_run('mkfs.ntfs', '-Q', '-F', '-L', label, image)
	assert hpcp_mod._probe_identity(str(image))[2] == label


def test_probe_identity_asks_ntfslabel_for_an_ntfs_label(hpcp_mod, reset_hpcp_globals, monkeypatch):
	calls = []
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda argv, **kwargs: calls.append(argv)
		or (['n' * 128] if argv[0] == 'ntfslabel' else ['ID_FS_LABEL_ENC=' + 'n' * 127, 'ID_FS_TYPE=ntfs']))
	monkeypatch.setattr(hpcp_mod, 'check_path', lambda tool: True)
	assert hpcp_mod._probe_identity('/dev/x1')[2] == 'n' * 128
	assert calls[1] == ['ntfslabel', '/dev/x1']


@pytest.mark.parametrize('line, name', [
	("Partition name: 'it's a  name '", "it's a  name "),
	("Partition name: ''", ''),
	("Partition name: '   '", '   '),
	("Partition name: 'a'b'c'", "a'b'c"),
	("Partition name: 'Ünïcode ✓'", 'Ünïcode ✓'),
])
def test_get_partition_details_reads_gpt_names_exactly(hpcp_mod, reset_hpcp_globals, monkeypatch, line, name):
	"""Review Focus 2: sgdisk prints the name raw between quotes (a quote inside it included)."""
	sgdisk_output = ['Partition GUID code: 0FC63DAF-8483-4772-8E79-3D69D8477DE4 (Linux filesystem)',
		'Partition unique GUID: 11111111-1111-1111-1111-111111111111', line,
		'Attribute flags: 0000000000000000', 'Partition size: 2048 sectors (1.0 MiB)']

	def fake(argv, **kwargs):
		if argv[0] == 'sgdisk':
			return sgdisk_output
		if argv[0] == 'blkid':
			return ['ID_FS_TYPE=ext4', 'ID_FS_LABEL_ENC=a\\x3db']
		return ['']

	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', fake)
	monkeypatch.setattr(hpcp_mod, 'get_target_partition', lambda device, partition: ('/dev/x1', None))
	monkeypatch.setattr(hpcp_mod, 'MIRROR_FS_PARAMS', False)
	hpcp_mod.get_partition_details.cache_clear()
	try:
		details = hpcp_mod.get_partition_details('/dev/x', '1')
	finally:
		hpcp_mod.get_partition_details.cache_clear()
	assert details['partition_name'] == name
	assert (details['fs_type'], details['fs_label']) == ('ext4', 'a=b')


@pytest.mark.parametrize('name', ['guid code: x', 'Partition unique GUID: y', 'attribute flags: 1', 'partition size: 5 sectors'])
def test_get_partition_details_anchors_each_sgdisk_field(hpcp_mod, reset_hpcp_globals, monkeypatch, name):
	"""Each sgdisk --info field is matched at the start of its line: a GPT name holding another field's label is the
	name, and the GUID, attribute and size fields stay as sgdisk printed them."""
	sgdisk_output = ['Partition GUID code: 0FC63DAF-8483-4772-8E79-3D69D8477DE4 (Linux filesystem)',
		'Partition unique GUID: 11111111-1111-1111-1111-111111111111', 'First sector: 2048 (at 1024.0 KiB)',
		'Last sector: 4095 (at 2.0 MiB)', 'Partition size: 2048 sectors (1.0 MiB)', 'Attribute flags: 0000000000000004',
		f"Partition name: '{name}'"]
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda argv, **kwargs: sgdisk_output)
	hpcp_mod.get_partition_details.cache_clear()
	try:
		details = hpcp_mod.get_partition_details('/dev/x', '1', identity=False)
	finally:
		hpcp_mod.get_partition_details.cache_clear()
	assert details['partition_name'] == name
	assert details['partition_guid_code'] == '0FC63DAF-8483-4772-8E79-3D69D8477DE4'
	assert details['unique_partition_guid'] == '11111111-1111-1111-1111-111111111111'
	assert details['partition_attrs'] == '0000000000000004'
	assert details['size'] == 2048 * 512
	assert details['first_sector'] == 2048  # (what the BIOS-boot warning of a clone goes by)


def test_exfat_serial_is_passed_in_exfatlabel_form(hpcp_mod):
	"""exfatlabel -i rejects blkid's XXXX-XXXX form ("invalid serial number") and takes 0xXXXXXXXX."""
	assert hpcp_mod._fs_identity_commands('exfat', '/dev/x1', uuid='ABCD-1234') == [['exfatlabel', '-i', '/dev/x1', '0xABCD1234']]


_AWKWARD_NAME_1 = "it's a  name "
_AWKWARD_NAME_2 = 'Ünïcode ✓'
_AWKWARD_LABEL = 'röot =x'
_HAS_EXFAT = shutil.which('mkfs.exfat') is not None and shutil.which('exfatlabel') is not None


def _make_identity_disk(path, names, label, exfat_serial=None):
	"""64 MiB GPT disk: p1 vfat (name names[0]), p2 ext4 (name names[1], label label), p3 exFAT (when the tools
	exist; serial exfat_serial, label 'dàta')."""
	with open(str(path), 'wb') as f:
		f.truncate(64 << 20)
	argv = ['sgdisk', '-n1:2048:+16M', '-t1:EF00', f'-c1:{names[0]}', '-n2:0:+24M', '-t2:8300', f'-c2:{names[1]}']
	if _HAS_EXFAT:
		argv += ['-n3:0:+16M', '-t3:0700', '-c3:data']
	_run(*(argv + [path]))
	with _attached(path) as loop:
		_run('mkfs.vfat', loop + 'p1')
		_run('mkfs.ext4', '-q', '-F', '-L', label, loop + 'p2')
		if _HAS_EXFAT:
			_run('mkfs.exfat', '-L', 'dàta', loop + 'p3')
			if exfat_serial:
				_run('exfatlabel', '-i', loop + 'p3', exfat_serial)


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_disk_patch_writes_awkward_labels_names_and_exfat_serials_exactly(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Spec Part 1: a golden whose GPT names hold an apostrophe, double and trailing spaces and non-ASCII
	characters, whose ext4 label is non-ASCII with a space and '=', and whose exFAT serial differs: the node ends
	with exactly those values."""
	base, golden = tmp_path / 'base.img', tmp_path / 'golden.img'
	_make_identity_disk(base, ('ESP', 'root'), 'ROOT', exfat_serial='0x11112222')
	shutil.copyfile(str(base), str(golden))
	_run('sgdisk', f'-c1:{_AWKWARD_NAME_1}', f'-c2:{_AWKWARD_NAME_2}', golden)
	with _attached(golden) as loop:
		_run('e2label', loop + 'p2', _AWKWARD_LABEL)
		if _HAS_EXFAT:
			_run('exfatlabel', '-i', loop + 'p3', '0xABCD1234')
	patch = str(tmp_path / 'patch.img')
	with _session(hpcp_mod) as (mount_points, loop_devices):
		assert hpcp_mod.process_get_disk_diff_image([str(golden)], [str(base)], patch, mount_points, loop_devices, max_workers=1) == patch
	target = tmp_path / 'node.img'
	shutil.copyfile(str(base), str(target))
	summary = _apply(hpcp_mod, patch, target)
	assert summary['failed'] == 0
	# From the image: sgdisk on the loop device makes udev re-read the table, and the partition nodes vanish for a moment.
	names = [subprocess.run(['sgdisk', '-i', str(number), str(target)], capture_output=True, text=True).stdout for number in (1, 2)]
	assert f"Partition name: '{_AWKWARD_NAME_1}'" in names[0] and f"Partition name: '{_AWKWARD_NAME_2}'" in names[1]
	with _attached(target, read_only=True) as loop:
		assert hpcp_mod._probe_identity(loop + 'p2')[2] == _AWKWARD_LABEL
		if _HAS_EXFAT:
			assert hpcp_mod._probe_identity(loop + 'p3')[1] == 'ABCD-1234'


def _lsblk_p(name, size, kname, pkname, kind):
	"""One `lsblk -p -nb -P` line."""
	return f'NAME="{name}" SIZE="{size}" KNAME="{kname}" PKNAME="{pkname}" TYPE="{kind}"'


@pytest.mark.parametrize('disk, lsblk, partitions, largest', [
	# An LVM LV spanning both partitions: larger than either, its name ends in '2', and it is not a partition.
	('/dev/cciss/c0d0', [_lsblk_p('/dev/cciss/c0d0', 1000, '/dev/cciss!c0d0', '', 'disk'),
		_lsblk_p('/dev/mapper/vg-data2', 990, '/dev/dm-3', '/dev/cciss!c0d0p1', 'lvm'),
		_lsblk_p('/dev/cciss/c0d0p1', 400, '/dev/cciss!c0d0p1', '/dev/cciss!c0d0', 'part'),
		_lsblk_p('/dev/cciss/c0d0p2', 600, '/dev/cciss!c0d0p2', '/dev/cciss!c0d0', 'part')],
		['/dev/cciss/c0d0p1', '/dev/cciss/c0d0p2'], '/dev/cciss/c0d0p2'),
	('/dev/disk/by-id/ata-DISK', [_lsblk_p('/dev/sda', 1000, '/dev/sda', '', 'disk'),
		_lsblk_p('/dev/sda1', 400, '/dev/sda1', '/dev/sda', 'part'), _lsblk_p('/dev/sda2', 600, '/dev/sda2', '/dev/sda', 'part'),
		_lsblk_p('/dev/mapper/luks-2', 584, '/dev/dm-0', '/dev/sda2', 'crypt')], ['/dev/sda1', '/dev/sda2'], '/dev/sda2'),
	('/dev/loop7', [_lsblk_p('/dev/loop7', 1000, '/dev/loop7', '', 'loop'),
		_lsblk_p('/dev/mapper/hpcp-holder-1', 900, '/dev/dm-1', '/dev/loop7p1', 'dm'),
		_lsblk_p('/dev/loop7p1', 900, '/dev/loop7p1', '/dev/loop7', 'part')], ['/dev/loop7p1'], '/dev/loop7p1'),
	# dm multipath: NAME (/dev/mapper/...) differs from KNAME (/dev/dm-N); parents are kernel names.
	('/dev/mapper/mpatha', [_lsblk_p('/dev/mapper/mpatha', 1000, '/dev/dm-0', '', 'mpath'),
		_lsblk_p('/dev/mapper/mpatha1', 400, '/dev/dm-1', '/dev/dm-0', 'part'),
		_lsblk_p('/dev/mapper/mpatha2', 600, '/dev/dm-2', '/dev/dm-0', 'part')],
		['/dev/mapper/mpatha1', '/dev/mapper/mpatha2'], '/dev/mapper/mpatha2'),
	# A whole-disk filesystem image: no partitions, so the disk itself is the largest.
	('/dev/loop8', [_lsblk_p('/dev/loop8', 1000, '/dev/loop8', '', 'loop')], [], '/dev/loop8'),
	# A disk that is a member of a partitioned md array: the array's partitions are TYPE part, but not the disk's.
	('/dev/loop9', [_lsblk_p('/dev/loop9', 1000, '/dev/loop9', '', 'loop'),
		_lsblk_p('/dev/md127', 990, '/dev/md127', '/dev/loop9', 'raid1'),
		_lsblk_p('/dev/md127p1', 400, '/dev/md127p1', '/dev/md127', 'part'),
		_lsblk_p('/dev/md127p2', 500, '/dev/md127p2', '/dev/md127', 'part')], [], '/dev/loop9'),
	# An md array on partition 1, partitioned itself: only the disk's own partitions count.
	('/dev/sdb', [_lsblk_p('/dev/sdb', 1000, '/dev/sdb', '', 'disk'),
		_lsblk_p('/dev/sdb1', 600, '/dev/sdb1', '/dev/sdb', 'part'),
		_lsblk_p('/dev/md126', 590, '/dev/md126', '/dev/sdb1', 'raid1'),
		_lsblk_p('/dev/md126p1', 580, '/dev/md126p1', '/dev/md126', 'part'),
		_lsblk_p('/dev/sdb2', 400, '/dev/sdb2', '/dev/sdb', 'part')], ['/dev/sdb1', '/dev/sdb2'], '/dev/sdb1'),
])
def test_partition_paths_come_from_lsblk_full_names(hpcp_mod, reset_hpcp_globals, monkeypatch, disk, lsblk, partitions, largest):
	"""lsblk -p prints each node's full path (cciss, by-id and kpartx alike), so those are used as they are. lsblk
	also lists every device stacked on the disk's partitions and those devices' own partitions (md127p1): only TYPE
	part rows whose parent (PKNAME) is the disk itself (its KNAME) are partitions."""
	argvs = []
	def fake_lsblk(argv, **kwargs):
		argvs.append(argv)
		return list(lsblk)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', fake_lsblk)
	monkeypatch.setattr(hpcp_mod, '_udev_settle', lambda: None)  # where udevadm exists (test_lsblk_disk_rows_settles_...)
	assert hpcp_mod.get_partitions(disk) == partitions
	assert hpcp_mod.get_largest_partition(disk) == largest
	assert all('-p' in argv and '-P' in argv and argv[argv.index('-o') + 1] == 'NAME,SIZE,KNAME,PKNAME,TYPE' for argv in argvs)


@pytest.mark.parametrize('disk, lsblk, kernel_partitions, partitions', [
	# lsblk 2.23.2 (EL7) and 2.32.1 (EL8) call a loop device's partitions TYPE loop.
	('/dev/loop3', [_lsblk_p('/dev/loop3', 1000, '/dev/loop3', '', 'loop'),
		_lsblk_p('/dev/loop3p1', 400, '/dev/loop3p1', '/dev/loop3', 'loop'),
		_lsblk_p('/dev/loop3p2', 600, '/dev/loop3p2', '/dev/loop3', 'loop')],
		{'/dev/loop3p1', '/dev/loop3p2'}, ['/dev/loop3p1', '/dev/loop3p2']),
	# TYPE is only ever a hint: a partitioned array's partition under any name it may have there.
	('/dev/md0', [_lsblk_p('/dev/md0', 1000, '/dev/md0', '', 'raid1'),
		_lsblk_p('/dev/md0p1', 900, '/dev/md0p1', '/dev/md0', 'md')], {'/dev/md0p1'}, ['/dev/md0p1']),
	# A loop device stacked on a partition is no partition of the disk, whatever its name: wrong parent, and sysfs says no.
	('/dev/sdc', [_lsblk_p('/dev/sdc', 1000, '/dev/sdc', '', 'disk'),
		_lsblk_p('/dev/sdc1', 900, '/dev/sdc1', '/dev/sdc', 'part'),
		_lsblk_p('/dev/loop4', 800, '/dev/loop4', '/dev/sdc1', 'loop')], {'/dev/sdc1'}, ['/dev/sdc1']),
	# A partition of an array on the disk: the kernel calls it a partition, but of the array.
	('/dev/loop5', [_lsblk_p('/dev/loop5', 1000, '/dev/loop5', '', 'loop'),
		_lsblk_p('/dev/md127', 990, '/dev/md127', '/dev/loop5', 'raid1'),
		_lsblk_p('/dev/md127p1', 400, '/dev/md127p1', '/dev/md127', 'md')], {'/dev/md127p1'}, []),
], ids=['loop', 'md', 'loop-on-a-partition', 'partition-of-an-array'])
def test_a_partition_is_what_the_kernel_says_whatever_lsblk_calls_it(hpcp_mod, reset_hpcp_globals, monkeypatch, disk, lsblk, kernel_partitions, partitions):
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda argv, **kwargs: list(lsblk))
	monkeypatch.setattr(hpcp_mod, '_udev_settle', lambda: None)
	monkeypatch.setattr(hpcp_mod, '_is_kernel_partition', lambda device: device in kernel_partitions)
	assert hpcp_mod.get_partitions(disk) == partitions


def test_is_kernel_partition_reads_sysfs(tmp_path, hpcp_mod):
	"""The kernel's own answer: a device with a 'partition' file in its sysfs directory, under its kernel name."""
	for name in ('loop0', 'loop0p1', 'cciss!c0d0p1', 'dm-1'):
		(tmp_path / name).mkdir()
	(tmp_path / 'loop0p1' / 'partition').write_text('1\n')
	(tmp_path / 'cciss!c0d0p1' / 'partition').write_text('1\n')
	check = lambda device: hpcp_mod._is_kernel_partition(device, sys_block_path=str(tmp_path))
	assert check('/dev/loop0p1') and check('/dev/cciss!c0d0p1') and check('/dev/cciss/c0d0p1')
	assert not check('/dev/loop0') and not check('/dev/dm-1') and not check('/dev/nosuch')


def test_target_partition_uses_lsblk_full_names(hpcp_mod, reset_hpcp_globals, monkeypatch):
	argvs = []
	def fake_lsblk(argv, **kwargs):
		argvs.append(argv)
		# A dm holder of partition 1 whose name ends in '2' comes before the partitions, as lsblk lists it.
		return ['NAME="/dev/cciss/c0d0" KNAME="/dev/cciss!c0d0" PKNAME="" TYPE="disk"',
			'NAME="/dev/mapper/hpcp-holder-2" KNAME="/dev/dm-0" PKNAME="/dev/cciss!c0d0p1" TYPE="dm"',
			'NAME="/dev/cciss/c0d0p1" KNAME="/dev/cciss!c0d0p1" PKNAME="/dev/cciss!c0d0" TYPE="part"',
			'NAME="/dev/cciss/c0d0p2" KNAME="/dev/cciss!c0d0p2" PKNAME="/dev/cciss!c0d0" TYPE="part"']
	monkeypatch.setattr(hpcp_mod, 'create_loop_device', lambda image: '/dev/cciss/c0d0')
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', fake_lsblk)
	monkeypatch.setattr(hpcp_mod, '_udev_settle', lambda: None)
	assert hpcp_mod.get_target_partition('/tmp/not-a-device.img', '2') == ('/dev/cciss/c0d0p2', '/dev/cciss/c0d0')
	assert '-P' in argvs[0] and argvs[0][argvs[0].index('-o') + 1] == 'NAME,KNAME,PKNAME,TYPE'


def test_lsblk_pairs_decode_escapes(hpcp_mod):
	"""Review Focus 2: lsblk -P writes special characters as \\xNN escapes."""
	assert hpcp_mod._lsblk_pairs('NAME="/dev/mapper/a\\x20b" SIZE="7" PKNAME=""') == {'NAME': '/dev/mapper/a b', 'SIZE': '7', 'PKNAME': ''}


def test_dev_path(hpcp_mod):
	assert hpcp_mod._dev_path('cciss!c0d0p1') == '/dev/cciss/c0d0p1'
	assert hpcp_mod._dev_path('nvme0n1p2') == '/dev/nvme0n1p2'


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
def test_lsblk_partition_paths_exist_on_a_real_loop_disk(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""On a real attached GPT disk, get_partitions and get_largest_partition return nodes that exist."""
	image = tmp_path / 'disk.img'
	with open(str(image), 'wb') as f:
		f.truncate(64 << 20)
	_run('sgdisk', '-n1:2048:+16M', '-n2:0:+24M', image)
	with _attached(image, read_only=True) as loop:
		paths = hpcp_mod.get_partitions(loop)
		assert paths == [loop + 'p1', loop + 'p2']
		assert all(os.path.exists(path) for path in paths)
		assert hpcp_mod.get_largest_partition(loop) == loop + 'p2'


@requires_root_and_disk_tools
@pytest.mark.root
@pytest.mark.loop
@pytest.mark.skipif(shutil.which('dmsetup') is None, reason='needs dmsetup')
def test_a_device_mapper_holder_is_never_taken_for_a_partition(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""lsblk -l lists a dm-linear device on partition 1 ahead of the partitions, and with -p its path is real: whose
	name ends in '2', it must be neither returned as a partition nor matched as partition 2, whose identity -dd copies."""
	image = tmp_path / 'disk.img'
	with open(str(image), 'wb') as f:
		f.truncate(64 << 20)
	_run('sgdisk', '-n1:2048:+16M', '-n2:0:+24M', image)
	holder = f'hpcp-holder-{os.getpid()}-2'
	with _attached(image) as loop:
		_run('mkfs.ext4', '-q', '-F', '-L', 'DMLABEL', loop + 'p1')
		_run('mkfs.ext4', '-q', '-F', '-L', 'P2LABEL', loop + 'p2')
		with open(f'/sys/class/block/{os.path.basename(loop)}p1/size') as f:
			sectors = int(f.read())
		_run('dmsetup', 'create', holder, '--table', f'0 {sectors} linear {loop}p1 0')
		try:
			if shutil.which('udevadm'):
				subprocess.run(['udevadm', 'settle'], capture_output=True)
			listing = subprocess.run(['lsblk', '-p', '-nbl', '-o', 'NAME', loop], capture_output=True, text=True).stdout.split()
			assert '/dev/mapper/' + holder in listing, listing
			hpcp_mod.get_partition_details.cache_clear()
			assert hpcp_mod.get_partitions(loop) == [loop + 'p1', loop + 'p2']
			assert hpcp_mod.get_largest_partition(loop) == loop + 'p2'
			assert hpcp_mod.get_target_partition(loop, '2') == (loop + 'p2', None)
			assert hpcp_mod.get_partition_details(loop, '2')['fs_label'] == 'P2LABEL'
		finally:
			hpcp_mod.get_partition_details.cache_clear()
			subprocess.run(['dmsetup', 'remove', '--retry', holder], capture_output=True)


def _refusal_target(hpcp_mod, tmp_path, monkeypatch, sections=(), kinds=None, payload=True, raw_size=1 << 20):
	"""A hand-made disk patch with a changed raw area on partition 2 and a target whose raw areas would be hashed;
	returns (volume, layout, hashed, mounted): hashed lists every _hash_area call, mounted every _mount_partition call."""
	raws = [('part2', 'raw/part2.img', _A, _B, raw_size)]
	volume, layout = _hand_made_disk_patch(hpcp_mod, tmp_path, monkeypatch, sections=sections, raws=raws, kinds=kinds, open_target=True)
	if payload:
		path = os.path.join(volume, 'raw', 'part2.img')
		os.makedirs(os.path.dirname(path))
		with open(path, 'wb') as f:
			f.truncate(raw_size)
	monkeypatch.setattr(hpcp_mod, '_refuse_if_image_in_use', lambda image: None)
	monkeypatch.setattr(hpcp_mod, '_attach_disk', lambda path, ro, loops: '/dev/fake')
	monkeypatch.setattr(hpcp_mod, '_partition_table_type', lambda device: 'gpt')
	monkeypatch.setattr(hpcp_mod, 'read_disk_layout', lambda disk, name=None, **kwargs: layout)
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda: [])
	monkeypatch.setattr(hpcp_mod, '_swap_devices', lambda: set())
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (7, 0))
	monkeypatch.setattr(hpcp_mod, '_partition_in_use', lambda device, devnum, entries, swaps: '')
	monkeypatch.setattr(hpcp_mod, '_exclusive_refusals', lambda devices: [])
	hashed = []
	monkeypatch.setattr(hpcp_mod, '_hash_area', lambda path, offset=0, length=None, direct=False: hashed.append(path) or _A)
	mounted = []
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: mounted.append(device))
	return volume, layout, hashed, mounted


def test_read_only_live_section_is_refused_before_any_raw_hash(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	volume, _, hashed, mounted = _refusal_target(hpcp_mod, tmp_path, monkeypatch, sections=[('part1', _one_row(hpcp_mod))])
	monkeypatch.setattr(hpcp_mod, '_live_mount', lambda devnum, entries, device='': ('/boot/efi', True) if device == '/dev/fake1' else (None, False))
	with pytest.raises(RuntimeError, match='^' + re.escape('Disk in use: partition 1 is mounted read-only at /boot/efi; apply this patch offline') + '$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert hashed == []


def test_unsupported_identity_change_is_refused_before_any_raw_hash(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	kinds = dict(_GOLDEN_KINDS)
	kinds[3] = ('fs', 'ntfs', 40 << 20)
	volume, _, hashed, mounted = _refusal_target(hpcp_mod, tmp_path, monkeypatch, sections=[('part1', _one_row(hpcp_mod))], kinds=kinds)
	path = os.path.join(volume, '.hpcp_diff', 'disk.tsv')
	rows = [row._replace(new='NEW-UUID') if (row.number, row.field) == ('3', 'fs_uuid') else row for row in hpcp_mod.read_disk_tsv(path)]
	hpcp_mod.write_disk_tsv(path, rows)
	with pytest.raises(RuntimeError, match=r'^Identity change error: .*nothing applied \(use -fa to apply the rest\)$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert hashed == [] and mounted == []


def test_exclusive_refusal_comes_before_any_raw_hash(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	volume, _, hashed, mounted = _refusal_target(hpcp_mod, tmp_path, monkeypatch, sections=[('part1', _one_row(hpcp_mod))])
	seen = []
	monkeypatch.setattr(hpcp_mod, '_exclusive_refusals', lambda devices: seen.append(dict(devices)) or ['partition 2 is held'])
	with pytest.raises(RuntimeError, match='^' + re.escape('Disk in use: partition 2 is held; nothing applied') + '$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert hashed == [] and mounted == [] and seen == [{2: '/dev/fake2'}]


def test_missing_raw_payload_is_refused_before_any_raw_hash(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	volume, _, hashed, mounted = _refusal_target(hpcp_mod, tmp_path, monkeypatch, sections=[('part1', _one_row(hpcp_mod))], payload=False)
	with pytest.raises(RuntimeError, match='^' + re.escape('Incomplete patch: raw payload raw/part2.img is missing or damaged; nothing applied') + '$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert hashed == [] and mounted == []


def test_unmountable_section_is_refused_before_any_raw_hash(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	volume, _, hashed, mounted = _refusal_target(hpcp_mod, tmp_path, monkeypatch, sections=[('part1', _one_row(hpcp_mod))])
	monkeypatch.setattr(hpcp_mod, '_live_mount', lambda devnum, entries, device='': (None, False))
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: None)
	with pytest.raises(RuntimeError, match='^' + re.escape('Disk layout mismatch: partition 1 (vfat) cannot be mounted read-write; nothing applied') + '$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert hashed == []


def test_wrong_size_raw_payload_is_refused_before_any_hash_or_mount(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	volume, _, hashed, mounted = _refusal_target(hpcp_mod, tmp_path, monkeypatch, sections=[('part1', _one_row(hpcp_mod))])
	with open(os.path.join(volume, 'raw', 'part2.img'), 'r+b') as f:
		f.truncate((1 << 20) - 1)
	with pytest.raises(RuntimeError, match='^' + re.escape('Incomplete patch: raw payload raw/part2.img is missing or damaged; nothing applied') + '$'):
		hpcp_mod.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])
	assert hashed == [] and mounted == []


def _generation_fakes(hpcp_mod, monkeypatch, tmp_path, new_raw_size=1 << 20, old_raw_size=1 << 20, raw_changes=True):
	"""Fake disks for process_get_disk_diff_image: p1 vfat (a section), p2 raw. Returns calls: the order of
	_hash_area / _partition_changes calls."""
	new = _layout({1: _part(fs_type='vfat', device='/dev/new1'), 2: _part(fs_type='', size=new_raw_size, device='/dev/new2')})
	old = _layout({1: _part(fs_type='vfat', device='/dev/old1'), 2: _part(fs_type='', size=old_raw_size, device='/dev/old2')})
	layouts = {'/dev/newdisk': new, '/dev/olddisk': old}
	monkeypatch.setattr(hpcp_mod, '_attach_disk', lambda path, ro, loops: '/dev/newdisk' if path.endswith('new.img') else '/dev/olddisk')
	monkeypatch.setattr(hpcp_mod, 'read_disk_layout', lambda disk, name=None, **kwargs: layouts[disk])
	monkeypatch.setattr(hpcp_mod, '_mountinfo_entries', lambda: [])
	monkeypatch.setattr(hpcp_mod, '_swap_devices', lambda: set())
	monkeypatch.setattr(hpcp_mod, '_refuse_raw_in_use', lambda number, disks, entries, swaps: None)
	monkeypatch.setattr(hpcp_mod, '_mount_partition', lambda device, read_only, mount_points: str(tmp_path))
	monkeypatch.setattr(hpcp_mod, '_release_mount', lambda root, mount_points: None)
	monkeypatch.setattr(hpcp_mod, '_live_mount', lambda devnum, entries, device='': (None, False))
	monkeypatch.setattr(hpcp_mod, '_device_number', lambda device: (7, 0))
	calls = []

	def changes(*args, **kwargs):
		calls.append('section')
		return []

	def hash_area(path, offset=0, length=None, direct=False):
		calls.append(path)
		return 'new' if raw_changes and path.startswith('/dev/new') else 'old'

	monkeypatch.setattr(hpcp_mod, '_partition_changes', changes)
	monkeypatch.setattr(hpcp_mod, '_hash_area', hash_area)
	for name in ('new.img', 'old.img'):
		(tmp_path / name).write_bytes(b'')
	return calls


def test_generation_refuses_a_raw_size_change_before_hashing(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	calls = _generation_fakes(hpcp_mod, monkeypatch, tmp_path, new_raw_size=2 << 20)
	with pytest.raises(RuntimeError, match=r'^Disk layout mismatch: partition 2 is a raw area and its size changed'):
		hpcp_mod.process_get_disk_diff_image([str(tmp_path / 'new.img')], [str(tmp_path / 'old.img')], str(tmp_path / 'p.img'), [], [], max_workers=1)
	assert calls == []


def test_generation_hashes_raw_areas_before_any_section(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	calls = _generation_fakes(hpcp_mod, monkeypatch, tmp_path, raw_changes=False)
	assert hpcp_mod.process_get_disk_diff_image([str(tmp_path / 'new.img')], [str(tmp_path / 'old.img')], str(tmp_path / 'p.img'), [], [], max_workers=1) is None
	assert calls.index('section') > max(calls.index('/dev/old2'), calls.index('/dev/new2'))


def test_generation_refuses_a_raw_area_too_large_for_dis_before_any_section(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Spec Part 2 item 2: the changed raw areas alone force a split and the largest one does not fit a volume."""
	calls = _generation_fakes(hpcp_mod, monkeypatch, tmp_path, new_raw_size=300 << 20, old_raw_size=300 << 20)
	with pytest.raises(RuntimeError, match=r'^Diff image error: a raw area of .* must fit in one patch volume; use -dis \d+MiB or larger$'):
		hpcp_mod.process_get_disk_diff_image([str(tmp_path / 'new.img')], [str(tmp_path / 'old.img')], str(tmp_path / 'p.img'), [], [],
			dest_image_size=100 << 20, max_workers=1)
	assert 'section' not in calls


def test_generation_does_not_refuse_an_unchanged_large_raw_area(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	calls = _generation_fakes(hpcp_mod, monkeypatch, tmp_path, new_raw_size=300 << 20, old_raw_size=300 << 20, raw_changes=False)
	assert hpcp_mod.process_get_disk_diff_image([str(tmp_path / 'new.img')], [str(tmp_path / 'old.img')], str(tmp_path / 'p.img'), [], [],
		dest_image_size=100 << 20, max_workers=1) is None
	assert 'section' in calls


@pytest.mark.parametrize('pattern', ['/', '*/'])
def test_disk_generation_refuses_a_root_matching_exclude_before_attaching(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, pattern):
	new, old, out = _fake_disk_paths(tmp_path)
	_fake_generation(hpcp_mod, monkeypatch, tmp_path, {}, {})
	def attach(*args, **kwargs):
		raise AssertionError('no disk may be attached before the refusal')
	monkeypatch.setattr(hpcp_mod, '_attach_disk', attach)
	with pytest.raises(RuntimeError, match=r'^Invalid arguments: exclude pattern .* matches the root of the filesystem'):
		hpcp_mod.process_get_disk_diff_image([new], [old], out, [], [], exclude=frozenset([pattern]), max_workers=1)


def test_a_blank_x_line_does_not_empty_a_partition_comparison(tmp_path, hpcp_mod, reset_hpcp_globals):
	hpcp_mod.HASH_SIZE = 65536
	new, base = tmp_path / 'new', tmp_path / 'base'
	_write(base / 'etc' / 'os-release', 'old')
	_write(new / 'etc' / 'os-release', 'newer')
	xfile = tmp_path / 'x.txt'
	xfile.write_text('/var/log/*\n\n')
	exclude = hpcp_mod.format_exclude(None, str(xfile))
	rows = hpcp_mod._partition_changes(str(new), str(base), [], [], exclude, False, 1, False)
	assert ('M', 'etc/os-release') in {(row.op, row.path) for row in rows}


# ---- 9.73: untrusted patch shapes refused before anything changes (review D4, D5, D7, D8) ----

def test_preflight_refuses_a_section_without_a_usable_payload_directory(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Review D4: partN a symlink on every volume leaves no payload root; a section of only deletes and directory rows
	passed the file-payload check and then failed with IndexError after its deletes."""
	hpcp_mod.HASH_SIZE = 65536
	target = tmp_path / 'target'
	gone = _write(target / 'gone.txt', 'bye')
	(tmp_path / 'outside').mkdir()
	volume = tmp_path / 'vol'
	volume.mkdir()
	os.symlink(str(tmp_path / 'outside'), str(volume / 'part1'))
	R = hpcp_mod.ChangeRow
	rows = [R('D', 'gone.txt', hpcp_mod.get_entry_state(gone), '-'), R('A', 'newdir/', '-', 'd:40755:0:0:-')]
	roots = hpcp_mod._section_volume_roots([str(volume)], 'part1')
	plan = hpcp_mod._plan_section('part1', rows, roots, str(target), True, False, 1)
	with pytest.raises(RuntimeError, match=r'^Incomplete patch: .*part1.*nothing applied'):
		hpcp_mod._preflight_section(plan)
	assert os.path.exists(gone) and not (target / 'newdir').exists()


@pytest.mark.parametrize('volume_field', ['1/0', '0/0', '1/-3', '2/1'])
def test_load_patch_refuses_an_impossible_volume_field(tmp_path, hpcp_mod, reset_hpcp_globals, volume_field):
	"""Review D5: a count below 1 (or a number outside 1..count) is a format error, not an IndexError."""
	volume = tmp_path / 'vol'
	diff_dir = volume / '.hpcp_diff'
	diff_dir.mkdir(parents=True)
	hpcp_mod.write_changes(str(diff_dir / 'part1.changes.tsv'), [])
	meta = dict(_disk_meta(), patch_id='p1', volume=volume_field, sections=[('part1', 'part1', 'part1.changes.tsv')], raws=[])
	hpcp_mod.write_manifest(str(diff_dir / 'manifest'), meta)
	with pytest.raises(RuntimeError, match=r'^Patch format error: .*bad volume field'):
		hpcp_mod._load_patch([str(volume)])


def test_patch_error_has_its_own_return_code(hpcp_mod, reset_hpcp_globals):
	"""Review D7: the autofs refusals ('Patch error: ...') are not mistaken for a failed command (128)."""
	hpcp_mod.eprint('Patch error: /boot/efi is an automount (autofs) that could not be mounted; mount it and re-run')
	assert hpcp_mod.get_rc_from_error() == 252


def test_unused_conflict_entry_point_is_gone(hpcp_mod):
	"""Review D8: every apply resolves conflicts through _resolve_section_conflicts."""
	assert not hasattr(hpcp_mod, '_resolve_conflicts')


def test_preflight_refuses_a_payloadless_section_even_when_everything_is_already_done(tmp_path, hpcp_mod, reset_hpcp_globals):
	"""Rows skipped as already done may still be restored after another section's delete (_restore_across_sections),
	which needs the payload root too: a section with rows and no usable payload directory is refused outright."""
	hpcp_mod.HASH_SIZE = 65536
	target = tmp_path / 'target'
	(target / 'newdir').mkdir(parents=True)
	(tmp_path / 'outside').mkdir()
	volume = tmp_path / 'vol'
	volume.mkdir()
	os.symlink(str(tmp_path / 'outside'), str(volume / 'part1'))
	rows = [hpcp_mod.ChangeRow('A', 'newdir/', '-', hpcp_mod.get_entry_state(str(target / 'newdir')))]
	plan = hpcp_mod._plan_section('part1', rows, hpcp_mod._section_volume_roots([str(volume)], 'part1'), str(target), True, False, 1)
	assert [check.action for check in plan.checks] == ['skip']
	with pytest.raises(RuntimeError, match=r'^Incomplete patch: .*part1.*nothing applied'):
		hpcp_mod._preflight_section(plan)


@pytest.mark.parametrize('first_mount_works', [True, False])
def test_existing_dest_image_of_a_cloned_xfs_mounts_with_nouuid(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, first_mount_works):
	"""Ultrareview: -di clone.img (an xfs whose UUID is mounted on the host) failed a plain mount, and the default
	answer then ran xfs_repair -L on a healthy image. Both mounts (first, and after a repair) use nouuid."""
	image = tmp_path / 'clone.img'
	image.write_bytes(b'')
	calls = []
	mounted = []
	def run(argv, **kwargs):
		calls.append(list(argv))
		if argv[0] == 'mount' and (first_mount_works or len([c for c in calls if c[0] == 'mount']) > 1):
			mounted.append(argv[-1])
		return []
	monkeypatch.setattr(hpcp_mod, 'create_loop_device', lambda path, **kw: '/dev/loop-fake')
	monkeypatch.setattr(hpcp_mod, 'get_largest_partition', lambda device: '/dev/loop-fake')
	monkeypatch.setattr(hpcp_mod, '_probe_fs_type', lambda device: 'xfs')
	monkeypatch.setattr(hpcp_mod, 'get_fs_type', lambda device: 'xfs')
	monkeypatch.setattr(hpcp_mod, 'fix_fs', lambda *a: None)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', run)
	monkeypatch.setattr(hpcp_mod.os.path, 'ismount', lambda path: path in mounted)
	monkeypatch.setattr(hpcp_mod.sys.stdin, 'isatty', lambda: False)
	mount_points = []
	try:
		dest, mount_point = hpcp_mod.get_dest_from_image(str(image), mount_points, [])
	finally:
		for path in mount_points:
			hpcp_mod._remove_mount_directory(path)
	assert dest == mount_point + os.sep
	mounts = [c for c in calls if c[0] == 'mount']
	assert mounts and all(c[:3] == ['mount', '-o', 'nouuid'] for c in mounts)
