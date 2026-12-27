'''hpcp 10.06, images, disks and patches: what a run mounts is the runner's alone, a patch or an image changes only what it is
applied to, and a disk or an image in use is left as it is. Each test fails on 10.05 unless it says it guards what 10.05
already does. The tools are stood in for (_Tools); the tests marked root run the real ones, on loop devices and mounts.'''
import errno
import functools
import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tempfile

import pytest

import hpcp
from test_diff_image import _clone, _patch_from, _write
from test_disk_patch import _attached, _layout, _make_golden, _make_patch, _mounted, _part, requires_root_and_disk_tools

pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='images, disks and patches are Linux')

MIB = 1024 * 1024
RUNNER = os.geteuid() if hasattr(os, 'geteuid') else 0


def _tree(top):
	return sorted(os.path.relpath(os.path.join(where, name), top) for where, dirs, files in os.walk(top) for name in dirs + files)


class _Tools:
	"""hpcp's tools stood in for: every command is recorded (commands) and none runs but cp. answers: {tool: its stdout lines, or a
	function of the command that gives them}. A mount makes its mount point one, unless its device is in unmountable, and puts
	the files of fill[device] there; above records who may enter the directory each lies in; an umount keeps what the device
	held then (held). A path below /dev/fakedisk is a block device that is there."""
	def __init__(self, monkeypatch, answers=None, unmountable=(), fill=None):
		self.commands, self.mounted, self.above, self.held = [], {}, [], {}
		self.answers = dict({'losetup': self.attach}, **(answers or {}))
		self.unmountable, self.fill, self.loops, self.files = unmountable, fill or {}, 0, {}
		real_ismount, real_exists, real_block, real_lstat = os.path.ismount, os.path.exists, hpcp.pathlib.Path.is_block_device, os.lstat
		node = os.stat_result((stat.S_IFBLK | 0o660, 0, 0, 1, 0, 0, 0, 0, 0, 0))
		def disk(path):
			return os.path.realpath(str(path)).startswith('/dev/fakedisk')
		self.real = hpcp.run_command_in_multicmd_with_path_check
		monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', self.run)
		monkeypatch.setattr(hpcp, 'check_path', lambda tool: True)
		monkeypatch.setattr(os.path, 'ismount', lambda path: str(path).rstrip(os.sep) in self.mounted or real_ismount(path))
		monkeypatch.setattr(os.path, 'exists', lambda path: disk(path) or real_exists(path))
		monkeypatch.setattr(hpcp.pathlib.Path, 'is_block_device', lambda path: disk(path) or real_block(path))
		monkeypatch.setattr(os, 'lstat', lambda path, **how: node if str(path).startswith('/dev/fakedisk') else real_lstat(path, **how))
		monkeypatch.setattr(hpcp, 'get_partitions', lambda device: [])
		monkeypatch.setattr(hpcp, 'get_largest_partition', lambda device: device)
		monkeypatch.setattr(hpcp, '_device_number', lambda device: (250, 250))
		monkeypatch.setattr(hpcp, '_loop_holds', lambda loop, fd: os.path.samestat(self.files[loop], os.fstat(fd)))
		monkeypatch.setattr(hpcp.os, 'geteuid', lambda: 0)

	def attach(self, command):
		if '--show' not in command:
			return []
		loop = '/dev/fakeloop%d' % self.loops
		self.loops += 1
		if os.path.exists(command[-1]):
			self.files[loop] = os.stat(command[-1])  # (what the name leads to is what the real one opens)
		return [loop]

	def run(self, command, **kwargs):
		command = list(command)
		if command[0] == 'cp':
			return self.real(command, **kwargs)
		self.commands.append(command)
		if command[0] == 'mount' and '--make-private' not in command and not any('remount' in word for word in command):
			device, where = command[-2], command[-1].rstrip(os.sep)
			above = os.stat(os.path.dirname(where))
			self.above.append((stat.S_IMODE(above.st_mode), above.st_uid == RUNNER))
			if device not in self.unmountable:
				self.mounted[where] = device
				for name, text in self.fill.get(device, {}).items():
					_write(os.path.join(where, name), text)
		elif command[0] == 'umount':
			where = command[1].rstrip(os.sep)
			if where in self.mounted:
				self.held[self.mounted.pop(where)] = _tree(where)
				shutil.rmtree(where)
				os.mkdir(where)
		answer = self.answers.get(command[0], [])
		return answer(command) if callable(answer) else list(answer)

	def of(self, tool):
		return [command for command in self.commands if command[0] == tool]

	def attached(self):
		return [command[-1] for command in self.of('losetup') if '--show' in command]


class _Terminal:
	def isatty(self):
		return True


@pytest.fixture
def tools(monkeypatch, reset_hpcp_globals):
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))
	return lambda **kwargs: _Tools(monkeypatch, **kwargs)


def _file(path, data=b''):
	path.write_bytes(data)
	return str(path)


# ---- 1. A mount is the runner's alone ----

def _mount_source(image, mounts, loops):
	hpcp.mount_src_image([image], [], mounts, loops)

def _mount_destination(image, mounts, loops):
	hpcp.get_dest_from_image(image, mounts, loops)

def _mount_new_volumes(image, mounts, loops):
	_, first = hpcp.get_dest_from_image(image + '.new', mounts, loops)
	made = hpcp.create_image(image + '.new', first, loops, [], mounts, dest_image_size=80 * MIB, init_size=80 * MIB)
	assert len(made) == 2

def _mount_patch(image, mounts, loops):
	hpcp._mount_single_fs_image(image, True, mounts, loops)


@pytest.mark.parametrize('mount, count', [(_mount_source, 1), (_mount_destination, 1), (_mount_new_volumes, 2), (_mount_patch, 1)],
	ids=['-si', '-di', '-di new', '-siff'])
def test_1006_what_a_run_mounts_lies_in_a_directory_only_the_runner_enters(tmp_path, tools, mount, count):
	fake = tools()
	mounts = []
	mount(_file(tmp_path / 'image.img'), mounts, [])
	assert fake.above == [(0o700, True)] * count
	made = list(mounts)
	hpcp.clean_up(mounts, [])
	assert not [path for path in made if os.path.exists(path) or os.path.exists(os.path.dirname(path.rstrip(os.sep)))]


def test_1006_a_disk_copy_mounts_its_partitions_where_only_the_runner_enters(tmp_path, tools, monkeypatch):
	(tmp_path / 'tmp').mkdir()
	monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'tmp'))
	fake = tools(fill={'/dev/fakedisk1p1': {'a.txt': 'a'}})
	monkeypatch.setattr(hpcp, 'create_dd_dest_part_table', lambda *a, **k: ({'/dev/fakedisk1': {}, '1': {'size': 4096}}, [], None))
	monkeypatch.setattr(hpcp, 'get_partitions', lambda device: [device + 'p1'])
	monkeypatch.setattr(hpcp, '_exclusive_open', lambda device: os.open(os.devnull, os.O_RDONLY))
	assert hpcp.hpcp(['/dev/fakedisk1'], dest_paths=['/dev/fakedisk2'], dd=True, single_thread=True) == 0
	assert fake.above == [(0o700, True)] * 2 and fake.held['/dev/fakedisk2p1'] == ['a.txt']
	assert os.listdir(str(tmp_path / 'tmp')) == []  # nothing the run made for its mounts stays


def test_1006_a_compare_leaves_out_the_directories_this_run_made_for_its_mounts(tmp_path, reset_hpcp_globals, monkeypatch):
	# As 10.05 left out its mount points (which had no directory of their own to lie in).
	new, old = tmp_path / 'new', tmp_path / 'old'
	for tree in (new, old):
		(tree / 'tmp').mkdir(parents=True)
	monkeypatch.setattr(tempfile, 'tempdir', str(new / 'tmp'))
	mounts = []
	hpcp._mount_directory(mounts)
	rows = hpcp._partition_changes(str(new), str(old), mounts, (), None, False, 1, False)
	assert [row.path for row in rows if row.path != 'tmp/'] == []


# ---- 2. A value of a patch is no part of a command line ----

@pytest.mark.parametrize('uuid, label', [(None, "it's"), ("1234'", None), ('1234', "'")])
def test_1006_an_xfs_value_with_a_quote_is_one_that_cannot_be_set(uuid, label):
	assert hpcp._fs_identity_commands('xfs', '/dev/x1', uuid=uuid, label=label) is None


def test_1006_other_labels_with_a_quote_are_set_as_before():
	# Guards 10.05: every other tool takes the value as an argument of its own.
	assert hpcp._fs_identity_commands('ext4', '/dev/x1', label="it's") == [['e2label', '/dev/x1', "it's"]]
	assert hpcp._fs_identity_commands('xfs', '/dev/x1', label='a b') == [['xfs_admin', '-L', 'a b', '/dev/x1']]


def test_1006_a_patch_with_such_an_xfs_label_says_it_cannot_be_set():
	layout = _layout({1: _part(fs_type='xfs', device='/dev/x1')})
	commands, unsupported = hpcp._identity_command_list([hpcp.IdentityChange(1, 'fs_label', 'old', "it's")], layout, '/dev/x')
	assert commands == [] and [text for _, _, text in unsupported] == ['partition 1 (xfs) cannot have its fs_label set']


# ---- 3. The mounts, as the kernel lists them ----

_ENTRIES = [
	'25 1 8:3 / / rw - ext4 /dev/sda3 rw',
	'36 25 0:44 / /home/a rw,nosuid - fuse.x name\rwith\x0cother\x0bblanks\x85in\u2028it rw',
	'37 25 0:45 / /home/b rw - fuse.x /dev/sda5 rw',
	'38 25 8:6 / /data rw - fuseblk /dev/sda6 rw',
	'39 25 0:50 / /btr rw - btrfs /dev/sda7 rw',
	'40 25 8:8 / /srv rw - ext4 /dev/sda8 rw',
	'41 40 0:51 / /srv rw - tmpfs none rw',
]


@pytest.fixture
def entries(tmp_path):
	path = tmp_path / 'mountinfo'
	path.write_bytes('\n'.join(_ENTRIES + ['']).encode())
	return hpcp._mountinfo_entries(str(path))


def test_1006_a_mount_is_one_line_and_its_fields_end_at_a_space(entries):
	assert [entry['mount_point'] for entry in entries] == ['/', '/home/a', '/home/b', '/data', '/btr', '/srv', '/srv']
	assert entries[1]['source'] == 'name\rwith\x0cother\x0bblanks\x85in\u2028it' and entries[1]['fstype'] == 'fuse.x'


def test_1006_a_fuse_mount_is_a_device_s_by_its_number_alone(entries):
	assert hpcp._live_mount((8, 5), entries, '/dev/sda5') == (None, False)
	assert hpcp._partition_in_use('/dev/sda5', (8, 5), entries, set(), '/nowhere') == ''
	# Guards 10.05: a FUSE mount of a block device has its number, and a btrfs is known by its source.
	assert hpcp._live_mount((8, 6), entries, '/dev/sda6') == ('/data', False)
	assert hpcp._live_mount((8, 7), entries, '/dev/sda7') == ('/btr', False)


def test_1006_a_mount_with_another_over_it_shows_no_partition(entries):
	assert hpcp._live_mount((8, 8), entries, '/dev/sda8') == (None, False)


def test_1006_a_partition_unmounted_while_raw_areas_are_read_is_mounted_itself(tmp_path, tools, monkeypatch):
	fake = tools()
	parts = lambda side: {1: _part(device=side + '1'), 2: _part(fs_type='', size=MIB, device=side + '2')}
	layouts = {'/dev/fakedisk1': _layout(parts('/dev/fakedisk1p')), '/dev/fakedisk2': _layout(parts('/dev/fakedisk2p'))}
	live = [{'mount_id': 1, 'parent_id': 0, 'devnum': (250, 250), 'root': '/', 'mount_point': str(tmp_path), 'options': ['rw'],
		'fstype': 'ext4', 'source': '/dev/fakedisk1p1', 'super_options': ['rw']}]
	def read_an_area(path, *args, **kwargs):
		live.clear()
		return path
	class Compared(Exception):
		pass
	def compared(*args, **kwargs):
		raise Compared()
	monkeypatch.setattr(hpcp, 'read_disk_layout', lambda disk, name=None, **kwargs: layouts[disk])
	monkeypatch.setattr(hpcp, '_mountinfo_entries', lambda: list(live))
	monkeypatch.setattr(hpcp, '_partition_in_use', lambda *args: '')
	monkeypatch.setattr(hpcp, '_hash_area', read_an_area)
	monkeypatch.setattr(hpcp, '_partition_changes', compared)
	mounts = []
	with pytest.raises(Compared):
		hpcp.process_get_disk_diff_image(['/dev/fakedisk1'], ['/dev/fakedisk2'], str(tmp_path / 'p.img'), mounts, [], max_workers=1)
	assert [command[-2] for command in fake.of('mount')] == ['/dev/fakedisk1p1', '/dev/fakedisk2p1']
	assert fake.above == [(0o700, True)] * 2
	hpcp.clean_up(mounts, [])


# ---- 4. A patch changes the directory it is applied to ----

@pytest.fixture
def patched(tmp_path, reset_hpcp_globals):
	"""(the patch's volume, its target, another directory with the target's content): the patch changes a file, removes one,
	adds a directory with a file, and gives the directory d the mode 0750."""
	hpcp.HASH_SIZE = 65536
	new, base = tmp_path / 'new', tmp_path / 'base'
	for tree in (new, base):
		_write(tree / 'd' / 'f', 'same')
		_write(tree / 'changed', str(tree))
	_write(base / 'gone', 'x')
	_write(base / 'tree' / 'left' / 'f', 'x')
	_write(new / 'added' / 'f', 'x')
	os.chmod(str(new / 'd'), 0o750)
	os.chmod(str(base / 'd'), 0o755)
	_patch_from(hpcp, new, base, [tmp_path / 'vol'])
	for name in ('target', 'other'):
		_clone(base, tmp_path / name)
	return str(tmp_path / 'vol'), tmp_path / 'target', tmp_path / 'other'


def _everything(top):
	found = {}
	for path in [str(top)] + [os.path.join(str(top), name) for name in _tree(str(top))]:
		info = os.lstat(path)
		content = open(path, 'rb').read() if stat.S_ISREG(info.st_mode) else None
		found[path] = (info.st_mode, info.st_uid, info.st_mtime_ns, content)
	return found


def _replace_with_a_link(path, leads_to):
	os.rename(str(path), str(path) + '.was')
	os.symlink(str(leads_to), str(path))


@pytest.mark.parametrize('force', [False, True])
def test_1006_an_apply_stays_with_the_directory_it_began_with(patched, monkeypatch, force):
	volume, target, other = patched
	if force:
		for tree in (target, other):
			os.unlink(str(tree / 'gone'))
			_write(tree / 'gone' / 'inner' / 'f', 'x')  # a directory where the patch removes a file: only -fa takes the tree
	before = _everything(other)
	real = hpcp._resolve_section_conflicts
	def planned(*args, **kwargs):
		result = real(*args, **kwargs)
		_replace_with_a_link(target, other)  # all is checked, and nothing written yet
		return result
	monkeypatch.setattr(hpcp, '_resolve_section_conflicts', planned)
	assert hpcp.apply_patch_tree([volume], str(target), force=force, max_workers=1)['failed'] > 0
	assert _everything(other) == before


def test_1006_a_directory_row_s_metadata_goes_to_that_directory(patched, monkeypatch):
	volume, target, other = patched
	before = _everything(other)
	real, real_replace = hpcp._key_path, hpcp._replace_files
	def key_path(root, key):
		# the path of the patch's own copy of d is made between the last look at the target's d and its owner, mode and times
		if key == 'd/' and str(root) == volume and not os.path.islink(str(target / 'd')):
			_replace_with_a_link(target / 'd', other / 'd')
		return real(root, key)
	def files_done(*args, **kwargs):
		result = real_replace(*args, **kwargs)
		monkeypatch.setattr(hpcp, '_key_path', key_path)
		return result
	monkeypatch.setattr(hpcp, '_replace_files', files_done)
	assert hpcp.apply_patch_tree([volume], str(target), max_workers=1)['failed'] > 0
	assert _everything(other) == before


def test_1006_a_target_named_through_a_link_is_patched_where_it_leads(patched, tmp_path):
	# Guards 10.05: a link the operator names is followed, and a directory gets its exact mode and times.
	volume, target, _ = patched
	os.symlink(str(target), str(tmp_path / 'link'))
	assert hpcp.apply_patch_tree([volume], str(tmp_path / 'link'), max_workers=1)['failed'] == 0
	assert stat.S_IMODE(os.stat(str(target / 'd')).st_mode) == 0o750 and (target / 'added' / 'f').read_text() == 'x'
	assert os.stat(str(target / 'd')).st_mtime_ns == os.stat(str(tmp_path / 'new' / 'd')).st_mtime_ns


# ---- 5. A disk or an image in use ----

def _attached_as(loop, times=10 ** 6):
	"""losetup's answers for an image that is attached to loop, for the first times it is asked."""
	asked = []
	def answer(command):
		if '--show' in command:
			return ['/dev/fakeloop9']
		asked.append(command)
		return ['%s: [2049]:12 (%s)' % (loop, command[-1])] if '-j' in command and len(asked) <= times else []
	return answer


@pytest.fixture
def clock(monkeypatch):
	"""A clock that a sleep moves: hpcp's wait for a device to be let go takes no time."""
	now = [1700000000.0]
	monkeypatch.setattr(hpcp.time, 'time', lambda: now[0])
	monkeypatch.setattr(hpcp.time, 'sleep', lambda seconds: now.__setitem__(0, now[0] + seconds))


@pytest.mark.parametrize('attach', [_mount_destination, lambda image, mounts, loops: hpcp._mount_single_fs_image(image, False, mounts, loops)],
	ids=['-di', '-siff -di'])
def test_1006_an_image_that_is_attached_already_is_not_written(tmp_path, tools, clock, attach):
	fake = tools(answers={'losetup': _attached_as('/dev/loop3')})
	mounts = []
	with pytest.raises(RuntimeError, match='^Disk in use: .*image.img is attached as /dev/loop3; nothing written'):
		attach(_file(tmp_path / 'image.img'), mounts, [])
	assert fake.attached() == [] and fake.of('mount') == []
	hpcp.clean_up(mounts, [])


def test_1006_an_image_that_is_only_read_may_be_attached_already(tmp_path, tools, clock):
	# Guards 10.05: -si and a patch read an image that is mounted elsewhere.
	fake = tools(answers={'losetup': _attached_as('/dev/loop3')})
	mounts = []
	_mount_source(_file(tmp_path / 'image.img'), mounts, [])
	assert len(fake.of('mount')) == 1
	hpcp.clean_up(mounts, [])


def test_1006_an_image_that_was_detached_just_now_is_written(tmp_path, tools, clock):
	# Guards 10.05: two runs into one image, one after the other. A loop device that is detached stays attached for as long as udev
	# reads it.
	fake = tools(answers={'losetup': _attached_as('/dev/loop3', times=3)})
	mounts = []
	image = _file(tmp_path / 'image.img')
	fake.files['/dev/fakeloop9'] = os.stat(image)
	_mount_destination(image, mounts, [])
	assert len(fake.of('mount')) == 1
	hpcp.clean_up(mounts, [])


_DISK = {'size': 8 * MIB, 'sector_size': 512, 'disk_identifier': 'X'}


def _disk_copy(monkeypatch, source, dest):
	"""rc of hpcp -dd source dest, the source's partitions stood in for."""
	monkeypatch.setattr(hpcp, 'get_partition_infos', functools.lru_cache()(lambda disk: {disk: dict(_DISK), '1': _part(number='1')}))
	return hpcp.hpcp([source], dest_paths=[dest], dd=True, single_thread=True)


def _written(fake):
	return [command[0] for command in fake.commands if command[0] in ('sgdisk', 'dd', 'mkfs')]


def test_1006_a_disk_copy_into_an_image_that_is_attached_writes_nothing(tmp_path, tools, clock, monkeypatch):
	fake = tools(answers={'losetup': _attached_as('/dev/loop3')})
	rc = _disk_copy(monkeypatch, _file(tmp_path / 'source.img', b'y'), _file(tmp_path / 'disk.img', b'x'))
	assert (_written(fake), rc) == ([], 251)


def test_1006_a_disk_copy_onto_its_own_source_writes_nothing(tmp_path, tools, monkeypatch):
	fake = tools()
	image = _file(tmp_path / 'disk.img', b'x')
	os.symlink(image, str(tmp_path / 'same.img'))
	os.symlink('/dev/fakedisk1', str(tmp_path / 'by-id'))
	monkeypatch.setattr(hpcp, '_partition_devices', lambda disk: {2: '/dev/fakedisk1p2'} if disk == '/dev/fakedisk1' else {})
	for source, dest in ((image, str(tmp_path / 'same.img')), ('/dev/fakedisk1', str(tmp_path / 'by-id')), ('/dev/fakedisk1', '/dev/fakedisk1p2')):
		rc = _disk_copy(monkeypatch, source, dest)
		assert (_written(fake), rc) == ([], 241)
	fake = tools(answers={'losetup': _attached_as('/dev/fakedisk1')})  # an image file, and the device it is attached to
	for dest in ('/dev/fakedisk1', '/dev/fakedisk1p2'):
		rc = _disk_copy(monkeypatch, image, dest)
		assert (_written(fake), rc) == ([], 241)


def test_1006_an_image_that_bears_the_disk_s_name_is_copied_onto_that_disk(tmp_path, tools, monkeypatch):
	# The partitions of a disk are asked for by its name, and a file named as the disk (its backup) has none.
	fake = tools()
	monkeypatch.setattr(hpcp, '_partition_devices', lambda disk: {1: '/dev/fakedisk2p1'} if os.path.basename(disk) == 'fakedisk2' else {})
	monkeypatch.setattr(hpcp, '_exclusive_open', lambda device: os.open(os.devnull, os.O_RDONLY))
	_disk_copy(monkeypatch, _file(tmp_path / 'fakedisk2', b'x'), '/dev/fakedisk2')
	assert ['sgdisk', '--clear', '/dev/fakedisk2'] in fake.commands


def test_1006_a_disk_copy_onto_a_disk_in_use_writes_nothing(tools, monkeypatch, capsys):
	fake = tools()
	monkeypatch.setattr(hpcp, 'get_partitions', lambda device: [device + 'p1', device + 'p2'])
	def exclusive(device):
		if device == '/dev/fakedisk2p2':
			raise OSError(errno.EBUSY, 'busy')
		return os.open(os.devnull, os.O_RDONLY)
	monkeypatch.setattr(hpcp, '_exclusive_open', exclusive)
	rc = _disk_copy(monkeypatch, '/dev/fakedisk1', '/dev/fakedisk2')
	assert (_written(fake), rc) == ([], 251)
	assert 'Disk in use: /dev/fakedisk2p2 is mounted, active swap or held' in capsys.readouterr().err


def test_1006_a_disk_copy_onto_a_free_disk_goes_on(tools, monkeypatch):
	# Guards 10.05.
	fake = tools()
	monkeypatch.setattr(hpcp, '_exclusive_open', lambda device: os.open(os.devnull, os.O_RDONLY))
	_disk_copy(monkeypatch, '/dev/fakedisk1', '/dev/fakedisk2')
	assert ['sgdisk', '--clear', '/dev/fakedisk2'] in fake.commands


def test_1006_an_image_s_name_is_a_path_to_losetup(tmp_path, tools, monkeypatch):
	fake = tools()
	monkeypatch.chdir(tmp_path)
	_file(tmp_path / '--detach-all')
	hpcp.create_loop_device('--detach-all', read_only=True)
	hpcp.create_loop_device('/images/a.img', read_only=True)
	assert fake.attached() == ['./--detach-all', '/images/a.img']


def test_1006_an_image_that_is_made_anew_is_detached_once(tmp_path, tools, monkeypatch):
	fake = tools(unmountable=['/dev/fakeloop0'])
	detached = []
	monkeypatch.setattr(sys, 'stdin', _Terminal())
	monkeypatch.setattr(hpcp.multiCMD, 'input_with_timeout_and_countdown', lambda *args: 'd')
	monkeypatch.setattr(hpcp, 'detach_loop_device', lambda loop: detached.append(loop) or True)
	mounts, loops = [], []
	image = _file(tmp_path / 'image.img')
	assert hpcp.get_dest_from_image(image, mounts, loops)[0] is None and not os.path.exists(image)
	hpcp.clean_up(mounts, loops)
	assert detached + [command[-1] for command in fake.of('losetup') if '-d' in command] == ['/dev/fakeloop0']


def test_1006_a_block_device_as_the_image_is_mounted_itself(tools):
	# What is mounted twice from one device is one filesystem; a loop device over it would make a second one.
	fake = tools()
	mounts, loops = [], []
	hpcp.get_dest_from_image('/dev/fakedisk1', mounts, loops)
	assert fake.attached() == [] and loops == [] and [command[-2] for command in fake.of('mount')] == ['/dev/fakedisk1']
	hpcp.clean_up(mounts, [])


def test_1006_a_device_whose_filesystem_holds_the_mount_point_too_is_mounted(tools, monkeypatch):
	# The disk that the temporary directory is on: a mount of it has its parent's st_dev, and the mount table tells it apart.
	fake = tools()
	monkeypatch.setattr(os.path, 'ismount', lambda path: False)
	monkeypatch.setattr(hpcp, '_mountinfo_entries', lambda: [{'mount_point': where, 'devnum': (250, 250), 'root': '/', 'options': ['rw'],
		'super_options': ['rw'], 'fstype': 'ext4', 'source': device} for where, device in fake.mounted.items()])
	repaired, mounts = [], []
	monkeypatch.setattr(hpcp, 'fix_fs', lambda *args: repaired.append(args))
	assert hpcp.get_dest_from_image('/dev/fakedisk1', mounts, [])[0] == mounts[0] + os.sep
	assert hpcp._mount_single_fs_image('/dev/fakedisk1', False, mounts, []) == mounts[1] + os.sep
	assert repaired == []
	hpcp.clean_up(mounts, [])


# ---- 6. The volumes of a split image ----

def _split_image(tmp_path, monkeypatch):
	"""(create_image as -di calls it for a source of 80 MiB and -dis 80M: two volumes, v.img and v_1.img; its mount points)."""
	monkeypatch.setattr(hpcp, 'get_file_list', lambda *args, **kwargs: (frozenset(), [], 80 * MIB, frozenset()))
	mounts, loops = [], []
	image = str(tmp_path / 'v.img')
	first = hpcp.get_dest_from_image(image, mounts, loops)[1]
	return lambda **how: hpcp.create_image(image, first, loops, [str(tmp_path / 'src')], mounts, max_workers=1, dest_image_size=80 * MIB, **how), mounts


@pytest.mark.parametrize('there', ['a file', 'a link'])
def test_1006_a_volume_name_that_is_taken_is_left_as_it_is(tmp_path, tools, monkeypatch, there):
	fake = tools()
	make, mounts = _split_image(tmp_path, monkeypatch)
	other = _file(tmp_path / 'other', b'mine')
	(shutil.copy if there == 'a file' else os.symlink)(other, str(tmp_path / 'v_1.img'))
	with pytest.raises(RuntimeError, match='^Invalid arguments: .*v_1.img already exists, where a new .*v.img is to be made; nothing copied$'):
		make()
	assert fake.attached() == [] and _written(fake) == [] and not os.path.lexists(str(tmp_path / 'v.img'))
	assert (tmp_path / 'other').read_bytes() == (tmp_path / 'v_1.img').read_bytes() == b'mine'
	hpcp.clean_up(mounts, [])


def test_1006_every_volume_is_attached_before_the_first_is_formatted(tmp_path, tools, monkeypatch):
	fake = tools()
	make, mounts = _split_image(tmp_path, monkeypatch)
	assert len(make()) == 2
	order = ['attach' if '--show' in command else 'format' for command in fake.commands if '--show' in command or command[0].startswith('mkfs')]
	assert order == ['attach', 'attach', 'format', 'format']
	# Guards 10.05: a volume of -di has the mode the umask gives, as an image of dd or tar has.
	mask = os.umask(0o022)
	os.umask(mask)
	assert stat.S_IMODE(os.stat(str(tmp_path / 'v_1.img')).st_mode) == 0o666 & ~mask
	hpcp.clean_up(mounts, [])


def test_1006_every_volume_of_an_earlier_set_is_named(tmp_path, tools, monkeypatch):
	fake = tools()
	make, mounts = _split_image(tmp_path, monkeypatch)
	monkeypatch.setattr(hpcp, 'get_file_list', lambda *args, **kwargs: (frozenset(), [], 130 * MIB, frozenset()))  # three volumes
	for name in ('v_1.img', 'v_2.img'):
		_file(tmp_path / name, b'mine')
	with pytest.raises(RuntimeError, match='^Invalid arguments: .*v_1.img, .*v_2.img already exist, where'):
		make()
	assert _written(fake) == [] and sorted(os.listdir(str(tmp_path))) == ['v_1.img', 'v_2.img']
	hpcp.clean_up(mounts, [])


def test_1006_a_new_image_is_a_new_file(tmp_path, tools, monkeypatch):
	# (The name was free when the run began.)
	fake = tools()
	make, mounts = _split_image(tmp_path, monkeypatch)
	other = _file(tmp_path / 'other', b'mine')
	def size(*args, **kwargs):
		os.symlink(other, str(tmp_path / 'v.img'))
		return frozenset(), [], 80 * MIB, frozenset()
	monkeypatch.setattr(hpcp, 'get_file_list', size)
	with pytest.raises(RuntimeError, match='^Invalid arguments: .*v.img already exists, where a new .*v.img is to be made; nothing copied$'):
		make()
	assert fake.attached() == [] and _written(fake) == [] and (tmp_path / 'other').read_bytes() == b'mine'
	assert sorted(os.listdir(str(tmp_path))) == ['other', 'v.img']
	hpcp.clean_up(mounts, [])


def test_1006_a_link_that_is_there_before_a_new_image_is_written_through(tmp_path, tools, monkeypatch):
	# Guards 10.05: the image is made where the operator's name leads.
	tools()
	make, mounts = _split_image(tmp_path, monkeypatch)
	os.symlink('elsewhere.img', str(tmp_path / 'v.img'))
	assert len(make(leads_to=hpcp._followed(str(tmp_path / 'v.img')))) == 2
	assert sorted(os.listdir(str(tmp_path))) == ['elsewhere.img', 'v.img', 'v_1.img'] and os.path.islink(str(tmp_path / 'v.img'))
	hpcp.clean_up(mounts, [])


def test_1006_a_new_disk_image_is_a_new_file(tmp_path, tools, monkeypatch):
	fake = tools()
	other, clone = _file(tmp_path / 'other', b'mine'), str(tmp_path / 'clone.img')
	def read(disk):
		os.symlink(other, clone)
		return {disk: dict(_DISK), '1': _part(number='1')}
	monkeypatch.setattr(hpcp, 'get_partition_infos', functools.lru_cache()(read))
	rc = hpcp.hpcp([_file(tmp_path / 'disk.img', b'x')], dest_paths=[clone], dd=True, single_thread=True)
	assert (_written(fake), rc, (tmp_path / 'other').read_bytes()) == ([], 241, b'mine')


# ---- 7. A source image that cannot be read whole ----

def _mirror(tmp_path, monkeypatch, images):
	"""rc of hpcp -si IMAGE... -d out -rme -rf, out holding a.txt and b.txt from an earlier run."""
	monkeypatch.setattr(hpcp, 'get_partitions', lambda device: [device + 'p1', device + 'p2'])
	(tmp_path / 'out').mkdir()
	for name in ('a.txt', 'b.txt'):
		_write(tmp_path / 'out' / name, name)
	return hpcp.hpcp([], src_image=images, dest_paths=[str(tmp_path / 'out') + os.sep], remove_extra=True, remove_force=True, single_thread=True)


_A = {'/dev/fakeloop0p1': {'a.txt': 'a.txt'}}


def test_1006_a_filesystem_that_cannot_be_mounted_stops_the_removal_of_extras(tmp_path, tools, monkeypatch):
	tools(fill=_A, unmountable=['/dev/fakeloop0p2'], answers={'blkid': ['ext4']})
	rc = _mirror(tmp_path, monkeypatch, [_file(tmp_path / 'x.img')])
	assert (sorted(os.listdir(str(tmp_path / 'out'))), rc) == (['a.txt', 'b.txt'], 212)


def test_1006_a_partition_that_holds_no_files_does_not(tmp_path, tools, monkeypatch):
	# Guards 10.05: an image with a swap or a boot loader's partition is mirrored.
	tools(fill=_A, unmountable=['/dev/fakeloop0p2'], answers={'blkid': lambda command: [] if '-u' in command else ['swap']})
	_mirror(tmp_path, monkeypatch, [_file(tmp_path / 'x.img')])
	assert os.listdir(str(tmp_path / 'out')) == ['a.txt']


def test_1006_an_image_that_is_not_there_is_reported_and_stops_it(tmp_path, tools, monkeypatch, capsys):
	tools(fill=_A)
	rc = _mirror(tmp_path, monkeypatch, [_file(tmp_path / 'x.img'), str(tmp_path / 'typo.img')])
	assert (sorted(os.listdir(str(tmp_path / 'out'))), rc) == (['a.txt', 'b.txt'], 212)
	assert 'typo.img does not exist' in capsys.readouterr().err


def test_1006_no_to_the_mount_question_ends_the_run(tmp_path, tools, monkeypatch):
	tools(fill=_A, unmountable=['/dev/fakeloop0p2'], answers={'blkid': ['ext4']})
	monkeypatch.setattr(hpcp, 'get_partitions', lambda device: [device + 'p1', device + 'p2'])
	monkeypatch.setattr(sys, 'stdin', _Terminal())
	monkeypatch.setattr(hpcp.multiCMD, 'input_with_timeout_and_countdown', lambda *args: 'n')
	(tmp_path / 'out').mkdir()
	hpcp.hpcp([], src_image=[_file(tmp_path / 'x.img')], dest_paths=[str(tmp_path / 'out') + os.sep], single_thread=True)
	assert os.listdir(str(tmp_path / 'out')) == []


def test_1006_an_image_of_an_xfs_that_is_mounted_here_is_mounted_beside_it(tmp_path, tools):
	fake = tools(answers={'blkid': ['xfs']})
	mounts = []
	_mount_source(_file(tmp_path / 'x.img'), mounts, [])
	assert fake.of('mount')[0][:3] == ['mount', '-o', 'ro,nouuid']
	hpcp.clean_up(mounts, [])


def test_1006_an_exclude_meets_no_word_of_hpcp_s_own(tmp_path, tools):
	# Guards 10.05: a file of a -si image is matched with the whole path it is mounted at.
	if 'hpcp' in tempfile.gettempdir() or 'mount' in tempfile.gettempdir():
		pytest.skip('the temporary directory bears such a word itself')
	tools(fill={'/dev/fakeloop0': {'a.txt': 'a'}})
	(tmp_path / 'out').mkdir()
	assert hpcp.hpcp([], src_image=[_file(tmp_path / 'x.img')], dest_paths=[str(tmp_path / 'out') + os.sep], single_thread=True,
		exclude=['hpcp*', 'mount*', '*-mount']) == 0
	assert os.listdir(str(tmp_path / 'out')) == ['a.txt']


def test_1006_a_quoted_pattern_for_an_image_is_said_to_be_one(tmp_path, tools, capsys):
	tools()
	with pytest.raises(RuntimeError, match='patch[*].img does not exist .hpcp expands no pattern'):
		hpcp._mount_single_fs_image(str(tmp_path / 'patch*.img'), True, [], [])
	hpcp.mount_src_image([str(tmp_path / '*.img')], [], [], [])
	assert '*.img does not exist (hpcp expands no pattern' in capsys.readouterr().err


# ---- 8. Partitions by number ----

def test_1006_a_partition_is_found_by_its_whole_number(tools, monkeypatch):
	monkeypatch.undo()
	rows = ['NAME="/dev/fakedisk1" SIZE="9" KNAME="/dev/fakedisk1" PKNAME="" TYPE="disk"'] + ['NAME="/dev/fakedisk1p%d" SIZE="1" '
		'KNAME="/dev/fakedisk1p%d" PKNAME="/dev/fakedisk1" TYPE="part"' % (number, number) for number in (11, 1, 2)]
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: rows if command[0] == 'lsblk' else [])
	monkeypatch.setattr(hpcp.pathlib.Path, 'is_block_device', lambda path: True)
	assert [hpcp.get_target_partition('/dev/fakedisk1', number)[0] for number in ('1', '2', '11', '3')] == [
		'/dev/fakedisk1p1', '/dev/fakedisk1p2', '/dev/fakedisk1p11', '']


def test_1006_a_disk_copy_pairs_its_partitions_by_number(tools, monkeypatch):
	fake = tools(fill={'/dev/fakedisk1p1': {'one': '1'}, '/dev/fakedisk1p11': {'eleven': '11'}})
	infos = {'/dev/fakedisk1': {}, '1': {'size': 4096}, '11': {'size': 4096}}
	monkeypatch.setattr(hpcp, 'create_dd_dest_part_table', lambda *a, **k: (infos, [], None))
	monkeypatch.setattr(hpcp, 'get_partitions', lambda device: [device + 'p11', device + 'p1'])
	monkeypatch.setattr(hpcp, '_exclusive_open', lambda device: os.open(os.devnull, os.O_RDONLY))
	assert hpcp.hpcp(['/dev/fakedisk1'], dest_paths=['/dev/fakedisk2'], dd=True, single_thread=True) == 0
	assert fake.held['/dev/fakedisk2p1'] == ['one'] and fake.held['/dev/fakedisk2p11'] == ['eleven']


# ---- 9. A patch's own files ----

@pytest.mark.parametrize('name', ['manifest', 'changes.tsv'])
def test_1006_a_patch_s_own_files_are_regular_files_in_it(patched, tmp_path, name, capsys):
	volume, target, _ = patched
	path = os.path.join(volume, '.hpcp_diff', name)
	outside = _file(tmp_path / 'outside', b'a line of another file\n')
	os.unlink(path)
	os.symlink(outside, path)
	before = _everything(target)
	with pytest.raises(RuntimeError) as error:
		hpcp.apply_patch_tree([volume], str(target), max_workers=1)
	assert str(error.value) == 'Incomplete patch: %s has no .hpcp_diff/%s' % (volume, name)
	assert 'a line of another file' not in capsys.readouterr().err and _everything(target) == before
	_file(tmp_path / 'outside', b'format\thpcp-diff\nformat_version\t2\nlayout\tdisk\ndisk\tdisk.tsv\n')  # (followed, it says 'disk')
	assert hpcp._patch_layout([volume]) == 'root'


def test_1006_a_disk_patch_s_table_is_a_regular_file_in_it(tmp_path, reset_hpcp_globals, monkeypatch):
	from test_disk_patch import _hand_made_disk_patch
	volume, _ = _hand_made_disk_patch(hpcp, tmp_path, monkeypatch)
	path = os.path.join(volume, '.hpcp_diff', 'disk.tsv')
	os.rename(path, str(tmp_path / 'outside'))
	os.symlink(str(tmp_path / 'outside'), path)
	with pytest.raises(RuntimeError, match='^Incomplete patch: .* has no .hpcp_diff/disk.tsv'):
		hpcp.apply_disk_patch([volume], str(tmp_path / 'node.img'), [], [])


# ---- 10. An image inside its own source ----

@pytest.fixture
def around(tmp_path, monkeypatch):
	"""A source that holds the image and the folder the run mounts it in."""
	top = tmp_path / 'top'
	_write(top / 'keep.txt', 'x')
	_write(top / 'deep' / 'keep.txt', 'x')
	(top / 'tmp').mkdir()
	monkeypatch.setattr(tempfile, 'tempdir', str(top / 'tmp'))
	return top


def _held_below(fake, top):
	"""What the image holds of top, which lands at its absolute path."""
	below = os.path.relpath(str(top), os.sep) + os.sep
	return [name[len(below):] for name in fake.held['/dev/fakeloop0'] if name.startswith(below)]


_WHOLE = ['deep', 'deep/keep.txt', 'keep.txt', 'tmp']


@pytest.mark.parametrize('there', [True, False], ids=['an image from before', 'a new one'])
@pytest.mark.parametrize('through', ['its name', 'a link'])
def test_1006_an_image_does_not_hold_itself(tmp_path, tools, around, there, through):
	fake = tools()
	if there:
		_file(around / 'b.img', b'x')
	source = around
	if through == 'a link':
		os.symlink(str(tmp_path), str(tmp_path / 'link'))
		source = tmp_path / 'link' / 'top'
	rc = hpcp.hpcp([str(source) + os.sep], dest_image=str(around / 'b.img'), single_thread=True)
	assert _held_below(fake, source) == _WHOLE
	assert rc == 0 or RUNNER  # only root can give the folders above the source (/tmp) their owner in the image


def test_1006_an_image_named_or_listed_as_a_source_is_left_out_of_itself(tmp_path, tools, around, monkeypatch):
	image = _file(around / 'b.img', b'x')
	monkeypatch.chdir(around)
	for number, kwargs in enumerate((dict(src_path=['b.img', 'keep.txt']),
			dict(src_path=[], source_file_list=_file(tmp_path / 'list', b'./b.img\nkeep.txt\n')))):
		fake = tools()
		rc = hpcp.hpcp(dest_image=image, single_thread=True, **kwargs)
		assert rc == 0 or RUNNER
		assert [name for name in fake.held['/dev/fakeloop0'] if name.endswith(('.img', '.txt'))] in (
			[os.path.relpath(str(around / 'keep.txt'), os.sep)], ['keep.txt'])


def test_1006_a_move_into_an_image_inside_its_source_leaves_the_image(tools, around, tmp_path, monkeypatch):
	(tmp_path / 'elsewhere').mkdir()
	monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'elsewhere'))  # a move into a mount inside its source is refused (241)
	fake = tools()
	image = _file(around / 'b.img', b'x')
	hpcp.hpcp([str(around) + os.sep], dest_image=image, remove=True, remove_force=True, single_thread=True)
	assert _held_below(fake, around) == _WHOLE and (around / 'b.img').read_bytes() == b'x'
	assert not (around / 'keep.txt').exists() or RUNNER  # (another user than root: see above; a copy with an error moves nothing)


def test_1006_a_link_to_the_image_does_not_bring_it_along(tools, around, capsys):
	# -lt copies what a relative link leads to; the image is still no part of its own copy.
	fake = tools()
	os.symlink('b.img', str(around / 'latest'))
	hpcp.hpcp([str(around) + os.sep], dest_image=_file(around / 'b.img', b'x'), single_thread=True, link_tracking=True)
	assert _held_below(fake, around) == ['deep', 'deep/keep.txt', 'keep.txt', 'latest', 'tmp']
	assert 'b.img: an image is not copied into itself' in capsys.readouterr().out


@pytest.mark.parametrize('tar', [False, True], ids=['-dfl', '-tdfl'])
def test_1006_a_comparison_leaves_the_image_out_of_its_source_too(tmp_path, tools, around, tar):
	tools(answers={'blkid': ['ext4']})
	assert hpcp.hpcp([str(around) + os.sep], dest_image=_file(around / 'b.img', b'x'), single_thread=True, diff_file_list=str(tmp_path / 'list'),
		tar_diff_file_list=tar) == 0
	text = (tmp_path / 'list').read_text()
	assert 'deep/keep.txt' in text and 'b.img' not in text and 'top/tmp/tmp' not in text


# ---- 11. A comparison writes nothing ----

@pytest.mark.parametrize('how', ['-cfl', '-dfl'])
def test_1006_a_comparison_with_an_image_reads_it_only(tmp_path, tools, how):
	fake = tools(answers={'blkid': ['ext4']})
	(tmp_path / 'src').mkdir()
	kwargs = {'compare_file_list': True} if how == '-cfl' else {'diff_file_list': str(tmp_path / 'list')}
	assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], dest_image=_file(tmp_path / 'x.img'), single_thread=True, **kwargs) == 0
	assert ['--read-only' in command for command in fake.of('losetup') if '--show' in command] == [True]
	assert [command[2].split(',')[0] for command in fake.of('mount')] == ['ro']


def test_1006_a_comparison_repairs_no_image(tmp_path, tools, monkeypatch):
	tools(unmountable=['/dev/fakeloop0'], answers={'blkid': ['ext4']})
	repaired = []
	monkeypatch.setattr(hpcp, 'fix_fs', lambda *args: repaired.append(args))
	monkeypatch.setattr(hpcp, 'get_fs_type', lambda device: 'ext4')
	(tmp_path / 'src').mkdir()
	rc = hpcp.hpcp([str(tmp_path / 'src')], dest_image=_file(tmp_path / 'x.img'), single_thread=True, compare_file_list=True)
	assert (repaired, rc) == ([], 221)


# ---- 12. A directory that becomes a link to another one ----

@pytest.fixture
def relinked(tmp_path, reset_hpcp_globals):
	"""(volume, target): in the patch app/ (a copy of v2/) becomes the link app -> v2; v2/ has no row of its own."""
	hpcp.HASH_SIZE = 65536
	new, base = tmp_path / 'new', tmp_path / 'base'
	for tree in (new, base):
		for name in ('v2/f', 'v2/deep/g'):
			_write(tree / name, 'kept')
	for name in ('app/f', 'app/deep/g'):
		_write(base / name, 'kept')
	os.symlink('v2', str(new / 'app'))
	rows, _ = _patch_from(hpcp, new, base, [tmp_path / 'vol'])
	assert {(row.op, row.path) for row in rows if row.path != './'} == {
		('D', 'app/'), ('D', 'app/f'), ('D', 'app/deep/'), ('D', 'app/deep/g'), ('A', 'app')}
	_clone(base, tmp_path / 'target')
	return str(tmp_path / 'vol'), tmp_path / 'target'


_RELINKED = ['app', 'v2', 'v2/deep', 'v2/deep/g', 'v2/f']


def _names(target):
	return [name for name in _tree(str(target))]


def test_1006_a_directory_that_becomes_a_link_is_verified_as_gone(relinked):
	volume, target = relinked
	summary = hpcp.apply_patch_tree([volume], str(target), max_workers=1)
	assert (summary['failed'], _names(target), os.readlink(str(target / 'app'))) == (0, _RELINKED, 'v2')


@pytest.mark.parametrize('force', [False, True])
def test_1006_such_a_patch_runs_again_and_leaves_what_the_link_leads_to(relinked, force):
	volume, target = relinked
	for _ in range(3):
		summary = hpcp.apply_patch_tree([volume], str(target), force=force, max_workers=1)
		assert _names(target) == _RELINKED
	assert summary['failed'] == summary['deleted'] == summary['added'] == summary['forced'] == 0


@pytest.mark.parametrize('force', [False, True])
def test_1006_what_the_link_leads_to_may_differ_from_what_the_patch_removed(relinked, force):
	# Another state behind the link is no conflict: it is not what the rows below app/ speak of.
	volume, target = relinked
	hpcp.apply_patch_tree([volume], str(target), max_workers=1)
	_write(target / 'v2' / 'f', 'written since')
	_write(target / 'v2' / 'deep' / 'more', 'written since')
	before = _names(target)
	summary = hpcp.apply_patch_tree([volume], str(target), force=force, max_workers=1)
	assert (_names(target), (target / 'v2' / 'f').read_text(), summary['failed'], summary['forced']) == (before, 'written since', 0, 0)


@pytest.mark.parametrize('after', ['app/f', 'app/deep/', 'app/', 'app'])
def test_1006_a_run_after_one_that_stopped_part_way_finishes_it(relinked, after):
	volume, target = relinked
	done = ['app/deep/g', 'app/f', 'app/deep/', 'app/', 'app']  # the order of the apply
	for name in done[:done.index(after) + 1]:
		path = str(target / name)
		if name == 'app':
			os.symlink('v2', path)
		else:
			(os.rmdir if name.endswith('/') else os.unlink)(path)
	assert hpcp.apply_patch_tree([volume], str(target), max_workers=1)['failed'] == 0
	assert _names(target) == _RELINKED
	assert hpcp.apply_patch_tree([volume], str(target), max_workers=1)['failed'] == 0 and _names(target) == _RELINKED


def test_1006_a_directory_moved_away_behind_a_link_keeps_its_files(relinked):
	# app/ was moved by hand and a link left in its place: the patch's rows do not reach through it, not even forced.
	volume, target = relinked
	os.rename(str(target / 'app'), str(target / 'moved'))
	os.symlink('moved', str(target / 'app'))
	with pytest.raises(RuntimeError, match='^Patch conflict: '):
		hpcp.apply_patch_tree([volume], str(target), max_workers=1)
	hpcp.apply_patch_tree([volume], str(target), force=True, max_workers=1)
	assert _names(target) == sorted(_RELINKED + ['moved', 'moved/deep', 'moved/deep/g', 'moved/f'])


def test_1006_such_a_patch_on_the_whole_system(relinked, tmp_path, monkeypatch):
	# -d /: the same rows, named from / (the target's own path in front of each), and nothing else.
	volume, target = relinked
	above = os.path.relpath(str(target), os.sep) + '/'
	rows = [row._replace(path=above + row.path) for row in hpcp.load_patch_volumes([volume])[1] if row.path != './']
	(tmp_path / 'whole').mkdir()
	hpcp.write_patch_metadata([str(tmp_path / 'whole')], rows, hpcp.make_patch_meta(rows, 'new', 'base', 'root'))
	for _ in range(2):
		assert hpcp.apply_patch_tree([str(tmp_path / 'whole')], os.sep, max_workers=1)['failed'] == 0
		assert _names(target) == _RELINKED


def test_1006_such_a_patch_with_a_filesystem_below_the_target(relinked, tmp_path, monkeypatch):
	# With more than one filesystem patched, the removals are looked at once more at the end.
	volume, target = relinked
	_write(tmp_path / 'new' / 'boot' / 'kernel', 'new')
	(target / 'boot').mkdir()
	(tmp_path / 'base' / 'boot').mkdir()
	_patch_from(hpcp, tmp_path / 'new', tmp_path / 'base', [tmp_path / 'two'])
	monkeypatch.setattr(hpcp, '_mount_scopes', lambda path, entries: [('', 'ext4', ''), ('boot', 'ext4', '')])
	for _ in range(2):
		assert hpcp.apply_patch_tree([str(tmp_path / 'two')], str(target), max_workers=1)['failed'] == 0
		assert _names(target) == sorted(_RELINKED + ['boot', 'boot/kernel'])


def test_1006_the_patch_back_makes_the_directory_again(relinked, tmp_path):
	# Guards 10.05: the link becomes a directory with files of its own.
	volume, target = relinked
	hpcp.apply_patch_tree([volume], str(target), max_workers=1)
	_patch_from(hpcp, tmp_path / 'base', tmp_path / 'new', [tmp_path / 'back'])
	for _ in range(2):
		assert hpcp.apply_patch_tree([str(tmp_path / 'back')], str(target), max_workers=1)['failed'] == 0
		assert _names(target) == _names(tmp_path / 'base') and not os.path.islink(str(target / 'app'))


def test_1006_rows_through_a_link_that_the_patch_does_not_speak_of_are_followed(tmp_path, reset_hpcp_globals):
	# Guards 10.05: lib is a link on the target and a directory where the patch was made; no row removes lib itself.
	hpcp.HASH_SIZE = 65536
	new, base, target = tmp_path / 'new', tmp_path / 'base', tmp_path / 'target'
	_write(base / 'lib' / 'old', 'x')
	_write(base / 'lib' / 'same', 'x')
	_write(new / 'lib' / 'same', 'x')
	_patch_from(hpcp, new, base, [tmp_path / 'vol'])
	_clone(base, target)
	(target / 'usr').mkdir()
	os.rename(str(target / 'lib'), str(target / 'usr' / 'lib'))
	os.symlink('usr/lib', str(target / 'lib'))
	hpcp.apply_patch_tree([str(tmp_path / 'vol')], str(target), force=True, max_workers=1)
	assert _names(target) == ['lib', 'usr', 'usr/lib', 'usr/lib/same']


# ---- 13. With the real tools, as root (in the test VM) ----

def as_root_on_loops(test):
	return pytest.mark.root(pytest.mark.loop(requires_root_and_disk_tools(test)))


def _as_another_user(call):
	"""What call() gives another user of the host: its result, or the errno of its OSError."""
	reader, writer = os.pipe()
	child = os.fork()
	if not child:
		try:
			os.setgroups([])
			os.setgid(65534)
			os.setuid(65534)
			try:
				said = repr(call())
			except OSError as e:
				said = repr(e.errno)
			os.write(writer, said.encode())
		finally:
			os._exit(0)
	os.close(writer)
	with os.fdopen(reader, 'rb') as answer:
		said = answer.read().decode()
	os.waitpid(child, 0)
	return said


def _image(path, files, size=64 * MIB, mkfs=('mkfs.ext4', '-q', '-F')):
	"""A filesystem image that holds files ({name: text}), its root open to everybody."""
	with open(str(path), 'wb') as f:
		f.truncate(size)
	subprocess.run(list(mkfs) + [str(path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
	with _attached(path) as loop, _mounted(loop) as root:
		os.chmod(root, 0o755)
		for name, text in files.items():
			_write(os.path.join(root, name), text)
	return str(path)


def _in_image(path):
	with _attached(path, read_only=True) as loop, _mounted(loop, options='ro') as root:
		return [name for name in _tree(root) if name != 'lost+found']


def _sha(path, size=-1):
	with open(str(path), 'rb') as f:
		return hashlib.sha256(f.read(size)).hexdigest()


@pytest.fixture
def no_list(monkeypatch):
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))  # a run with no source but -si reads a list from stdin


@pytest.fixture
def out(tmp_path):
	(tmp_path / 'out').mkdir()
	return str(tmp_path / 'out') + os.sep


@as_root_on_loops
@pytest.mark.parametrize('run', ['-si and a new -di', 'an existing -di', '-dd', '-siff'])
def test_1006_no_other_user_reaches_what_a_run_mounts(tmp_path, reset_hpcp_globals, no_list, monkeypatch, run):
	image = _image(tmp_path / 'a.img', {'f': 'x'})
	if run == '-siff':
		old, new, patch = _make_patch(hpcp, tmp_path)
	elif run == '-dd':
		_make_golden(tmp_path / 'disk.img')
	seen, real = [], hpcp.run_command_in_multicmd_with_path_check
	def ask(command, **kwargs):
		result = real(command, **kwargs)
		if command[0] == 'mount' and os.path.ismount(command[-1]):
			seen.append(_as_another_user(lambda: os.listdir(command[-1])))
		return result
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', ask)
	if run == '-si and a new -di':
		assert hpcp.hpcp([], src_image=[image], dest_image=str(tmp_path / 'b.img'), single_thread=True) == 0
	elif run == 'an existing -di':
		assert hpcp.hpcp([__file__], dest_image=image, single_thread=True) == 0
	elif run == '-dd':
		hpcp.hpcp([str(tmp_path / 'disk.img')], dest_paths=[str(tmp_path / 'clone.img')], dd=True, single_thread=True)
	else:
		shutil.copyfile(str(old), str(tmp_path / 'node.img'))
		assert hpcp.hpcp([], load_diff_image=[patch], dest_paths=[str(tmp_path / 'node.img')], single_thread=True) == 0
	assert seen and set(seen) == {str(errno.EACCES)}


@as_root_on_loops
def test_1006_a_mounted_image_is_not_written_beside_its_mount(tmp_path, reset_hpcp_globals):
	image = _image(tmp_path / 'a.img', {'f': 'x'})
	(tmp_path / 'src').mkdir()
	_write(tmp_path / 'src' / 'g', 'y')
	landing = os.path.relpath(str(tmp_path / 'src' / 'g'), os.sep)
	with _attached(image) as loop, _mounted(loop) as live:
		assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], dest_image=image, single_thread=True) == 251
		assert not os.path.exists(os.path.join(live, landing))
		# What the message offers: the loop device in its place, which shares the filesystem that is mounted.
		assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], dest_image=loop, single_thread=True) == 0
		assert os.path.exists(os.path.join(live, landing))
		assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], dest_image=loop, single_thread=True, compare_file_list=True) == 0
	assert subprocess.run(['e2fsck', '-fn', image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


@as_root_on_loops
def test_1006_one_run_after_another_writes_the_same_image(tmp_path, reset_hpcp_globals):
	# Guards 10.05: the device of the run before is let go of by then.
	image = str(tmp_path / 'a.img')
	(tmp_path / 'src').mkdir()
	for number in range(8):
		_write(tmp_path / 'src' / str(number), 'x')
		assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], dest_image=image, single_thread=True) == 0
	assert len([name for name in _in_image(image) if os.path.basename(name).isdigit()]) == 8


@as_root_on_loops
def test_1006_a_disk_with_a_mounted_partition_keeps_its_table(tmp_path, reset_hpcp_globals):
	_make_golden(tmp_path / 'disk.img')
	_make_golden(tmp_path / 'other.img')
	with _attached(tmp_path / 'other.img') as loop:
		with _mounted(loop + 'p3') as live:
			before = _sha(loop, MIB)
			rc = hpcp.hpcp([str(tmp_path / 'disk.img')], dest_paths=[loop], dd=True, single_thread=True)
			assert _sha(loop, MIB) == before and os.path.exists(os.path.join(live, 'etc', 'keep.conf')) and rc == 251
		assert hpcp.hpcp([loop], dest_paths=[str(tmp_path / 'other.img')], dd=True, single_thread=True) == 251
		assert _sha(loop, MIB) == before
		hpcp.hpcp([str(tmp_path / 'disk.img')], dest_paths=[loop], dd=True, single_thread=True)  # free now
		assert _sha(loop, MIB) != before


@as_root_on_loops
def test_1006_twelve_partitions_are_each_found_by_number(tmp_path, reset_hpcp_globals):
	# (10.05 passes where lsblk lists them in the order of their numbers; the test with a stand-in, above, does not depend on that.)
	with open(str(tmp_path / 'disk.img'), 'wb') as f:
		f.truncate(32 * MIB)
	subprocess.run(['sgdisk'] + ['-n%d:0:+1M' % number for number in range(1, 13)] + [str(tmp_path / 'disk.img')], check=True, stdout=subprocess.DEVNULL)
	with _attached(tmp_path / 'disk.img') as loop:
		found = {number: hpcp.get_target_partition(loop, str(number))[0] for number in range(1, 13)}
		assert found == {number: '%sp%d' % (loop, number) for number in range(1, 13)}


@as_root_on_loops
def test_1006_an_unreadable_filesystem_keeps_its_earlier_files_and_a_swap_does_not_matter(tmp_path, reset_hpcp_globals, no_list, out):
	_make_golden(tmp_path / 'disk.img')
	kwargs = dict(src_image=[str(tmp_path / 'disk.img')], dest_paths=[out], remove_extra=True, remove_force=True, single_thread=True)
	_write(out + 'extra', 'x')
	hpcp.hpcp([], **kwargs)
	assert not os.path.exists(out + 'extra') and os.path.exists(out + 'etc/keep.conf') and os.path.exists(out + 'EFI')
	with _attached(tmp_path / 'disk.img') as loop:  # a feature this kernel does not know
		subprocess.run(['debugfs', '-w', '-R', 'feature +FEATURE_I31', loop + 'p3'], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
	rc = hpcp.hpcp([], **kwargs)
	assert os.path.exists(out + 'etc/keep.conf') and rc == 212


@as_root_on_loops
def test_1006_an_image_in_its_own_source_holds_all_but_itself(tmp_path, reset_hpcp_globals, monkeypatch):
	top = tmp_path / 'top'
	_write(top / 'keep.txt', 'x')
	(top / 'tmp').mkdir()
	monkeypatch.setattr(tempfile, 'tempdir', str(top / 'tmp'))
	for _ in range(2):
		assert hpcp.hpcp([str(top) + os.sep], dest_image=str(top / 'b.img'), single_thread=True) == 0
	monkeypatch.setattr(tempfile, 'tempdir', None)
	below = os.path.relpath(str(top), os.sep) + os.sep
	assert [name[len(below):] for name in _in_image(top / 'b.img') if name.startswith(below)] == ['keep.txt', 'tmp']


@as_root_on_loops
def test_1006_a_comparison_leaves_the_image_byte_for_byte(tmp_path, reset_hpcp_globals):
	image = _image(tmp_path / 'a.img', {'f': 'x'})
	(tmp_path / 'src').mkdir()
	before = _sha(image)
	assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], dest_image=image, single_thread=True, compare_file_list=True) == 0
	assert _sha(image) == before


@as_root_on_loops
def test_1006_split_volumes_are_new_files_and_hold_everything(tmp_path, reset_hpcp_globals):
	(tmp_path / 'src').mkdir()
	for number in range(20):
		_write(tmp_path / 'src' / str(number), b'x' * (4 * MIB))
	kwargs = dict(dest_image=str(tmp_path / 'v.img'), dest_image_size=80 * MIB, single_thread=True)
	_write(tmp_path / 'v_1.img', 'mine')
	rc = hpcp.hpcp([str(tmp_path / 'src') + os.sep], **kwargs)
	assert ((tmp_path / 'v_1.img').read_bytes(), os.path.exists(str(tmp_path / 'v.img')), rc) == (b'mine', False, 241)
	os.unlink(str(tmp_path / 'v_1.img'))
	assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], **kwargs) == 0
	held = [os.path.basename(name) for image in ('v.img', 'v_1.img') for name in _in_image(tmp_path / image)]
	assert sorted(int(name) for name in held if name.isdigit()) == list(range(20))
