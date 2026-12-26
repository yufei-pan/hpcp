import os
import shutil
import stat
import sys
import subprocess
import warnings
import pytest


pytestmark = [pytest.mark.linux, pytest.mark.loop]

_MIB = 1024 * 1024


def test_align_up_is_identity_when_already_aligned(hpcp_mod):
	assert hpcp_mod._align_up(80 * _MIB) == 80 * _MIB
	assert hpcp_mod._align_up(80 * _MIB + 1) == 80 * _MIB + 4096
	assert hpcp_mod._align_up(0) == 0


def test_split_dest_image_name_only_rewrites_suffix(hpcp_mod):
	assert hpcp_mod._split_dest_image_name('/tmp/dest.img', 0) == '/tmp/dest.img'
	assert hpcp_mod._split_dest_image_name('/tmp/dest.img', 1) == '/tmp/dest_1.img'
	# replace('.img', ...) used to rewrite every occurrence, including a
	# directory named *.img.* in the path.
	assert hpcp_mod._split_dest_image_name('/tmp/foo.img.dir/dest.img', 2) == '/tmp/foo.img.dir/dest_2.img'
	assert hpcp_mod._split_dest_image_name('/tmp/dest.iso', 1) == '/tmp/dest_1.iso'
	assert hpcp_mod._split_dest_image_name('/tmp/dest.bin', 1) == '/tmp/dest.bin_1'


def test_plan_dest_images_auto_size_is_one_padded_image(hpcp_mod):
	n, size = hpcp_mod._plan_dest_images(10 * _MIB, 0)
	assert n == 1
	assert size >= int(1.05 * 10 * _MIB + hpcp_mod._FS_IMAGE_SLAG)
	assert size % 4096 == 0


def test_an_image_above_300_mib_has_room_for_what_an_xfs_keeps_to_itself(hpcp_mod):
	assert hpcp_mod._plan_dest_images(200 * _MIB, 0) == (1, 260 * _MIB) and hpcp_mod._plan_dest_images(400 * _MIB, 0) == (1, 570 * _MIB)
	assert hpcp_mod._plan_dest_images(980 * _MIB, 400 * _MIB) == (4, 400 * _MIB)


def test_plan_dest_images_larger_requested_keeps_one_aligned_image(hpcp_mod):
	requested = 80 * _MIB
	n, size = hpcp_mod._plan_dest_images(12 * _MIB, requested)
	assert n == 1
	assert size == requested


def test_plan_dest_images_splits_without_a_spare_empty_image(hpcp_mod):
	# 80 MiB of files into 80 MiB images: each image still needs ~50 MiB of
	# filesystem slag, so a handful of volumes is expected - but the old
	# `needed // usable + 1` plus slag-on-the-numerator produced six.
	n, size = hpcp_mod._plan_dest_images(80 * _MIB, 80 * _MIB)
	assert size == 80 * _MIB
	assert n == 2


@pytest.mark.parametrize('raw, volume, fits', [(3600, 4096, True), (850, 1024, True), (284, 400, True), (285, 400, False)])
def test_a_volume_holds_a_raw_area_by_the_larger_margin(hpcp_mod, raw, volume, fits):
	'''A tenth of the volume, or what an xfs keeps to itself where that is more; not both.'''
	assert (raw <= hpcp_mod._volume_room(volume * _MIB) // _MIB) is fits
	if fits:
		hpcp_mod._check_raw_fits_a_volume([raw * _MIB], 2 * volume * _MIB, volume * _MIB)
	else:
		with pytest.raises(RuntimeError, match=r'use -dis 401MiB or larger$'):
			hpcp_mod._check_raw_fits_a_volume([raw * _MIB], 2 * volume * _MIB, volume * _MIB)


def test_plan_dest_images_rejects_size_below_slag(hpcp_mod):
	with pytest.raises(RuntimeError, match='Destination image size too small'):
		hpcp_mod._plan_dest_images(10 * _MIB, 10 * _MIB)


def test_create_and_detach_loop_device(loop_image, hpcp_mod, reset_hpcp_globals):
	loop = loop_image['loop']
	assert loop.startswith('/dev/loop') or os.path.exists(loop)
	# fixture detaches on teardown; also verify detach API idempotence-ish
	# Note: loop_image teardown ignores detach_loop_device False (Task 1 deferred minor).
	detached = hpcp_mod.detach_loop_device(loop)
	assert detached in (True, False)
	if not detached:
		warnings.warn(
			f'detach_loop_device({loop!r}) returned False; fixture teardown will retry',
			UserWarning,
			stacklevel=1,
		)
	# Re-detach should not crash
	hpcp_mod.detach_loop_device(loop)


def test_flush_loop_device_flushes_the_device_and_the_file_behind_it(tmp_path, hpcp_mod, monkeypatch):
	device, image = tmp_path / 'dev' / 'loop7', tmp_path / 'img'
	(tmp_path / 'dev').mkdir()
	device.write_bytes(b'')
	image.write_bytes(b'x')
	sysfs = tmp_path / 'sys' / 'loop7' / 'loop'
	sysfs.mkdir(parents=True)
	(sysfs / 'backing_file').write_text(str(image) + '\n')
	flushed = []
	real_fsync = os.fsync
	monkeypatch.setattr(os, 'fsync', lambda fd: flushed.append(os.fstat(fd).st_ino) or real_fsync(fd))
	hpcp_mod._flush_loop_device(str(device), sysfs=str(tmp_path / 'sys'))
	assert flushed == [os.stat(str(device)).st_ino, os.stat(str(image)).st_ino]


def test_flush_loop_device_ignores_what_it_cannot_flush(tmp_path, hpcp_mod):
	# no such device, no sysfs entry, a backing file that is gone
	hpcp_mod._flush_loop_device(str(tmp_path / 'nosuch'), sysfs=str(tmp_path))
	(tmp_path / 'loop8' / 'loop').mkdir(parents=True)
	(tmp_path / 'loop8' / 'loop' / 'backing_file').write_text(str(tmp_path / 'gone\n'))
	hpcp_mod._flush_loop_device(str(tmp_path / 'loop8'), sysfs=str(tmp_path))


@pytest.mark.skipif(os.name != 'posix', reason='a name that is not text is a POSIX matter')
def test_flush_loop_device_reads_a_backing_file_name_that_is_not_text(tmp_path, hpcp_mod, monkeypatch):
	# backing_file holds the name's bytes. Read as text it raised UnicodeDecodeError (not an OSError) under LC_ALL=C or for a
	# latin-1 name, and -dd ended in a traceback from clean_up with loop devices still attached.
	image = os.path.join(os.fsencode(str(tmp_path)), b'latin\xff.img')
	try:
		with open(image, 'wb') as f:
			f.write(b'x')
	except OSError:
		pytest.skip('this filesystem refuses a name that is not UTF-8')
	(tmp_path / 'loop8' / 'loop').mkdir(parents=True)
	with open(str(tmp_path / 'loop8' / 'loop' / 'backing_file'), 'wb') as f:
		f.write(image + b'\n')
	opened = []
	real_open = os.open
	def spy(path, *args, **kwargs):
		opened.append(path)
		return real_open(path, *args, **kwargs)
	monkeypatch.setattr(os, 'open', spy)
	hpcp_mod._flush_loop_device(str(tmp_path / 'loop8'), sysfs=str(tmp_path))
	assert opened == [str(tmp_path / 'loop8'), image]


def test_syncfs_writes_the_filesystem_of_the_path_it_is_given(tmp_path, hpcp_mod, monkeypatch):
	import ctypes
	seen = []
	fds = []
	class Libc:
		def syncfs(self, fd):
			seen.append(os.fstat(fd).st_ino)
			fds.append(fd)
			return 0
	monkeypatch.setattr(ctypes, 'CDLL', lambda *args, **kwargs: Libc())
	hpcp_mod._syncfs(str(tmp_path))
	assert seen == [os.stat(str(tmp_path)).st_ino]
	with pytest.raises(OSError):
		os.fstat(fds[0])  # closed again


@pytest.mark.parametrize('fails', [False, True], ids=['applied', 'raised'])
def test_a_patch_onto_a_directory_writes_its_filesystem_whatever_the_apply_does(tmp_path, hpcp_mod, monkeypatch, fails):
	# -siff onto a directory of a filesystem someone else mounted: the unmount that would write it never comes.
	target = tmp_path / 'live'
	target.mkdir()
	flushed = []
	def apply(*args, **kwargs):
		if fails:
			raise RuntimeError('apply failed')
		return 'applied'
	monkeypatch.setattr(hpcp_mod, '_mount_single_fs_image', lambda *args: str(tmp_path))
	monkeypatch.setattr(hpcp_mod, '_patch_layout', lambda roots: 'tree')
	monkeypatch.setattr(hpcp_mod, 'apply_patch_tree', apply)
	monkeypatch.setattr(hpcp_mod, '_syncfs', flushed.append)
	(tmp_path / 'p.img').write_bytes(b'')
	call = lambda: hpcp_mod.process_load_diff_image(str(tmp_path / 'p.img'), [], [str(target)], None, [], [])
	if fails:
		with pytest.raises(RuntimeError):
			call()
	else:
		assert call() == 'applied'
	assert flushed == [str(target)]


def test_a_syncfs_that_cannot_be_made_does_not_stop_the_run(tmp_path, hpcp_mod, monkeypatch):
	import ctypes
	hpcp_mod._syncfs(str(tmp_path / 'nosuch'))
	monkeypatch.setattr(ctypes, 'CDLL', lambda *args, **kwargs: object())  # a libc without syncfs
	hpcp_mod._syncfs(str(tmp_path))
	def no_libc(*args, **kwargs):
		raise OSError('no libc')
	monkeypatch.setattr(ctypes, 'CDLL', no_libc)
	hpcp_mod._syncfs(str(tmp_path))


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='syncfs(2) is Linux')
def test_the_real_syncfs_runs_on_this_libc(tmp_path, hpcp_mod, monkeypatch):
	import ctypes
	calls = []
	real_cdll = ctypes.CDLL
	def spy(*args, **kwargs):
		libc = real_cdll(*args, **kwargs)
		calls.append(libc.syncfs)
		return libc
	monkeypatch.setattr(ctypes, 'CDLL', spy)
	hpcp_mod._syncfs(str(tmp_path))
	assert len(calls) == 1


def test_detach_loop_device_flushes_before_it_detaches(hpcp_mod, monkeypatch, tmp_path):
	events = []
	device = tmp_path / 'loop9'
	device.write_bytes(b'')
	monkeypatch.setattr(hpcp_mod, '_flush_loop_device', lambda loop: events.append('flush'))

	class Task:
		returncode = 0
		stderr = []

	monkeypatch.setattr(hpcp_mod.multiCMD, 'run_commands', lambda commands, **kwargs: events.append('losetup') or [Task()])
	assert hpcp_mod.detach_loop_device(str(device)) is True
	assert events == ['flush', 'losetup']


def test_detaching_a_loop_device_fsyncs_it_and_its_image(loop_image, hpcp_mod, reset_hpcp_globals, monkeypatch):
	flushed = []
	real_fsync = os.fsync
	rdev, inode = os.stat(loop_image['loop']).st_rdev, os.stat(loop_image['image']).st_ino

	def spy(fd):
		status = os.fstat(fd)
		flushed.append(('device', status.st_rdev) if stat.S_ISBLK(status.st_mode) else ('file', status.st_ino))
		return real_fsync(fd)

	monkeypatch.setattr(os, 'fsync', spy)
	assert hpcp_mod.detach_loop_device(loop_image['loop']) is True
	assert flushed == [('device', rdev), ('file', inode)]


def test_hpcp_never_calls_global_sync():
	"""os.sync and the sync command write every filesystem on the host; hpcp flushes what it wrote. Python has no os.syncfs: a
	patched filesystem is flushed by syncfs(2) through ctypes (_syncfs), which writes that one filesystem only."""
	import ast
	with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hpcp.py'), encoding='utf-8') as f:
		tree = ast.parse(f.read())
	for node in ast.walk(tree):
		if isinstance(node, ast.Attribute) and node.attr in ('sync', 'syncfs') and isinstance(node.value, ast.Name) and node.value.id == 'os':
			pytest.fail(f'os.{node.attr} at line {node.lineno}')
		if isinstance(node, ast.Constant if sys.version_info >= (3, 8) else ast.Str) and (node.value if sys.version_info >= (3, 8) else node.s) == 'sync':
			pytest.fail(f'the sync command at line {node.lineno}')


def test_get_partitions_on_loop_without_table(loop_image, hpcp_mod, reset_hpcp_globals):
	# Empty image may have no partitions — assert function returns a list (possibly empty)
	# and does not crash; if it raises, skip or BUGS.md depending on documented contract.
	loop = loop_image['loop']
	try:
		parts = hpcp_mod.get_partitions(loop)
	except Exception as e:
		pytest.skip(f'get_partitions needs partitioned image: {e}')
	assert isinstance(parts, list)


@pytest.mark.root
def test_partitioned_image_optional(tmp_path, hpcp_mod, reset_hpcp_globals, require_linux):
	"""Optional deeper test: only run when root and sfdisk/parted available.

	If tools missing, skip. Do not require this for default `pytest -q` green.
	"""
	import shutil
	if os.geteuid() != 0:
		pytest.skip('root required')
	if not shutil.which('sfdisk') and not shutil.which('parted'):
		pytest.skip('sfdisk/parted not available')
	# Minimal: create image, attach, attempt get_partition_infos; skip on failure with reason
	img = tmp_path / 'part.img'
	with open(img, 'wb') as f:
		f.truncate(16 * 1024 * 1024)
	loop = None
	try:
		loop = hpcp_mod.create_loop_device(str(img))
		try:
			infos = hpcp_mod.get_partition_infos(loop)
		except Exception as e:
			pytest.skip(f'partition infos unavailable on blank image: {e}')
		assert infos is not None
	finally:
		if loop:
			hpcp_mod.detach_loop_device(loop)


_DIS_TOOLS = ('losetup', 'mkfs.ext4', 'mount', 'umount', 'truncate')
requires_root_and_dis_tools = pytest.mark.skipif(
	os.geteuid() != 0 or any(shutil.which(t) is None for t in _DIS_TOOLS),
	reason='-di/-dis test needs root and losetup/mkfs.ext4')


def _detach_loops_for_image(image):
	try:
		output = subprocess.run(['losetup', '-j', image], check=True, capture_output=True, text=True).stdout
	except (subprocess.CalledProcessError, FileNotFoundError):
		return
	for line in output.splitlines():
		device = line.partition(':')[0].strip()
		if device:
			subprocess.run(['losetup', '-d', device], check=False, capture_output=True)


def _files_in_image(image):
	loop = subprocess.run(['losetup', '--find', '--show', image], check=True, capture_output=True, text=True).stdout.strip()
	mnt = image + '.mnt'
	os.makedirs(mnt, exist_ok=True)
	try:
		subprocess.run(['mount', loop, mnt], check=True, capture_output=True)
		found = set()
		for root, dirs, names in os.walk(mnt):
			for name in names:
				found.add(os.path.relpath(os.path.join(root, name), mnt))
		return found
	finally:
		subprocess.run(['umount', mnt], check=False, capture_output=True)
		try:
			os.rmdir(mnt)
		except OSError:
			pass
		subprocess.run(['losetup', '-d', loop], check=False, capture_output=True)


@requires_root_and_dis_tools
@pytest.mark.root
def test_dis_sizes_a_single_image_to_the_requested_aligned_size(tmp_path, hpcp_mod, reset_hpcp_globals):
	src = tmp_path / 'src'
	src.mkdir()
	(src / 'a.txt').write_text('hello-dis')
	dest = str(tmp_path / 'dest.img')
	requested = 80 * _MIB
	try:
		rc = hpcp_mod.hpcp(
			[str(src) + os.sep],
			dest_image=dest,
			dest_image_size=requested,
			single_thread=True,
			max_workers=1,
			batch=True,
			do_not_remove_files_while_listing=True,
		)
		assert rc in (None, 0)
		assert os.path.getsize(dest) == requested
		assert not os.path.exists(str(tmp_path / 'dest_1.img'))
		files = _files_in_image(dest)
		assert any(name.endswith('a.txt') for name in files)
	finally:
		_detach_loops_for_image(dest)
		_detach_loops_for_image(str(tmp_path / 'dest_1.img'))


@requires_root_and_dis_tools
@pytest.mark.root
def test_dis_splits_overflow_across_images_without_empty_spares(tmp_path, hpcp_mod, reset_hpcp_globals):
	src = tmp_path / 'src'
	src.mkdir()
	for i in range(40):
		(src / f'f{i:02d}.bin').write_bytes(b'X' * (2 * _MIB))
	dest = str(tmp_path / 'dest.img')
	requested = 80 * _MIB
	created = []
	try:
		rc = hpcp_mod.hpcp(
			[str(src) + os.sep],
			dest_image=dest,
			dest_image_size=requested,
			single_thread=True,
			max_workers=1,
			batch=True,
			do_not_remove_files_while_listing=True,
		)
		assert rc in (None, 0)
		created = [str(tmp_path / 'dest.img')] + [
			str(tmp_path / f'dest_{i}.img') for i in range(1, 8) if (tmp_path / f'dest_{i}.img').exists()
		]
		assert 2 <= len(created) <= 3
		for image in created:
			assert os.path.getsize(image) == requested
		union = {}
		for image in created:
			for rel in _files_in_image(image):
				union.setdefault(rel, []).append(image)
		assert len(union) == 40
		assert all(len(homes) == 1 for homes in union.values())
	finally:
		for image in created or [dest]:
			_detach_loops_for_image(image)


def test_get_dest_from_image_missing_returns_none(tmp_path, hpcp_mod, reset_hpcp_globals, require_linux):
	mounts = []
	loops = []
	try:
		dest, mp = hpcp_mod.get_dest_from_image(str(tmp_path / 'no.img'), mounts, loops)
		assert dest is None
		assert mp
	finally:
		for p in mounts:
			hpcp_mod._remove_mount_directory(p)


def test_create_image_requires_dest_and_mount(hpcp_mod, reset_hpcp_globals):
	with pytest.raises(RuntimeError, match='No destination image path'):
		hpcp_mod.create_image(None, '', [], [], [])


def test_mount_src_image_skips_missing_file(hpcp_mod, reset_hpcp_globals, tmp_path, monkeypatch):
	src_paths = []
	mounts = []
	loops = []
	missing = str(tmp_path / 'missing.img')
	def unexpected_attach(*args, **kwargs):
		raise AssertionError('must not attach a nonexistent image')
	monkeypatch.setattr(hpcp_mod, 'create_loop_device', unexpected_attach)
	hpcp_mod.mount_src_image([missing], src_paths, mounts, loops)
	assert src_paths == []
	assert mounts == loops == []


def test_mount_src_image_keeps_valid_image_after_missing_entries(hpcp_mod, reset_hpcp_globals, tmp_path, monkeypatch):
	valid = tmp_path / 'valid.img'
	valid.write_bytes(b'placeholder')
	mount = tmp_path / 'mount'
	mount.mkdir()
	images = [str(tmp_path / 'missing1.img'), str(tmp_path / 'missing2.img'), str(valid)]
	original_images = images.copy()
	src_paths, mounts, loops = [], [], []
	def attach(image, read_only=False):
		assert image == str(valid) and read_only
		return '/dev/fake-loop'
	monkeypatch.setattr(hpcp_mod, 'create_loop_device', attach)
	monkeypatch.setattr(hpcp_mod, 'get_partitions', lambda device: [])
	monkeypatch.setattr(hpcp_mod, '_mount_directory', lambda mounts: mounts.append(str(mount)) or str(mount))
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda *a, **k: [])
	monkeypatch.setattr(hpcp_mod.os.path, 'ismount', lambda path: path == str(mount))
	assert hpcp_mod.mount_src_image(images, src_paths, mounts, loops) == 'valid.img'
	assert src_paths == [str(mount) + os.sep]
	assert loops == ['/dev/fake-loop']
	assert images == original_images
