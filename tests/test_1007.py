'''hpcp 10.07: a copy has the holes its source has and no others, by every route, and -S makes holes for an archive; an image is
made in the file that the run made, whatever is put at its name; and small ones.'''
import contextlib
import functools
import os
import shutil
import stat
import subprocess
import sys
import tempfile

import pytest

import hpcp
from test_1006_images import MIB, _DISK, _Tools, _disk_copy, _file, _part, _split_image, _tree
from test_dd_fs_params import _build_single_partition_source, _detach_loops_for_image, _fake_tool, _first_partition, requires_root_and_tools
from test_landings import run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')
gnu_cp = pytest.mark.skipif(os.name != 'posix' or hpcp.cp_supports_sparse() is not True, reason='needs GNU cp')
linux_only = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='needs Linux')

_MIB = 1 << 20


def blocks(path):
	'''The bytes that path takes on its disk.'''
	return os.stat(str(path)).st_blocks * 512


@pytest.fixture
def elsewhere(tmp_path):
	'''A directory on another filesystem than tmp_path, which cp can only write to, not clone into; skipped where there is none.'''
	for base in ('/dev/shm', '/var/tmp'):
		if os.path.isdir(base) and os.access(base, os.W_OK) and os.stat(base).st_dev != os.stat(str(tmp_path)).st_dev:
			directory = tempfile.mkdtemp(prefix='hpcp-1007-', dir=base)
			try:
				yield type(tmp_path)(directory)
			finally:
				shutil.rmtree(directory, ignore_errors=True)
			return
	pytest.skip('needs a second filesystem to write in')


def sources(root):
	'''One file whose zeros are written, one with a hole where the first has them, and one with neither.'''
	data = os.urandom(65536)
	write(root / 'zeros', data + bytes(2 * _MIB) + data)
	write(root / 'full', os.urandom(_MIB))
	with open(str(root / 'hole'), 'wb') as handle:
		handle.write(data)
		handle.seek(2 * _MIB, os.SEEK_CUR)
		handle.write(data)
	os.utime(str(root / 'hole'), (1700000000, 1700000000))
	if blocks(root / 'hole') >= _MIB or blocks(root / 'zeros') < 2 * _MIB:
		pytest.skip('this filesystem makes no holes, or makes them by itself')


def same(one, other):
	return all((one / name).read_bytes() == (other / name).read_bytes() for name in ('zeros', 'full', 'hole'))


# (each a route of cp's: a first copy, a rewrite in place, one beside, cp -f, a move, the pool)
@gnu_cp
@pytest.mark.parametrize('there', [False, True], ids=['new', 'rewrite'])
@pytest.mark.parametrize('flags', [['-s'], ['-j', '2'], ['-s', '-wb'], ['-s', '-co'], ['-s', '-rm', '-rf']], ids=' '.join)
def test_a_copy_has_the_holes_of_its_source_and_no_others(tmp_path, elsewhere, flags, there):
	# (To 10.06 cp was called with --sparse=always, and the copy of 'zeros' had a hole: swapon refuses such a swap file.)
	sources(elsewhere)
	kept = {name: (elsewhere / name).read_bytes() for name in ('zeros', 'full', 'hole')}  # (sendfile fills a hole on a tmpfs: Linux 3.10)
	if there:
		for name in ('zeros', 'full', 'hole'):
			write(tmp_path / 'out' / name, os.urandom(3 * _MIB))
	rc, output = run([str(elsewhere) + '/', '-d', 'out/'] + flags, tmp_path)
	assert rc == 0 and kept == {name: (tmp_path / 'out' / name).read_bytes() for name in kept}, output
	taken = {name: blocks(tmp_path / 'out' / name) for name in ('zeros', 'full', 'hole')}
	assert taken['zeros'] >= 2 * _MIB and taken['full'] >= _MIB, taken
	assert taken['hole'] < _MIB or there and '-wb' not in flags, taken  # (cp 8 asks a rewrite's old room of some filesystems)


@gnu_cp
@pytest.mark.parametrize('word', ['-S', '--sparse', '--sparse=always'])
@pytest.mark.parametrize('flags', [['-s'], ['-j', '2'], ['-s', '-wb'], ['-s', '-co']], ids=' '.join)
def test_an_option_makes_holes_for_an_archive(tmp_path, elsewhere, flags, word):
	sources(elsewhere)
	rc, output = run([word, str(elsewhere) + '/', '-d', 'out/'] + flags, tmp_path)
	assert rc == 0 and same(elsewhere, tmp_path / 'out'), output
	assert blocks(tmp_path / 'out' / 'zeros') < _MIB and blocks(tmp_path / 'out' / 'hole') < _MIB, output


@gnu_cp
def test_a_copy_that_takes_less_room_than_its_source_is_the_same_file(tmp_path, elsewhere):
	'''What 10.06, or -S, left there: a rerun copies nothing, and a comparison and a move find nothing to say.'''
	sources(elsewhere)
	os.makedirs(str(tmp_path / 'out'))
	subprocess.run(['cp', '-a', '--sparse=always', str(elsewhere) + '/.', str(tmp_path / 'out')], check=True)
	before = {name: (os.stat(str(tmp_path / 'out' / name)).st_ctime_ns, blocks(tmp_path / 'out' / name)) for name in ('zeros', 'full', 'hole')}
	assert before['zeros'][1] < _MIB
	rc, output = run([str(elsewhere) + '/', '-d', 'out/', '-cfl'], tmp_path)
	assert rc == 0 and output.count(b'count: 0\n') == 3, output
	rc, output = run([str(elsewhere) + '/', '-d', 'out/', '-s'], tmp_path)
	assert rc == 0, output
	assert before == {name: (os.stat(str(tmp_path / 'out' / name)).st_ctime_ns, blocks(tmp_path / 'out' / name)) for name in before}
	rc, output = run([str(elsewhere) + '/', '-d', 'out/', '-rm', '-rf'], tmp_path)
	assert rc == 0 and not os.path.exists(str(elsewhere / 'zeros')), output


def recorded_cps(monkeypatch):
	'''The cp commands of the runs that follow; a --sparse word is taken off before the real cp gets it.'''
	commands = []
	real = hpcp.run_command_in_multicmd_with_path_check
	def cp(command, *args, **kwargs):
		if command[0] == 'cp':
			commands.append(list(command))
			command = [word for word in command if not word.startswith('--sparse')]
		return real(command, *args, **kwargs)
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', cp)
	return commands


@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.usefixtures('by_cp')
def test_the_flag_goes_to_every_cp_or_to_none(tmp_path, reset_hpcp_globals, monkeypatch, sparse):
	commands = recorded_cps(monkeypatch)
	monkeypatch.setattr(hpcp, 'cp_supports_sparse', lambda: True)
	for name in 'ab':
		write(tmp_path / 'src' / name, name)
	assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep], single_thread=True, sparse=sparse) == 0
	write(tmp_path / 'src' / 'a', 'other')
	assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep], single_thread=True, sparse=sparse) == 0
	assert len(commands) == 3 and all(('--sparse=always' in command) is sparse for command in commands), commands


@pytest.mark.parametrize('gnu', [True, False], ids=['GNU', 'BSD'])
@pytest.mark.usefixtures('by_cp')
def test_a_source_that_takes_less_room_than_its_size_is_copied_with_holes(tmp_path, reset_hpcp_globals, monkeypatch, gnu):
	'''Its filesystem may not show where its holes are, and cp would write them whole. A file that takes all its size, as a swap file
	or one with room reserved for it does, is copied as it is; so is every file with a cp that knows no such option.'''
	commands = recorded_cps(monkeypatch)
	monkeypatch.setattr(hpcp, 'cp_supports_sparse', lambda: gnu)
	write(tmp_path / 'src' / 'zeros', bytes(_MIB))
	with open(str(tmp_path / 'src' / 'hole'), 'wb') as handle:
		handle.write(b'x')
		handle.truncate(_MIB)
	with open(str(tmp_path / 'src' / 'reserved'), 'wb') as handle:
		if hasattr(os, 'posix_fallocate'):
			os.posix_fallocate(handle.fileno(), 0, _MIB)
		else:
			handle.write(bytes(_MIB))
	if blocks(tmp_path / 'src' / 'hole') >= _MIB or blocks(tmp_path / 'src' / 'zeros') < _MIB or blocks(tmp_path / 'src' / 'reserved') < _MIB:
		pytest.skip('this filesystem makes no holes, or makes them by itself')
	for name in ('zeros', 'hole', 'reserved'):
		del commands[:]
		assert hpcp.hpcp([str(tmp_path / 'src' / name)], [str(tmp_path / 'out' / name)], single_thread=True) == 0
		assert ['--sparse=always' in command for command in commands] == [gnu and name == 'hole'], (name, commands)


@pytest.fixture
def cp_without_holes(exec_dir):
	'''A CP_PATH that copies as cp does from a filesystem that shows no holes (NFS before 4.2): it makes one only when told to.'''
	real = shutil.which('cp')
	return _fake_tool(exec_dir, 'cp', 'case " $* " in *" --sparse=always "*) exec %s "$@";; esac\nexec %s --sparse=never "$@"\n' % (real, real))


@gnu_cp
def test_a_file_whose_filesystem_shows_no_holes_arrives_with_them(tmp_path, elsewhere, cp_without_holes):
	sources(elsewhere)
	rc, output = run([str(elsewhere) + '/', '-d', 'out/', '-s'], tmp_path, env={'CP_PATH': cp_without_holes})
	assert rc == 0 and same(elsewhere, tmp_path / 'out'), output
	assert blocks(tmp_path / 'out' / 'hole') < _MIB and blocks(tmp_path / 'out' / 'full') >= _MIB, output


@gnu_cp
def test_a_hole_after_a_long_run_of_data_stays_a_hole(tmp_path, elsewhere):
	# (Onto XFS, cp leaves what it preallocated in such a hole unless it is told to punch it: the copy took twice its source's room.)
	data = os.urandom(2 * _MIB)
	with open(str(elsewhere / 'long'), 'wb') as handle:
		handle.write(data)
		handle.seek(2 * _MIB, os.SEEK_CUR)
		handle.write(data[:65536])
	if blocks(elsewhere / 'long') >= 3 * _MIB:
		pytest.skip('this filesystem makes no holes')
	subprocess.run(['cp', '--sparse=always', str(elsewhere / 'long'), str(tmp_path / 'probe')], check=True)
	if blocks(tmp_path / 'probe') >= 3 * _MIB:
		pytest.skip('this cp leaves what was preallocated in the hole')  # (CentOS 7's 8.22, onto XFS)
	rc, output = run([str(elsewhere / 'long'), '-d', 'out/', '-s'], tmp_path)
	assert rc == 0 and (tmp_path / 'out' / 'long').read_bytes() == (elsewhere / 'long').read_bytes(), output
	assert blocks(tmp_path / 'out' / 'long') < 3 * _MIB, output


@pytest.mark.usefixtures('by_cp')
def test_a_cp_that_makes_no_holes_is_said_and_copies(tmp_path, reset_hpcp_globals, monkeypatch, capsys):
	commands = recorded_cps(monkeypatch)
	monkeypatch.setattr(hpcp, 'cp_supports_sparse', lambda: False)
	write(tmp_path / 'src' / 'a', 'a')
	with open(str(tmp_path / 'src' / 'hole'), 'wb') as handle:
		handle.truncate(_MIB)
	for sparse in (True, False):
		out = tmp_path / ('out%d' % sparse)
		assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], [str(out) + os.sep], single_thread=True, sparse=sparse) == 0
		assert (out / 'a').read_text() == 'a'
		assert ('the cp here makes no holes' in capsys.readouterr().err) is sparse
	assert len(commands) == 4 and not any(word.startswith('--sparse') for command in commands for word in command), commands


def test_the_words_for_a_sparse_copy(monkeypatch):
	monkeypatch.setattr(sys, 'argv', ['hpcp'])
	with contextlib.redirect_stdout(None):
		assert [hpcp.get_args(['src', '-d', 'out'] + words).sparse for words in ([], ['-S'], ['--sparse'], ['--sparse=always'])] == [False, True, True, True]
		assert hpcp.get_args(['-S', 'src', '-d', 'out']).src_path == ['src'] and not hpcp.get_args(['-s', 'src']).sparse


@requires_root_and_tools
@pytest.mark.skipif(os.name != 'posix' or not all(map(shutil.which, ('mkswap', 'swapon', 'swapoff'))), reason='needs mkswap, swapon and swapoff')
@pytest.mark.parametrize('kind', ['-dd', '-di'])
def test_a_swap_file_can_be_used_in_a_clone_and_in_an_image(tmp_path, kind):
	# (To 10.06: "swapon: ...: skipping - it appears to have holes".)
	source, dest, mounted = _build_single_partition_source(tmp_path), str(tmp_path / 'dest.img'), str(tmp_path / 'mounted')
	os.makedirs(mounted)
	swap = tmp_path / 'tree' / 'swapfile'
	write(swap, bytes(16 * _MIB))
	os.chmod(str(swap), 0o600)
	subprocess.run(['mkswap', str(swap)], check=True, stdout=subprocess.DEVNULL)
	try:
		if kind == '-dd':
			with _first_partition(source, mounted):
				subprocess.run(['cp', '-a', str(swap), mounted], check=True)
			words, there = ['-dd', source, dest], 'swapfile'
		else:
			words, there = [str(swap.parent) + '/', '-di', dest], str(swap).lstrip('/')
		rc, output = run(words, tmp_path, timeout=900)
		assert rc == 0, output
		loop = subprocess.run(['losetup', '--partscan', '--find', '--show', dest], check=True, stdout=subprocess.PIPE).stdout.decode().strip()
		try:
			subprocess.run(['udevadm', 'settle'])
			subprocess.run(['mount', loop + ('p1' if kind == '-dd' else ''), mounted], check=True)
			try:
				path = os.path.join(mounted, there)
				used = subprocess.run(['swapon', path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
				assert used.returncode == 0, used.stdout
				subprocess.run(['swapoff', path], check=True)
			finally:
				subprocess.run(['umount', mounted], check=True)
		finally:
			subprocess.run(['losetup', '-d', loop], check=True)
	finally:
		_detach_loops_for_image(source)
		_detach_loops_for_image(dest)


# ---- An image is made in the file that the run made


@pytest.fixture
def swapped(tmp_path, monkeypatch, reset_hpcp_globals):
	"""_Tools, with the name of each new image a link to another file by the time it is attached."""
	other = tmp_path / 'other'
	_file(other, b'theirs')
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))
	def attach(command):
		if '--show' in command:
			os.unlink(command[-1])
			os.symlink(str(other), command[-1])
		return tools.attach(command)
	tools = _Tools(monkeypatch, answers={'losetup': attach, 'sgdisk': ['2048']})
	detached = []
	monkeypatch.setattr(hpcp, 'detach_loop_device', detached.append)
	yield tools, detached
	assert other.read_bytes() == b'theirs'


@linux_only
@pytest.mark.parametrize('volumes', [1, 2])
@pytest.mark.parametrize('patch', [False, True], ids=['-di', '-diff'])
def test_an_image_whose_name_was_given_to_another_file_is_not_written(tmp_path, swapped, monkeypatch, patch, volumes):
	# (Until now what the name led to by then was cut to the image's size and formatted.)
	tools, detached = swapped
	mounts, loops = [], []
	monkeypatch.setattr(hpcp, 'get_file_list', lambda *args, **kwargs: (frozenset(), [], volumes * 40 * MIB, frozenset()))
	first = hpcp._mount_directory(mounts)
	with pytest.raises(RuntimeError, match='^Destination image broken: another file was put in the place of .*v.img as it was attached; nothing is written to that$'):
		hpcp.create_image(str(tmp_path / 'v.img'), first, loops, [str(tmp_path / 'src')], mounts, dest_image_size=80 * MIB, init_size=volumes * 40 * MIB if patch else None)
	assert [command[0] for command in tools.commands if command[0] != 'losetup'] == [] and detached == ['/dev/fakeloop0'] and loops == []
	hpcp.clean_up(mounts, [])


@linux_only
@pytest.mark.parametrize('there', [False, True], ids=['new', 'there'])
def test_a_disk_image_whose_name_was_given_to_another_file_is_not_written(tmp_path, swapped, there):
	tools, detached = swapped
	clone, source = tmp_path / 'clone.img', _file(tmp_path / 'source', bytes(4096))
	if there:
		_file(clone, b'an old clone')
	infos = {source: {'size': 1 << 20, 'disk_identifier': 'x', 'sector_size': 512}, '1': {'size': 1 << 20}}
	held = os.open(str(clone), os.O_WRONLY | os.O_CREAT)
	made = os.fstat(held)
	seen = []
	tools.answers['sgdisk'] = lambda command: seen.append(os.path.samestat(os.stat(command[-1]), made)) or ['2048']
	try:
		with pytest.raises(RuntimeError, match='^Destination image broken: another file'):
			hpcp.create_partition_table(str(clone), infos, ['1', source], held)
	finally:
		os.close(held)
	assert seen == [True, True] and detached == ['/dev/fakeloop0']  # (the file that was made, by the descriptor it is held by)


@requires_root_and_tools
@pytest.mark.parametrize('kind', ['-di', '-dd', '-dd there', '-diff'])
def test_an_image_whose_name_is_a_link_by_then_is_not_written(tmp_path, exec_dir, kind):
	'''With the real tools: the loop device says which file it holds.'''
	image, other = str(tmp_path / 'new.img'), tmp_path / 'other'
	_file(other, os.urandom(8 * MIB))
	before = other.read_bytes()
	for name in ('src/a', 'base/b'):
		write(tmp_path / name, name)
	swap = _fake_tool(exec_dir, 'swap', 'case "$*" in *--show*new.img) mv "$HPCP_TEST_IMAGE" "$HPCP_TEST_IMAGE.made"; ln -s "$HPCP_TEST_OTHER" "$HPCP_TEST_IMAGE";; esac\n'
		'exec %s "$@"\n' % shutil.which('losetup'))
	source = _build_single_partition_source(tmp_path) if kind.startswith('-dd') else 'src/'
	if kind == '-dd there':
		_file(tmp_path / 'new.img', b'an old clone')
	words = {'-di': [source, '-di', image], '-diff': ['-diff', image, 'src', '-d', 'base']}.get(kind, ['-dd', source, image])
	try:
		rc, output = run(words, tmp_path, env={'LOSETUP_PATH': swap, 'HPCP_TEST_IMAGE': image, 'HPCP_TEST_OTHER': str(other)})
		assert rc == 221 and b'another file was put in the place of' in output, output
		assert other.read_bytes() == before and os.path.islink(image)
		for path in (image, image + '.made', str(other), source):
			assert not os.path.isfile(path) or subprocess.run(['losetup', '-j', path], stdout=subprocess.PIPE).stdout == b'', path
		# (and without the swap it is made)
		os.unlink(image)
		assert run(words, tmp_path)[0] == 0 and os.path.getsize(image) > 8 * MIB
	finally:
		for path in (image, image + '.made', str(other), source):
			_detach_loops_for_image(path)


@linux_only
def test_an_exclude_of_a_disk_copy_is_a_path_in_the_partition(tmp_path, monkeypatch, reset_hpcp_globals):
	# (Until now 'tmp*' and '/tmp/*' fitted the directory that hpcp mounts the partition below: nothing was copied, with exit code 0.)
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))
	monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'tmp'))
	(tmp_path / 'tmp').mkdir()
	tools = _Tools(monkeypatch, fill={'/dev/fakedisk1p1': {name: name for name in ('a', 'tmpfile', 'etc/x', 'etc/y', 'var/etc/x', 'tmp/t')}})
	monkeypatch.setattr(hpcp, 'create_dd_dest_part_table', lambda *a, **k: ({'/dev/fakedisk1': {}, '1': {'size': 4096}}, [], None))
	monkeypatch.setattr(hpcp, 'get_partitions', lambda device: [device + 'p1'])
	monkeypatch.setattr(hpcp, '_exclusive_open', lambda device: os.open(os.devnull, os.O_RDONLY))
	assert hpcp.hpcp(['/dev/fakedisk1'], dest_paths=['/dev/fakedisk2'], dd=True, single_thread=True, exclude=['tmpf*', '/etc/x', '/tmp/*', str(tmp_path) + '/*']) == 0
	assert tools.held['/dev/fakedisk2p1'] == ['a', 'etc', 'etc/y', 'tmp', 'var', 'var/etc', 'var/etc/x']


# ---- Small ones

@pytest.mark.parametrize('path, root', [('/s/a', '/s/'), ('/s/a', '/s'), ('/s/d/a b', '/s/'), ('/s', '/s'), ('/s/', '/s/'), ('/sa/x', '/s'), ('/a', '/'), ('s/a', 's/'),
	('./a', '.'), ('/s//a', '/s//')])
def test_a_path_below_its_source_is_what_relpath_says(path, root):
	assert hpcp._path_below(path, root) == os.path.relpath(path, root)


@linux_only
def test_a_mirror_into_an_image_cleans_it_where_the_source_holds_its_mount_point(tmp_path, monkeypatch, reset_hpcp_globals):
	'''hpcp / -di x.img -rme -rf: the image is mounted below '/', and every extra in it was taken for a part of the source.'''
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))
	top = tmp_path / 'top'
	write(top / 'a', 'a')
	(top / 'tmp').mkdir()
	monkeypatch.setattr(tempfile, 'tempdir', str(top / 'tmp'))
	store = str(top).lstrip(os.sep)
	tools = _Tools(monkeypatch, fill={'/dev/fakeloop0': {store + '/a': 'old', store + '/gone': 'x', store + '/old/x': 'x'}})
	image = _file(tmp_path / 'x.img', b'i')
	assert hpcp.hpcp([str(top) + os.sep], dest_image=image, remove_extra=True, remove_force=True, single_thread=True) == 0
	assert [name for name in tools.held['/dev/fakeloop0'] if name.startswith(store + os.sep)] == [store + '/a', store + '/tmp']


@pytest.mark.parametrize('content_only', [True, False], ids=['-co', 'plain'])
@pytest.mark.parametrize('again', [b'new', b'old', None], ids=['other', 'the-same', 'not-written'])
def test_a_move_keeps_a_source_that_was_written_again(tmp_path, reset_hpcp_globals, monkeypatch, content_only, again):
	# (With -co the copy has no time of its source's, and its size alone was asked.)
	write(tmp_path / 'src' / 'a', b'old')
	write(tmp_path / 'src' / 'b', b'b')
	os.utime(str(tmp_path / 'src' / 'a'), (1700000000, 1700000000))
	real = hpcp.finish_directories
	def finish(*args, **kwargs):
		if again:
			write(tmp_path / 'src' / 'a', again)
		return real(*args, **kwargs)
	monkeypatch.setattr(hpcp, 'finish_directories', finish)
	rc = hpcp.hpcp([str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep], remove=True, remove_force=True, content_only=content_only, single_thread=True)
	left = (tmp_path / 'src' / 'a').read_bytes() if (tmp_path / 'src').exists() else None
	assert (rc, left) == ((213, b'new') if again == b'new' else (0, None))
	assert (tmp_path / 'out' / 'a').read_bytes() == b'old' and not (tmp_path / 'src' / 'b').exists()


def test_a_content_only_move_keeps_a_source_written_again_with_its_old_time(tmp_path, reset_hpcp_globals, monkeypatch):
	'''What cp -p, rsync -a or tar do: the new content with the old modification time. The change time alone tells.'''
	write(tmp_path / 'src' / 'a', b'old')
	os.utime(str(tmp_path / 'src' / 'a'), (1700000000, 1700000000))
	real = hpcp.finish_directories
	def finish(*args, **kwargs):
		write(tmp_path / 'src' / 'a', b'new')
		os.utime(str(tmp_path / 'src' / 'a'), (1700000000, 1700000000))
		return real(*args, **kwargs)
	monkeypatch.setattr(hpcp, 'finish_directories', finish)
	rc = hpcp.hpcp([str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep], remove=True, remove_force=True, content_only=True, single_thread=True)
	assert (rc, (tmp_path / 'src' / 'a').exists()) == (213, True) and (tmp_path / 'src' / 'a').read_bytes() == b'new'


def test_a_content_only_move_reads_again_only_what_was_written_since(tmp_path, reset_hpcp_globals, monkeypatch):
	for name in 'ab':
		write(tmp_path / 'src' / name, name)
		write(tmp_path / 'out' / name, name)
	read = []
	monkeypatch.setattr(hpcp, 'CONTENT_ONLY', True)
	monkeypatch.setattr(hpcp, '_same_contents', lambda first, second: read.append(first) or True)
	now = os.stat(str(tmp_path / 'src' / 'b')).st_ctime_ns
	entries = [str(tmp_path / 'src' / name) for name in 'ab']
	for began, asked in ((now + 3 * 10**9, []), (now, entries), (None, [])):
		del read[:]
		assert hpcp._not_held(entries, [str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep], began_ns=began) == {} and sorted(read) == asked


@linux_only
@pytest.mark.parametrize('renames', [True, False])
def test_an_unfinished_copy_loses_its_flags_before_it_is_removed(tmp_path, reset_hpcp_globals, monkeypatch, renames):
	'''As on macOS, whose own test is in test_darwin.py (a stand-in for the flags here): only one that was not renamed, by the
	descriptor it is held by.'''
	source, landing, cleared = tmp_path / 'src' / 'x', tmp_path / 'out' / 'x', []
	write(source, 'new content')
	write(landing, 'old')
	if hpcp._held_route() is None:
		pytest.skip('cp cannot write a held file here')
	monkeypatch.setattr(os, 'chflags', None, raising=False)
	monkeypatch.setattr(hpcp, '_fchflags', lambda fd, flags: cleared.append((os.path.basename(os.readlink('/proc/self/fd/%d' % fd))[:10], flags)))
	monkeypatch.setattr(hpcp, 'WRITE_BESIDE', True)
	monkeypatch.setattr(hpcp, 'NAMED_DESTS', frozenset([str(landing.parent)]))
	if not renames:
		def refused(*args, **kwargs):
			raise PermissionError(1, 'Operation not permitted')
		monkeypatch.setattr(os, 'rename', refused)
	hpcp.copy_file(str(source), [str(landing)])
	assert os.listdir(str(landing.parent)) == ['x'] and landing.read_text() == ('new content' if renames else 'old')
	assert cleared == ([] if renames else [('.hpcp_tmp_', 0)] * 2) and bool(hpcp.ERRORS) is not renames


_ANOTHER_S = next((path for path in ('/etc/passwd', '/etc/hosts', '/etc/shells', '/etc/services') if os.path.isfile(path) and os.stat(path).st_uid != os.geteuid()
	and not getattr(os.stat(path), 'st_flags', 0) & stat.UF_COMPRESSED), None)  # (macOS compresses some of its own; a copy cannot be given that flag)


@pytest.mark.skipif(os.geteuid() == 0 or _ANOTHER_S is None, reason='needs a file of another user')
def test_a_rerun_over_another_user_s_files_changes_nothing(tmp_path):
	# (Their owner cannot be given, so each rerun set the mode again, and with it the change time.)
	for turn in range(2):
		rc, output = run([_ANOTHER_S, '-d', 'out/'], tmp_path)
		assert rc == 0, output
		changed = os.stat(str(tmp_path / 'out' / os.path.basename(_ANOTHER_S))).st_ctime_ns
		assert not turn or changed == before
		before = changed


@linux_only
def test_an_image_of_a_btrfs_is_copied_as_a_plain_mount_shows_it(tmp_path, monkeypatch, reset_hpcp_globals):
	'''-si: its files land by their paths in the mount, so from the top (as -dd takes it) those of an image with a default subvolume
	(openSUSE) would land below '@/', and -rme would remove the ones that an earlier version put in their place.'''
	image, commands = _file(tmp_path / 'x.img', b'i'), []
	monkeypatch.setattr(hpcp, 'create_loop_device', lambda *args, **kwargs: '/dev/fakeloop0')
	monkeypatch.setattr(hpcp, 'get_partitions', lambda device: [])
	monkeypatch.setattr(hpcp, '_mountinfo_entries', lambda: [])
	monkeypatch.setattr(hpcp, '_probe_fs_type', lambda *args: 'btrfs')
	monkeypatch.setattr(hpcp, '_mount_directory', lambda mounts: str(tmp_path / 'm'))
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **kwargs: commands.append(command) or [])
	monkeypatch.setattr(hpcp.os.path, 'ismount', lambda path: True)
	found = []
	hpcp.mount_src_image([image], found, [], [])
	assert commands == [['mount', '-o', 'ro', '/dev/fakeloop0', str(tmp_path / 'm')]] and found == [str(tmp_path / 'm') + os.sep]


def test_the_root_directory_is_listed_by_its_name(monkeypatch, reset_hpcp_globals):
	''''/' was listed as '//': no exclude that is a path held ('/proc' is not '//proc'), nor the run's own image and destination, every
	file was a 'Destination clash', and into an image (-di) the search for the directories above it took all of the memory.'''
	assert hpcp._copy_job('/', ['/x/']) == ('/', ['/x'], [])
	asked = []
	def listing(path, **kwargs):
		asked.append(path)
		return frozenset(), frozenset(), 0, frozenset(['/a'])
	monkeypatch.setattr(hpcp, 'get_file_list', listing)
	assert hpcp._covered_directories(['/'], ['/x/']) == {'/', '/x', '/x/a'}
	monkeypatch.setattr(hpcp, '_plan_dest_images', lambda *args: 1 / 0)
	with pytest.raises(ZeroDivisionError):
		hpcp.create_image('/nowhere/x.img', '/nowhere/m', [], ['/', '/x'], [])
	assert asked == ['/', '/', '/x']


def test_a_new_image_is_planned_with_an_inode_for_each_entry(monkeypatch, reset_hpcp_globals):
	# (Of files of up to 4 KiB an eighth of what they take: an image for 280,000 of them ended in 'No space left on device'.)
	planned = []
	monkeypatch.setattr(hpcp, 'get_file_list', lambda path, **kwargs: (frozenset(['/x/a', '/x/b']), frozenset(['/x/l']), 8192, frozenset(['/x'])))
	monkeypatch.setattr(hpcp, '_plan_dest_images', lambda size, *args: planned.append(size) or 1 / 0)
	with pytest.raises(ZeroDivisionError):
		hpcp.create_image('/nowhere/x.img', '/nowhere/m', [], ['/x'], [])
	assert planned == [8192 + 4 * 512]


@linux_only
@pytest.mark.parametrize('size, volumes, entries, inodes', [(80, 1, 19000, None), (80, 1, 20000, 21000), (511, 1, 100000, None), (512, 1, 31000, None), (512, 1, 32000, 33600),
	(200, 2, 40000, None), (200, 2, 90000, None), (600, 2, 38000, None), (600, 2, 39000, 39000), (600, 2, 900000, 153600)])
@pytest.mark.parametrize('patch', [False, True], ids=['-di', '-diff'])
def test_an_ext4_image_has_an_inode_for_each_entry(tmp_path, monkeypatch, reset_hpcp_globals, patch, size, volumes, entries, inodes):
	# (By itself mkfs.ext4 makes one for each 4 KiB, from 512 MiB on for each 16: too few for 85,000 small files, or 40,000 links.)
	tools, mounts = _Tools(monkeypatch), []
	monkeypatch.setattr(hpcp.shutil, 'which', lambda tool, *args, **kwargs: None)
	monkeypatch.setattr(hpcp, '_plan_dest_images', lambda planned, *args: (volumes, size * MIB))
	monkeypatch.setattr(hpcp, 'get_file_list', lambda *args, **kwargs: (range(entries - 2), ['/x/l'], 1, ['/x']))
	hpcp.create_image(str(tmp_path / 'x.img'), hpcp._mount_directory(mounts), [], ['/x'], mounts, **({'init_size': 1, 'entries': entries} if patch else {}))
	made = [command for command in tools.commands if command[0] == 'mkfs.ext4']
	assert made == [['mkfs.ext4', '-F'] + (['-N', str(inodes)] if inodes else []) + ['/dev/fakeloop%d' % number] for number in range(volumes)]
	hpcp.clean_up(mounts, [])


@pytest.mark.parametrize('destination', [None, '/'], ids=['a-folder', 'itself'])
@pytest.mark.parametrize('source', ['/', '.', '/.'])
def test_a_move_of_the_root_directory_is_refused(tmp_path, monkeypatch, reset_hpcp_globals, source, destination):
	# ('hpcp "$A/" -d "$B/" -rm -rf' with neither set is one: refused before anything is asked, listed or removed.)
	monkeypatch.chdir(os.sep)
	for step in ('process_copy', '_settle_destinations', 'get_dests', 'remove_moved_sources'):
		monkeypatch.setattr(hpcp, step, lambda *args, **kwargs: 1 / 0)
	assert hpcp.hpcp([source], [destination or str(tmp_path / 'out') + os.sep], remove=True, remove_force=True) == 241
	assert not (tmp_path / 'out').exists()


def test_the_root_directory_does_not_lie_in_itself():
	# (As the source it was taken for a destination inside it, and left out: 'hpcp / -d /x -d /' copied nothing, with exit code 0.)
	assert hpcp._inside_destinations(['/'], ['/'], hpcp._RealPlaces())[2] == set()


@linux_only
def test_a_move_of_the_root_directory_by_another_name_is_refused(tmp_path, monkeypatch, reset_hpcp_globals):
	# (A bind mount of it, say. A list names many paths, and is not asked for each of them.)
	monkeypatch.setattr(hpcp, '_is_filesystem_root', lambda path: path == str(tmp_path / 'bound'))
	with pytest.raises(RuntimeError, match='a move will not remove the filesystem root'):
		hpcp._without_dot_names([str(tmp_path / 'bound') + os.sep], move=True)
	assert hpcp._without_dot_names([str(tmp_path / 'other')], move=True) == [str(tmp_path / 'other')]


def test_a_move_from_a_folder_at_the_top_leaves_its_parent_out(monkeypatch, reset_hpcp_globals):
	# (What a shell before bash 5.2 makes of '.*' in /scratch: '..' is '/' there, and is left out as everywhere, and the rest goes.)
	monkeypatch.chdir('/usr')
	assert hpcp._without_dot_names(['..', 'a'], move=True) == ['a']


# ---- What an image's name is, is asked once

def _stand_in(tmp_path, monkeypatch, **kwargs):
	'''The tools stood in for, a partition of each disk, and a file that counts as a disk (tmp_path / 'sdz').'''
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))
	tools = _Tools(monkeypatch, **kwargs)
	monkeypatch.setattr(hpcp, 'get_partitions', lambda device: [device + 'p1'])
	monkeypatch.setattr(hpcp, '_exclusive_open', lambda device: os.open(os.devnull, os.O_RDONLY))
	disk, block = os.path.realpath(_file(tmp_path / 'sdz', b'a disk')), hpcp.pathlib.Path.is_block_device
	monkeypatch.setattr(hpcp.pathlib.Path, 'is_block_device', lambda path: os.path.realpath(str(path)) == disk or block(path))
	# (the boot code is read off the source, a stand-in's loop device that is not there: a file stands for it)
	boot, write_area = _file(tmp_path / 'boot', b'B' * 512), hpcp._write_area
	monkeypatch.setattr(hpcp, '_write_area', lambda target, payload, offset, length: write_area(target, boot, offset, length))
	monkeypatch.setattr(hpcp, 'write_partition_info', lambda *args: [])
	return tools


@linux_only
@pytest.mark.parametrize('to', ['sdz', 'other'], ids=['a-disk', 'a-file'])
@pytest.mark.parametrize('moment', ['check', 'read', 'table'])
@pytest.mark.parametrize('there', [False, True], ids=['new', 'there'])
def test_a_link_put_at_the_name_of_a_clone_gets_nothing_written(tmp_path, monkeypatch, reset_hpcp_globals, there, moment, to):
	# Asked once: neither a disk nor a file that a link put there leads to is written.
	tools = _stand_in(tmp_path, monkeypatch)
	clone, other = str(tmp_path / 'clone.img'), _file(tmp_path / 'other', b'theirs')
	if there:
		_file(tmp_path / 'clone.img', b'an old clone')
	def swap():
		if not os.path.islink(clone):
			if os.path.exists(clone):
				os.unlink(clone)
			os.symlink(str(tmp_path / to), clone)
	refuse = hpcp._refuse_dd_destination
	def check(*args):
		refuse(*args)
		if moment == 'check':
			swap()
	monkeypatch.setattr(hpcp, '_refuse_dd_destination', check)
	def read(disk):
		if moment == 'read':
			swap()
		return {disk: dict(_DISK), '1': _part(number='1')}
	def sgdisk(command):
		if moment == 'table':
			swap()
		return ['2048']
	monkeypatch.setattr(hpcp, 'get_partition_infos', functools.lru_cache()(read))
	tools.answers['sgdisk'] = sgdisk
	rc = hpcp.hpcp([_file(tmp_path / 'source.img', b'y')], dest_paths=[clone], dd=True, single_thread=True)
	assert rc == (241 if moment == 'read' and not there else 221)
	assert (tmp_path / to).read_bytes() == (b'a disk' if to == 'sdz' else b'theirs') and open(other, 'rb').read() == b'theirs'
	# Nothing went to the name: what was written was written by the descriptor that holds the clone.
	assert [command for command in tools.commands if command[0] != 'losetup' and any(word in (clone, str(tmp_path / to)) for word in command)] == []
	assert not {'mkfs', 'mkfs.ext4', 'dd', 'mount'} & {command[0] for command in tools.commands}, tools.commands


@linux_only
@pytest.mark.parametrize('to', ['sdz', 'other', 'nothing'], ids=['a-disk', 'a-file', 'a-free-name'])
@pytest.mark.parametrize('before', ['get_dests', 'create_image'])
def test_a_link_put_at_the_name_of_a_new_image_is_not_followed(tmp_path, monkeypatch, reset_hpcp_globals, before, to):
	# (Put there before the run looks whether an image is there, or once it has seen that nothing has the name.)
	tools = _stand_in(tmp_path, monkeypatch)
	image, other, make = str(tmp_path / 'new.img'), _file(tmp_path / 'other', b'theirs'), getattr(hpcp, before)
	write(tmp_path / 'src' / 'a', 'a')
	def swap(*args, **kwargs):
		os.symlink(str(tmp_path / to), image)
		return make(*args, **kwargs)
	monkeypatch.setattr(hpcp, before, swap)
	assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], dest_image=image, single_thread=True) == 241
	assert (tmp_path / 'sdz').read_bytes() == b'a disk' and open(other, 'rb').read() == b'theirs' and not (tmp_path / 'nothing').exists()
	assert tools.attached() == []


def test_a_link_that_the_kernel_does_not_follow_is_not_followed(tmp_path):
	# (It is asked, not only read: a loop stands for another user's link in a sticky folder, fs.protected_symlinks.)
	os.symlink('loop.img', str(tmp_path / 'loop.img'))
	with pytest.raises(OSError):
		hpcp._followed(str(tmp_path / 'loop.img'))


@linux_only
@pytest.mark.parametrize('there', [False, True], ids=['new', 'there'])
def test_a_link_that_the_operator_named_is_followed_once(tmp_path, monkeypatch, reset_hpcp_globals, there):
	'''-dd: what it led to as the run began is written, whatever is at the link's name by then.'''
	tools = _stand_in(tmp_path, monkeypatch)
	link, mine, other = str(tmp_path / 'clone.img'), tmp_path / 'mine.img', _file(tmp_path / 'other', b'theirs')
	if there:
		_file(mine, b'an old clone')
	os.symlink('mine.img', link)
	def read(disk):
		os.unlink(link)
		os.symlink(other, link)
		return {disk: dict(_DISK), '1': _part(number='1')}
	monkeypatch.setattr(hpcp, 'get_partition_infos', functools.lru_cache()(read))
	tools.answers['sgdisk'] = ['2048']
	assert hpcp.hpcp([_file(tmp_path / 'source.img', b'y')], dest_paths=[link], dd=True, single_thread=True) == 0
	assert mine.stat().st_size > 8 * MIB and open(other, 'rb').read() == b'theirs'


@linux_only
@pytest.mark.parametrize('there', [False, True], ids=['new', 'there'])
@pytest.mark.parametrize('before', ['verify_src_path', 'get_dests'])
def test_a_link_that_the_operator_named_for_an_image_is_followed_once(tmp_path, monkeypatch, reset_hpcp_globals, there, before):
	'''-di: what it led to as the run began is the image, made or mounted, whatever is at the link's name by then.'''
	tools = _stand_in(tmp_path, monkeypatch)
	link, mine, other = str(tmp_path / 'x.img'), tmp_path / 'mine.img', _file(tmp_path / 'other', b'theirs')
	if there:
		_file(mine, b'an image')
	os.symlink('mine.img', link)
	write(tmp_path / 'src' / 'a', 'a')
	real = getattr(hpcp, before)
	def swap(*args, **kwargs):
		os.unlink(link)
		os.symlink(other, link)
		return real(*args, **kwargs)
	monkeypatch.setattr(hpcp, before, swap)
	assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], dest_image=link, single_thread=True) == 0
	assert open(other, 'rb').read() == b'theirs'
	assert mine.stat().st_size == 8 if there else mine.stat().st_size > 40 * MIB
	assert [os.path.basename(name) for name in tools.attached()] == ['mine.img'], tools.attached()


@linux_only
def test_the_partition_table_of_a_clone_goes_to_the_file_that_is_held(tmp_path, swapped):
	# (The name is another file's before the first sgdisk, not only when it is attached.)
	tools, detached = swapped
	clone, source = tmp_path / 'clone.img', _file(tmp_path / 'source', os.urandom(4096))
	infos = {source: {'size': 1 << 20, 'disk_identifier': 'x', 'sector_size': 512}, '1': {'size': 1 << 20}}
	held = os.open(str(clone), os.O_WRONLY | os.O_CREAT)
	made = os.fstat(held)
	os.unlink(str(clone))
	os.symlink(str(tmp_path / 'other'), str(clone))
	seen = []
	tools.answers['sgdisk'] = lambda command: seen.append(os.path.samestat(os.stat(command[-1]), made)) or ['2048']
	try:
		with pytest.raises(RuntimeError, match='^Destination image broken: another file'):
			hpcp.create_partition_table(str(clone), infos, ['1', source], held)
	finally:
		os.close(held)
	assert seen == [True, True]


@linux_only
def test_a_clone_onto_an_image_that_is_there_sizes_that_file(tmp_path, monkeypatch, reset_hpcp_globals):
	tools = _stand_in(tmp_path, monkeypatch)
	monkeypatch.setattr(hpcp, 'get_partition_infos', functools.lru_cache()(lambda disk: {disk: dict(_DISK), '1': _part(number='1')}))
	clone, sizes = _file(tmp_path / 'clone.img', b'an old clone'), []
	tools.answers['sgdisk'] = lambda command: sizes.append(os.stat(clone).st_size) or ['2048']
	hpcp.hpcp([_file(tmp_path / 'source.img', b'x')], dest_paths=[clone], dd=True, single_thread=True)
	assert sizes and sizes[0] > 8 * MIB, (tools.commands, sizes)


@linux_only
@pytest.mark.parametrize('by_link', [False, True], ids=['by-name', 'by-link'])
def test_a_mirror_onto_a_device_that_holds_the_source_keeps_it(tmp_path, monkeypatch, reset_hpcp_globals, by_link):
	'''hpcp /mnt/disk/projects -di /dev/sdX1 -rme -rf with /mnt/disk on sdX1: a mount of the device shows the source. By a link to it
	too, wherever that leads once the run has begun.'''
	disk, link, other = tmp_path / 'disk', str(tmp_path / 'link'), _file(tmp_path / 'other', b'a file')
	os.symlink('/dev/fakedisk1', link)
	write(disk / 'projects' / 'work', 'mine')
	write(disk / 'stale', 'old')
	tools = _stand_in(tmp_path, monkeypatch, unmountable=['/dev/fakedisk1'])
	def mount(command):
		where = command[-1].rstrip(os.sep)
		if command[-2] == '/dev/fakedisk1' and os.path.isdir(where) and not os.path.islink(where):
			os.rmdir(where)
			os.symlink(str(disk), where)  # (the same files under a second name, as a second mount of the device shows them)
			os.unlink(link)
			os.symlink(other, link)
		return []
	def umount(command):
		where = command[1].rstrip(os.sep)
		if os.path.islink(where):
			os.unlink(where)
			os.mkdir(where)
		return []
	tools.answers['mount'], tools.answers['umount'] = mount, umount
	monkeypatch.setattr(os.path, 'ismount', lambda path: os.path.islink(str(path).rstrip(os.sep)))
	rc = hpcp.hpcp([str(disk / 'projects') + os.sep], dest_image=link if by_link else '/dev/fakedisk1', remove_extra=True, remove_force=True, single_thread=True)
	assert (disk / 'projects' / 'work').exists(), (rc, sorted(os.listdir(str(disk))))
	# (-di keeps the source's whole path in the image, so 'projects' at its top is an extra that only that guard keeps)
	assert rc == 0 and not (disk / 'stale').exists(), (rc, sorted(os.listdir(str(disk))))


@linux_only
def test_a_mirror_onto_an_image_and_a_folder_keeps_the_source_that_lies_in_it(tmp_path, monkeypatch, reset_hpcp_globals):
	'''hpcp /data/mine/src/ -di x.img -d /data/ -rme -rf: an image file holds no source, and a folder named beside it can.'''
	_stand_in(tmp_path, monkeypatch, fill={'/dev/fakeloop0': {'extra': 'x'}})
	data = tmp_path / 'data'
	write(data / 'mine' / 'src' / 'a', 'a')
	write(data / 'stale', 'old')
	rc = hpcp.hpcp([str(data / 'mine' / 'src') + os.sep], dest_paths=[str(data) + os.sep], dest_image=_file(tmp_path / 'x.img', b'i'), remove_extra=True, remove_force=True,
		single_thread=True)
	assert rc == 0 and (data / 'mine' / 'src' / 'a').exists() and not (data / 'stale').exists()


@linux_only
def test_a_clash_of_volume_names_leaves_the_operator_s_link(tmp_path, monkeypatch, reset_hpcp_globals):
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))
	_Tools(monkeypatch)
	make, mounts = _split_image(tmp_path, monkeypatch)
	os.symlink('elsewhere.img', str(tmp_path / 'v.img'))
	_file(tmp_path / 'v_1.img', b'mine')
	with pytest.raises(RuntimeError, match='already exist'):
		make()
	hpcp.clean_up(mounts, [])
	assert os.path.islink(str(tmp_path / 'v.img'))


# ---- Sources of a disk copy

@linux_only
@pytest.mark.parametrize('table', ['dos', 'gpt'])
def test_a_clone_of_a_disk_without_a_gpt_says_that_a_bios_needs_grub(tmp_path, monkeypatch, reset_hpcp_globals, capsys, table):
	tools = _stand_in(tmp_path, monkeypatch)
	tools.answers['blkid'] = lambda command: [table] if 'PTTYPE' in command else []
	tools.answers['sgdisk'] = ['2048']
	rc = _disk_copy(monkeypatch, _file(tmp_path / 'source.img', b'y'), str(tmp_path / 'dest.img'))
	err = capsys.readouterr().err
	assert (rc, err.count('grub-install')) == (0, int(table == 'dos')) and hpcp.ERRORS == [], err


@linux_only
def test_a_btrfs_mounted_from_its_top_is_seen_so_where_ismount_says_no(tmp_path, monkeypatch, reset_hpcp_globals):
	'''A TMPDIR that lies in the source btrfs: the mount has the device number of the folder around it.'''
	tools = _stand_in(tmp_path, monkeypatch, fill={'/dev/fakedisk1p1': {'a': 'a'}})
	monkeypatch.setattr(os.path, 'ismount', lambda path: tools.mounted.get(str(path).rstrip(os.sep), '/dev/fakedisk1p1') != '/dev/fakedisk1p1')
	monkeypatch.setattr(hpcp, '_mountinfo_entries', lambda *args: [{'mount_id': 1, 'parent_id': 0, 'devnum': (0, 50), 'root': '/', 'mount_point': where,
		'options': [], 'fstype': 'btrfs', 'source': device, 'super_options': []} for where, device in tools.mounted.items()])
	monkeypatch.setattr(hpcp, '_probe_fs_type', lambda *args: 'btrfs')
	monkeypatch.setattr(hpcp, 'create_dd_dest_part_table', lambda *a, **k: ({'/dev/fakedisk1': {}, '1': {'size': 4096, 'fs_type': 'btrfs'}}, [], None))
	made = []
	monkeypatch.setattr(hpcp, '_make_btrfs_subvolumes', lambda src, dest, exclude=None: made.append(src) or [])
	assert hpcp.hpcp(['/dev/fakedisk1'], dest_paths=['/dev/fakedisk2'], dd=True, single_thread=True) == 0
	assert len(made) == 1 and tools.held['/dev/fakedisk2p1'] == ['a']


@linux_only
@pytest.mark.parametrize('mounted_from, temp_fsid, with_dd', [('sdz9', False, True), ('fakedisk1p1', False, False), (None, False, False), ('sdz9', True, False)],
	ids=['another', 'this-one', 'none', 'temp_fsid'])
def test_a_btrfs_with_the_uuid_of_a_mounted_one_is_copied_with_dd(tmp_path, monkeypatch, reset_hpcp_globals, capsys, mounted_from, temp_fsid, with_dd):
	'''Without temp_fsid the kernel has one filesystem for a UUID, and shows the mounted one, now and then, for the second.'''
	tools = _stand_in(tmp_path, monkeypatch, fill={'/dev/fakedisk1p1': {'live': 'live'}})
	monkeypatch.setattr(hpcp, '_BTRFS_SYSFS', str(tmp_path / 'sys'), raising=False)
	monkeypatch.setattr(hpcp, '_btrfs_temp_fsid_supported', lambda: temp_fsid)
	if mounted_from:
		write(tmp_path / 'sys' / 'u-1' / 'devices' / mounted_from, '')
	monkeypatch.setattr(hpcp, '_probe_fs_type', lambda *args: 'btrfs')
	monkeypatch.setattr(hpcp, '_make_btrfs_subvolumes', lambda src, dest, exclude=None: [])
	monkeypatch.setattr(hpcp, 'get_partition_infos', functools.lru_cache()(lambda disk: {'1': {'size': 4096}}))
	monkeypatch.setattr(hpcp, 'create_dd_dest_part_table',
		lambda *a, **k: ({'/dev/fakedisk1': {}, '1': {'size': 4096, 'fs_type': 'btrfs', 'fs_uuid': 'u-1'}}, [], None))
	seen = []  # what is mounted as dd starts: it writes the partition itself, which a mount of it would write over
	tools.answers['dd'] = lambda command: seen.append(sorted(tools.mounted.values())) or []
	rc = hpcp.hpcp(['/dev/fakedisk1'], dest_paths=['/dev/fakedisk2'], dd=True, single_thread=True)
	assert rc == (181 if with_dd else 0), hpcp.ERRORS
	assert [command[1:3] for command in tools.of('dd')] == ([['if=/dev/fakedisk1p1', 'of=/dev/fakedisk2p1']] if with_dd else [])
	assert seen == ([[]] if with_dd else []) and ('it keeps its UUID: do not mount it' in capsys.readouterr().err) is with_dd, seen
	assert tools.held.get('/dev/fakedisk2p1', []) == ([] if with_dd else ['live'])


def test_a_mounted_btrfs_is_known_by_its_device_s_name_in_sysfs(tmp_path, monkeypatch):
	# (/dev/cciss/c0d0p2, a partition of an older Smart Array, is cciss!c0d0p2 there.)
	monkeypatch.setattr(hpcp, '_BTRFS_SYSFS', str(tmp_path))
	monkeypatch.setattr(hpcp, '_btrfs_temp_fsid_supported', lambda: False)
	write(tmp_path / 'u-1' / 'devices' / 'cciss!c0d0p2', '')
	assert [hpcp._shows_another_btrfs('/dev/cciss/' + name, 'u-1') for name in ('c0d0p2', 'c0d1p2')] == [False, True]


# ---- With real disks: loop devices, as root

_btrfs_tools = pytest.mark.skipif(not all(map(shutil.which, ('mkfs.btrfs', 'btrfs'))), reason='needs the btrfs tools')


def _sh(*command):
	return subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout.decode()


@contextlib.contextmanager
def _attached(image, *options):
	'''The loop device that image is attached to, with its partitions.'''
	loop = _sh('losetup', '--partscan', '--find', '--show', *options, str(image)).strip()
	try:
		subprocess.run(['udevadm', 'settle'])
		yield loop
	finally:
		_sh('losetup', '-d', loop)


@contextlib.contextmanager
def _mounted(device, where, *options):
	os.makedirs(str(where), exist_ok=True)
	_sh('mount', *options, device, str(where))
	try:
		yield where
	finally:
		_sh('umount', str(where))


def _disk(image, table, mkfs, size='600M'):
	'''An image of a disk with one partition of the whole of it, formatted by mkfs.'''
	_sh('truncate', '-s', size, str(image))
	if table == 'gpt':
		_sh('sgdisk', '--clear', '--new=1:0:0', '--typecode=1:8300', str(image))
	else:
		# (CentOS 7's sfdisk knows no 'label:' line; without one each sfdisk writes a dos table)
		subprocess.run(['sfdisk', '-q', '-uS', '--force', str(image)], input=b'2048,,83\n', check=True, stdout=subprocess.DEVNULL)
	with _attached(image) as loop:
		subprocess.run(list(mkfs) + [loop + 'p1'], check=True, stdout=subprocess.DEVNULL)


@requires_root_and_tools
@_btrfs_tools
def test_a_btrfs_that_holds_the_temporary_folder_is_copied_from_its_top(tmp_path):
	# (A mount of the source that has the device number of the folder around it is still one from its top.)
	source, dest, live, mounted = tmp_path / 'source.img', tmp_path / 'dest.img', tmp_path / 'live', tmp_path / 'mounted'
	_disk(source, 'gpt', ['mkfs.btrfs', '-q', '-f'])
	try:
		with _attached(source) as loop, _mounted(loop + 'p1', live):
			_sh('btrfs', 'subvolume', 'create', str(live / 'inner'))
			write(live / 'inner' / 'a', 'a')
			os.makedirs(str(live / 'tmp'))
			rc, output = run(['-dd', loop, str(dest)], tmp_path, env={'TMPDIR': str(live / 'tmp')}, timeout=900)
			assert rc == 0, output
		with _attached(dest) as loop, _mounted(loop + 'p1', mounted, '-o', 'ro,subvolid=5'):
			assert 'path inner' in _sh('btrfs', 'subvolume', 'list', str(mounted)) and (mounted / 'inner' / 'a').read_text() == 'a'
	finally:
		_detach_loops_for_image(str(dest))


@requires_root_and_tools
@_btrfs_tools
def test_a_folder_that_a_line_of_the_list_spells_stays_a_folder(tmp_path):
	'''A name with a line break gives the list of subvolumes a line more: what it spells can be there, and be no subvolume.'''
	source, dest, mounted = tmp_path / 'source.img', tmp_path / 'dest.img', tmp_path / 'mounted'
	_disk(source, 'gpt', ['mkfs.btrfs', '-q', '-f'])
	try:
		with _attached(source) as loop, _mounted(loop + 'p1', mounted):
			_sh('btrfs', 'subvolume', 'create', str(mounted / '@'))
			write(mounted / '@' / 'folder' / 'a', 'a')
			(mounted / 'x\nID 999 gen 9 top level 5 path @').mkdir()
			_sh('btrfs', 'subvolume', 'create', str(mounted / 'x\nID 999 gen 9 top level 5 path @' / 'folder'))
		rc, output = run(['-dd', str(source), str(dest)], tmp_path, timeout=900)
		assert rc == 181 and b'is not there by that name' in output, output
		with _attached(dest) as loop, _mounted(loop + 'p1', mounted, '-o', 'ro,subvolid=5'):
			assert hpcp._is_btrfs_subvolume(str(mounted / '@')) and not hpcp._is_btrfs_subvolume(str(mounted / '@' / 'folder'))
			assert (mounted / '@' / 'folder' / 'a').read_text() == 'a'
	finally:
		_detach_loops_for_image(str(dest))


@requires_root_and_tools
@_btrfs_tools
@pytest.mark.skipif(hpcp._btrfs_temp_fsid_supported(), reason='this kernel mounts two btrfs with one UUID')
@pytest.mark.parametrize('to', ['an-image', 'a-disk'])
def test_a_clone_of_a_copy_of_a_mounted_btrfs_takes_its_own_files(tmp_path, exec_dir, to):
	'''A backup image of a btrfs that is mounted here, onto an image or a disk. Where the kernel shows the mounted one for the image's
	(a stand-in mount does here: that is rare), the partition is copied with dd and the run says so, never the mounted files.'''
	golden, live, spare, dest, there = [tmp_path / name for name in ('golden.img', 'live.img', 'spare.img', 'dest.img', 'there')]
	_disk(golden, 'gpt', ['mkfs.btrfs', '-q', '-f'])
	with _attached(golden) as loop, _mounted(loop + 'p1', there):
		write(there / 'who', 'golden')
	shutil.copyfile(str(golden), str(live))
	mount = _fake_tool(exec_dir, 'mount', 'case "$*" in *ro,subvolid=5*) for last; do :; done; exec %s --bind "$HPCP_TEST_LIVE" "$last";; esac\n'
		'exec %s "$@"\n' % (shutil.which('mount'), shutil.which('mount')))
	_sh('truncate', '-s', '700M', str(spare))
	try:
		with _attached(live) as loop, _mounted(loop + 'p1', there) as running, _attached(spare) as disk:
			write(running / 'who', 'live')
			target = str(dest) if to == 'an-image' else disk
			rc, output = run(['-dd', str(golden), target], tmp_path, env={'MOUNT_PATH': mount, 'HPCP_TEST_LIVE': str(running)}, timeout=900)
			assert rc == 181 and b'may show another btrfs' in output, output
		with _attached(dest if to == 'an-image' else spare) as loop, _mounted(loop + 'p1', there, '-o', 'ro'):
			assert (there / 'who').read_text() == 'golden'
	finally:
		for image in (golden, live, spare, dest):
			_detach_loops_for_image(str(image))


@requires_root_and_tools
@pytest.mark.parametrize('to', ['disk', 'file'])
@pytest.mark.parametrize('moment', ['-j', '--print', '--clear'], ids=['check', 'read', 'table'])
@pytest.mark.parametrize('there', [False, True], ids=['new', 'there'])
def test_a_link_put_at_the_name_of_a_clone_leaves_what_it_leads_to(tmp_path, exec_dir, there, moment, to):
	'''With the real tools, onto a loop disk and a file of the test's own: the name is swapped while the run asks whether the image is
	in use, while the source is read, or as the partition table is written.'''
	source = _build_single_partition_source(tmp_path)
	clone, spare, other = str(tmp_path / 'clone.img'), tmp_path / 'spare.img', tmp_path / 'other'
	_file(spare, os.urandom(4 * MIB))
	_file(other, os.urandom(4 * MIB))
	if there:
		_file(tmp_path / 'clone.img', b'an old clone')
	tool = 'losetup' if moment == '-j' else 'sgdisk'
	swap = _fake_tool(exec_dir, tool, 'case "$1" in "$HPCP_TEST_AT") [ -L "$HPCP_TEST_IMAGE" ] || { mv "$HPCP_TEST_IMAGE" "$HPCP_TEST_IMAGE.made" 2> /dev/null; '
		'ln -s "$HPCP_TEST_TO" "$HPCP_TEST_IMAGE"; };; esac\nexec %s "$@"\n' % shutil.which(tool))
	try:
		with _attached(spare) as disk:
			target = disk if to == 'disk' else str(other)
			before = (spare.read_bytes(), other.read_bytes())
			rc, output = run(['-dd', source, clone], tmp_path, env={tool.upper() + '_PATH': swap, 'HPCP_TEST_AT': moment, 'HPCP_TEST_IMAGE': clone,
				'HPCP_TEST_TO': target}, timeout=900)
			assert os.path.islink(clone) and rc == (241 if moment == '--print' and not there else 221), output
			_sh('sync')
			assert (spare.read_bytes(), other.read_bytes()) == before, output
	finally:
		for path in (source, clone, clone + '.made', str(spare), str(other)):
			_detach_loops_for_image(path)


@requires_root_and_tools
@pytest.mark.skipif(shutil.which('sfdisk') is None, reason='needs sfdisk')
def test_a_clone_of_an_mbr_disk_says_that_a_bios_needs_grub(tmp_path):
	source, dest = tmp_path / 'mbr.img', str(tmp_path / 'dest.img')
	_disk(source, 'dos', ['mkfs.ext4', '-q', '-F'])
	try:
		rc, output = run(['-dd', str(source), dest], tmp_path, timeout=900)
		assert rc == 0 and output.count(b'grub-install') == 1 and b'dos partition table' in output, output
		assert 'PTTYPE="gpt"' in _sh('blkid', '-p', dest)
		if shutil.which('grub-install') and os.path.isdir('/usr/lib/grub/i386-pc'):
			# What the line says to do is run as it says it: grub-install refuses a GPT without a BIOS-boot partition.
			words = output.decode().partition('BIOS-boot partition (')[2].partition(' DISK)')[0].split()
			with _attached(dest) as loop:
				_sh(*(words + [loop]))
				subprocess.run(['udevadm', 'settle'])
				with _mounted(loop + 'p1', tmp_path / 'mounted') as where:
					_sh('grub-install', '--target=i386-pc', '--boot-directory=%s' % (where / 'boot'), loop)
	finally:
		_detach_loops_for_image(str(source))
		_detach_loops_for_image(dest)


@requires_root_and_tools
def test_an_image_fits_a_source_whose_filesystem_shows_no_holes(tmp_path, cp_without_holes):
	'''The image is planned from what the source's files take: cp has to make the holes (10.06 made them in every file).'''
	source, image, mounted = tmp_path / 'source', str(tmp_path / 'b.img'), tmp_path / 'mounted'
	source.mkdir()
	with open(str(source / 'vm.img'), 'wb') as handle:
		handle.write(os.urandom(MIB))
		handle.truncate(200 * MIB)
	try:
		rc, output = run([str(source) + '/', '-di', image], tmp_path, env={'CP_PATH': cp_without_holes}, timeout=900)
		assert rc == 0, output
		with _attached(image) as loop, _mounted(loop, mounted, '-o', 'ro'):
			copy = mounted / str(source / 'vm.img').lstrip('/')
			assert copy.read_bytes() == (source / 'vm.img').read_bytes() and blocks(copy) < 8 * MIB
	finally:
		_detach_loops_for_image(image)


@requires_root_and_tools
@pytest.mark.skipif(shutil.which('mkfs.xfs') is None, reason='needs mkfs.xfs')
def test_a_new_image_holds_what_it_is_planned_for(tmp_path):
	'''An xfs, which an image above 300 MiB is, keeps 80 MiB and more to itself: 240 MiB to 1.1 GiB of files ended in 'No space
	left on device' (190).'''
	source, image = tmp_path / 'source', str(tmp_path / 'b.img')
	source.mkdir()
	with open(str(source / 'f'), 'wb') as handle:
		for _ in range(400):
			handle.write(os.urandom(MIB))
	try:
		rc, output = run([str(source) + '/', '-di', image], tmp_path, timeout=900)
		assert rc == 0 and b' as xfs' in output, output
	finally:
		_detach_loops_for_image(image)
		for big in (str(source / 'f'), image):  # (some 900 MB, which pytest would keep)
			with contextlib.suppress(OSError):
				os.unlink(big)
