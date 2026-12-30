'''hpcp 10.13: a folder that a link leads to is copied by the pool, a small plain file without a cp, and nothing else about -lt changes.'''
import contextlib
import errno
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import types

import pytest

import hpcp
import links_oracle
from conftest import skip_unless_apart
from test_1006_names import names
from test_1010x import _linked
from test_diff_image import _patch_from
from test_landings import HPCP, run

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')


def _pooled(args, cwd, first='hpcp._POOL_FROM = 0'):
	'''hpcp's command line in cwd, the pool taken for a folder of one file too (or what first does): (return code, stdout and stderr together).'''
	code = 'import sys; sys.path.insert(0, %r); import hpcp; %s; sys.argv[0] = "hpcp"; hpcp.main()' % (os.path.dirname(HPCP), first)
	p = subprocess.run([sys.executable, '-c', code] + args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(cwd), timeout=120)
	return p.returncode, p.stdout


# ---- -lt: a linked folder is copied by a pool, and each thing that a link leads to in its turn

@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
def test_a_chain_of_thirty_linked_folders_is_brought_whole(tmp_path, how):
	_linked(tmp_path, [('app/go', '../d0')] + [('d%d/go' % n, '../d%d' % (n + 1)) for n in range(29)], ['d29/f'])
	rc, output = run(['app', '-d', 'out/', '-lt'] + how, tmp_path)
	assert rc == 0 and (tmp_path / 'out/d29/f').read_text() == 'd29/f', output[-3000:]


@pytest.mark.skipif(not hpcp._PATH_FDS, reason='where a new file is made beside its place: elsewhere a linked folder gets no pool')
@pytest.mark.parametrize('kind', ['folder', 'both'])
def test_a_linked_folder_is_copied_by_one_pool(tmp_path, kind):
	# (10.12 started a cp for one file after the other, in the parent: a fifth of the speed of the same files as sources.)
	_linked(tmp_path, [], ['src/f0/%d' % number for number in range(80)])
	files = names(tmp_path / 'src')
	links = [('app/f0', '../src/f0')]
	if kind == 'both':
		links += [('app/x', '../lone/x'), ('app/y', '../lone/x'), ('app/z', '../lone/../lone/z')]
	_linked(tmp_path, links, ['lone/x', 'lone/z', 'app/own'])
	count = '''hpcp.pools, hpcp.alone, pool, copy = [], [], hpcp._copy_pool, hpcp.copy_file
hpcp._copy_pool = lambda workers: hpcp.pools.append(1) or pool(workers)
hpcp.copy_file = lambda *a, **k: hpcp.alone.append(1) or copy(*a, **k)
import atexit; atexit.register(lambda pid=hpcp.os.getpid(): pid == hpcp.os.getpid() and print("POOLS", len(hpcp.pools), "ALONE", len(hpcp.alone)))'''
	rc, output = _pooled(['app', '-d', 'out/', '-lt', '-j', '4'], tmp_path, first='exec(%r)' % count)
	assert rc == 0 and (b'POOLS 2 ALONE 2' if kind == 'both' else b'POOLS 2 ALONE 0') in output, output[-2000:]  # (one pool for app itself)
	assert names(tmp_path / 'out/src') == files and all((tmp_path / 'out' / name).read_text() == (tmp_path / name).read_text() for name, _ in links if (tmp_path / name).is_file())
	rc, output = _pooled(['app', '-d', 'out/', '-lt', '-j', '4'], tmp_path, first='exec(%r)' % count)
	assert rc == 0 and b'POOLS 1 ALONE 0' in output, output[-2000:]  # (a rerun copies nothing)


@pytest.mark.skipif(not hpcp._PATH_FDS, reason='where a new file is made beside its place: elsewhere a linked folder gets no pool')
@pytest.mark.parametrize('number, size, pools', [(3, 30, 2), (3, 10, 1), (1, 90, 1)], ids=['large', 'small', 'alone'])
def test_a_few_large_files_of_a_linked_folder_are_copied_side_by_side(tmp_path, number, size, pools):
	# (One after the other gives a fraction of what a storage can: the shards of a model, say. MiB; one file, or little in all, starts no pool.)
	_linked(tmp_path, [('app/all', '../src')], ['app/own'])
	(tmp_path / 'src').mkdir()
	for n in range(number):
		with open(str(tmp_path / 'src' / str(n)), 'wb') as f:
			f.write(bytes(size << 20))
	count = 'hpcp.pools, pool = [], hpcp._copy_pool; hpcp._copy_pool = lambda workers: hpcp.pools.append(workers) or pool(workers); import atexit; atexit.register(lambda pid=hpcp.os.getpid(): pid == hpcp.os.getpid() and print("POOLS", hpcp.pools))'
	rc, output = _pooled(['app', '-d', 'out/', '-lt', '-j', '4'], tmp_path, first=count)
	assert rc == 0 and ('POOLS ' + str([4, number][:pools])).encode() in output, output[-2000:]
	assert [os.path.getsize(str(tmp_path / 'out/src' / name)) for name in names(tmp_path / 'out/src')] == [size << 20] * number


def test_a_link_to_a_dead_link_is_said_to_lead_nowhere(tmp_path):
	# (`F/`, F a file, leads nowhere, and realpath drops the slash.)
	_linked(tmp_path, [('app/a', '../y/F'), ('app/lib/dead', '../../y/F/'), ('app/z/via', '../lib/dead')], ['y/F', 'app/own'])
	rc, output = run(['app', '-d', 'out/', '-lt', '-j', '4'], tmp_path)
	assert rc == 0 and ("which is linked by " + str(tmp_path / 'app/z/via') + " doesn't exist").encode() in output, output[-2000:]


@pytest.mark.skipif(not hpcp._PATH_FDS, reason='where a new file is made beside its place: elsewhere a linked folder gets no pool')
def test_a_folder_of_small_files_gets_a_pool_by_its_files(tmp_path):
	# (A worker for each of 80 small files where -j is large: the folders were copied more slowly than one at a time, for the time the workers take to start.)
	_linked(tmp_path, [('app/all', '../src')], ['app/own'] + ['src/%d' % n for n in range(80)])
	count = 'hpcp.pools, pool = [], hpcp._copy_pool; hpcp._copy_pool = lambda workers: hpcp.pools.append(workers) or pool(workers); import atexit; atexit.register(lambda pid=hpcp.os.getpid(): pid == hpcp.os.getpid() and print("POOLS", hpcp.pools))'
	rc, output = _pooled(['app', '-d', 'out/', '-lt', '-j', '32'], tmp_path, first='hpcp._POOL_FROM = 0; ' + count)
	assert rc == 0 and b'POOLS [32, 8]' in output, output[-2000:]
	assert names(tmp_path / 'out/src') == names(tmp_path / 'src')


def test_a_linked_folder_is_whole_before_the_next_is_made(tmp_path):
	# (What is there is taken as it is: a run that is stopped can leave the folder it is at half there, and no other.)
	_linked(tmp_path, [('app/' + name, '../sw' + name) for name in 'abc'], ['sw%s/%d' % (name, number) for name in 'abc' for number in range(3)] + ['app/own'])
	look = '''hpcp._POOL_FROM, sync = 0, hpcp._sync_tracked
hpcp._sync_tracked = lambda source, *a: print("THERE", sum(len(hpcp.os.listdir("out/" + name)) for name in hpcp.os.listdir("out") if name != "app")) or sync(source, *a)'''
	rc, output = _pooled(['app', '-d', 'out/', '-lt', '-j', '4'], tmp_path, first='exec(%r)' % look)
	assert rc == 0 and re.findall(b'THERE ([0-9]+)', output) == [b'0', b'3', b'6'], output[-2000:]


def _as_10_12_and_by_the_pool(root, make, args):
	'''[(exit code, the tree)] of the same tree and words with one worker and with the pool.'''
	told = []
	for how in (['-s'], ['-j', '4']):
		here = root / 'at'
		make(here)
		rc, output = _pooled(args + how, here)
		told.append((rc, links_oracle.snap(str(here))))
		here.rename(root / how[0])
	return told


@pytest.mark.parametrize('first', range(0, 40, 10))
def test_random_trees_come_out_as_with_one_worker(tmp_path, first):
	for seed in range(first, first + 10):
		def make(here):
			world = links_oracle.World(seed, str(here))
			world.build()
			world.grow(30, 'm')
			sources[:], _, kind, dests[:] = world.option()
			world.old(dests, kind)
		sources, dests = [], []
		root = tmp_path / str(seed)
		root.mkdir()
		make(root / 'look')
		one, pool = _as_10_12_and_by_the_pool(root, make, sources + [word for dest in dests for word in ('-d', dest)] + ['-lt'] + [[], ['-rme', '-rf'], ['-nds'], ['-rm', '-rf']][seed % 4])
		assert one == pool, (seed, sources, dests)


@pytest.mark.parametrize('links, files', [
	# a folder and a file in it, each first; two names of one file; a link of the source in the place of what another brings
	([('app/a', '../sw/f'), ('app/b', '../sw'), ('app/c', '../sw/g')], ['sw/f', 'sw/g', 'sw/x/y']),
	([('app/a', '../sw'), ('app/b', '../sw/f'), ('app/c', '../sw/../sw/f')], ['sw/f', 'sw/g']),
	([('app/a', '../lib64/f'), ('app/b', '../lib/f'), ('lib64', 'lib')], ['lib/f', 'lib/g']),
	([('app/a', '../on/f'), ('app/b', '../on/l/f'), ('on/l', '../sw')], ['on/f', 'sw/f']),
	([('one/l', '../x'), ('two/deep/l', '../x'), ('app/a', '../one'), ('app/b', '../two/deep')], ['x', 'two/x']),
	([(name, to) for n in range(5) for name, to in (('app/x%d.so.1' % n, '../lib/x%d.so.1' % n), ('app/x%d.so' % n, 'x%d.so.1' % n))], ['lib/x%d.so.1' % n for n in range(5)]),
], ids=['file-first', 'folder-first', 'through-a-link', 'behind-a-link', 'nested', 'chains-to-a-file'])
def test_named_trees_come_out_as_with_one_worker(tmp_path, links, files):
	one, pool = _as_10_12_and_by_the_pool(tmp_path, lambda here: _linked(here, links, files + ['app/own', 'out/old']), ['app', '-d', 'out/', '-lt'])
	assert one == pool and one[0] in (0, 162)
	if len(files) == 5:  # (the chains of libraries: brought, not only alike)
		assert one[0] == 0 and [(tmp_path / '-s/out/app' / ('x%d.so' % n)).read_text() for n in range(5)] == files


# ---- -lt: a file has its name once it is whole, as the next run takes what is there as it is

@pytest.mark.skipif(not hpcp._PATH_FDS, reason='where cp writes a file that hpcp holds')
@pytest.mark.parametrize('by', ['cp', 'hpcp'])
def test_a_killed_copy_of_what_a_link_leads_to_leaves_no_half_file(tmp_path, by):
	# (SIGKILL to the process that writes it: the file was half there under its name, and the next run took it as it was, with exit code 0.)
	_linked(tmp_path, [('app/%d' % n, '../src/%d' % n) for n in range(6)], ['src/%d' % n for n in range(6)] + ['app/own'])
	die = '''def killed(source, fd):
	if hpcp.os.path.basename(source) == "3":
		hpcp.os.write(fd, b"half")
		hpcp.os.kill(hpcp.os.getpid(), 9)
if BY == "hpcp":
	here = hpcp._copied_here
	hpcp._copied_here = lambda src_fd, fd, *a: killed(hpcp.os.readlink("/proc/self/fd/%d" % src_fd), fd) or here(src_fd, fd, *a)
else:
	hpcp._PLAIN_BYTES, held = -1, hpcp._cp_held
	hpcp._cp_held = lambda command, source, target, fd, *a, **k: killed(source, fd) or held(command, source, target, fd, *a, **k)'''
	rc, output = _pooled(['app', '-d', 'out/', '-lt'], tmp_path, first='exec(%r, {"hpcp": hpcp, "BY": %r})' % (die, by))
	assert rc == -9 and not (tmp_path / 'out/src/3').exists(), output[-2000:]  # (killed by itself, at the file)
	rc, output = _pooled(['app', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and [(tmp_path / 'out/src' / str(n)).read_text() for n in range(6)] == ['src/%d' % n for n in range(6)], output[-2000:]


@pytest.mark.skipif(not hpcp._PATH_FDS, reason='where cp writes a file that hpcp holds')
def test_two_names_that_the_destination_takes_for_one_leave_one_of_them_whole(tmp_path):
	# (Stand-in for a destination that folds case: `foo` lands where `Foo` does. Two workers then wrote one file at once, and it held a mix of both.)
	_linked(tmp_path, [('app/all', '../sw')], ['app/own'])
	(tmp_path / 'sw').mkdir()
	(tmp_path / 'sw/Foo').write_text('A' * 64)
	(tmp_path / 'sw/foo').write_text('B' * 64)
	both = '''import os, time
land = hpcp._landing_path
hpcp._landing_path = lambda dest, *a, **k: land(dest[:-3] + "Foo" if dest.endswith("/foo") else dest, *a, **k)
def wait(name):
	end = time.monotonic() + 20
	while not os.path.exists(os.path.join(HERE, name)) and time.monotonic() < end:
		time.sleep(.01)
	return os.path.exists(os.path.join(HERE, name))
held = hpcp._cp_held
def slow(command, source, target, fd, *a, **k):
	if os.path.basename(source) not in ("Foo", "foo"):
		return held(command, source, target, fd, *a, **k)
	text = open(source, "rb").read()
	try:
		os.mkdir(os.path.join(HERE, "first"))
	except OSError:  # (the other one is writing: it goes all the way, then lets the first end)
		wait("half")
		os.ftruncate(fd, 0)
		os.pwrite(fd, text, 0)
		open(os.path.join(HERE, "done"), "w").close()
		return len(text)
	os.ftruncate(fd, 0)
	os.pwrite(fd, text[:32], 0)
	open(os.path.join(HERE, "half"), "w").close()
	if wait("done"):
		hpcp._line("MET\\n")
	os.pwrite(fd, text[32:], 32)
	return len(text)
hpcp._cp_held = slow
hpcp._POOL_FROM, hpcp._PLAIN_BYTES = 0, -1
hpcp.multiprocessing.set_start_method("fork", force=True)'''
	rc, output = _pooled(['app', '-d', 'out/', '-lt', '-j', '4'], tmp_path, first='exec(%r, {"hpcp": hpcp, "HERE": %r})' % (both, str(tmp_path)))
	assert rc == 0 and b'MET' in output and (tmp_path / 'out/sw/Foo').read_text() in ('A' * 64, 'B' * 64), output[-2000:]
	assert names(tmp_path / 'out/sw') == ['Foo']


@pytest.mark.skipif(not hpcp._PATH_FDS or os.name != 'posix', reason='where cp writes a file that hpcp holds')
@pytest.mark.parametrize('what', ['make', 'cp', 'rename', 'nameless'])
def test_what_fails_for_a_link_s_file_is_said_of_its_name(tmp_path, what):
	_linked(tmp_path, [('app/a', '../src/a')], ['src/a', 'app/own'])
	fail = '''import errno
hpcp._held_route()
if WHAT == "make":
	create = hpcp._create
	def made(base, name, *a):
		if name.startswith(".hpcp_tmp_"):
			raise OSError(errno.EDQUOT, "Disk quota exceeded", name)
		return create(base, name, *a)
	hpcp._create = made
elif WHAT == "cp":
	hpcp._PLAIN_BYTES, run = -1, hpcp.run_command_in_multicmd_with_path_check
	def ran(command, *a, **k):
		if command[0].endswith("cp"):
			text = "cp: error writing '%s': No space left on device" % command[-1]
			hpcp.ERRORS.append(text)
			raise RuntimeError(text)
		return run(command, *a, **k)
	hpcp.run_command_in_multicmd_with_path_check = ran
elif WHAT == "nameless":
	hpcp._PLAIN_BYTES = -1
	def held(*a, **k):
		raise OSError(errno.EDQUOT, "Disk quota exceeded")  # (as fstat, fchmod or close raise it: of no name)
	hpcp._cp_held = held
else:
	rename = hpcp.os.rename
	def renamed(source, target, *a, **k):
		if str(source).startswith(".hpcp_tmp_"):
			raise OSError(errno.EIO, "Input/output error", source, None, target)
		return rename(source, target, *a, **k)
	hpcp.os.rename = renamed'''
	rc, output = _pooled(['app', '-d', 'out/', '-lt', '-s'], tmp_path, first='exec(%r, {"hpcp": hpcp, "WHAT": %r})' % (fail, what))
	assert rc != 0 and b'.hpcp_tmp_' not in output and str(tmp_path / 'out/src/a').encode() in output and b': None' not in output, output[-3000:]
	assert names(tmp_path / 'out/src') == ['src/'] or not (tmp_path / 'out/src/a').exists(), output[-2000:]


# ---- -lt: a small plain file is copied without a cp, and comes out as by cp

def _acl(*entries):
	return struct.pack('<I', 2) + b''.join(struct.pack('<HHI', tag, bits, who) for tag, bits, who in entries)


def _some(path, size=5000):
	with open(path, 'wb') as f:
		f.write((b'%09d\n' % size) * (size // 10 + 1))
		f.truncate(size)


NOBODY = 0xffffffff
KINDS = {  # {name: (what makes it, whether cp has to copy it)}
	'plain': (_some, False), 'empty': (lambda p: _some(p, 0), False), 'large': (lambda p: _some(p, 1 << 20), False), 'larger': (lambda p: _some(p, (1 << 20) + 1), True),
	'read-only': (lambda p: _some(p) or os.chmod(p, 0o444), False), 'program': (lambda p: _some(p) or os.chmod(p, 0o755), False), 'set-ID': (lambda p: _some(p) or os.chmod(p, 0o4755), True),
	'sticky': (lambda p: _some(p) or os.chmod(p, 0o1755), True), 'holes': (lambda p: _some(p) or os.truncate(p, 400000), True), 'xattr': (lambda p: _some(p) or os.setxattr(p, 'user.x', b'1'), True),
	'acl': (lambda p: _some(p) or os.setxattr(p, 'system.posix_acl_access', _acl((1, 6, NOBODY), (2, 4, 12345), (4, 4, NOBODY), (16, 4, NOBODY), (32, 0, NOBODY))), True),
	# (root alone can make these)
	'another-s': (lambda p: _some(p) or os.chown(p, 1000, 1001), False), 'another-s-read-only': (lambda p: _some(p) or os.chown(p, 1000, 1001) or os.chmod(p, 0o400), False),
	'capability': (lambda p: _some(p) or os.setxattr(p, 'security.capability', struct.pack('<IIIII', 0x02000001, 1 << 10, 0, 0, 0)), True)}


def _told(path):
	st = os.lstat(str(path))
	xattrs = {name: os.getxattr(str(path), name) for name in os.listxattr(str(path))}
	return st.st_mode, st.st_uid, st.st_gid, st.st_size, st.st_atime_ns, st.st_mtime_ns, xattrs, path.read_bytes()


def _cps(monkeypatch):
	'''The commands of the cps that are started from here on.'''
	started, run_command = [], hpcp.run_command_in_multicmd_with_path_check
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, *a, **k: started.append(command) or run_command(command, *a, **k))
	return started


@pytest.fixture
def brought(tmp_path, monkeypatch, reset_hpcp_globals):
	'''Copies a file as -lt does what a link leads to: brought(source, place) says its errors.'''
	if not hpcp._PATH_FDS or hpcp._held_route() != 'c':
		pytest.skip('where cp writes a file that hpcp holds, and empties it first')
	monkeypatch.setattr(hpcp, 'NEW_BESIDE', True)
	(tmp_path / 'out').mkdir()
	return lambda source, place: hpcp.copy_file(str(source), [str(place)]) and list(hpcp.ERRORS)


@pytest.mark.parametrize('kind', sorted(KINDS))
def test_a_small_plain_file_comes_out_as_by_cp_without_one(tmp_path, monkeypatch, brought, kind):
	make, by_cp = KINDS[kind]
	source = tmp_path / 's'
	try:
		make(str(source))
	except OSError as e:
		pytest.skip('no such file here: %s' % e)
	with contextlib.suppress(OSError):  # (the harder place for a plain copy: a folder with a default ACL)
		os.setxattr(str(tmp_path / 'out'), 'system.posix_acl_default', _acl((1, 7, NOBODY), (2, 7, 12345), (4, 7, NOBODY), (16, 7, NOBODY), (32, 0, NOBODY)))
	when = (1111111111123456789, 1222222222987654321)
	os.utime(str(source), ns=when)
	subprocess.check_call(['cp', '-a', '--sparse=always' if kind == 'holes' else '--sparse=auto', str(source), str(tmp_path / 'by-cp')])
	os.utime(str(source), ns=when)  # (cp has read it)
	started = _cps(monkeypatch)
	assert brought(source, tmp_path / 'out/f') == [] and bool(started) is by_cp, started
	assert _told(tmp_path / 'out/f') == _told(tmp_path / 'by-cp') and os.listdir(str(tmp_path / 'out')) == ['f']


@pytest.mark.parametrize('what', ['shrinks', 'grows', 'part', 'full', 'close', 'owner', 'names', 'no-calls'])
def test_a_plain_file_that_hpcp_cannot_copy_itself_is_copied_by_cp(tmp_path, monkeypatch, brought, what):
	import fcntl
	source, once, done = tmp_path / 's', [], types.SimpleNamespace(write=os.write, dup=os.dup, listxattr=os.listxattr)
	_some(str(source), 5000)
	def failing(name, instead):
		def called(*a, **k):
			if name != 'dup' and once or sys._getframe(1).f_code.co_name != '_copied_here':
				return getattr(done, name)(*a, **k)
			once.append(1)
			return instead(*a, **k)
		monkeypatch.setattr(os, name, called)
	def fails(code):
		def instead(*a, **k):
			raise OSError(code, os.strerror(code))
		return instead
	monkeypatch.setattr(fcntl, 'ioctl', fails(errno.EOPNOTSUPP))  # (no clone: what is at stake is the data)
	if what in ('shrinks', 'grows'):  # (between the look at its size and the read)
		failing('listxattr', lambda path: _some(str(source), 100 if what == 'shrinks' else 60000) or [])
	elif what == 'part':
		failing('write', lambda fd, data: done.write(fd, data[:1000]))
	elif what == 'full':
		failing('write', fails(errno.ENOSPC))
	elif what == 'close':
		failing('dup', fails(errno.EDQUOT))
	elif what == 'names':
		failing('listxattr', fails(errno.EIO))
	elif what == 'no-calls':  # (a Python without the xattr calls)
		failing('listxattr', lambda *a, **k: os.no_such_call)
	else:
		monkeypatch.setattr(hpcp, '_chown_like_cp', fails(errno.EIO))
		here = hpcp._copied_here
		monkeypatch.setattr(hpcp, '_copied_here', lambda src_fd, fd, made, base: once.append(1) or here(src_fd, fd, types.SimpleNamespace(st_uid=made.st_uid + 1, st_gid=made.st_gid), base))
	started = _cps(monkeypatch)
	assert brought(source, tmp_path / 'out/f') == [] and once and len(started) == 1, started
	assert (tmp_path / 'out/f').read_bytes() == source.read_bytes() and os.stat(str(tmp_path / 'out/f')).st_mtime_ns == os.stat(str(source)).st_mtime_ns


def test_a_source_without_xattrs_on_its_filesystem_is_plain(tmp_path, monkeypatch, brought):
	def none(path, *a, **k):
		raise OSError(errno.ENOTSUP, 'Operation not supported')
	_some(str(tmp_path / 's'))
	monkeypatch.setattr(os, 'listxattr', none)
	started = _cps(monkeypatch)
	assert brought(tmp_path / 's', tmp_path / 'out/f') == [] and not started and (tmp_path / 'out/f').read_bytes() == (tmp_path / 's').read_bytes()


@pytest.mark.parametrize('kernel', ['with', 'without'])
def test_a_label_is_cp_s_to_copy_where_no_selinux_runs(tmp_path, monkeypatch, brought, kernel):
	# (There a new file has none, and a source keeps the one that it got when SELinux ran: an xattr like others, which cp -a gives a root run's copy.)
	listed, get = os.listxattr, os.getxattr
	def label(path, name, **how):
		if name != 'security.selinux':
			return get(path, name, **how)
		if kernel == 'without' and os.path.realpath('/proc/self/fd/%d' % path if path.__class__ is int else path) != str(tmp_path / 's'):
			raise OSError(errno.ENODATA, 'No data available')
		return b'system_u:object_r:usr_t:s0'
	_some(str(tmp_path / 's'))
	monkeypatch.setattr(os, 'getxattr', label)
	monkeypatch.setattr(os, 'listxattr', lambda path, **how: listed(path, **how) + ['security.selinux'])
	started = _cps(monkeypatch)
	assert brought(tmp_path / 's', tmp_path / 'out/f') == [] and bool(started) is (kernel == 'without'), started


def test_a_clone_is_asked_for_by_the_kernel_s_number(tmp_path, monkeypatch, brought):
	import fcntl
	asked = []
	def cloned(fd, number, source):
		asked.append(number)
		os.write(fd, b'cloned')
	monkeypatch.setattr(fcntl, 'ioctl', cloned)
	_some(str(tmp_path / 's'))
	started = _cps(monkeypatch)
	assert brought(tmp_path / 's', tmp_path / 'out/f') == [] and not started and (tmp_path / 'out/f').read_bytes() == b'cloned'
	assert asked == [getattr(fcntl, 'FICLONE', 0x40049409)]  # (Python names it from 3.12 on; x86's and ARM's below)


def test_what_a_source_holds_and_co_and_a_full_disk_go_by_cp(tmp_path, monkeypatch, brought):
	_some(str(tmp_path / 's'))
	started = _cps(monkeypatch)
	monkeypatch.setattr(hpcp, 'NEW_BESIDE', False)
	assert brought(tmp_path / 's', tmp_path / 'out/f') == [] and len(started) == 1
	monkeypatch.setattr(hpcp, 'NEW_BESIDE', True)
	monkeypatch.setattr(hpcp, 'CONTENT_ONLY', True)
	assert brought(tmp_path / 's', tmp_path / 'out/g') == [] and len(started) == 2
	monkeypatch.setattr(hpcp, 'CONTENT_ONLY', False)
	monkeypatch.setattr(hpcp, 'get_free_space_bytes', lambda path: 100)
	assert [error for error in brought(tmp_path / 's', tmp_path / 'out/h') if not error.startswith('Space warning:')] == [] and len(started) == 3  # (short of room: warned of first, then cp's to try)


def test_only_a_temporary_file_that_is_there_is_warned_of(tmp_path, monkeypatch, capsys):
	# (A read-only filesystem refuses the removal of a name that is not there before it says that it is not there.)
	def refused(path, *args, **kwargs):
		raise OSError(errno.EROFS, 'Read-only file system', path)
	(tmp_path / 'n2').write_text('x')
	monkeypatch.setattr(hpcp.os, 'unlink', refused)
	hpcp._discard_temp(str(tmp_path / 'n1'))
	hpcp._discard_temp(str(tmp_path / 'n2'))
	monkeypatch.undo()
	said = capsys.readouterr().err
	assert said.count('Warning') == 1 and str(tmp_path / 'n2') in said, said


@pytest.mark.skipif(not hpcp._PATH_FDS, reason='where cp writes a file that hpcp holds')
@pytest.mark.parametrize('flags', [False, True], ids=['none', 'chflags'])
def test_where_files_have_flags_a_new_one_is_made_at_its_name(tmp_path, monkeypatch, reset_hpcp_globals, flags):
	# (macOS: cp -a gives the copy its source's flags and ACL: a locked one cannot be renamed, and one with `everyone deny delete` stayed under its temporary name, exit code 0.)
	if flags:
		monkeypatch.setattr(os, 'chflags', os.chmod, raising=False)
	else:
		monkeypatch.delattr(os, 'chflags', raising=False)
	monkeypatch.setattr(hpcp, 'NEW_BESIDE', True)
	seen, held = [], hpcp._cp_held
	monkeypatch.setattr(hpcp, '_cp_held', lambda command, source, target, *a, **k: seen.append(os.path.basename(target)) or held(command, source, target, *a, **k))
	(tmp_path / 's').write_text('x')
	hpcp._cp_new(['cp', '-a'], str(tmp_path / 's'), str(tmp_path / 't'), os.lstat(str(tmp_path / 's')), None)
	assert (seen == ['t']) is flags and (tmp_path / 't').read_text() == 'x'


@pytest.mark.parametrize('route, flags, taken', [('c', False, 'copy_files_parallel_batch'), ('c', True, 'copy_files_serial_batch'), (None, False, 'copy_files_serial_batch')], ids=['beside', 'chflags', 'no-route'])
def test_a_linked_folder_gets_a_pool_only_where_its_files_are_made_beside(tmp_path, monkeypatch, route, flags, taken):
	# (macOS's destination takes Foo and foo for one name: two workers wrote both into one file at once, and it held a mix of them, exit code 0.)
	_linked(tmp_path, [], ['src/%d' % n for n in range(80)])
	if flags:
		monkeypatch.setattr(os, 'chflags', os.chmod, raising=False)
	else:
		monkeypatch.delattr(os, 'chflags', raising=False)
	called = []
	monkeypatch.setattr(hpcp, '_held_route', lambda: route)
	for name in ('copy_files_serial_batch', 'copy_files_parallel_batch'):
		monkeypatch.setattr(hpcp, name, lambda *a, name=name, **k: called.append(name) or (0, 0, {}))
	assert hpcp._copy_linked(str(tmp_path / 'src'), [str(tmp_path / 'out')], None, 4) == {} and called == [taken]


@pytest.mark.skipif(not hpcp._PATH_FDS, reason='where cp writes a file that hpcp holds')
def test_a_folder_that_takes_no_renames_gets_the_file_at_its_name(tmp_path, monkeypatch, reset_hpcp_globals):
	# (chattr +a: the new file could not take its name, 190, where 10.12 wrote it at once.)
	monkeypatch.setattr(hpcp, 'NEW_BESIDE', True)
	real = os.rename
	def rename(source, target, **kwargs):
		if '.hpcp_tmp_' in str(source):
			raise PermissionError(errno.EPERM, 'Operation not permitted', source)
		return real(source, target, **kwargs)
	monkeypatch.setattr(os, 'rename', rename)
	(tmp_path / 's').write_text('x')
	hpcp._cp_new(['cp', '-a'], str(tmp_path / 's'), str(tmp_path / 't'), os.lstat(str(tmp_path / 's')), None)
	assert (tmp_path / 't').read_text() == 'x' and sorted(os.listdir(str(tmp_path))) == ['s', 't']


# ---- a link copied onto links to folders

@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_a_link_takes_no_place_of_several_destinations(tmp_path, move):
	# (It took the place of the first, and the other links went, with exit code 0.)
	_linked(tmp_path, [('current', 'data'), ('a', 'one'), ('b', 'two')], ['data/f', 'one/o', 'two/o'])
	rc, output = run(['current', '-d', 'a', '-d', 'b'] + move, tmp_path)
	assert rc == (212 if move else 162) and str(tmp_path / 'data').encode() in output, output[-2000:]
	assert [os.readlink(str(tmp_path / name)) for name in ('current', 'a', 'b')] == ['data', 'one', 'two'] and names(tmp_path / 'one') == names(tmp_path / 'two') == ['o']
	assert run(['current', '-d', 'a'] + move, tmp_path)[0] == 0 and os.readlink(str(tmp_path / 'a')) == 'data'  # (one gives way, as before)


@pytest.mark.parametrize('source', ['current/', 'current/.', 'current//.', 'current/./.', './current/.', '$PWD/current/.', '$PWD//current/.'])
def test_a_move_of_what_a_link_leads_to_is_refused_however_the_slash_is_typed(tmp_path, source):
	# (`current/.` was taken for `current`: the link moved into the destination's place, with exit code 0.)
	_linked(tmp_path, [('current', 'data'), ('previous', 'old')], ['data/f', 'old/o'])
	rc, output = run([source.replace('$PWD', str(tmp_path)), '-d', 'previous', '-rm', '-rf'], tmp_path)
	assert rc == 212 and str(tmp_path / 'data').encode() in output, output[-2000:]
	assert [os.readlink(str(tmp_path / name)) for name in ('current', 'previous')] == ['data', 'old'] and names(tmp_path / 'data') == ['f']


# ---- a link in a patch

@pytest.mark.skipif(not hpcp._PATH_FDS, reason='what a link is given, it is given through /proc')
def test_a_link_that_a_patch_brings_has_its_source_s_owner_and_time(tmp_path, hpcp_mod, reset_hpcp_globals):
	# (It was root's, and as old as the patch or the apply.)
	new, base, target, root = tmp_path / 'new', tmp_path / 'base', tmp_path / 'target', os.geteuid() == 0
	_linked(new, [('d/added', 'f'), ('d/led', 'f')], ['d/f'])
	_linked(base, [('d/led', 'gone')], ['d/f'])
	shutil.copytree(str(base), str(target), symlinks=True)
	for name in ('d/added', 'd/led'):
		os.utime(str(new / name), ns=(10**18, 10**18), follow_symlinks=False)
		if root:
			os.lchown(str(new / name), 1000, 1001)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	assert hpcp_mod.apply_patch_tree([str(tmp_path / 'vol')], str(target), max_workers=1)['failed'] == 0
	for name in ('d/added', 'd/led'):
		st = os.lstat(str(target / name))
		assert os.readlink(str(target / name)) == 'f' and st.st_mtime_ns == 10**18
		assert (st.st_uid, st.st_gid) == ((1000, 1001) if root else (os.geteuid(), st.st_gid))


@pytest.mark.skipif(not hpcp._PATH_FDS, reason='what a link is given, it is given through /proc')
def test_a_link_gets_nothing_from_a_patch_that_another_user_made(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# (Made by a user who is not root from root's tree, and applied by root: the links became that user's, with no word. As root, the manifest is that
	# user's; else the runner is another one for the apply.)
	new, base, target = tmp_path / 'new', tmp_path / 'base', tmp_path / 'target'
	_linked(new, [('d/added', 'f')], ['d/f'])
	_linked(base, [], ['d/f'])
	shutil.copytree(str(base), str(target), symlinks=True)
	os.utime(str(new / 'd/added'), ns=(10**18, 10**18), follow_symlinks=False)
	_patch_from(hpcp_mod, new, base, [tmp_path / 'vol'])
	if os.geteuid() == 0:
		os.chown(str(tmp_path / 'vol/.hpcp_diff/manifest'), 1000, 1000)
	else:
		monkeypatch.setattr(os, 'geteuid', lambda uid=os.geteuid(): uid + 1)
	assert hpcp_mod.apply_patch_tree([str(tmp_path / 'vol')], str(target), max_workers=1)['failed'] == 0
	assert os.readlink(str(target / 'd/added')) == 'f' and os.lstat(str(target / 'd/added')).st_mtime_ns != 10**18


# ---- a move of sources that lie in one another, or behind a link of one another

@pytest.mark.parametrize('sources, late', [(['app/r2/', 'app/', 'b/'], None), (['app/', 'app/r2/', 'b/'], None), (['app/r2/', 'app', 'b/', 'b'], None), (['app/r2/', 'app/', 'b/', 'c/'], 'r2/f')])
def test_a_move_keeps_a_replaced_file_only_where_no_other_place_holds_it(tmp_path, sources, late):
	# (r2/f is replaced at out/f by b/f, and held at out/r2/f: each source stayed, 212. Files of one size and one time: only the names tell them apart.)
	_linked(tmp_path, [('app/r2/l', 'f'), ('b/l', 'g')], ['app/r2/f', 'app/top', 'b/f', 'c/other'])
	if late:
		_linked(tmp_path / 'c', [], [late])
	for path, _, files in os.walk(str(tmp_path)):
		for name in files:
			if not os.path.islink(os.path.join(path, name)):
				with open(os.path.join(path, name), 'w') as f:
					f.write('%-12.12s' % os.path.relpath(os.path.join(path, name), str(tmp_path)))
				os.utime(os.path.join(path, name), (10**9, 10**9))
	rc, output = run(sources + ['-d', 'out/', '-rm', '-rf'], tmp_path)
	if late:  # (c/ takes the other place too: app/r2/f holds the only copy)
		assert rc == 212 and b'holds their only copy' in output and (tmp_path / 'app/r2/f').read_text() == 'app/r2/f    ', output[-2000:]
		return
	place = 'out/r2/' if 'app/' in sources else 'out/app/r2/'
	assert rc == 0 and not (tmp_path / 'app').exists() and not (tmp_path / 'b').exists(), output[-2000:]
	assert (tmp_path / place / 'f').read_text() == 'app/r2/f    ' and (tmp_path / 'out/f').read_text() == 'b/f         '
	assert os.readlink(str(tmp_path / place / 'l')) == 'f' and os.readlink(str(tmp_path / 'out/l')) == 'g'


@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
@pytest.mark.parametrize('sources', [['src/lb/x', 'src'], ['src', 'src/lb/x'], ['src/lb/x/lc/y', 'src/lb/x', 'src'], ['src/lb/x/f', 'src/lb/x/lc', 'src/lb/x/lc/y', 'src']], ids=lambda s: '+'.join(s).replace('/', '_'))
def test_a_move_of_what_lies_behind_a_link_of_another_source_takes_it(tmp_path, sources, how):
	# (src went first, its link lb with it: what src/lb/x holds was copied and stayed, mostly with exit code 0.)
	_linked(tmp_path, [('src/lb', '../far'), ('far/x/lc', '../../deep')], ['src/own', 'far/x/f', 'far/stays', 'deep/y/g', 'deep/stays'])
	rc, output = run(sources + ['-d', 'out/', '-rm', '-rf'] + how, tmp_path)
	assert rc == 0 and not (tmp_path / 'src').exists(), output[-2000:]
	assert not (tmp_path / 'far/x/f').exists() and (tmp_path / 'deep/y/g').exists() is ('src/lb/x/lc/y' not in sources), output[-2000:]
	assert (tmp_path / 'far/stays').exists() and (tmp_path / 'deep/stays').exists()  # (named by nobody)
	assert (tmp_path / ('out/f' if 'src/lb/x/f' in sources else 'out/x/f')).read_text() == 'far/x/f' and os.readlink(str(tmp_path / 'out/src/lb')) == '../far'


@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
def test_a_move_takes_a_named_link_behind_another_named_link(tmp_path, how):
	# (The outer link went first, or at the same time: the inner one was copied and stayed at the source, with exit code 0.)
	_linked(tmp_path, [('lb', 'real'), ('real/x/lc', '../../other')], ['real/own', 'other/g'])
	rc, output = run(['lb', 'lb/x/lc', '-d', 'out/', '-rm', '-rf'] + how, tmp_path)
	assert rc == 0 and not os.path.lexists(str(tmp_path / 'real/x/lc')), output[-2000:]


def test_a_named_link_is_not_taken_before_what_is_reached_through_it(tmp_path):
	# (app/y/l leads back to app/y: `app/y/l/l` is that link itself, and `app/y/l/r/r` a folder reached through it. Taken in the order of the links on their
	# way, the link went first, and what the folder held stayed, with exit code 0.)
	_linked(tmp_path, [('app/y/l', '.')], ['app/y/r/r/f'])
	rc, output = run(['app/y/l/l', 'app/y/l/r/r', '-d', 'out/', '-rm', '-rf', '-s'], tmp_path)
	assert rc == 0 and not os.path.lexists(str(tmp_path / 'app/y/r/r/f')) and not os.path.lexists(str(tmp_path / 'app/y/l')), output[-2000:]


@pytest.mark.parametrize('how', [['-s'], ['-j', '8']], ids=['serial', 'pool'])
@pytest.mark.parametrize('sources, links, gone', [
	(['srv/today/shared/x', 'srv/releases/5'], [('srv/today', 'releases/5'), ('srv/releases/5/shared', '../../../shared')], ['shared/x/f', 'srv/releases/5']),
	(['src', 'z/q/x'], [('src/lb', '../far'), ('z/q', '../src/lb')], ['far/x/f', 'src']),
	(['a/r/lc/r'], [('a/r/lc', '..')], ['a/r/f', 'a/r/d/g']),
	(['a/r/lc/r', 'a'], [('a/r/lc', '..')], ['a'])], ids=['by-another-name', 'two-links-on-the-way', 'a-link-in-itself', 'and-the-folder-round-it'])
def test_a_move_takes_each_source_by_where_it_is_when_it_begins(tmp_path, sources, links, gone, how):
	# (A link on a source's way went with the same move before all that is reached by it: the rest was copied and stayed, with exit code 0.)
	files = {'srv': ['shared/x/f', 'srv/releases/5/own'], 'src': ['far/x/f', 'src/own'], 'a': ['a/r/f', 'a/r/d/g', 'a/top']}[sources[0].split('/')[0]]
	_linked(tmp_path, links, files)
	rc, output = run(sources + ['-d', 'out/', '-rm', '-rf'] + how, tmp_path)
	assert rc == 0 and not [name for name in gone if os.path.lexists(str(tmp_path / name))], output[-2000:]
	held = {(tmp_path / 'out' / name).read_text() for name in names(tmp_path / 'out') if os.path.isfile(str(tmp_path / 'out' / name))}
	assert {name for name in files if not (tmp_path / name).exists()} <= held, output[-2000:]


@pytest.mark.parametrize('excludes, stays', [(['{top}/scratch/src/spool*', '{top}/scratch/src/keep*'], ['keep/f', 'spool/']), (['*/scratch/*/spool', '*/scratch/*/keep'], ['keep/f', 'spool/']), (['*/disk.tmp/*'], [])],
	ids=['by-its-path', 'at-any-depth', 'that-fits-the-real-name-alone'])
def test_a_move_holds_an_exclude_against_the_source_as_it_was_typed(tmp_path, excludes, stays):
	# (The folders of a source behind a link were held against the name of the folder where it is: an excluded empty one went, or all of them stayed.)
	_linked(tmp_path, [('scratch', 'disk.tmp')], ['disk.tmp/src/sub/a', 'disk.tmp/src/keep/f'])
	(tmp_path / 'disk.tmp/src/spool').mkdir()
	words = [str(tmp_path / 'scratch/src'), '-d', 'out/', '-rm', '-rf']
	for pattern in excludes:
		words += ['-e', pattern.format(top=tmp_path)]
	rc, output = run(words, tmp_path)
	left = sorted(os.path.relpath(os.path.join(path, name), str(tmp_path / 'disk.tmp/src')) + ('/' if name in folders and not os.listdir(os.path.join(path, name)) else '')
		for path, folders, found in os.walk(str(tmp_path / 'disk.tmp/src')) for name in found + folders if name in found or not os.listdir(os.path.join(path, name)))
	assert rc == 0 and left == stays and b'Move left entries' not in output, output[-2000:]
	assert (tmp_path / 'disk.tmp/src').exists() is bool(stays)


def test_what_a_move_leaves_behind_a_link_is_named_where_it_is(tmp_path):
	# (The path by the link src/lb was named, which the move had taken away.)
	_linked(tmp_path, [('src/lb', '../far')], ['src/own', 'far/x/f'])
	os.mkfifo(str(tmp_path / 'far/x/pipe'))
	rc, output = run(['src/lb/x', 'src', '-d', 'out/', '-rm', '-rf'], tmp_path)
	assert rc == 0 and ('left in place: ' + str(tmp_path / 'far/x/pipe')).encode() in output.replace(b"'", b''), output[-2000:]


@pytest.mark.parametrize('how', [['-s'], ['-j', '8']], ids=['serial', 'pool'])
def test_a_move_takes_an_empty_folder_behind_a_link_of_a_source(tmp_path, how):
	# (Whether src/lb is a link was asked once it had gone, where no file had asked it before: the folder stayed, with exit code 0.)
	_linked(tmp_path, [('src/lb', '../far')], ['src/own', 'far/stays'])
	os.makedirs(str(tmp_path / 'far/x/y'))
	rc, output = run(['src/lb/x', 'src', '-d', 'out/', '-rm', '-rf'] + how, tmp_path)
	assert rc == 0 and os.listdir(str(tmp_path / 'far')) == ['stays'], output[-2000:]


@pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='root may write in any folder')
def test_what_a_move_leaves_is_named_once_and_where_it_is(tmp_path):
	# (A folder that cannot go was named by the link src/lb, gone by then; what two names of one folder leave was named, and counted, twice.)
	_linked(tmp_path, [('src/lb', '../far'), ('two', 'one')], ['src/own', 'far/x/d/f', 'one/x/f'])
	os.mkfifo(str(tmp_path / 'one/x/pipe'))
	os.chmod(str(tmp_path / 'far/x'), 0o555)
	try:
		rc, output = run(['src/lb/x', 'src', '-d', 'out/', '-rm', '-rf'], tmp_path)
	finally:
		for name in ('far/x', 'out/x'):  # (or pytest cannot remove its folder)
			os.chmod(str(tmp_path / name), 0o755)
	assert rc == 211 and ('Remove directory failed: ' + str(tmp_path / 'far/x/d')).encode() in output, output[-2000:]
	rc, output = run(['two/x', 'one', '-d', 'out2/', '-rm', '-rf'], tmp_path)
	assert rc == 0 and b'Move left entries: 1 source entries' in output, output[-2000:]


def test_a_move_keeps_a_file_whose_place_an_excluded_source_took(tmp_path, reset_hpcp_globals):
	# (Beside several destinations a source that an exclude names is still copied and stays; a file that would go, and whose place it took, stays too.)
	for name, text in (('a/r/g', '1'), ('c/x/g', '2'), ('out/r/g', '1')):
		_linked(tmp_path, [], [name])
		(tmp_path / name).write_text(text)
		os.utime(str(tmp_path / name), (1000000000, 1000000000))
	hpcp.remove_moved_sources([str(tmp_path / 'c/x') + '/', str(tmp_path / 'a/r')], [str(tmp_path / 'c/x/g'), str(tmp_path / 'a/r/g')], {}, single_thread=True, remove_force=True,
		exclude=['*/r'], dests=[str(tmp_path / 'out/r') + '/', str(tmp_path / 'out') + '/'])
	assert (tmp_path / 'c/x/g').exists() and [line for line in hpcp.ERRORS if 'c/x/g' in line], hpcp.ERRORS


def test_a_move_asks_of_no_folder_whether_it_is_a_link(tmp_path, monkeypatch, reset_hpcp_globals):
	# (A look at each folder of the source, one after the other: a round trip each on a file server. Only what stands above a source can lead to one.)
	files = ['src/%d/%d/f' % (n, k) for n in range(10) for k in range(10)]
	_linked(tmp_path, [], files)
	asked, real = [], os.path.islink
	monkeypatch.setattr(os.path, 'islink', lambda path: asked.append(path) or real(path))
	hpcp.remove_moved_sources([str(tmp_path / 'src')], [str(tmp_path / name) for name in files], {}, single_thread=True, remove_force=True)
	assert not (tmp_path / 'src').exists() and not [path for path in asked if path.startswith(str(tmp_path / 'src') + os.sep)]


@pytest.mark.parametrize('sources', [['src'], ['src', 'src/d'], ['src/d', 'src']], ids=lambda s: '+'.join(s).replace('/', '_'))
def test_a_folder_that_a_link_took_the_place_of_during_a_move_is_an_error(tmp_path, sources):
	# (It ended 0 with a note, and what the folder held stayed where it was now.)
	_linked(tmp_path, [], ['src/top', 'src/d/f', 'other/f'])
	swap = '''import os
finish = hpcp.finish_directories
def swapped(*a, **k):
	done = finish(*a, **k)
	os.rename("src/d", "moved")
	os.symlink(os.path.abspath("moved"), "src/d")
	return done
hpcp.finish_directories = swapped'''
	rc, output = _pooled(sources + ['-d', 'out/', '-rm', '-rf'], tmp_path, first='exec(%r)' % swap)
	assert rc == 192 and b'no longer what the copy listed' in output and (tmp_path / 'moved/f').is_file(), output[-2000:]


def test_a_file_that_two_sources_bring_to_one_place_gives_way_to_a_later_source(tmp_path):
	# (Of a/r and a/, which both bring a/r/0 to out/r/0, one alone was left out: the other wrote it beside b/'s, and in half of the runs over it: 213.)
	_linked(tmp_path, [], ['a/r/%d' % n for n in range(4)] + ['b/r/%d' % n for n in range(4)])
	got = hpcp._settle_destinations([str(tmp_path / 'a/r'), str(tmp_path / 'a') + '/', str(tmp_path / 'b') + '/'], [str(tmp_path / 'out') + '/'], max_workers=1)
	files = {str(tmp_path / 'a/r' / str(n)) for n in range(4)}
	assert list(got[0].values()) == [files, files] and got[1] == 4


# ---- destinations that lie in one another: every file that a later source replaced counts, as in 10.12

@pytest.mark.parametrize('how', [['-s'], ['-j', '4'], ['-s', '-co']], ids=['plain', 'pool', 'co'])
def test_a_move_onto_a_disk_in_another_destination_keeps_what_was_replaced_there(tmp_path, how):
	# (out/ is short of room, so b/f went to out/r/f, where a/'s r/f went after it: files of one size and one time. b/f was removed, and held nowhere.)
	_linked(tmp_path, [], ['a/r/f', 'b/f', 'out/r/old'])
	for name in ('a/r/f', 'b/f'):
		(tmp_path / name).write_text('%-9s' % name)
		os.utime(str(tmp_path / name), (10**9, 10**9))
	rc, output = _pooled(['a/r/', 'b/', 'a/', '-d', 'out/', '-d', 'out/r/', '-rm', '-rf'] + how, tmp_path,
		first='hpcp.get_free_space_bytes = lambda path: 0 if path.endswith("/out") else 1 << 40')
	held = {(tmp_path / name).read_text() for name in ('a/r/f', 'b/f', 'out/f', 'out/r/f', 'out/r/r/f') if (tmp_path / name).exists()}
	assert rc == 212 and held == {'a/r/f    ', 'b/f      '}, output[-2000:]


@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
def test_a_move_with_one_destination_in_another_keeps_every_source(tmp_path, how):
	# (It ended 213 after a part of the sources was removed; 10.12 ends 212 and removes nothing.)
	files = ['app/r2/f', 'app/top', 'b/f', 'b/g']
	_linked(tmp_path, [], files)
	rc, output = run(['app/r2/', 'app/', 'b/', '-d', 'out/', '-d', 'out/r2/', '-rm', '-rf'] + how, tmp_path)
	assert rc == 212 and b'every source stays' in output and all((tmp_path / name).is_file() for name in files), output[-2000:]


@pytest.mark.parametrize('how', [['-s'], ['-j', '8']], ids=['serial', 'pool'])
def test_a_chain_of_sixty_releases_is_brought_whole(tmp_path, how):
	# (Each release links to the one before it. A stop for links that lead back was tried in several forms, and each left out a part of a chain such as this one: behind the 40th link,
	# where the first link brings something further up, where the oldest lie a folder deeper, where the last leads far down.)
	releases, deep = ['rel/old/%d' % n if n <= 10 else 'rel/%d' % n for n in range(1, 61)], '/'.join('abcdefghijklmnop')
	_linked(tmp_path, [(new + '/previous', os.path.relpath(old, new)) for old, new in zip(releases, releases[1:])] + [('app/cur', '../current'), ('current', 'rel/60'),
		('app/conf', '../etc'), ('rel/old/1/lib', '../../../' + deep), (deep + '/libc.so', 'libc.so.1')], [name + '/bin' for name in releases] + ['etc/f', deep + '/libc.so.1'])
	rc, output = run(['app', '-d', 'out/', '-lt'] + how, tmp_path)
	assert rc == 0 and all((tmp_path / 'out' / name).is_file() for name in [name + '/bin' for name in releases] + ['app/conf/f', 'rel/old/1/lib/libc.so']), output[-2000:]


# ---- another process's root: a link whose text names a place of this host (/proc/PID/root, /proc/PID/cwd)

@pytest.fixture
def far(tmp_path, monkeypatch, reset_hpcp_globals):
	'''Stands in for /proc/PID/root: `root` leads to the folder `other`, and its text says this folder. Returns this folder.'''
	(tmp_path / 'other').mkdir()
	os.symlink('other', str(tmp_path / 'root'))
	readlink, root = os.readlink, str(tmp_path / 'root')
	monkeypatch.setattr(os, 'readlink', lambda path, **kwargs: str(tmp_path) if str(path) == root else readlink(path, **kwargs))
	return tmp_path


def _hpcp(*sources, **how):
	return hpcp.hpcp([str(source) for source in sources], single_thread=True, **how)


def test_a_move_takes_the_sources_of_another_process_s_root(far):
	# (All was copied, and the removal looked at this host's paths: the source stayed, with exit code 0.)
	_linked(far, [], ['other/src/f', 'other/src/d/g', 'other/one', 'src/f', 'one'])
	hpcp.remove_moved_sources([str(far / 'root/src'), str(far / 'root/one')], [str(far / 'root' / name) for name in ('src/f', 'src/d/g', 'one')], {}, single_thread=True, remove_force=True)
	assert os.listdir(str(far / 'other')) == [] and names(far / 'src') == ['f'] and (far / 'one').is_file() and not hpcp.ERRORS
	# (Beside the link that it lies behind, too: that goes in the same move.)
	_linked(far, [('other/cur', 'rel/5')], ['other/rel/5/d/z'])
	hpcp.remove_moved_sources([str(far / 'root/cur/d/z'), str(far / 'root/cur')], [str(far / 'root/cur/d/z')], {str(far / 'root/cur'): []}, single_thread=True, remove_force=True)
	assert names(far / 'other') == ['rel/5/d/'] and not hpcp.ERRORS and hpcp._real_folder(str(far / 'root/rel/5') + os.sep) == str(far / 'root/rel/5')


def test_a_folder_that_this_host_shares_with_a_container_is_taken_by_the_name_given(tmp_path, monkeypatch, reset_hpcp_globals):
	# (docker run -v /srv:/srv -v data:/srv/app/data: by its real name the move took this host's files from below the volume, and a mirror left the volume's extras, exit code 0.)
	_linked(tmp_path, [('root', '.')], ['srv/app/f', 'srv/app/data/g', 'build/new'])
	there, asked = str(tmp_path / 'root/srv/app'), []
	assert hpcp._real_folder(there) == str(tmp_path / 'srv/app')
	monkeypatch.setattr(hpcp, '_of_other_mounts', lambda path: path.startswith(str(tmp_path / 'root')))
	assert hpcp._real_folder(there) == there
	assert _hpcp(str(tmp_path / 'build') + os.sep, dest_paths=[there + os.sep], remove_extra=True, remove_force=True) == 241 and names(tmp_path / 'srv/app') == ['data/g', 'f']
	items = hpcp._items_below
	monkeypatch.setattr(hpcp, '_items_below', lambda pairs, tops: asked.extend(top[0] for top in tops.values()) or items(pairs, tops))
	hpcp.remove_moved_sources([there], [there + '/f', there + '/data/g'], {}, single_thread=True, remove_force=True)
	assert asked == [there] and not (tmp_path / 'srv/app').exists()


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='/proc')
def test_the_mounts_of_another_process_are_told_by_its_namespace(tmp_path, monkeypatch):
	# (By a link of this host too: a move through `way` took this host's files from below the volume, exit code 0, and a mirror was not refused.)
	root = '/proc/%d/root' % os.getpid()
	_linked(tmp_path, [('way', root), ('pid', os.path.dirname(root)), ('d/up', '../way/tmp'), ('x', 'x'), ('my/proc/7/l', 'f')], ['my/proc/7/f'])  # (a folder of one's own that is named so)
	monkeypatch.chdir(str(tmp_path))
	there, here = [root + '/srv', str(tmp_path / 'way/srv'), 'way', 'd/up/f', 'pid/root/srv'], ['/srv', 'x', 'd', 'no/f', 'my/proc/7/l']
	assert not any(map(hpcp._of_other_mounts, there + here + ['/proc/self/root/srv'])) and hpcp._real_folder('way/tmp', '-rme') == os.path.realpath('/tmp')
	real = hpcp._identity_or_none
	monkeypatch.setattr(hpcp, '_identity_or_none', lambda path: (4, 1) if path == '/proc/%d/ns/mnt' % os.getpid() else real(path))
	assert all(map(hpcp._of_other_mounts, there)) and not any(map(hpcp._of_other_mounts, here))
	assert hpcp._real_folder('way/tmp') == root + '/tmp'
	with pytest.raises(RuntimeError, match='takes no -rme'):
		hpcp._real_folder('way/tmp', '-rme')


def test_a_mirror_a_clean_a_patch_and_two_dots_after_a_link_are_refused_in_another_process_s_root(far):
	# (Each removed or changed this host's files of the same paths, with exit code 0, and left those there.)
	_linked(far, [('other/cur', 'app/sub'), ('cur', 'app/sub'), ('way', 'root')], [top + name for top in ('', 'other/') for name in ('app/old', 'app/sub/x', 'app/f')] + ['build/new', 'base/old'])
	build, there = str(far / 'build') + os.sep, os.path.join(str(far / 'root/app'), '')
	assert _hpcp(there, target_file_list=str(far / 'L')) == 0, hpcp.ERRORS
	_linked(far, [], ['app/extra', 'other/app/extra'])
	before = names(far / 'app'), names(far / 'app/sub'), names(far / 'other/app'), names(far / 'other/app/sub')
	for dest in ('root/app', 'root/cur', 'way/app', 'root/new'):
		assert _hpcp(build, dest_paths=[str(far / dest) + os.sep], remove_extra=True, remove_force=True) == 241, dest
	assert _hpcp(there, target_file_list=str(far / 'L'), remove_extra=True, remove_force=True) == 241
	_patch_from(hpcp, far / 'build', far / 'base', [far / 'vol'])
	with pytest.raises(RuntimeError, match='takes no patch'):
		hpcp.apply_patch_tree([str(far / 'vol')], there, force=True)
	climbs = os.path.join(str(far / 'root/cur'), os.pardir, 'f')
	assert _hpcp(climbs, remove=True, remove_force=True) == _hpcp(climbs, dest_paths=[str(far / 'out') + os.sep]) == 241
	assert before == (names(far / 'app'), names(far / 'app/sub'), names(far / 'other/app'), names(far / 'other/app/sub')) and not (far / 'out/f').exists()


def test_what_a_link_leads_to_above_a_destination_in_another_process_s_root_is_brought_there(far):
	# (-lt wrote it at that path of this host, and the run named the link as leading nowhere, 162.)
	_linked(far, [('s/tree/a/link', '../../lib/f')], ['s/lib/f'])
	(far / 'other/lt').mkdir()
	assert _hpcp(str(far / 's/tree') + os.sep, dest_paths=[str(far / 'root/lt/deep') + os.sep], link_tracking=True) == 0, hpcp.ERRORS
	assert (far / 'other/lt/lib/f').is_file() and not (far / 'lt').exists()


def test_what_a_link_of_another_process_s_root_leads_to_is_read_there(far):
	# (By realpath's name of its folder that is this host's file of the same path.)
	_linked(far, [('other/src/a', '../lib/x')], ['other/lib/x', 'lib/x'])
	(far / 'out/lib').mkdir(parents=True)
	assert hpcp.hpcp([str(far / 'root/src') + os.sep], dest_paths=[str(far / 'out/s') + os.sep], link_tracking=True, max_workers=4) == 0, hpcp.ERRORS
	assert (far / 'out/lib/x').read_text() == 'other/lib/x'


def test_a_folder_of_another_process_s_root_is_a_destination_of_its_own(far):
	# (It was taken for the same folder as this host's by that path, and dropped: nothing spilled over to it.)
	_linked(far, [], ['src/f'])
	(far / 'two').mkdir()
	(far / 'other/two').mkdir()
	dests = hpcp.get_dests([str(far / 'two') + os.sep, str(far / 'root/two') + os.sep], None, [], [], [str(far / 'src') + os.sep], [str(far / 'src') + os.sep])[0]
	assert len(dests) == 2, dests


def test_a_move_into_another_process_s_root_is_no_move_onto_itself(far):
	# (241: the source and the destination were taken for one place, by the text.)
	_linked(far, [], ['src/f'])
	(far / 'other/src').mkdir()
	assert _hpcp(str(far / 'src') + os.sep, dest_paths=[str(far / 'root/src') + os.sep], remove=True, remove_force=True) == 0, hpcp.ERRORS
	assert names(far / 'other/src') == ['f'] and not (far / 'src/f').exists()


def test_a_comparison_with_a_folder_of_another_process_s_root_leaves_nothing_of_the_source_out(far):
	# (By its text the destination lay in the source, so `sub` was left out of the comparison, and the copy brings it.)
	_linked(far, [], ['s/f', 's/sub/g'])
	(far / 'other/s/sub').mkdir(parents=True)
	assert _hpcp(str(far / 's') + os.sep, dest_paths=[str(far / 'root/s/sub') + os.sep], diff_file_list=str(far / 'rows')) == 0, hpcp.ERRORS
	assert sorted((row.op, row.path) for row in hpcp.read_changes(str(far / 'rows'))) == [('A', 'f'), ('A', 'sub/'), ('A', 'sub/g')]


def test_a_move_into_another_process_s_root_writes_that_folder_to_disk(far, monkeypatch):
	# (Before the sources went, this host's folder of the same path was written to disk, and the one moved into was not.)
	_linked(far, [], ['src/f'])
	(far / 'dst').mkdir()
	(far / 'other/dst').mkdir()
	synced, real = set(), os.fsync
	monkeypatch.setattr(os, 'fsync', lambda fd: synced.add(os.fstat(fd).st_ino) or real(fd))
	assert _hpcp(str(far / 'src') + os.sep, dest_paths=[str(far / 'root/dst') + os.sep], remove=True, remove_force=True) == 0, hpcp.ERRORS
	assert os.stat(str(far / 'other/dst')).st_ino in synced and os.stat(str(far / 'dst')).st_ino not in synced


def test_what_a_link_climbs_to_in_another_process_s_root_is_read_there(far):
	# (-lt brought this host's file of that path, with exit code 0, and a patch made of the folder held this host's.)
	for top in ('', 'other/'):
		_linked(far, [(top + 'app/cur', 'rel/5'), (top + 'app/rel/5/l', '../shared/f')], [top + 'app/rel/shared/f'])
	assert _hpcp(str(far / 'root/app/cur') + os.sep, dest_paths=[str(far / 'out/a') + os.sep], link_tracking=True) == 0, hpcp.ERRORS
	assert (far / 'out/shared/f').read_text() == 'other/app/rel/shared/f'
	assert hpcp.build_root_maps(str(far / 'root/app/cur'), str(far / 'out'), max_workers=1)[0]['l'] == str(far / 'root/app/rel/5/l')


def test_a_move_of_a_link_there_names_the_folder_there(far, capfd):
	# (It named this host's folder, and a move of that would have taken this host's files.)
	_linked(far, [('other/cur', 'app')], ['other/app/f'])
	assert _hpcp(str(far / 'root/cur') + os.sep, dest_paths=[str(far / 'out') + os.sep], remove=True, remove_force=True) == 212
	assert 'name that folder: %s/' % (far / 'root/app') in capfd.readouterr().err and (far / 'other/app/f').is_file()


def test_the_real_folder_of_any_other_path_is_what_realpath_says(tmp_path, monkeypatch):
	_linked(tmp_path, [('l', 'd/e'), ('d/up', '..'), ('dead', 'no/where'), ('x', 'x'), ('y', 'z/more'), ('z', 'y'), ('s', 'd/')], ['d/e/f'])
	monkeypatch.chdir(str(tmp_path))
	for path in ('l', 'l/', 'l/f', 'l/new/er', 'd/up/l/..', 'dead', 'dead/new', 'x', 'x/f', 'y', 'z', 's/e', 'no/../d', '.', '/', str(tmp_path / 'l') + '/../e/f'):
		assert hpcp._real_folder(path) == hpcp._real_folder(path, 'patch') == os.path.realpath(path), path


# ---- -lt: each file in its turn: what the links made and the files copied after it change is nothing to it (each tree as 10.12 leaves it)

@pytest.mark.parametrize('link,dest,more', [('../../sh/b2/x', 'sh/', []), ('../../sh/b2/x', 'shl/', [('shl', 'sh')]), ('../../alias/x', 'sh/', [('alias', 'sh/b2')])],
	ids=['in-the-destination', 'destination-typed-through-a-link', 'source-link-that-leads-in'])
def test_a_linked_file_is_read_before_a_later_link_takes_a_place_on_its_way(tmp_path, link, dest, more):
	# (Here one in the place of `sh/b2`, through which its source is reached: a copy that waited read another file's content, with exit code 0.)
	_linked(tmp_path, [('s/b2', 'app/c'), ('s/app/a3', link), ('sh/b2', '../out')] + more, ['out/x', 's/app/c/x'])
	rc, output = _pooled(['s', 's/', '-d', dest, '-lt', '-j', '4'], tmp_path)
	assert rc == 0 and (tmp_path / 'sh' / link[6:]).read_text() == 'out/x', (rc, output[-3000:])


@pytest.mark.parametrize('sources,dest,place,links,files', [(['s', 'u/t'], 'd/', 'd/d/new/x', [('s/0', '../new/x'), ('s/a', '../d/new/x'), ('u/t/b', '../new/x')], ['new/x', 'u/new/x']),
	(['s', 'u/t'], 'way/', 'd/d/new/x', [('s/0', '../new/x'), ('s/a', '../d/new/x'), ('u/t/b', '../new/x'), ('way', 'd')], ['new/x', 'u/new/x']),
	(['p/s', 'v/u/t'], 'o/d/', 'o/o/new/x', [('p/s/0', '../../new/x'), ('p/s/a', '../../o/new/x'), ('v/u/t/b', '../../new/x')], ['new/x', 'v/new/x'])],
	ids=['in-the-destination', 'destination-typed-through-a-link', 'above-the-destination'])
def test_a_linked_file_is_copied_before_a_later_one_goes_over_it(tmp_path, sources, dest, place, links, files):
	# (`s/a` leads to the place that `s/0` brings, and `u/t/b` brings another file there: a copy that waited had the later one's content, with exit code 0.)
	(tmp_path / place).parent.mkdir(parents=True)
	(tmp_path / 'o/d').mkdir(parents=True, exist_ok=True)
	_linked(tmp_path, links, files)
	rc, output = _pooled(sources + ['-d', dest, '-lt', '-j', '4'], tmp_path)
	assert rc == 0 and (tmp_path / place).read_text() == 'new/x', (rc, output[-3000:])


def test_two_links_that_spell_one_folder_two_ways_both_get_their_file(tmp_path):
	# (`LIB` -> `lib` beside `lib`: out/LIB/x has to be there too.)
	skip_unless_apart(tmp_path, ('lib', 'LIB'))
	_linked(tmp_path, [('w/LIB', 'lib'), ('w/app/p/a', '../../lib/x'), ('w/app/q/b', '../../LIB/x')], ['w/lib/x'])
	rc, output = _pooled(['w/app/', '-d', 'out/app/', '-lt', '-j', '4'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/app/q/b').read_text() == 'w/lib/x', (rc, output[-3000:])


@pytest.mark.parametrize('more, code', [([], 162), (['-rm', '-rf'], 212), (['-rme', '-rf'], 212)], ids=['copy', 'move', 'mirror'])
def test_a_link_whose_copy_leads_to_its_own_place_is_an_error(tmp_path, more, code):
	# (The file takes the place, and the link cannot: a copy that waited went over the link, with exit code 0, and a mirror cleaned.)
	_linked(tmp_path, [('u/t/y', '../../d/t/y')], ['d/t/y', 'o/d/extra'])
	rc, output = _pooled(['u/t', '-d', 'o/d/', '-lt', '-j', '4'] + more, tmp_path)
	assert rc == code and (tmp_path / 'o/d/t/y').read_text() == 'd/t/y' and os.path.islink(str(tmp_path / 'u/t/y')) and (tmp_path / 'o/d/extra').exists(), (rc, output[-3000:])


@pytest.mark.parametrize('there', [[], ['rel/shared/lib-4/x']], ids=['new', 'there'])
def test_a_linked_file_lands_where_its_link_leads_when_its_turn_comes(tmp_path, there):
	# (A release whose `lib` leads to other libraries than the one that is there: the tool's file goes in by the old `lib`, then that link is made anew. A copy that waited
	# went in by the new one, over a good file, with exit code 0, or a folder took the link's place, 162.)
	_linked(tmp_path, [('src/current', 'r4'), ('src/r4/lib', '../shared/lib-4'), ('src/r4/bin/tool', '../../current/lib/x'), ('rel/current', 'r5'), ('rel/r5/lib', '../shared/lib-3')],
		['src/r4/readme', 'src/shared/lib-4/x', 'rel/shared/lib-3/z'] + there)
	rc, output = _pooled(['src/r4/', '-d', 'rel/r5/', '-lt', '-j', '4'], tmp_path)
	assert rc == 0 and os.readlink(str(tmp_path / 'rel/r5/lib')) == '../shared/lib-4' and (tmp_path / 'rel/r5/bin/tool').is_file(), (rc, output[-3000:])
	assert (tmp_path / 'rel/shared/lib-4/x').read_text() == (there or ['src/shared/lib-4/x'])[0] and (tmp_path / 'rel/shared/lib-3/x').read_text() == 'src/shared/lib-4/x'
