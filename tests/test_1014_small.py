'''hpcp 10.14: every small plain file is copied without a cp, and comes out as cp makes it. (What such a file is, and what falls back to cp: test_1013.py, with -lt and without.)'''
import errno
import os
import stat
import struct
import subprocess
import sys
import types

import pytest

import hpcp
from test_1013 import NOBODY, _acl, _cps, _some, _told
from test_landings import HPCP

pytestmark = pytest.mark.skipif(not hpcp._PATH_FDS, reason='where cp writes a file that hpcp holds')
WHEN = (1111111111123456789, 1222222222987654321)


@pytest.fixture
def copied(tmp_path, monkeypatch, reset_hpcp_globals):
	'''Copies a source: copied(source, place) says its errors, copied.cps the cps that were started for it.'''
	if hpcp._held_route() != 'c':
		pytest.skip('where cp empties a file that hpcp holds')
	(tmp_path / 'out').mkdir()
	def copy(source, place):
		return hpcp.copy_file(str(source), [str(place)]) and list(hpcp.ERRORS)
	copy.cps = _cps(monkeypatch)
	return copy


@pytest.mark.parametrize('words', [[], ['-s'], ['-j', '3'], ['-co'], ['-rm', '-rf'], ['-sfl'], ['-d', 'out2/'], ['-wb'], ['-S'], ['-nds'], ['-lt']], ids=' '.join)
def test_no_cp_is_started_for_small_files(tmp_path, words):
	# (Its version and how it writes a held file are asked for once.)
	if hpcp._held_route() != 'c':
		pytest.skip('where cp empties a file that hpcp holds')
	cp = tmp_path / 'cp'
	cp.write_text('#!/bin/sh\necho "$*" >> "%s"\nexec "%s" "$@"\n' % (tmp_path / 'asked', hpcp._bin('cp')))
	cp.chmod(0o755)
	names = ['src/%d' % n for n in range(8)] + ['src/a/%d' % n for n in range(8)]
	(tmp_path / 'src/a').mkdir(parents=True)
	for n, name in enumerate(names):
		_some(str(tmp_path / name), 4000 * n)
		os.utime(str(tmp_path / name), ns=WHEN)
	texts = {name: (tmp_path / name).read_bytes() for name in names}
	given = ['src']
	if words == ['-sfl']:
		(tmp_path / 'list').write_text('\n'.join(names) + '\n')
		given = ['-sfl', 'list']
	p = subprocess.run([sys.executable, HPCP] + given + ['-d', 'out/'] + ([] if words == ['-sfl'] else words), cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
		stdin=subprocess.DEVNULL, timeout=120, env=dict(os.environ, CP_PATH=str(cp)))
	assert p.returncode == 0, p.stdout[-2000:]
	assert {name: (tmp_path / 'out' / name).read_bytes() for name in names} == texts and b'Total files copied:     16\n' in p.stdout
	assert '-co' in words or all(os.stat(str(tmp_path / 'out' / name)).st_mtime_ns == WHEN[1] for name in names)
	asked = (tmp_path / 'asked').read_text().splitlines()
	assert [line for line in asked if line != '--version' and 'hpcp-held-probe' not in line] == [], asked


def test_a_small_file_under_co_is_made_as_cp_makes_it(tmp_path, monkeypatch, copied):
	monkeypatch.setattr(hpcp, 'CONTENT_ONLY', True)
	for mode in (0o644, 0o444, 0o755, 0o4755, 0o600):
		source = tmp_path / ('%o' % mode)
		_some(str(source))
		os.chmod(str(source), mode)
		os.utime(str(source), ns=WHEN)
		subprocess.check_call(['cp', '-f', str(source), str(tmp_path / 'by-cp')])
		assert copied(source, tmp_path / 'out' / source.name) == [] and not copied.cps
		ours, cps = os.stat(str(tmp_path / 'out' / source.name)), os.stat(str(tmp_path / 'by-cp'))
		assert stat.S_IMODE(ours.st_mode) == stat.S_IMODE(cps.st_mode) & 0o777 and ours.st_mtime_ns > WHEN[1] and (tmp_path / 'out' / source.name).read_bytes() == source.read_bytes()
		os.unlink(str(tmp_path / 'by-cp'))


@pytest.mark.parametrize('zeros', [0, 511, 5000])
def test_a_small_file_where_holes_are_asked_for(tmp_path, monkeypatch, copied, zeros):
	# (Also each file that takes less room than its size, as on a filesystem that compresses. One that cp is left to copy keeps its read time.)
	monkeypatch.setattr(hpcp, 'MAKE_HOLES', True)
	source = tmp_path / 's'
	source.write_bytes(b'x' * 4096 + bytes(zeros) + b'y' * 9000)
	os.utime(str(source), ns=WHEN)
	assert copied(source, tmp_path / 'out/f') == [] and bool(copied.cps) is (zeros == 5000)
	st = os.stat(str(tmp_path / 'out/f'))
	assert (st.st_atime_ns, st.st_mtime_ns) == WHEN and (tmp_path / 'out/f').read_bytes() == source.read_bytes()


def test_another_user_s_file_where_holes_are_asked_for_needs_no_cp(tmp_path, monkeypatch, copied):
	# (O_NOATIME is the owner's alone: asked for another user's file the open fails, and every such file went to cp.)
	monkeypatch.setattr(hpcp, 'MAKE_HOLES', True)
	real, source = os.open, tmp_path / 's'
	_some(str(source))
	other = os.stat(str(source)).st_uid + 1
	def refused(path, flags, *a, **k):
		if flags & os.O_NOATIME:
			raise PermissionError(errno.EPERM, 'Operation not permitted')
		return real(path, flags, *a, **k)
	monkeypatch.setattr(os, 'geteuid', lambda: other)
	monkeypatch.setattr(os, 'open', refused)
	assert copied(source, tmp_path / 'out/f') == [] and not copied.cps, copied.cps
	assert (tmp_path / 'out/f').read_bytes() == source.read_bytes()


@pytest.mark.parametrize('how', ['part', 'whole'])
def test_a_killed_copy_of_a_small_file_is_copied_again(tmp_path, how):
	# (SIGKILL in the middle of its write, or right after it: what is there does not have its source's time.)
	(tmp_path / 'src').mkdir()
	for n in range(4):
		_some(str(tmp_path / 'src' / str(n)), 6000 + n)
		os.utime(str(tmp_path / 'src' / str(n)), ns=WHEN)
	die = '''import fcntl, os
def none(*a):
	raise OSError(95, "no clone")
fcntl.ioctl, write = none, os.write
def half(fd, data):
	if len(data) != 6002:
		return write(fd, data)
	write(fd, data[:3000] if HOW == "part" else data)
	os.kill(os.getpid(), 9)
os.write = half'''
	code = 'import sys; sys.path.insert(0, %r); import hpcp; hpcp._held_route(); exec(%r, {"HOW": %r}); sys.argv[0] = "hpcp"; hpcp.main()' % (os.path.dirname(HPCP), die, how)
	if hpcp._held_route() != 'c':
		pytest.skip('where cp empties a file that hpcp holds')
	assert subprocess.run([sys.executable, '-c', code, 'src', '-d', 'out/', '-s'], cwd=str(tmp_path), stdout=subprocess.PIPE, timeout=120).returncode == -9
	left = tmp_path / 'out/src/2'
	assert left.stat().st_size == (3000 if how == 'part' else 6002) and left.stat().st_mtime_ns != WHEN[1]
	p = subprocess.run([sys.executable, HPCP, 'src', '-d', 'out/', '-s'], cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
	assert p.returncode == 0, p.stdout[-2000:]
	assert all((tmp_path / 'out/src' / str(n)).read_bytes() == (tmp_path / 'src' / str(n)).read_bytes() and os.stat(str(tmp_path / 'out/src' / str(n))).st_mtime_ns == WHEN[1] for n in range(4))



# ---- over an old copy

@pytest.mark.parametrize('old', ['longer', 'shorter', 'empty', 'mode', 'xattr', 'acl', 'read-only'])
@pytest.mark.parametrize('new', ['plain', 'nothing', 'xattr'])
def test_a_small_file_is_written_over_an_old_copy_as_by_cp(tmp_path, copied, old, new):
	source, places = tmp_path / 's', [tmp_path / 'out/f', tmp_path / 'by-cp']
	_some(str(source), 0 if new == 'nothing' else 5000)
	try:
		if new == 'xattr':
			os.setxattr(str(source), 'user.x', b'1')
		for place in places:
			_some(str(place), {'longer': 9000, 'empty': 0}.get(old, 300))
			if old == 'xattr':
				os.setxattr(str(place), 'user.old', b'1')
			elif old == 'acl':
				os.setxattr(str(place), 'system.posix_acl_access', _acl((1, 6, NOBODY), (2, 4, 12345), (4, 4, NOBODY), (16, 4, NOBODY), (32, 0, NOBODY)))
			elif old in ('mode', 'read-only'):
				os.chmod(str(place), 0o777 if old == 'mode' else 0o444)
	except OSError as e:
		pytest.skip('no such file here: %s' % e)
	os.chmod(str(source), 0o640)
	os.utime(str(source), ns=WHEN)
	inode = os.stat(str(places[0])).st_ino
	subprocess.check_call(['cp', '-af', str(source), str(places[1])])
	for name in set(os.listxattr(str(places[1]))) - set(os.listxattr(str(source))):
		os.removexattr(str(places[1]), name)  # (hpcp takes away what the source does not have)
	os.utime(str(source), ns=WHEN)
	assert copied(source, places[0]) == [] and bool(copied.cps) is (new == 'xattr'), copied.cps
	assert _told(places[0]) == _told(places[1]) and (os.stat(str(places[0])).st_ino == inode) is (old != 'read-only' or os.geteuid() == 0)  # (root writes a read-only one in place, as cp does)


@pytest.mark.parametrize('why', ['itself', 'another-s', 'full'])
def test_an_old_copy_that_is_cp_s_to_write(tmp_path, monkeypatch, copied, why):
	# (The source itself, by a way that the checks before the copy do not see (a bind mount): cp says so, and it stays as it is. One of another owner: cp narrows its mode first.)
	source, place = tmp_path / 's', tmp_path / 'out/f'
	_some(str(source), 5000)
	_some(str(place), 6000)
	command = ['cp', '-afL', '/proc/self/fd/9']
	fd, src_fd = os.open(str(source if why == 'itself' else place), os.O_WRONLY), os.open(str(source), os.O_PATH)
	try:
		fst = os.fstat(fd)
		if why == 'another-s':
			fst = types.SimpleNamespace(**{name: getattr(fst, name) for name in ('st_dev', 'st_ino', 'st_size', 'st_gid')}, st_uid=fst.st_uid + 1)
		elif why == 'full':
			import fcntl
			def full(*a):
				raise OSError(errno.ENOSPC, 'No space left on device')
			monkeypatch.setattr(os, 'write', full)
			monkeypatch.setattr(fcntl, 'ioctl', full)
		assert hpcp._copied_here(command, src_fd, fd, fst, str(tmp_path / 'out'), False) is False
	finally:
		os.close(fd)
		os.close(src_fd)
	assert source.stat().st_size == 5000 and place.stat().st_size == (0 if why == 'full' else 6000)


@pytest.mark.parametrize('kind', ['small', 'large', 'xattr', 'no-cp'])
@pytest.mark.parametrize('mode', [0o4755, 0o2755, 0o1755])
def test_an_old_copy_loses_its_set_id_and_sticky_bits_before_it_is_written(tmp_path, monkeypatch, copied, kind, mode):
	# (Its source has none, and the copy has none from before anything is written there. Looked at as the file is emptied, here or by cp.)
	source, place, seen, empty, run_command = tmp_path / 's', tmp_path / 'out/f', [], os.ftruncate, hpcp.run_command_in_multicmd_with_path_check
	_some(str(source), 5000 if kind in ('small', 'xattr') else (1 << 20) + 1)
	_some(str(place), 300)
	if kind == 'xattr':
		try:
			os.setxattr(str(source), 'user.x', b'1')
		except OSError as e:
			pytest.skip('no xattrs here: %s' % e)
	os.chmod(str(source), 0o755)
	os.chmod(str(place), mode)
	if stat.S_IMODE(os.stat(str(place)).st_mode) != mode:
		pytest.skip('the bit does not stay here')
	def looked(call):
		def first(*a, **k):
			seen.append(stat.S_IMODE(os.stat(str(place)).st_mode))
			if kind == 'no-cp':
				raise RuntimeError('cp cannot be started')
			return call(*a, **k)
		return first
	monkeypatch.setattr(os, 'ftruncate', looked(empty))
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', looked(run_command))
	assert bool(copied(source, place)) is (kind == 'no-cp') and set(seen) == {0o755}, seen
	# (One that nothing was written over stays, as ever.)
	assert stat.S_IMODE(os.stat(str(place)).st_mode) == 0o755 and place.stat().st_size == (300 if kind == 'no-cp' else source.stat().st_size)


# ---- the xattr that a network filesystem gives each of its files

def _nfs4_acl(*entries):
	return struct.pack('>I', len(entries)) + b''.join(struct.pack('>IIII', 0, flag, mask, len(who)) + who + bytes(-len(who) % 4) for flag, mask, who in entries)


OWNER, GROUP, EVERYONE = (0, 0x16018f, b'OWNER@'), (0x40, 0x120089, b'GROUP@'), (0, 0x120089, b'EVERYONE@')


@pytest.mark.parametrize('name, value, there, by_cp', [
	('lustre.lov', b'layout', errno.ENOTSUP, False), ('lustre.lov', b'layout', errno.ENODATA, True),
	('system.nfs4_acl', _nfs4_acl(OWNER, GROUP, EVERYONE), errno.ENOTSUP, False), ('system.nfs4_acl', _nfs4_acl(OWNER, GROUP, EVERYONE), errno.ENODATA, True),
	('system.nfs4_acl', _nfs4_acl(OWNER, (0, 0x120089, b'bob@example.org'), GROUP, EVERYONE), errno.ENOTSUP, True), ('system.nfs4_acl', _nfs4_acl(OWNER, OWNER, EVERYONE), errno.ENOTSUP, True),
	('system.posix_acl_access', b'acl', errno.ENOTSUP, True), ('user.x', b'1', errno.ENOTSUP, False)],
	ids=['lustre-elsewhere', 'lustre-to-lustre', 'nfs4-elsewhere', 'nfs4-to-nfs4', 'a-user', 'odd', 'posix-acl', 'user'])
def test_what_the_copy_s_filesystem_has_no_place_for_needs_no_cp(tmp_path, monkeypatch, copied, name, value, there, by_cp):
	# (cp -a leaves it out without a word, 8.22 to 9.12, run with a source that lists it. But cp 9.7 and later fail where an NFSv4 ACL says more than a mode.)
	listed, get, source = os.listxattr, os.getxattr, tmp_path / 's'
	of_source = lambda path: os.path.realpath('/proc/self/fd/%d' % path if path.__class__ is int else path) == str(source)
	def got(path, asked, **how):
		if asked != name:
			return get(path, asked, **how)
		if of_source(path):
			return value
		raise OSError(there, os.strerror(there))
	_some(str(source))
	monkeypatch.setattr(os, 'listxattr', lambda path, **how: listed(path, **how) + [name] * of_source(path))
	monkeypatch.setattr(os, 'getxattr', got)
	assert copied(source, tmp_path / 'out/f') == [] and bool(copied.cps) is by_cp
	assert (tmp_path / 'out/f').read_bytes() == source.read_bytes()


# ---- the jobs of a pool

def test_no_job_of_a_pool_is_longer_than_half_a_worker_s_share_of_what_is_left(tmp_path, monkeypatch, reset_hpcp_globals):
	# (Jobs grew as long as they came back fast, also where many came back at once: at 10 ms a file the last ones went on for seconds while the other workers had none.)
	(tmp_path / 'src').mkdir()
	files = [str(tmp_path / 'src' / ('%04d' % n)) for n in range(800)]
	for file in files:
		open(file, 'w').close()
	given, submit = [], hpcp._submit_task
	def submitted(executor, func, jobs, *args):
		given.append(len(jobs))
		return submit(executor, func, jobs, *args)
	monkeypatch.setattr(hpcp, '_submit_task', submitted)
	hpcp.copy_file_list_parallel_batch([(str(tmp_path / 'src'), [str(tmp_path / 'out')], files)], 2, files_per_job=700, total_item_count=len(files))
	assert sum(given) == len(files) == len(os.listdir(str(tmp_path / 'out')))
	assert given[0] > 100 and all(size <= max(1, (800 - sum(given[:n])) / 4 * 1.1 + 1) for n, size in enumerate(given)), given
