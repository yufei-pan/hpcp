'''hpcp 10.14: every small plain file is copied without a cp, and comes out as cp makes it. (What such a file is, and what falls back to cp: test_1013.py, with -lt and without.)'''
import os
import stat
import subprocess
import sys

import pytest

import hpcp
from test_1013 import _cps, _some, _told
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
