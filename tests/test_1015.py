'''hpcp 10.15: what 10.14 left.'''
import errno
import fnmatch
import glob
import os
import shutil
import stat
import subprocess
import sys

import pytest

import hpcp
from conftest import same_name, skip_unless_apart
from test_1006_names import names, utf8_names
from test_1010x import _linked
from test_1013 import _pooled, far  # noqa: F401 (a fixture)
from test_landings import run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')


# ---- -lt: links that lead back: what the run itself has put into a folder is no source

_BACK = {  # (sources, destination, links, files, what is below out then)
	# (a link into a folder where another one leads to the destination)
	'to-the-destination': (['app/'], 'out/new/', [('app/m', '../out/t'), ('out/t/l', '../new')], ['app/f', 'out/t/g'], ['new/f', 'new/m', 'out/new/', 'out/t/g', 'out/t/l', 't/g', 't/l']),
	# (what the run has made, reached by the name of a link)
	'through-a-link': (['s/', 'sh'], 'out/new/', [('s/all', '../out/t'), ('s/cur', '../out'), ('s/app/m', '../cur/new'), ('out/t/up', '../../s/app'), ('sh/m', '../out/t')], ['out/h', 'sh/f'],
		['h', 'new/all', 'new/app/m', 'new/cur', 'new/out/t/up', 'new/s/app/m', 'new/s/cur/new/', 'new/sh/f', 'new/sh/m', 'out/h', 'out/new/', 'out/t/up', 's/app/m', 's/cur/new/', 't/up']),
	# (links that lead to each other's folders, some of which hold the destination)
	'from-one-to-the-next': (['s/'], 'sh/v/', [('s/a/l', '../../out/t'), ('out/t/cur', '..'), ('out/t/l', '../../s/a'), ('out/new/m', '../../sh/v'), ('sh/v/all', '../../out'), ('sh/up', '../out/t')],
		['s/f', 'out/h'], ['h', 'new/m', 't/cur', 't/l']),
}

@pytest.mark.parametrize('how', [['-s'], ['-j', '4'], ['-nds']], ids=['serial', 'pool', 'nds'])
@pytest.mark.parametrize('tree', sorted(_BACK))
def test_links_that_lead_back_end(tmp_path, tree, how):
	# (Each turn brought the same folders again, one folder deeper: until the names were too long, the disk was full or somebody stopped it.)
	sources, dest, links, files, there = _BACK[tree]
	_linked(tmp_path, links, files)
	(tmp_path / dest).mkdir(parents=True, exist_ok=True)
	for _ in range(2):
		rc, output = run(sources + ['-d', dest, '-lt'] + how, tmp_path, timeout=60)  # (20 was short on a loaded machine)
		assert rc == 0, output[-2000:]
		assert names(tmp_path / 'out') == there, output[-2000:]
	assert not [path for path, folders, files in os.walk(str(tmp_path)) for name in folders + files if os.path.islink(os.path.join(path, name)) and not os.path.exists(os.path.join(path, name))]


@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
def test_a_linked_folder_comes_as_it_was_when_the_run_began(tmp_path, how):
	# (With all that the destination in it held then, and without what the run has put there: 10.14 brought `out/new/app` along, into itself.)
	_linked(tmp_path, [('app/all', '../out')], ['app/f', 'out/data', 'out/new/old/g', 'out/new/kept'])
	rc, output = run(['app', '-d', 'out/new/', '-lt'] + how, tmp_path)
	assert rc == 0 and names(tmp_path / 'out/new') == ['app/all', 'app/f', 'kept', 'old/g', 'out/data', 'out/new/kept', 'out/new/old/g'], output[-2000:]


def test_a_link_to_a_folder_that_the_run_has_made_is_as_dead_as_it_was(tmp_path):
	# (`app/l` led nowhere when the run began, and a file that it names comes all the same, as in 10.14.)
	_linked(tmp_path, [('app/k', '../sh'), ('app/l', '../out/sh'), ('app/m', '../out/sh/f')], ['sh/f'])
	rc, output = run(['app', '-d', 'out/', '-lt', '-s'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['app/k', 'app/l', 'app/m', 'out/sh/f', 'sh/f'], output[-2000:]
	assert b"linked by '%s', was not there before this run" % os.fsencode(str(tmp_path / 'app/l')) in output, output[-2000:]


# ---- -lt: a name that a listing has otherwise than it is typed, or not at all, was there all along

# What a Mac's volume or a server does with a listing, which a stand-in for os.listdir does here. Each: the file behind the link, what the link says, the source, what the
# listing makes of a name, which names it shows.
_LISTS = 'import os, unicodedata; _listed = os.listdir; os.listdir = lambda *path: [%s for name in _listed(*path) if %s]'
_SPELT = {
	'other-case': ('Shared/f', '../Shared', 'app', "name.replace('Shared', 'shared')", 'True'),
	'typed-so': ('proj/shared/f', '../shared', 'proj/app', "name.replace('proj', 'Proj')", 'True'),
	'accent': ('caf\u00e9/f', '../caf\u00e9', 'app', "unicodedata.normalize('NFD', name)", 'True'),
	'snapshot': ('.snapshot/shared/f', '../shared', '.snapshot/app', 'name', "name != '.snapshot'"),
	'zfs': ('.zfs/shared/f', '../shared', '.zfs/app', 'name', "name != '.zfs'"),
}

@pytest.mark.parametrize('how', ['-s', '-nds'])
@pytest.mark.parametrize('case', [pytest.param(case, marks=utf8_names if case == 'accent' else ()) for case in sorted(_SPELT)])
def test_a_folder_listed_otherwise_than_it_is_typed_is_not_new(tmp_path, case, how):
	# (10.15 before the fix took it for one that the run had made: the link stayed dead, exit code 0.)
	file, text, source, lists, shows = _SPELT[case]
	_linked(tmp_path, [(source + '/l', text)], [file])
	rc, output = _pooled([source, '-d', 'out/', '-lt', how], tmp_path, first=_LISTS % (lists, shows))
	assert rc == 0 and b'was not there before this run' not in output, output[-2000:]
	assert (tmp_path / 'out' / os.path.basename(source) / 'l/f').read_text() == file


def test_what_was_there_is_not_taken_for_new(tmp_path):
	# (`/` lies in no folder that lists it: with a destination right below it, `-d /backup/`, or a chain of new folders, each linked folder was left out as new, its link
	# dead, exit code 0. A name that is not listed as it is typed is not new either.)
	_linked(tmp_path, [], ['shared/f'])
	top, had = os.path.realpath(str(tmp_path)), {}
	hpcp._note_names('/not there before this test/x/y/', had)
	hpcp._note_names(os.path.join(top, 'made'), had)
	(tmp_path / 'made').mkdir()
	assert sorted(folder for folder in had if had[folder] is not None) == ['/', top]
	assert [hpcp._is_new(top + name, had, {}) for name in ('', '/shared/f', '/SHARED', '/made', '/made/x')] == [False, False, False, True, True]


def test_a_folder_is_listed_once_for_the_links_that_lead_into_it(tmp_path, monkeypatch, reset_hpcp_globals):
	# (Links of the source into the destination, to what the run has made there: each listed all of it, and 4,000 of them took 8 s where 10.14 took 1.3.)
	monkeypatch.chdir(tmp_path)
	_linked(tmp_path, [('app/l%d' % number, '../out/d%d' % number) for number in range(8)], ['app/d%d/f' % number for number in range(8)])
	(tmp_path / 'out').mkdir()
	names_in, asked = hpcp._names_in, []
	monkeypatch.setattr(hpcp, '_names_in', lambda folder: asked.append(folder) or names_in(folder))
	assert hpcp.hpcp(['app/'], ['out/'], link_tracking=True, single_thread=True) == 0, hpcp.ERRORS
	assert asked == [os.path.realpath(str(tmp_path / 'out'))]


def test_a_link_costs_no_look_at_each_folder_that_was_noted(tmp_path):
	# (9,000 links, three into each of 3,000 folders: every one went through all the folders noted so far.)
	class Noted(dict):
		def items(self):
			raise AssertionError('gone through')
		__iter__ = items
	_linked(tmp_path, [], ['f'])
	path = os.path.realpath(str(tmp_path / 'f'))
	assert hpcp._new_below(path, path, Noted({os.path.dirname(path): set()}), [None]) == []


def test_names_to_leave_out_are_looked_up_not_tried_in_turn(monkeypatch):
	# (-lt leaves out each new name: as 100,000 parts of one expression, each path was tried against them all, for minutes.)
	translate, asked = fnmatch.translate, []
	monkeypatch.setattr(fnmatch, 'translate', lambda pattern: asked.append(pattern) or translate(pattern))
	left_out = frozenset(glob.escape('/d/f[%d]*' % number) for number in range(100)) | {'*/x*', '/d/keep/'}
	assert hpcp.is_excluded('/d/f[7]*', left_out) and hpcp.is_excluded('/a/xy', left_out) and not hpcp.is_excluded('/d/f[7]*2', left_out)
	assert hpcp.is_excluded('/d/keep', left_out, directory=True) and not hpcp.is_excluded('/d/keep', left_out)
	assert asked == ['*/x*']


# ---- -lt: Foo and foo of a linked folder, where the destination takes the two for one name: at each run, not only at the first

FOLDS = 'hpcp._ask_names = lambda directory, names: ({name: names[0] for name in names}, {}); hpcp._takes_either_case = lambda path: True'

@pytest.mark.parametrize('how', [['-s'], ['-j', '4'], ['-rm', '-rf']], ids=['serial', 'pool', 'move'])
def test_two_names_of_a_linked_folder_are_a_clash_at_each_run(tmp_path, how):
	# (Stand-in for a volume that folds case. The second run ended with 0 and said nothing, and `foo` was still not there.)
	skip_unless_apart(tmp_path, ('Foo', 'foo'))
	_linked(tmp_path, [('app/all', '../sw'), ('app/more', '../sw')], ['app/own', 'sw/Foo', 'sw/foo', 'sw/x/g'])
	for _ in range(3):
		rc, output = _pooled(['app', '-d', 'out/', '-lt'] + how, tmp_path, first=FOLDS)
		assert rc == 213 and output.count(b'\nDestination clash: ') == 1, output[-2000:]
		assert names(tmp_path / 'out/sw') == ['Foo', 'x/g'] and (tmp_path / 'app/own').is_file()


def test_a_folder_is_asked_for_by_its_name_in_the_other_case(tmp_path, monkeypatch):
	_linked(tmp_path, [], ['Rel/2026/f'])
	folds = same_name(tmp_path, 'Rel', 'rEL')
	assert [hpcp._takes_either_case(str(tmp_path / name)) for name in ('Rel', 'Rel/2026')] == [folds, folds] and not hpcp._takes_either_case('/')
	monkeypatch.setattr(hpcp, '_path_identity', lambda path: path.lower())
	assert hpcp._takes_either_case(str(tmp_path / 'Rel')) and hpcp._takes_either_case(str(tmp_path / 'Rel/2026'))


@pytest.mark.root
@pytest.mark.loop
@pytest.mark.skipif(not sys.platform.startswith('linux') or os.geteuid() != 0, reason='needs root to mount an image (a VM)')
def test_on_a_volume_that_folds_case_each_run_says_the_clash(tmp_path):
	mkfs = shutil.which('mkfs.ext4') or shutil.which('/usr/sbin/mkfs.ext4') or shutil.which('/sbin/mkfs.ext4')
	if not mkfs:
		pytest.skip('needs mkfs.ext4')
	_linked(tmp_path, [('app/all', '../sw')], ['sw/Foo', 'sw/foo', 'image'])
	os.truncate(str(tmp_path / 'image'), 32 << 20)
	(tmp_path / 'volume').mkdir()
	quiet = {'stdout': subprocess.PIPE, 'stderr': subprocess.STDOUT}
	if (subprocess.run([mkfs, '-O', 'casefold', str(tmp_path / 'image')], **quiet).returncode or
			subprocess.run(['mount', '-o', 'loop', str(tmp_path / 'image'), str(tmp_path / 'volume')], **quiet).returncode):
		pytest.skip('no ext4 with casefold here')
	try:
		(tmp_path / 'volume/out').mkdir()
		if subprocess.run(['chattr', '+F', str(tmp_path / 'volume/out')], **quiet).returncode:
			pytest.skip('chattr +F refused')
		for _ in range(2):
			rc, output = run(['app', '-d', 'volume/out/', '-lt', '-s'], tmp_path)
			assert rc == 213 and names(tmp_path / 'volume/out') == ['app/all', 'sw/Foo'], output[-2000:]
	finally:
		subprocess.run(['umount', str(tmp_path / 'volume')])


# ---- On a Mac: cp gets the file that hpcp holds by a number that no other worker uses

@pytest.mark.parametrize('there', [False, True], ids=['new', 'rewritten'])
@pytest.mark.usefixtures('by_cp')
def test_a_worker_hands_cp_its_file_by_a_number_of_its_own(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, there):
	# (With one number in all workers a Mac's cp says now and then that an open file is none: the file went to a later destination, exit code 0.)
	monkeypatch.chdir(tmp_path)
	_linked(tmp_path, [], ['app/f', 'app/g', 'out/old'] + ['out/f'] * there)
	write(tmp_path / 'app/f', 'new content')
	if hpcp_mod._held_route() is None:
		pytest.skip('cp writes no file that hpcp holds here')
	ask, asked, before = hpcp_mod.run_command_in_multicmd_with_path_check, [], set(os.listdir('/dev/fd'))
	def noted(command, **how):
		if os.path.basename(command[0]) == 'cp':
			asked.append((command[-1], how['pass_fds'][0]))
		return ask(command, **how)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', noted)
	monkeypatch.setattr(hpcp_mod, '_CP_LOSES_HELD', True)
	monkeypatch.setattr(os, 'getpid', lambda: 4096 + 100)  # (64 + pid % 4096 may lie past a hard limit of 4096, CentOS 7's: 1 process in 64)
	assert hpcp_mod.hpcp(['app/'], ['out/'], single_thread=True) == 0, hpcp_mod.ERRORS
	least = 64 + os.getpid() % 4096
	assert [number for _, number in asked] == [least] * 2 and [name for name, _ in asked] == [hpcp_mod._HELD_NAME % least] * 2
	assert (tmp_path / 'out/f').read_text() == 'new content' and str(least) not in set(os.listdir('/dev/fd')) - before
	resource = pytest.importorskip('resource')  # (and where so many may not be open, by the one that it has)
	limits = resource.getrlimit(resource.RLIMIT_NOFILE)
	(tmp_path / 'out/f').unlink()
	try:
		resource.setrlimit(resource.RLIMIT_NOFILE, (64, limits[1]))
		assert hpcp_mod.hpcp(['app/f'], ['out/'], single_thread=True) == 0, hpcp_mod.ERRORS
	finally:
		resource.setrlimit(resource.RLIMIT_NOFILE, limits)
	assert (tmp_path / 'out/f').read_text() == 'new content' and asked[-1][1] < 64


# ---- Several destinations: a folder that stands at a file's place in one of them

@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
def test_a_file_whose_place_a_folder_takes_is_said_to_be_elsewhere(tmp_path, how):
	# (Exit code 0 and no word, not with -v either: 10.14 said so where the file could not be written.)
	_linked(tmp_path, [], ['app/f', 'app/g', 'one/f/old', 'two/old'])
	rc, output = run(['app/', '-d', 'one/', '-d', 'two/', '-v'] + how, tmp_path)
	assert rc == 0 and names(tmp_path / 'one') == ['f/old', 'g'] and names(tmp_path / 'two') == ['f', 'old'], output[-2000:]
	assert output.count(b'Note: a file that could not be written to %s went to another destination' % os.fsencode(str(tmp_path / 'one'))) == 1, output[-2000:]
	assert os.fsencode(str(tmp_path / 'one/f')) + b' is a directory, not copying ' in output, output[-2000:]
	rc, output = run(['app/', '-d', 'one/', '-d', 'two/'] + how, tmp_path)
	assert rc == 0 and b'Note: a file' not in output, output[-2000:]
	# (Not where the first one takes it, and the folder stands in a later one, nor with -rds, where no -d comes first.)
	_linked(tmp_path, [], ['three/old', 'four/f/old', 'five/old'])
	rc, output = run(['app/', '-d', 'three/', '-d', 'one/'] + how, tmp_path)
	assert rc == 0 and names(tmp_path / 'three') == ['f', 'old'] and b'Note: a file' not in output, output[-2000:]  # (g is in one/ already)
	rc, output = run(['app/', '-d', 'four/', '-d', 'five/', '-rds'] + how, tmp_path)
	assert rc == 0 and (tmp_path / 'five/f').is_file() and b'Note: a file' not in output, output[-2000:]


# ---- A refused move of /proc/PID/cwd/ of a container's process: the hint names the folder there

def test_a_move_of_another_process_s_working_directory_names_the_folder_there(far, capfd, monkeypatch):
	# (It named the path that was just typed.)
	_linked(far, [('cwd', 'other/srv/app')], ['other/srv/app/f'])
	readlink, cwd = os.readlink, str(far / 'cwd')
	monkeypatch.setattr(os, 'readlink', lambda path, **kwargs: '/srv/app' if str(path) == cwd else readlink(path, **kwargs))
	monkeypatch.setattr(hpcp, '_real_folder', lambda path, refused=None, real=hpcp._real_folder: path.rstrip('/') if path.rstrip('/') == cwd else real(path, refused))
	assert hpcp.hpcp([cwd + os.sep], [str(far / 'out') + os.sep], remove=True, remove_force=True, single_thread=True) == 212
	assert 'name that folder: %s/' % (far / 'root/srv/app') in capfd.readouterr().err and (far / 'other/srv/app/f').is_file()


# ---- -lt from a source in another process's root (/proc/PID/root): `far` stands in for one

@pytest.mark.parametrize('there', [False, True], ids=['the-folder-itself', 'one-in-it'])
def test_what_this_run_has_made_is_not_looked_for_in_another_process_s_root(far, there):
	# (`app/x`, or `app/x/y`, is new on this host, and was there all along on the other side.)
	_linked(far, [('other/app/rel/5/l', '../../x')], ['other/app/x/y/keep', 'other/app/rel/5/f'])
	(far / 'app/x' if there else far / 'app').mkdir(parents=True)
	assert hpcp.hpcp([str(far / 'root/app/rel/5') + os.sep], [str(far / 'app/x/y/z') + os.sep], link_tracking=True, single_thread=True) == 0, hpcp.ERRORS
	assert (far / 'app/x/x/y/keep').is_file()


@pytest.mark.parametrize('way', ['root/app/current', 'way/current'])
def test_a_link_that_climbs_above_a_linked_release_there_is_brought(far, way):
	# (Each link was left dead with exit code 0, or said to go through a symlinked directory: the two names of its target were held against each other as paths of this host.)
	_linked(far, [('other/app/current', 'rel/5'), ('other/app/rel/5/conf', '../../shared/conf'), ('other/app/rel/5/cur', '../../current/bin'), ('way', 'root/app')],
		['other/app/rel/5/bin/f', 'other/app/shared/conf/c', 'other/app/rel/4/old'])
	assert hpcp.hpcp([str(far / way) + os.sep], [str(far / 'out/a/b') + os.sep], link_tracking=True, single_thread=True) == 0, hpcp.ERRORS
	assert names(far / 'out') == ['a/b/bin/f', 'a/b/conf', 'a/b/cur', 'current/bin/f', 'shared/conf/c']


# ---- The time of a folder and of a link where the clock ticks every 4 ms, and where the filesystem keeps steps

@pytest.mark.parametrize('step', [1, 10**7], ids=['exact', 'steps-of-10-ms'])
def test_a_folder_gets_its_source_s_time_though_its_own_looks_like_a_step(tmp_path, monkeypatch, reset_hpcp_globals, step):
	# (x.280 s was taken for a time that is kept in steps of 10 ms, and the source's x.284 for as good as it: the folder's time stayed 4 ms off.)
	real, made, stored, wanted = os.utime, [], 1700000000 * 10**9 + 280 * 10**6, 1700000000 * 10**9 + 284 * 10**6
	monkeypatch.setattr(os, 'utime', lambda path, ns, **how: made.append(ns) or real(path, ns=tuple(at // step * step for at in ns), **how))
	monkeypatch.setattr(hpcp, '_KEEPS_STEPS', {}, raising=False)
	for name in ('a', 'b'):
		folder = str(tmp_path / name)
		os.mkdir(folder)
		real(folder, ns=(stored, stored))
		hpcp._finish_directory((str(tmp_path / 'src'), folder, stat.S_IMODE(os.lstat(folder).st_mode), wanted, wanted, None))
		assert os.lstat(folder).st_mtime_ns == wanted // step * step and not hpcp.ERRORS
	assert len(made) == (2 if step == 1 else 1)  # (where steps are kept, it is asked once: a rerun leaves the rest as they are)


@pytest.mark.parametrize('refusal', [errno.EPERM, errno.EACCES, errno.EROFS, errno.EIO], ids=lambda number: errno.errorcode[number])
def test_a_folder_s_time_that_cannot_be_set_is_an_error_only_where_it_is_wrong(tmp_path, monkeypatch, reset_hpcp_globals, refusal):
	# (Another user's folder, or a disk that is read-only by now, its time cut to seconds by tar: 193, where 10.14 left it and ended with 0. A disk that fails is still said.)
	folder, stored = str(tmp_path / 'a'), 1700000000 * 10**9
	os.mkdir(folder)
	os.utime(folder, ns=(stored, stored))
	def refused(*args, **how):
		raise OSError(refusal, os.strerror(refusal))
	monkeypatch.setattr(os, 'utime', refused)
	monkeypatch.setattr(hpcp, '_KEEPS_STEPS', {}, raising=False)
	for wanted, errors in ((stored + 284 * 10**6, int(refusal == errno.EIO)), (stored + 3 * 10**9, 1)):
		del hpcp.ERRORS[:]
		hpcp._finish_directory((str(tmp_path / 'src'), folder, stat.S_IMODE(os.lstat(folder).st_mode), wanted, wanted, None))
		assert len(hpcp.ERRORS) == errors, hpcp.ERRORS


@pytest.mark.skipif(not hpcp._PATH_FDS, reason='links get their times on Linux with /proc')
def test_a_link_gets_its_source_s_time_too(tmp_path, monkeypatch, reset_hpcp_globals):
	stored = 1700000000 * 10**9 + 280 * 10**6
	monkeypatch.setattr(hpcp, '_KEEPS_STEPS', {}, raising=False)
	for name, at in (('src', stored + 4 * 10**6), ('out', stored)):
		os.symlink('to', str(tmp_path / name))
		os.utime(str(tmp_path / name), ns=(at, at), follow_symlinks=False)
	hpcp._settle_link(str(tmp_path), 'out', str(tmp_path / 'src'), os.lstat(str(tmp_path / 'src')), 'to')
	assert os.lstat(str(tmp_path / 'out')).st_mtime_ns == stored + 4 * 10**6
