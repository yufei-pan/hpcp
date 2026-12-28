'''hpcp 10.11: what -lt brings for the links of a copy, a source that is a link with a slash behind it, one source in another, and what a refused image leaves.'''
import os
import subprocess
import sys

import pytest

import hpcp
import links_oracle
from test_1006_names import names
from test_1010x import SEEDS, _linked
from test_landings import run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')


def _says(root, *links):
	return {name: os.readlink(str(root / name)) for name in links}


# ---- -lt: each link is followed once, at the source, and the same steps are taken at the destination

@pytest.mark.parametrize('first', range(0, 60, 10))
def test_after_a_run_with_exit_code_0_each_link_leads_to_a_copy_of_what_it_leads_to(tmp_path, first):
	'''Random trees, each copied twice with something new in between, judged by the trees alone (links_oracle).'''
	wrong = []
	for seed in range(first, first + 10):
		for entry in links_oracle.one(str(tmp_path / str(seed)), seed, lambda argv, root: run(argv, root)):
			if links_oracle.verdict(entry) in ('silent', 'unsaid', 'false'):
				wrong.append((seed,) + entry)
	assert not wrong, wrong[:2]


@pytest.mark.parametrize('links', [[('sw/lib64', 'lib'), ('src/a', '../sw'), ('src/b', '../sw/lib64/f')], [('sw/lib64', 'lib'), ('src/l', '../sw/lib64'), ('src/b', '../sw/lib64/f')]], ids=['the-tree', 'the-link'])
def test_a_link_of_a_linked_tree_is_on_the_way_of_one_of_the_source(tmp_path, links):
	# (A folder was made in the place of lib64: 162 at the first run.)
	_linked(tmp_path, links, ['sw/lib/f', 'sw/lib/g'])
	for _ in range(2):
		rc, output = run(['src', '-d', 'out/', '-lt'], tmp_path)
		assert rc == 0 and names(tmp_path / 'out/sw') == ['lib/f', 'lib/g', 'lib64'] and os.readlink(str(tmp_path / 'out/sw/lib64')) == 'lib', output[-2000:]


def test_a_link_that_the_destination_has_already_stays_a_link(tmp_path):
	# (It is no link of this run. `bin` became a folder with vi alone, so etc/sh led nowhere until the next run: exit code 0.)
	_linked(tmp_path, [('sw/lib64', 'lib'), ('mod/sw', '../sw'), ('bin', 'usr/bin'), ('etc/sh', '../bin/sh'), ('out/bin', 'usr/bin')], ['sw/lib/a.so', 'usr/bin/sh', 'usr/bin/vi', 'out/usr/bin/sh'])
	assert run(['mod', 'etc', '-d', 'out/', '-lt'], tmp_path)[0] == 0
	_linked(tmp_path, [('mod/new.so', '../sw/lib64/new.so'), ('etc/vi', '../bin/vi')], ['sw/lib/new.so'])
	rc, output = run(['mod', 'etc', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['bin', 'etc/sh', 'etc/vi', 'mod/new.so', 'mod/sw', 'sw/lib/a.so', 'sw/lib/new.so', 'sw/lib64', 'usr/bin/sh', 'usr/bin/vi'], output[-2000:]
	assert _says(tmp_path / 'out', 'sw/lib64', 'bin') == {'sw/lib64': 'lib', 'bin': 'usr/bin'}


def test_a_link_on_the_way_that_is_in_no_source_comes_as_a_link(tmp_path):
	# (A folder took its place, so a copy of `app` later ended with 162.)
	_linked(tmp_path, [('app/current', 'releases/1'), ('bin/tool', '../app/current/bin/tool'), ('bin/far', '../data/in'), ('data', str(tmp_path / 'disk'))], ['app/releases/1/bin/tool', 'app/releases/1/more', 'disk/in'])
	for sources in (['bin'], ['bin'], ['app', 'bin']):
		rc, output = run(sources + ['-d', 'out/', '-lt'], tmp_path)
		assert rc == 0 and _says(tmp_path / 'out', 'app/current', 'data') == {'app/current': 'releases/1', 'data': str(tmp_path / 'disk')}, output[-2000:]
		assert (tmp_path / 'out/bin/tool').read_text() == 'app/releases/1/bin/tool' and (tmp_path / 'out/bin/far').read_text() == 'disk/in'
	assert names(tmp_path / 'out/app') == ['current', 'releases/1/bin/tool', 'releases/1/more']


@pytest.mark.parametrize('seed', SEEDS[:3], ids=lambda seed: seed['PYTHONHASHSEED'])
@pytest.mark.parametrize('name', ['aa', 'z'])
def test_a_folder_of_which_another_link_brings_a_part_is_brought_whole(tmp_path, name, seed):
	# (`conf` led to a folder with x alone, by the names of the links: exit code 0.)
	_linked(tmp_path, [('src/app/current', '../shared'), ('src/app/conf', 'current/sub'), ('src/app/' + name, '../shared/sub/x')], ['src/shared/sub/x', 'src/shared/sub/y', 'src/shared/old', 'out/shared/old'])
	rc, output = run(['src/app', '-d', 'out/', '-lt'], tmp_path, env=seed)
	assert rc == 0 and names(tmp_path / 'out/shared') == ['old', 'sub/x', 'sub/y'], output[-2000:]


@pytest.mark.parametrize('exclude', ['shared', 'shared/new', 'new'])
def test_what_an_exclude_names_behind_a_link_is_not_missing(tmp_path, exclude):
	# (162 at each run, and a move removed nothing.)
	_linked(tmp_path, [('src/app/current', '../shared'), ('src/app/conf', 'current/new')], ['src/shared/new', 'src/app/a'])
	for move in ([], ['-rm', '-rf']):
		rc, output = run(['src/app', '-d', 'out/', '-lt', '-e', exclude] + move, tmp_path)
		assert rc == 0 and b'is excluded: not copying it' in output and not (tmp_path / 'out/app/conf').exists(), output[-2000:]
		assert os.readlink(str(tmp_path / 'out/app/conf')) == 'current/new'


def test_with_several_destinations_a_link_is_where_what_it_leads_through_is(tmp_path):
	# (-rds: the file went to one, `current` to the other, and `conf` led nowhere: 162 at every run.)
	_linked(tmp_path, [('src/app/current', '../shared'), ('src/app/lib64', 'lib')] + [('src/app/c{}'.format(i), 'current/{}'.format(i)) for i in range(6)] + [('src/app/l{}'.format(i), 'lib64/{}'.format(i)) for i in range(6)],
		['src/shared/{}'.format(i) for i in range(6)] + ['src/app/lib/{}'.format(i) for i in range(6)])
	for tracking in (['-lt'], ['-lt'], []):
		for sources in (['src/app'], ['src/app', 'src/shared']):
			rc, output = run(sources + ['-d', 'one/', '-d', 'two/', '-rds'] + tracking, tmp_path)
			assert rc == 0, output[-2000:]
			for kind, at in (('c', 'src/shared/'), ('l', 'src/app/lib/')):
				for number in range(6):
					found = [path.read_text() for path in ((tmp_path / dest / 'app' / (kind + str(number))) for dest in ('one', 'two')) if path.exists()]
					assert found == [at + str(number)], (kind, number, output[-2000:])


@pytest.mark.parametrize('move', [[], ['-rme', '-rf'], ['-rm', '-rf']], ids=['copy', 'mirror', 'move'])
def test_two_destinations_of_which_one_is_named_through_a_link(tmp_path, move):
	# (Both links led nowhere, with exit code 0: the file went into b by its name, and they are seen from data/a.)
	_linked(tmp_path, [('a', 'data/a'), ('src/app/l', '../b/k/f'), ('src/app/m', '../b/k/f')], ['src/b/k/f', 'src/app/top', 'b/old', 'data/a/old'])
	rc, output = run(['src/app/', '-d', 'a/', '-d', 'b/', '-lt'] + move, tmp_path)
	assert rc == 0 and (tmp_path / 'data/a/l').read_text() == (tmp_path / 'data/a/m').read_text() == 'src/b/k/f', output[-2000:]


@pytest.mark.parametrize('flags', [[], ['-nds'], ['-rme', '-rf']], ids=lambda flags: ' '.join(flags) or 'plain')
def test_a_folder_that_a_link_leaves_again_is_made(tmp_path, flags):
	# (`../../tool/bin/../lib/x`: the kernel goes through `bin`, so the link led nowhere without it.)
	_linked(tmp_path, [('app/bin/x', '../../tool/bin/../lib/x'), ('app/y', '../app/gen/../bin/f')], ['tool/bin/run', 'tool/lib/x', 'app/bin/f', 'app/gen/g'])
	os.chmod(str(tmp_path / 'tool/bin'), 0o750)
	for _ in range(2):
		rc, output = run(['app', '-d', 'out/', '-lt'] + flags, tmp_path)
		assert rc == 0 and (tmp_path / 'out/app/bin/x').read_text() == 'tool/lib/x' and (tmp_path / 'out/app/y').read_text() == 'app/bin/f', output[-2000:]
		assert names(tmp_path / 'out/tool') == ['bin/', 'lib/x'] and ('-nds' in flags or (tmp_path / 'out/tool/bin').stat().st_mode & 0o777 == 0o750)


def test_the_destination_s_own_link_is_followed(tmp_path):
	# (A folder took the place of `shared`, and what is behind it was gone from there: exit code 0.)
	_linked(tmp_path, [('src/app/conf', '../shared/new'), ('out/shared', '../big/shared')], ['src/shared/new', 'big/shared/old'])
	rc, output = run(['src/app', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/app/conf').read_text() == 'src/shared/new', output[-2000:]
	assert names(tmp_path / 'big') == ['shared/new', 'shared/old'] and os.readlink(str(tmp_path / 'out/shared')) == '../big/shared'


def test_a_root_run_does_not_follow_another_user_s_link_at_the_destination(tmp_path, reset_hpcp_globals, monkeypatch, capsys):
	link = tmp_path / 'link'
	link.symlink_to('there')
	mine = os.lstat(str(link)).st_uid
	monkeypatch.setattr(os, 'geteuid', lambda: 0)
	assert hpcp._may_follow(str(link)) is (mine == 0) and hpcp._may_follow(str(tmp_path / 'none')) is True
	monkeypatch.setattr(os, 'geteuid', lambda: 1000)
	assert hpcp._may_follow(str(link)) is True
	monkeypatch.undo()
	monkeypatch.setattr(hpcp, '_may_follow', lambda link: False)
	_linked(tmp_path, [('src/app/conf', '../shared/new'), ('out/shared', '../big/shared')], ['src/shared/new', 'big/shared/old'])
	assert hpcp.hpcp([str(tmp_path / 'src/app')], [str(tmp_path / 'out') + '/'], link_tracking=True, single_thread=True) == 162
	assert 'Failed to bring what a link leads to' in capsys.readouterr().err and names(tmp_path / 'big') == ['shared/old']
	assert os.readlink(str(tmp_path / 'out/shared')) == '../big/shared' and os.readlink(str(tmp_path / 'out/app/conf')) == '../shared/new'


def test_two_links_that_want_two_things_in_one_place_say_so(tmp_path):
	_linked(tmp_path, [('one/app/l', '../shared/x'), ('two/lib/l', '../shared/x')], ['one/shared/x', 'two/shared/x'])
	rc, output = run(['one/app', 'two/lib', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 162 and b'which another link leads to, has its place' in output and (tmp_path / 'out/shared/x').read_text() == 'one/shared/x', output[-2000:]


def test_a_mirror_keeps_the_links_on_the_way_and_cleans_a_target_that_is_copied(tmp_path):
	# (The source goes by the name of a link, so its places have two names.)
	_linked(tmp_path, [('disk', 'real'), ('real/src/app/l', '../sw/cur/f'), ('real/src/sw/cur', 'v1'), ('real/src/in/d', '../app/d'), ('way', 'data')], ['real/src/sw/v1/f', 'real/src/app/d/g', 'data/app/d/extra', 'data/in/extra'])
	for _ in range(2):
		rc, output = run(['disk/src/app/', 'disk/src/in', '-d', 'way/app/', '-d', 'way/', '-lt', '-rme', '-rf'], tmp_path)
		assert rc == 0 and (tmp_path / 'data/app/l').read_text() == 'real/src/sw/v1/f' and os.readlink(str(tmp_path / 'data/sw/cur')) == 'v1', output[-2000:]
		assert not [name for name in names(tmp_path / 'data') if name.endswith('extra')], output[-2000:]


def test_a_source_that_was_named_through_a_link_keeps_its_excludes(tmp_path):
	_linked(tmp_path, [('disk', 'real/deep'), ('real/deep/src/l', '../shared')], ['real/deep/shared/a.tmp', 'real/deep/shared/b'])
	rc, output = run(['disk/src', '-d', 'out/', '-lt', '-e', str(tmp_path / 'disk/shared/*.tmp')], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['shared/b', 'src/l'], output[-2000:]


def test_a_link_costs_a_few_looks(tmp_path, monkeypatch, reset_hpcp_globals):
	# (10.10 took each link's way apart twice, by a realpath: 100,000 links that lead out of the destination took half as much CPU again as in 10.09.)
	_linked(tmp_path, [('src/app/d/l{}'.format(i), '../../shared/deep/{}'.format(i)) for i in range(200)], ['src/shared/deep/{}'.format(i) for i in range(200)])
	links = {str(tmp_path / 'src/app/d/l{}'.format(i)): [str(tmp_path / 'out/app/d/l{}'.format(i))] for i in range(200)}
	looks, real = [], os.readlink
	monkeypatch.setattr(os, 'readlink', lambda path, **how: looks.append(path) or real(path, **how))
	assert len(hpcp._track_links([(link, places) for link, places in links.items()], None, True, None, None)[0]) == 200
	assert len(looks) < 5 * 200, len(looks)  # (the link, its place, what it leads to and its place; and the few folders on the way)
	assert len(os.listdir(str(tmp_path / 'out/shared/deep'))) == 200


# ---- a source that is a link to a folder, with a slash behind it

@pytest.mark.parametrize('typed', ['app/current/', 'app/current/.', '{top}/app/current/'])
@pytest.mark.parametrize('dest', ['out/', 'out', 'new'])
def test_a_link_with_a_slash_is_the_folder_that_it_leads_to(tmp_path, typed, dest):
	# (It ended with 162, `out is a directory in the destination`, and nothing was copied.)
	_linked(tmp_path, [('app/current', 'releases/1'), ('app/releases/1/l', 'd/g')], ['app/releases/1/f', 'app/releases/1/d/g', 'app/releases/1/d/x.log', 'out/extra'])
	typed = typed.format(top=tmp_path)
	log = str(tmp_path / 'app/current/d/*.log')
	rc, output = run([typed, '-d', dest, '-e', log], tmp_path)
	assert rc == 0 and [name for name in names(tmp_path / dest) if name != 'extra'] == ['d/g', 'f', 'l'], output[-2000:]
	rc, output = run([typed, '-d', dest, '-dfl', 'rows'], tmp_path)
	rows = [line.split('\t')[:2] for line in (tmp_path / 'rows').read_text().splitlines() if line[:2] in ('A\t', 'D\t', 'M\t') and not line.split('\t')[1].endswith('/')]
	assert rc == 0 and rows == [['D', 'extra']] * dest.startswith('out') + [['A', 'd/x.log']], output[-2000:]
	rc, output = run([typed, '-d', dest, '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / dest) == ['d/g', 'd/x.log', 'f', 'l'], output[-2000:]


def test_a_move_of_a_link_with_a_slash_moves_the_folder(tmp_path):
	_linked(tmp_path, [('app/current', 'releases/1')], ['app/releases/1/f', 'app/releases/2/f'])
	rc, output = run(['app/current/', '-d', 'out/', '-rm', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['f'] and names(tmp_path / 'app') == ['current', 'releases/2/f'], output[-2000:]


def test_what_a_slash_behind_a_link_does_not_change(tmp_path):
	_linked(tmp_path, [('app/current', 'releases/1'), ('gone', 'nowhere')], ['app/releases/1/f'])
	for number, dest in enumerate(('out/', 'out', 'new')):  # (without a slash it is a link, as cp, mv and rsync take it: with `-d out` it ended with 162)
		assert run(['app/current', '-d', dest], tmp_path)[0] == 0 and os.readlink(str(tmp_path / (dest if number == 2 else 'out/current'))) == 'releases/1'
	assert run(['app/current', '-d', 'as-link', '-rm', '-rf'], tmp_path)[0] == 0 and names(tmp_path / 'app') == ['releases/1/f'] and os.readlink(str(tmp_path / 'as-link')) == 'releases/1'
	_linked(tmp_path, [('app/current', 'releases/1')], ['there/f'])
	rc, output = run(['app/current', '-d', 'there', '-cfl'], tmp_path)
	assert rc == 0 and b'Added (in src, not in dest) count: 0' in output and b'Deleted (in dest, not in src) count: 0' in output, output[-2000:]
	done = subprocess.run([sys.executable, hpcp.__file__, '-sfl', '-', '-d', 'listed/'], input=b'app/current/\n', cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
	assert done.returncode == 0 and names(tmp_path / 'listed') == ['app/current'], done.stdout
	rc, output = run(['-rf', 'app/current/'], tmp_path)
	assert rc == 0 and names(tmp_path / 'app') == ['releases/1/f'], output[-2000:]  # (a removal takes the link)


# ---- a source that lies in another

@pytest.mark.parametrize('sources', [['src/a', 'src'], ['src', 'src/a'], ['src/a/', 'src']], ids=' '.join)
@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_the_links_of_a_source_that_lies_in_another_come_with_both(tmp_path, sources, move):
	# (`out/a` was made without them, with exit code 0.)
	_linked(tmp_path, [('src/a/l', 'f'), ('src/a/d/m', '../f'), ('src/top', 'a')], ['src/a/f', 'src/a/d/g'])
	rc, output = run(sources + ['-d', 'out/'] + move, tmp_path)
	inner = [name if sources[0].endswith('/') else 'a/' + name for name in ('d/g', 'd/m', 'f', 'l')]
	assert rc == 0 and names(tmp_path / 'out') == sorted(inner + ['src/a/d/g', 'src/a/d/m', 'src/a/f', 'src/a/l', 'src/top']), output[-2000:]
	assert (tmp_path / 'src').exists() is not bool(move)


def test_an_exclude_leaves_a_link_out_of_the_source_that_it_fits(tmp_path):
	_linked(tmp_path, [('src/a/d/l', 'f')], ['src/a/d/f', 'src/g'])
	rc, output = run(['src/a/d', 'src', '-d', 'out/', '-e', 'a'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['d/f', 'd/l', 'src/g'], output[-2000:]


# ---- a stored list of a source that ends in '..'

@pytest.mark.parametrize('source', ['x/src/s/..', '..', 'x/src/s/../..'])
def test_a_stored_list_of_a_folder_above_is_read_as_what_the_folder_holds(tmp_path, source):
	# (It names '../f' for f: all was shown as added and as deleted.)
	_linked(tmp_path, [('x/src/s/l', '../g'), ('x/src/m', 's/f:x')], ['x/src/s/f', 'x/src/g', 'x/src/s/in/h', 'x/gone'])
	cwd = tmp_path / 'x/src/s' if source == '..' else tmp_path
	top = 'src/' if source.endswith('../..') else ''
	lst = str(tmp_path / 'LIST')
	assert run([source, '-fl', lst], cwd)[0] == 0 and '../' in open(lst).read()
	os.unlink(str(tmp_path / 'x/src/m'))
	os.symlink('s', str(tmp_path / 'x/src/m'))
	os.unlink(str(tmp_path / 'x/src/s/in/h'))
	write(tmp_path / 'x/src/s/f', 'other')
	write(tmp_path / 'x/src/s/new')
	rc, output = run([source, '-fl', lst, '-dfl', str(tmp_path / 'rows')], cwd)
	rows = [line.split('\t')[:2] for line in (tmp_path / 'rows').read_text().splitlines() if line[:2] in ('A\t', 'D\t', 'M\t')]
	assert rc == 0 and rows == [['D', top + 's/in/h'], ['A', top + 's/new'], ['M', top + 'm'], ['M', top + 's/f']], (rows, output[-2000:])


# ---- a new image that cannot be attached

@pytest.mark.parametrize('volumes', [1, 3])
def test_an_image_that_cannot_be_attached_leaves_no_file(tmp_path, monkeypatch, reset_hpcp_globals, volumes):
	# (A Mac has no losetup: a refused -diff left an empty image of 50 MB.)
	calls = []
	def refuse(path, **how):
		calls.append(path)
		if len(calls) == volumes:
			raise RuntimeError('Command not found: losetup')
		return '/dev/none%d' % len(calls)
	monkeypatch.setattr(hpcp, 'create_loop_device', refuse)
	monkeypatch.setattr(hpcp, '_plan_dest_images', lambda size, room=0: (volumes, 1 << 20))
	with pytest.raises(RuntimeError):
		hpcp.create_image(str(tmp_path / 'patch.img'), str(tmp_path), [], [], [], init_size=1000)
	assert len(calls) == volumes and os.listdir(str(tmp_path)) == []


def test_an_image_that_cannot_be_attached_leaves_another_s_file(tmp_path, monkeypatch, reset_hpcp_globals):
	def refuse(path, **how):
		os.unlink(path)
		write(path, 'mine')
		raise RuntimeError('Destination image broken: another file')
	monkeypatch.setattr(hpcp, 'create_loop_device', refuse)
	with pytest.raises(RuntimeError):
		hpcp.create_image(str(tmp_path / 'patch.img'), str(tmp_path), [], [], [], init_size=1000)
	assert (tmp_path / 'patch.img').read_text() == 'mine'
