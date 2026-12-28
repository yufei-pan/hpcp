'''hpcp 10.11: what -lt brings for the links of a copy, a source that is a link with a slash behind it, one source in another, and what a refused image leaves.'''
import argparse
import os
import subprocess
import sys

import pytest

import hpcp
import links_oracle
from test_1006_names import names
from test_1010x import SEEDS, _linked
from test_landings import root_only, run, write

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
	_linked(tmp_path, [('app/current', 'releases/1'), ('bin/tool', '../app/current/bin/tool')], ['app/releases/1/bin/tool', 'app/releases/1/more'])
	for sources in (['bin'], ['bin'], ['app', 'bin']):
		rc, output = run(sources + ['-d', 'out/', '-lt'], tmp_path)
		assert rc == 0 and _says(tmp_path / 'out', 'app/current') == {'app/current': 'releases/1'} and (tmp_path / 'out/bin/tool').read_text() == 'app/releases/1/bin/tool', output[-2000:]
	assert names(tmp_path / 'out/app') == ['current', 'releases/1/bin/tool', 'releases/1/more']


@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_an_absolute_link_on_the_way_comes_as_a_folder(tmp_path, move):
	# (The link leads back to the source: nothing was copied behind it, and after a move into which it led conf led nowhere, exit code 0. As the last step it is a link, like one inside a source.)
	disk, inside = str(tmp_path / 'disk'), str(tmp_path / 'src/app/v1')
	_linked(tmp_path, [('src/data', disk), ('src/now', inside), ('src/app/far', '../data/deep/in'), ('src/app/conf', '../now/conf.yml'), ('src/app/all', '../data')][:4 if move else 5], ['disk/deep/in', 'disk/other', 'src/app/v1/conf.yml'])
	rc, output = run(['src/app', '-d', 'out/', '-lt'] + move, tmp_path)
	assert rc == 0, output[-2000:]
	os.rename(str(tmp_path / 'src'), str(tmp_path / 'gone'))
	assert (tmp_path / 'out/app/conf').read_text() == 'src/app/v1/conf.yml' and (tmp_path / 'out/app/far').read_text() == 'disk/deep/in'
	if move:
		assert names(tmp_path / 'out/data') == ['deep/in'] and names(tmp_path / 'out/now') == ['conf.yml']


def test_an_absolute_link_that_is_what_a_link_leads_to_stays_one(tmp_path):
	os.makedirs(str(tmp_path / 'src/x'), 0o700)
	_linked(tmp_path, [('src/x/set', str(tmp_path / 'disk')), ('src/app/data', '../x/set')], ['disk/a'])
	rc, output = run(['src/app', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and _says(tmp_path / 'out', 'x/set') == {'x/set': str(tmp_path / 'disk')} and names(tmp_path / 'out') == ['app/data', 'x/set'], output[-2000:]
	assert (tmp_path / 'out/x').stat().st_mode & 0o777 == 0o700  # (0755: a folder made for such a link alone had the defaults)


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


@pytest.mark.parametrize('mirror', [[], ['-rme', '-rf']], ids=['copy', 'mirror'])
def test_a_link_of_the_destination_s_own_stays_while_all_is_behind_it(tmp_path, mirror):
	# (A mirror removed it, and conf led nowhere: exit code 0.)
	_linked(tmp_path, [('src/app/conf', '../shared/old'), ('out/shared', 'big')], ['src/shared/old', 'out/big/old', 'other/x'])
	rc, output = run(['src/app', 'other/', '-d', 'out/', '-lt'] + mirror, tmp_path)
	assert rc == 0 and (tmp_path / 'out/app/conf').read_text() == 'out/big/old' and os.readlink(str(tmp_path / 'out/shared')) == 'big', output[-2000:]


@pytest.mark.parametrize('mirror', [[], ['-rme', '-rf']], ids=['copy', 'mirror'])
def test_a_link_of_the_destination_s_own_gives_way_to_a_folder_of_the_source_s(tmp_path, mirror):
	# (Where something is missing behind it. It is not written through: 10.10 put a folder with that file alone in the link's place, and `old` led nowhere until the next run, exit code 0.)
	_linked(tmp_path, [('src/app/a', '../shared/old'), ('src/app/conf', '../shared/new'), ('src/app/z', '../shared/old'), ('out/shared', '../big/shared')], ['src/shared/old', 'src/shared/new', 'src/shared/more', 'big/shared/old', 'other/x'])
	for _ in range(2):
		rc, output = run(['src/app', 'other/', '-d', 'out/', '-lt'] + mirror, tmp_path)
		assert rc == 0 and [(tmp_path / 'out/app' / name).read_text() for name in ('a', 'conf', 'z')] == ['src/shared/old', 'src/shared/new', 'src/shared/old'], output[-2000:]
		assert names(tmp_path / 'big') == ['shared/old'] and names(tmp_path / 'out/shared') == ['new', 'old']


@pytest.mark.parametrize('mirror', [[], ['-rme', '-rf']], ids=['copy', 'mirror'])
def test_a_link_on_the_way_moves_on_with_the_source_s(tmp_path, mirror):
	# (The new file went into the old release; as root where the link is another user's: 162 at each run. A mirror removed `current`, and tool led nowhere: exit code 0.)
	_linked(tmp_path, [('src/app/tool', '../rel/current/tool'), ('src/rel/current', 'v1')], ['src/rel/v1/tool', 'src/rel/v2/tool', 'src/rel/v2/new', 'other/x'])
	command = ['src/app', 'other/', '-d', 'out/', '-lt'] + mirror
	assert run(command, tmp_path)[0] == 0 and (tmp_path / 'out/app/tool').read_text() == 'src/rel/v1/tool'
	os.remove(str(tmp_path / 'src/rel/current'))
	os.symlink('v2', str(tmp_path / 'src/rel/current'))
	rc, output = run(command, tmp_path)
	assert rc == 0 and (tmp_path / 'out/app/tool').read_text() == 'src/rel/v1/tool', output[-2000:]  # (nothing is missing: taken as it is)
	os.symlink('../rel/current/new', str(tmp_path / 'src/app/new'))
	for _ in range(2):
		rc, output = run(command, tmp_path)
		assert rc == 0 and _says(tmp_path / 'out', 'rel/current') == {'rel/current': 'v2'}, output[-2000:]
		assert [(tmp_path / 'out/app' / name).read_text() for name in ('tool', 'new')] == ['src/rel/v2/tool', 'src/rel/v2/new'] and not (tmp_path / 'out/rel/v1/new').exists()


def test_nothing_is_put_behind_a_link_of_the_destination_s_own(tmp_path):
	# (What the way ends at was there, and a link on the way was made where the destination's own link leads.)
	_linked(tmp_path, [('src/app/l', '../rel/v1/conf'), ('src/rel/v1/conf', '../../shared/etc'), ('out/rel/v1', '../gone')], ['src/shared/etc/f', 'src/rel/v1/g', 'shared/etc/f'])
	rc, output = run(['src/app', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/app/l/f').read_text() == 'src/shared/etc/f' and names(tmp_path / 'out') == ['app/l', 'rel/v1/conf', 'shared/etc/f'], output[-2000:]


def test_beside_the_destination_no_link_is_replaced(tmp_path):
	# (Only below what -d names is anything the copy's. What is missing goes where the link there leads, as in 10.10.)
	_linked(tmp_path, [('src/app/conf', '../shared/new'), ('out/shared', '../big/shared')], ['src/shared/new', 'big/shared/old'])
	rc, output = run(['src/app/', '-d', 'out/app/', '-lt'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/app/conf').read_text() == 'src/shared/new', output[-2000:]
	assert names(tmp_path / 'big') == ['shared/new', 'shared/old'] and os.readlink(str(tmp_path / 'out/shared')) == '../big/shared'


@pytest.mark.parametrize('there', [[], ['big/a/b/l']], ids=['', 'a-file-of-its-name'])
@pytest.mark.parametrize('flags', [['-nds'], ['-nds', '-s'], []], ids=lambda flags: ' '.join(flags) or 'plain')
def test_the_place_of_a_link_goes_by_its_names(tmp_path, flags, there):
	# (The destination has a link where the copy makes a folder: below a destination a place is looked up by its names, so that link is not the way to it.)
	_linked(tmp_path, [('src/app/sub/l', '../../lib/x'), ('out/app/sub', '../../big/a/b')], ['src/lib/x', 'src/app/top', 'big/a/b/old'] + there)
	rc, output = run(['src/app', '-d', 'out/', '-lt'] + flags, tmp_path)
	assert rc == 0 and (tmp_path / 'out/app/sub/l').read_text() == 'src/lib/x', output[-2000:]
	assert names(tmp_path / 'big') == ['a/b/l'] * bool(there) + ['a/b/old'] and names(tmp_path / 'out') == ['app/sub/l', 'app/top', 'lib/x']


def test_a_folder_of_the_copy_that_is_a_link_by_now_leads_nothing_elsewhere(tmp_path, reset_hpcp_globals, monkeypatch):
	# (The folder is a link by the time the links are looked at: nothing is written through it.)
	_linked(tmp_path, [('src/app/l', '../lib/x')], ['src/lib/x', 'src/app/f', 'big/a/b/old'])
	track = hpcp._track_links
	def swapped(*args):
		os.rename(str(tmp_path / 'out/app'), str(tmp_path / 'out/aside'))
		os.symlink(str(tmp_path / 'big/a/b'), str(tmp_path / 'out/app'))
		return track(*args)
	monkeypatch.setattr(hpcp, '_track_links', swapped)
	assert hpcp.hpcp([str(tmp_path / 'src/app')], [str(tmp_path / 'out') + '/'], link_tracking=True, single_thread=True) == 213
	assert names(tmp_path / 'big') == ['a/b/old'] and (tmp_path / 'out/lib/x').read_text() == 'src/lib/x'


@pytest.mark.parametrize('where', ['far', '../../far'], ids=['absolute', 'relative'])
def test_a_link_of_another_source_does_not_choose_the_place(tmp_path, where):
	# (Two sources whose folders have one name: a link of the second is not the way to a place of the first.)
	_linked(tmp_path, [('one/app/l', '../lib/x/new'), ('two/lib/x', str(tmp_path / 'far') if where == 'far' else where)], ['one/lib/x/new', 'far/old'])
	rc, output = run(['one/app', 'two/lib', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 162 and b'Failed to bring what a link leads to' in output and names(tmp_path / 'far') == ['old'], output[-2000:]


@pytest.mark.parametrize('first', ['one', 'two'])
def test_a_link_of_one_source_and_a_folder_of_the_other_on_the_way(tmp_path, first):
	# (162, and one of the two led nowhere.)
	_linked(tmp_path, [('one/a/l', '../lnk/f'), ('one/z/l', '../lnk/f'), ('one/lnk', 'dir1'), ('two/m/l', '../lnk/g')], ['one/dir1/f', 'two/lnk/g'])
	rc, output = run(['one/a' if first == 'one' else 'one/z', 'two/m', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and (tmp_path / 'out' / ('a' if first == 'one' else 'z') / 'l').read_text() == 'one/dir1/f' and (tmp_path / 'out/m/l').read_text() == 'two/lnk/g', output[-2000:]


def test_parts_of_two_folders_of_one_name_go_into_one(tmp_path):
	# (162: "p/shared/2 has its place", which there is not.)
	_linked(tmp_path, [('p/a/x', '../shared'), ('q/b/y', '../shared/2')], ['p/shared/1', 'q/shared/2', 'q/shared/3'])
	rc, output = run(['p/a', 'q/b', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['a/x', 'b/y', 'shared/1', 'shared/2'], output[-2000:]


@pytest.mark.parametrize('kind', ['file', 'folder', 'part'])
def test_two_sites_with_the_same_shared_thing(tmp_path, kind):
	# (162 for the second, though what is there is what it wants. A file more in one of the two folders, and it is not.)
	for site in ('one', 'two'):
		_linked(tmp_path, [(site + '/' + site[0] + 'app/l', '../shared' + '/conf' * (kind == 'file')), (site + '/shared/cur', 'conf')], [])
		write(tmp_path / site / 'shared/conf', 'same')
	rc, output = run(['one/oapp', 'two/tapp', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/tapp/l' / ('conf' * (kind != 'file'))).read_text() == 'same', output[-2000:]
	if kind == 'part':
		write(tmp_path / 'two/shared/more', 'more')
		rc, output = run(['one/oapp', 'two/tapp', '-d', 'new/', '-lt'], tmp_path)
		assert rc == 162 and b'which another link leads to, has its place' in output, output[-2000:]


def test_two_links_of_one_place_that_say_two_things(tmp_path):
	# (The second took the place of the first, which gave the file of the other source then: exit code 0.)
	_linked(tmp_path, [('one/app/l', '../cur/f'), ('one/cur', 'v1'), ('two/lib/l', '../cur/f'), ('two/cur', 'v2')], ['one/v1/f', 'two/v2/f'])
	rc, output = run(['one/app', 'two/lib', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 162 and b'which another link leads to, has its place' in output and (tmp_path / 'out/app/l').read_text() == 'one/v1/f', output[-2000:]


def test_a_mirror_keeps_the_folder_that_a_way_leaves_again(tmp_path):
	# (At every second run it was removed, and x led nowhere: exit code 0.)
	_linked(tmp_path, [('src/app/x', '../tool/bin/../lib/x')], ['src/tool/bin/run', 'src/tool/lib/x', 'other/b'])
	for _ in range(3):
		rc, output = run(['src/app', 'other/', '-d', 'out/', '-lt', '-rme', '-rf'], tmp_path)
		assert rc == 0 and (tmp_path / 'out/app/x').read_text() == 'src/tool/lib/x', output[-2000:]


def test_what_links_bring_goes_where_there_is_room_for_all_of_it(tmp_path, reset_hpcp_globals, monkeypatch):
	# (Each was held against the same free space: 190, and the second destination stayed empty.)
	_linked(tmp_path, [('src/app/l{}'.format(i), '../shared/{}'.format(i)) for i in range(5)], ['src/shared/{}'.format(i) for i in range(5)])
	room = {'one': 2 * hpcp._allocated_size(os.lstat(str(tmp_path / 'src/shared/0'))), 'two': 1 << 30}
	monkeypatch.setattr(hpcp, 'get_free_space_bytes', lambda path, reserved=False: room['one' if '/one' in path else 'two'])
	assert hpcp.hpcp([str(tmp_path / 'src/app')], [str(tmp_path / 'one') + '/', str(tmp_path / 'two') + '/'], link_tracking=True, single_thread=True) == 0
	assert [names(tmp_path / dest / 'shared') for dest in ('one', 'two')] == [['0', '1'], ['2', '3', '4']]


def test_folders_that_many_links_leave_are_noted_once(tmp_path, reset_hpcp_globals):
	# (Each was held again for each link: it is held once.)
	top = tmp_path.resolve()
	_linked(top, [('src/app/l{}'.format(i), '../far/' + 'd/../' * 150 + 'f') for i in range(30)], ['src/far/f', 'src/far/d/g'])
	assert len(hpcp._follow(str(top / 'src/app/l0'), str(top / 'out/app/l0'), hpcp._text_at, hpcp._text_at)[2]) == 3
	jobs, keep, asked = hpcp._track_links([(str(top / 'src/app' / 'l{}'.format(i)), [str(top / 'out/app' / 'l{}'.format(i))]) for i in range(30)], None, True, None, None)
	assert len(jobs) == len(asked) == 30 and len(keep) == 60 and names(top / 'out/far') == ['d/', 'f']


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


def test_a_run_that_is_stopped_leaves_one_folder_begun(tmp_path, monkeypatch, reset_hpcp_globals):
	# (All folders that links lead to were made before the first file went in, and the next run took each for whole: exit code 0, and nearly all was missing.)
	_linked(tmp_path, [('src/app/' + name, '../data/' + name) for name in 'abcd'], ['src/data/{}/in/f'.format(name) for name in 'abcd'])
	real = hpcp.copy_file
	def copy_file(src, *args, **how):
		if '/data/b/' in src:
			raise KeyboardInterrupt
		return real(src, *args, **how)
	monkeypatch.setattr(hpcp, 'copy_file', copy_file)
	assert hpcp.hpcp([str(tmp_path / 'src/app')], [str(tmp_path / 'out') + '/'], link_tracking=True, single_thread=True) == 130
	monkeypatch.undo()
	rc, output = run(['src/app', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out/data') == ['a/in/f', 'b/in/', 'c/in/f', 'd/in/f'], output[-2000:]


@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_an_exclude_of_all_that_a_linked_folder_holds_is_no_error(tmp_path, move):
	# (162 at each run, 212 for a move.)
	_linked(tmp_path, [('src/app/current', '../shared')], ['src/shared/new', 'src/app/a'])
	rc, output = run(['src/app', '-d', 'out/', '-lt', '-e', str(tmp_path / 'src/shared/*')] + move, tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['app/a', 'app/current', 'shared/'] and (tmp_path / 'out/app/current').is_dir(), output[-2000:]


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


# ---- such a source keeps the name that was typed, in every step

RELEASE = ['srv/rel[1]/f', 'srv/rel[1]/a.key', 'srv/rel[1]/k/s']


@pytest.mark.parametrize('exclude', ['current/k', 'current/*.key', '*/current/k', 'srv/current/k', './srv/current/k/', '{top}/srv/current/k', '{top}/srv/current/*.key', '{top}/srv/rel[1]/k'])
def test_an_exclude_holds_below_a_link_with_a_slash_by_the_name_that_was_typed(tmp_path, exclude):
	# (It was held against the name of the folder behind the link: a move took what it names along, a mirror removed it at the destination, and a comparison listed it.)
	_linked(tmp_path, [('srv/current', 'rel[1]')], RELEASE + ['out/k/old', 'out/b.key', 'out/extra'])
	kept, mine = ('a.key', 'b.key') if exclude.endswith('.key') else ('k/s', 'k/old')
	exclude = exclude.format(top=tmp_path)
	rc, output = run(['srv/current/', '-d', 'out/', '-e', exclude, '-dfl', 'rows'], tmp_path)
	rows = {line.split('\t')[1] for line in (tmp_path / 'rows').read_text().splitlines() if line[:2] in ('A\t', 'D\t', 'M\t')}
	assert rc == 0 and rows - {'k/'} == {'f', 'extra', 'k/s', 'k/old', 'a.key', 'b.key'} - {kept}, output[-2000:]  # (what the destination has of its own is listed)
	rc, output = run(['srv/current/', '-d', 'out/', '-e', exclude, '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == sorted({'f', 'k/s', 'a.key', mine} - {kept}), output[-2000:]
	rc, output = run(['srv/current/', '-d', 'moved/', '-e', exclude, '-rm', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'srv') == ['current', 'rel[1]/' + kept] and names(tmp_path / 'moved') == sorted({'f', 'k/s', 'a.key'} - {kept}), output[-2000:]


@pytest.mark.parametrize('exclude', ['current/cache', 'current/cache/', 'app/current/cache/*', 'current/*ache'])
def test_an_exclude_by_the_end_of_the_name_of_a_link_with_a_slash(tmp_path, exclude):
	# (It was held against the name of the folder alone: a move took it along, and a mirror removed it at the destination.)
	_linked(tmp_path, [('srv/app/current', 'rel/1')], ['srv/app/rel/1/f', 'srv/app/rel/1/cache/new', 'out/cache/old', 'elsewhere/x'])
	source = str(tmp_path / 'srv/app/current') + '/'
	rc, output = run([source, '-d', str(tmp_path / 'out') + '/', '-rme', '-rf', '-e', exclude], tmp_path / 'elsewhere')
	assert rc == 0 and names(tmp_path / 'out') == ['cache/old', 'f'], output[-2000:]
	rc, output = run([source, '-d', str(tmp_path / 'moved') + '/', '-rm', '-rf', '-e', exclude], tmp_path / 'elsewhere')
	assert rc == 0 and names(tmp_path / 'srv/app') == ['current', 'rel/1/cache/new'], output[-2000:]


@pytest.mark.parametrize('exclude', ['{top}/mnt/*', 'disk*', '.*'])
def test_an_exclude_of_where_a_link_with_a_slash_leads_says_nothing_of_it(tmp_path, exclude):
	# (`data/`, a link into /mnt, was left out by the '/mnt/*' of a general list: an empty backup, with exit code 0.)
	_linked(tmp_path, [('data', '.pool/disk1' if exclude == '.*' else 'mnt/disk1')], ['mnt/disk1/f', '.pool/disk1/f'])
	(tmp_path / 'out').mkdir()
	exclude = exclude.format(top=tmp_path)
	assert b'Added (in src, not in dest) count: 1' in run(['data/', '-d', 'out/', '-e', exclude, '-cfl'], tmp_path)[1]
	rc, output = run(['data/', '-d', 'out/', '-e', exclude], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['f'], output[-2000:]


@pytest.mark.parametrize('exclude', ['apps/current', 'current', 'curr*', 'current/', '{top}/ext/x'])
def test_a_link_with_a_slash_that_an_exclude_names_is_left_out(tmp_path, exclude):
	# (The shell's `apps/*/` gives the link its slash. What it leads to was moved, or landed among the others.)
	_linked(tmp_path, [('apps/current', '../ext/x')], ['apps/one/1', 'ext/x/p', 'out/p'])
	exclude = exclude.format(top=tmp_path)
	rc, output = run(['apps/current/', 'apps/one/', '-d', 'out/', '-e', exclude, '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['1', 'p'] and (tmp_path / 'out/p').read_text() == 'out/p', output[-2000:]
	rc, output = run(['apps/current/', 'apps/one/', '-d', 'moved/', '-e', exclude, '-rm', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'moved') == ['1'] and names(tmp_path / 'ext') == ['x/p'] and names(tmp_path / 'apps') == ['current'], output[-2000:]


@pytest.mark.parametrize('there', ['folder', 'link'])
@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_a_source_behind_a_link_and_a_dot_dot_is_the_one_that_the_kernel_finds(tmp_path, there, move):
	# (home/proj/../data/ is scratch/data. It was read as home/data, a link to another folder: that one was copied, or moved, with exit code 0.)
	_linked(tmp_path, [('home/data', '../archive'), ('home/proj', '../scratch/proj')] + ([('scratch/data', 'v1')] if there == 'link' else []),
		['scratch/proj/x', 'scratch/{}/right'.format('v1' if there == 'link' else 'data'), 'archive/other'])
	rc, output = run(['home/proj/../data/', '-d', 'out/'] + move, tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['right'] and names(tmp_path / 'archive') == ['other'], output[-2000:]


def test_an_image_gets_a_link_with_a_slash_as_a_folder_of_its_name(tmp_path, monkeypatch, reset_hpcp_globals):
	# (It got the folder by its real name, and nothing named `current`.)
	_linked(tmp_path, [('app/current', 'releases/1')], ['app/releases/1/f', 'x.img'])
	(tmp_path / 'mounted').mkdir()
	monkeypatch.setattr(hpcp, 'get_dest_from_image', lambda *args, **how: (str(tmp_path / 'mounted') + '/', str(tmp_path / 'mounted')))
	assert hpcp.hpcp([str(tmp_path / 'app/current') + '/'], dest_image=str(tmp_path / 'x.img'), single_thread=True) == 0
	assert names(tmp_path / 'mounted' / str(tmp_path)[1:]) == ['app/current/f']


def test_a_new_image_has_room_for_what_a_link_with_a_slash_leads_to(tmp_path, monkeypatch, reset_hpcp_globals):
	_linked(tmp_path, [('app/current', 'releases/1')], [])
	write(tmp_path / 'app/releases/1/f', 'x' * 100000)
	sizes = []
	def plan(size, room=0):
		sizes.append(size)
		raise RuntimeError('Seen: enough')
	monkeypatch.setattr(hpcp, '_plan_dest_images', plan)
	with pytest.raises(RuntimeError):
		hpcp.create_image(str(tmp_path / 'x.img'), str(tmp_path), [], [str(tmp_path / 'app/current') + '/'], [])
	assert sizes[0] > 100000


def test_a_mirror_leaves_the_link_that_is_its_source(tmp_path):
	# (It was extra in www, and went: the next run found no source.)
	_linked(tmp_path, [('www/current', '../data/1')], ['data/1/f', 'www/old'])
	for _ in range(2):
		rc, output = run(['www/current/', '-d', 'www/', '-rme', '-rf'], tmp_path)
		assert rc == 0 and names(tmp_path / 'www') == ['current', 'f'] and names(tmp_path / 'data') == ['1/f'], output[-2000:]


def test_a_move_of_a_link_to_the_root_with_a_slash_is_refused(tmp_path):
	os.symlink('/', str(tmp_path / 'r'))
	for typed in ('/r/', '/r/.'):
		with pytest.raises(RuntimeError, match='will not remove the filesystem root'):
			hpcp._without_dot_names([str(tmp_path) + typed], move=True)
	assert hpcp._without_dot_names([str(tmp_path / 'r')], move=True)  # (the link)


@pytest.mark.parametrize('sources', [['app/current/', 'app'], ['app', 'app/current/'], ['app/current/', 'app/releases/1'], ['app/current/', 'app/current'], ['app/current', 'app/current/'], ['app/current/', 'app/current/d']], ids=' '.join)
@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_a_link_with_a_slash_beside_a_source_that_it_shares_files_with(tmp_path, sources, move):
	_linked(tmp_path, [('app/current', 'releases/1'), ('app/releases/1/l', 'f'), ('app/releases/1/d/m', '../f')], ['app/releases/1/f', 'app/releases/1/d/g'])
	inside = ['d/g', 'd/m', 'f', 'l']
	beside = {'app': ['app/current'] + ['app/releases/1/' + name for name in inside], 'app/releases/1': ['1/' + name for name in inside], 'app/current': ['current']}
	for number in range(1 if move else 2):
		rc, output = run(sources + ['-d', 'out/'] + move, tmp_path)
		assert rc == 0 and names(tmp_path / 'out') == sorted(inside + [name for source in sources for name in beside.get(source, ())]), output[-2000:]
	if move:
		left = [name for name in names(tmp_path / 'app') if not name.endswith('/')]
		assert left == ([] if 'app' in sources or 'app/current' in sources else ['current'])


@pytest.mark.parametrize('sources', [['src/lb/x', 'src'], ['src/lb/x', 'src/lb']], ids=' '.join)
def test_a_source_that_is_reached_through_a_link_of_another_leaves_that_link(tmp_path, sources):
	# (The copy of the link became a folder that held a link which leads nowhere, with exit code 0.)
	_linked(tmp_path, [('src/lb', '../far'), ('far/x/l', 'g')], ['far/x/g'])
	for _ in range(2):
		rc, output = run(sources + ['-d', 'out/'], tmp_path)
		link = 'src/lb' if 'src' in sources else 'lb'
		assert rc == 0 and names(tmp_path / 'out') == sorted([link, 'x/g', 'x/l']) and os.readlink(str(tmp_path / 'out' / link)) == '../far', output[-2000:]


@pytest.mark.parametrize('by_path', [False, True], ids=['held', 'by-path'])
@pytest.mark.parametrize('move', [False, True], ids=['copy', 'move'])
def test_a_link_with_a_slash_that_is_led_elsewhere_while_it_is_copied_is_an_error(tmp_path, monkeypatch, capsys, reset_hpcp_globals, by_path, move):
	# (A deploy that ends meanwhile. By path, as on macOS, the copy could be of both releases.)
	_linked(tmp_path, [('current', '1')], ['1/a', '1/b', '2/a', '2/b'])
	copy_file = hpcp.copy_file
	def copied(src, *args, **how):
		done = copy_file(src, *args, **how)
		if os.readlink(str(tmp_path / 'current')) == '1':
			os.unlink(str(tmp_path / 'current'))
			os.symlink('2', str(tmp_path / 'current'))
		return done
	monkeypatch.setattr(hpcp, 'copy_file', copied)
	if by_path:
		monkeypatch.setattr(hpcp, '_PATH_FDS', False)
	rc = hpcp.hpcp([str(tmp_path / 'current') + '/'], [str(tmp_path / 'out') + '/'], single_thread=True, remove=move, remove_force=move)
	assert rc == (212 if move else 190) and 'leads elsewhere now' in capsys.readouterr().err and names(tmp_path / '1') == names(tmp_path / '2') == ['a', 'b']


@pytest.mark.parametrize('source, at, own', [('app/current/', 'w/', ['w/e/g', 'w/e/up', 'w/e/x/f', 'w/e/x/up']), ('app/current/x/', '', ['w/e/f', 'w/e/up'])], ids=['the-link', 'below-it'])
def test_what_a_link_in_a_linked_source_leads_to_comes_as_the_folder_that_it_is(tmp_path, source, at, own):
	# (Where that was the folder behind the source's own link, that link was copied in its place, and the folder beside it.)
	_linked(tmp_path, [('app/current', 'rel/1'), ('app/rel/1/x/up', '../../1'), ('app/rel/1/up', '../2')], ['app/rel/1/x/f', 'app/rel/1/g', 'app/rel/2/h'])
	for _ in range(2):
		rc, output = run([source, '-d', 'q/w/e/', '-lt'], tmp_path)
		assert rc == 0 and names(tmp_path / 'q') == sorted(own + [at + name for name in ('1/g', '1/up', '1/x/f', '1/x/up', '2/h')]), (names(tmp_path / 'q'), output[-2000:])


# ---- a source that an exclude leaves out whole

@pytest.mark.parametrize('exclude, into', [('r2/', 'r2'), ('r2*', 'r2'), ('r2/*', 'r2'), ('r2/', 'r2/sub')])
@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_a_link_that_leads_into_a_source_that_is_left_out_whole_is_left_out_with_it(tmp_path, exclude, into, move):
	# (`runs/*/ -e r2/` with latest -> r2: a move took the files of r2 through latest/, with exit code 0.)
	_linked(tmp_path, [('runs/latest', into)], ['runs/r1/a', 'runs/r2/b', 'runs/r2/sub/s'])
	rc, output = run(['latest/', 'r1/', 'r2/', '-d', '../arch/', '-e', exclude] + move, tmp_path / 'runs')
	assert rc == 0 and names(tmp_path / 'arch') == ['a'], output[-2000:]
	assert names(tmp_path / 'runs') == (['latest', 'r2/b', 'r2/sub/s'] if move else ['latest', 'r1/a', 'r2/b', 'r2/sub/s']), output[-2000:]


@pytest.mark.parametrize('move', [False, True], ids=['copy', 'move'])
def test_a_link_with_a_slash_that_is_left_out_and_led_elsewhere_is_no_error(tmp_path, monkeypatch, capsys, reset_hpcp_globals, move):
	# (`app/*/ -e current` with a deploy meanwhile ended with 190, a move with 212 and nothing removed, though nothing of current/ was copied.)
	_linked(tmp_path, [('app/current', '1')], ['app/1/a', 'app/2/b', 'app/other/o'])
	create_sym_links = hpcp.create_sym_links
	def deployed(*args, **how):
		os.unlink(str(tmp_path / 'app/current'))
		os.symlink('2', str(tmp_path / 'app/current'))
		return create_sym_links(*args, **how)
	monkeypatch.setattr(hpcp, 'create_sym_links', deployed)
	rc = hpcp.hpcp([str(tmp_path / 'app/current') + '/', str(tmp_path / 'app/other') + '/'], [str(tmp_path / 'out') + '/'], exclude=['current'], single_thread=True, remove=move, remove_force=move)
	assert rc == 0 and 'leads elsewhere' not in capsys.readouterr().err and names(tmp_path / 'out') == ['o'] and names(tmp_path / 'app/1') == ['a']


# ---- a link to the destination

@pytest.mark.parametrize('flags', [['-rm', '-rf'], ['-rm', '-rme', '-rf'], ['-rm', '-rf', '-d', 't2/'], ['-rme', '-rf']], ids=' '.join)
def test_a_link_that_a_glob_brings_and_that_leads_to_the_destination_is_left_out(tmp_path, flags):
	# (`proj/*/ -d target/ -rm` ended with 241 and moved nothing, where 10.10 left that one out and moved the rest.)
	_linked(tmp_path, [('proj/latest', '../target')], ['proj/a/fa', 'proj/b/fb', 'target/ft'])
	rc, output = run(['proj/a/', 'proj/b/', 'proj/latest/', '-d', 'target/'] + flags, tmp_path)
	assert rc == 0 and b'Left out' in output and names(tmp_path / 'target') == ['fa', 'fb', 'ft'], output[-2000:]
	assert names(tmp_path / 'proj') == (['latest'] if '-rm' in flags else ['a/fa', 'b/fb', 'latest']), output[-2000:]


def test_a_move_of_a_link_to_its_own_destination_leaves_it_out(tmp_path):
	# (241, where 10.10 did nothing and ended with 0.)
	_linked(tmp_path, [('app/current', 'releases/1')], ['app/releases/1/f'])
	rc, output = run(['app/current/', '-d', 'app/releases/1/', '-rm', '-rf'], tmp_path)
	assert rc == 0 and b'Left out' in output and names(tmp_path / 'app') == ['current', 'releases/1/f'], output[-2000:]


# ---- an image in which a folder and a link want one place

@pytest.mark.parametrize('sources', [['app', 'app/current/'], ['app/current/', 'app'], ['app/*/', 'app/']], ids=' '.join)
@pytest.mark.parametrize('move', [False, True], ids=['copy', 'move'])
def test_an_image_gets_the_folder_where_a_link_with_a_slash_and_its_link_want_one_place(tmp_path, monkeypatch, capsys, reset_hpcp_globals, sources, move):
	# (162 at every run, 212 for a move, where 10.10 ended with 0.)
	_linked(tmp_path, [('app/current', 'releases/1')], ['app/releases/1/f', 'app/other/o', 'x.img'])
	(tmp_path / 'mounted').mkdir()
	monkeypatch.setattr(hpcp, 'get_dest_from_image', lambda *args, **how: (str(tmp_path / 'mounted') + '/', str(tmp_path / 'mounted')))
	monkeypatch.setattr(hpcp.time, 'sleep', lambda seconds: None)  # (its pause for a runner who is not root)
	if sources == ['app/*/', 'app/']:  # (as the shell expands it)
		sources = ['app/current/', 'app/other/', 'app/releases/', 'app/']
	sources = [str(tmp_path) + '/' + source for source in sources]
	image = tmp_path / 'mounted' / str(tmp_path)[1:]
	for number in range(1 if move else 2):  # (and again onto the same image)
		rc = hpcp.hpcp(list(sources), dest_image=str(tmp_path / 'x.img'), single_thread=True, remove=move, remove_force=move)
		assert rc == 0 and names(image) == ['app/current/f', 'app/other/o', 'app/releases/1/f'], capsys.readouterr()
	if move:  # (the image has no place for the link: it stays, and is named)
		assert names(tmp_path / 'app') == ['current'] and str(tmp_path / 'app/current') in capsys.readouterr().err


def test_an_image_gets_the_link_where_the_folder_is_left_out(tmp_path, monkeypatch, reset_hpcp_globals):
	_linked(tmp_path, [('app/current', 'releases/1')], ['app/releases/1/f', 'x.img'])
	(tmp_path / 'mounted').mkdir()
	monkeypatch.setattr(hpcp, 'get_dest_from_image', lambda *args, **how: (str(tmp_path / 'mounted') + '/', str(tmp_path / 'mounted')))
	monkeypatch.setattr(hpcp.time, 'sleep', lambda seconds: None)
	assert hpcp.hpcp([str(tmp_path / 'app'), str(tmp_path / 'app/current') + '/'], dest_image=str(tmp_path / 'x.img'), exclude=['current/'], single_thread=True) == 0
	assert os.readlink(str(tmp_path / 'mounted' / str(tmp_path)[1:] / 'app/current')) == 'releases/1'


# ---- a move behind a link of another user's

@pytest.mark.parametrize('link, folder, theirs', [(0, 7, False), (7, 7, False), (5, 7, False), (6, 7, True), (6, 0, True)])
def test_whose_link_a_move_goes_by(tmp_path, monkeypatch, link, folder, theirs):
	# (link, folder: whose they are; 5 is who runs it.)
	os.mkdir(str(tmp_path / 'far'))
	os.symlink('far', str(tmp_path / 'current'))
	monkeypatch.setattr(os, 'geteuid', lambda: 5)
	monkeypatch.setattr(os, 'lstat', lambda path, real=os.lstat: argparse.Namespace(st_uid=link) if str(path).endswith('/current') else real(path))
	monkeypatch.setattr(os, 'stat', lambda path, real=os.stat, **how: argparse.Namespace(st_uid=folder) if str(path).endswith('/far') else real(path, **how))
	found = hpcp._anothers_link(str(tmp_path / 'current') + '/', str(tmp_path / 'far'))
	monkeypatch.undo()
	assert found is theirs


@pytest.mark.parametrize('beside', ['in/other', 'in'])
def test_a_move_takes_nothing_away_behind_a_link_of_another_user(tmp_path, monkeypatch, capsys, reset_hpcp_globals, beside):
	# (The folder was moved, exit code 0. 10.10: 212, and nothing was touched. Also where another source holds the link.)
	_linked(tmp_path, [('in/current', '../far')], ['far/f', 'far/sub/g', 'in/other/h'])
	monkeypatch.setattr(hpcp, '_anothers_link', lambda src, folder: True)
	assert hpcp.hpcp([str(tmp_path / 'in/current') + '/', str(tmp_path / beside)], [str(tmp_path / 'out') + '/'], remove=True, remove_force=True, single_thread=True) == 212
	done, said = capsys.readouterr()
	assert 'Removing the {} files and links'.format(2 if beside == 'in' else 1) in done, done  # (nothing below the link is counted, or asked about)
	assert 'the link is neither' in said and 'Remove process exception' not in said and 'Remove directory failed' not in said, said
	assert names(tmp_path / 'far') == ['f', 'sub/g'] and names(tmp_path / 'in') == (['current'] if beside == 'in/other' else [])


@root_only
@pytest.mark.parametrize('link, folder, rc', [(65534, 0, 212), (65534, 65534, 0), (0, 65534, 0)], ids=['another-users', 'one-owner', 'roots'])
def test_a_move_by_root_behind_the_link_of_a_user(tmp_path, link, folder, rc):
	_linked(tmp_path, [('in/current', '../far')], ['far/f'])
	os.lchown(str(tmp_path / 'in/current'), link, link)
	os.chown(str(tmp_path / 'far'), folder, folder)
	got, output = run(['in/current/', '-d', 'out/', '-rm', '-rf'], tmp_path)
	assert got == rc and names(tmp_path / 'out') == ['f'] and (tmp_path / 'far/f').exists() == (rc == 212), output[-2000:]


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


@pytest.mark.parametrize('sources', [['src/a', 'src/a/'], ['src/a/', 'src/a']], ids=' '.join)
@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_the_links_of_a_folder_that_is_given_twice_come_at_both_places(tmp_path, sources, move):
	# (`out/a` or `out` was made without them, with exit code 0.)
	_linked(tmp_path, [('src/a/l', 'f')], ['src/a/f'])
	rc, output = run(sources + ['-d', 'out/'] + move, tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['a/f', 'a/l', 'f', 'l'], output[-2000:]


def test_a_source_that_is_left_out_whole_gets_no_links_of_an_inner_one(tmp_path):
	# (out/src/a/l was made for `src`, which the exclude leaves out: it took the place of the destination's own.)
	_linked(tmp_path, [('src/a/l', 'f'), ('out/src/a/l', 'MINE')], ['src/a/f'])
	rc, output = run(['src/a', 'src', '-d', 'out/', '-e', 'src/'], tmp_path)
	assert rc == 0 and os.readlink(str(tmp_path / 'out/src/a/l')) == 'MINE' and names(tmp_path / 'out') == ['a/f', 'a/l', 'src/a/l'], output[-2000:]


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


# (list made as, in, compared as, in): 'full' holds g, s/f, s/in/h and s/l in x/src; 'lone' holds s alone, with s/f and a folder s in it
SPELLINGS = [('x/src/', '', 'x/src/s/..', ''), ('.', 'x/src', '..', 'x/src/s'), ('{top}/x/src/s/..', '', 'x/src/s/..', ''), ('{top}/x/src/', '', '..', 'x/src/s'),
	('x/src/s/..', '', 'x/src/s/..', ''), ('..', 'x/src/s', '..', 'x/src/s'), ('x/src/s/..', '', '..', 'x/src/s')]


# (A list made as '..' in a folder that is alone in its parent and holds one of its own name names nothing that tells it from a list of x/src/: limitations.md.)
@pytest.mark.parametrize('tree, made, made_in, compared, compared_in', [(tree,) + spelling for tree in ('full', 'lone', 'lone-twin') for spelling in SPELLINGS if (tree, spelling[0]) != ('lone-twin', '..')],
	ids=lambda value: value or '-')
def test_a_stored_list_is_compared_right_however_it_and_the_source_are_spelled(tmp_path, tree, made, made_in, compared, compared_in):
	# (A list of x/src/ compared as x/src/s/.. showed all as added and as deleted; so did a list of '..' made in the only folder of another, with no '../' line.)
	write(tmp_path / 'x/src/s/f')
	if tree == 'full':
		write(tmp_path / 'x/src/g')
		write(tmp_path / 'x/src/s/in/h')
		os.symlink('../g', str(tmp_path / 'x/src/s/l'))
	elif tree == 'lone-twin':
		write(tmp_path / 'x/src/s/s/f', 'twin')
	lst = str(tmp_path / 'LIST')
	assert run([made.format(top=os.path.realpath(str(tmp_path))), '-fl', lst], tmp_path / made_in)[0] == 0
	command = [compared, '-fl', lst, '-dfl', str(tmp_path / 'rows')]
	def rows():
		rc, output = run(command, tmp_path / compared_in)
		assert rc == 0, output[-2000:]
		return [line.split('\t')[:2] for line in (tmp_path / 'rows').read_text().splitlines() if line[:2] in ('A\t', 'D\t', 'M\t')]
	assert rows() == []
	write(tmp_path / 'x/src/s/f', 'other')
	write(tmp_path / 'x/src/s/new')
	assert rows() == [['A', 's/new'], ['M', 's/f']]


@pytest.mark.parametrize('made, made_in', [('x/', ''), ('.', 'x')], ids=lambda value: value or '-')
def test_a_stored_list_of_the_folder_is_not_read_as_one_of_a_folder_above(tmp_path, made, made_in):
	# (The files went down into the only folder, and the list read from there named more of them: 0 added, 1 deleted, with exit code 0.)
	for number in range(3):
		write(tmp_path / 'x/f{}'.format(number))
	os.mkdir(str(tmp_path / 'x/s'))
	lst = str(tmp_path / 'LIST')
	assert run([made, '-fl', lst], tmp_path / made_in)[0] == 0
	for number in range(3):
		os.rename(str(tmp_path / 'x/f{}'.format(number)), str(tmp_path / 'x/s/f{}'.format(number)))
	rc, output = run(['x/s/..', '-fl', lst, '-dfl', str(tmp_path / 'rows')], tmp_path)
	rows = [line.split('\t')[:2] for line in (tmp_path / 'rows').read_text().splitlines() if line[:2] in ('A\t', 'D\t', 'M\t')]
	assert rc == 0 and rows == [['D', 'f0'], ['D', 'f1'], ['D', 'f2'], ['A', 's/f0'], ['A', 's/f1'], ['A', 's/f2']], (rows, output[-2000:])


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


@pytest.mark.parametrize('there', [False, True], ids=['new', 'there-before'])
def test_a_dd_image_that_cannot_be_attached_leaves_no_new_file(tmp_path, monkeypatch, reset_hpcp_globals, there):
	# (As create_image's: a new -dd image stayed behind.)
	monkeypatch.setattr(hpcp, 'get_partition_infos', lambda source: {source: {'size': 0, 'disk_identifier': 'x', 'sector_size': 512}, '1': {'size': 1 << 20}})
	monkeypatch.setattr(hpcp, '_partition_table_type', lambda source: 'gpt')
	monkeypatch.setattr(hpcp, 'run_command_in_multicmd_with_path_check', lambda command, **how: [''])
	monkeypatch.setattr(hpcp, '_write_area', lambda *args: None)
	def refuse(path, **how):
		raise RuntimeError('Command not found: losetup')
	monkeypatch.setattr(hpcp, 'create_loop_device', refuse)
	image = tmp_path / 'clone.img'
	if there:
		image.write_bytes(b'old')
	with pytest.raises(RuntimeError):
		hpcp.create_dd_dest_part_table('/dev/fake', dest_path=str(image))
	assert os.listdir(str(tmp_path)) == ['clone.img'] * there

