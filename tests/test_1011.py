'''hpcp 10.11: a link that leads nowhere after -lt is an error, a source that is a link with a slash behind it, one source in another, what a refused image leaves, and a stored list of links whose targets have a '..'.'''
import os
import stat
import subprocess
import sys

import pytest

import hpcp
import links_oracle
from test_1006_names import first_lines, names
from test_1010x import SEEDS, _linked
from test_990 import _a_socket, _cli_as_macos_takes_a_socket
from test_landings import run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')


def _says(root, *links):
	return {name: os.readlink(str(root / name)) for name in links}


# ---- -lt: a run that ends with 0 leaves no link that leads nowhere

@pytest.mark.parametrize('first', range(0, 60, 10))
def test_after_a_run_with_exit_code_0_no_link_that_leads_somewhere_leads_nowhere(tmp_path, first):
	'''Random trees, each copied twice with something new in between, judged by the trees alone (links_oracle).'''
	wrong = []
	for seed in range(first, first + 10):
		for entry in links_oracle.one(str(tmp_path / str(seed)), seed, lambda argv, root: run(argv, root)):
			if not entry[3] and any(flaw[0] == 'DEAD' for flaw in entry[4]):
				wrong.append((seed,) + entry)
	assert not wrong, wrong[:2]


@pytest.mark.parametrize('move', [[], ['-rm', '-rf'], ['-rme', '-rf']], ids=['copy', 'move', 'mirror'])
def test_a_link_that_goes_through_a_linked_folder_and_up_again_is_named(tmp_path, move):
	# (hpcp does not follow it. Its copy led nowhere, with a note and exit code 0: a move removed the source, a mirror cleaned.)
	_linked(tmp_path, [('src/bin/lib', '../cur/../lib/so'), ('src/cur', 'sw/1')], ['src/bin/x', 'src/sw/1/f', 'src/sw/lib/so', 'out/bin/extra'])
	rc, output = run(['src/bin', '-d', 'out/', '-lt'] + move, tmp_path)
	assert rc == (212 if move else 162) and b'Failed to bring what a link leads to' in output and str(tmp_path / 'src/sw/lib/so').encode() in output, output[-2000:]
	assert names(tmp_path / 'src/bin') == ['lib', 'x'] and names(tmp_path / 'out/bin') == ['extra', 'lib', 'x']
	assert run(['src/bin', 'src/cur', 'src/sw', '-d', 'out/', '-lt'] + move, tmp_path)[0] == 0 and (tmp_path / 'out/bin/lib').read_text() == 'src/sw/lib/so'


def test_a_link_that_led_through_one_of_the_destination_s_own_is_named_and_comes_with_the_next_run(tmp_path):
	# (`out/bin` became a folder with vi alone, and etc/sh led nowhere until the next run: exit code 0.)
	_linked(tmp_path, [('src/bin', 'usr/bin'), ('src/etc/sh', '../bin/sh'), ('src/etc/vi', '../bin/vi'), ('out/bin', 'usr/bin')], ['src/usr/bin/sh', 'src/usr/bin/vi', 'out/usr/bin/sh'])
	for code in (162, 0):
		rc, output = run(['src/etc', '-d', 'out/', '-lt'], tmp_path)
		assert rc == code and (b'src/etc/sh' in output.partition(b'Failed to bring what a link leads to')[2]) is bool(code), output[-2000:]
	assert (tmp_path / 'out/etc/sh').read_text() == 'src/usr/bin/sh' and names(tmp_path / 'out/usr') == ['bin/sh']


@pytest.mark.parametrize('source, dest', [('home/u/app', 'out/a/b/'), ('home/u/app/', 'out/a/b/app/')])
def test_a_link_that_climbs_above_the_link_that_its_source_was_named_through(tmp_path, source, dest):
	# (home/shared is another folder than mnt/shared, which app/data leads to. In 10.10 the copy led nowhere, with a note and exit code 0.)
	_linked(tmp_path, [('home/u', '../mnt/u'), ('mnt/u/app/data', '../../shared')], ['mnt/shared/f', 'mnt/u/app/a', 'home/shared/f'])
	for _ in range(2):
		rc, output = run([source, '-d', dest, '-lt'], tmp_path)
		assert rc == 0 and names(tmp_path / 'out') == ['a/b/app/a', 'a/b/app/data', 'a/shared/f'] and (tmp_path / 'out/a/b/app/data/f').read_text() == 'mnt/shared/f', output[-2000:]


@pytest.mark.parametrize('exclude, comes', [([], True), (['-e', 'logs'], True), (['-e', 'app/shared/config'], False)], ids=['all', 'logs', 'config'])
def test_a_release_by_its_link_with_what_its_links_lead_to(tmp_path, exclude, comes):
	_linked(tmp_path, [('app/current', 'releases/5'), ('app/releases/5/config', '../../shared/config'), ('app/releases/5/logs', '../../shared/logs')], ['app/releases/5/f', 'app/shared/config/db', 'app/shared/logs/l'])
	rc, output = run(['app/current/', '-d', 'x/y/bak/', '-lt'] + exclude, tmp_path)
	assert rc == 0 and names(tmp_path / 'x') == sorted(['shared/config/db'] * comes + ['shared/logs/l'] * (exclude[-1:] != ['logs']) + ['y/bak/config', 'y/bak/f'] + ['y/bak/logs'] * (exclude[-1:] != ['logs'])), output[-2000:]


@pytest.mark.parametrize('sources', [['src/app'], ['src/app', 'src/ext']], ids=['app', 'app-ext'])
def test_links_that_lead_through_one_to_what_an_exclude_leaves_out_are_no_error(tmp_path, sources):
	# (Straight, by two links, by a link of a linked folder. 10.10: 162 for conf, and nothing said of the others.)
	_linked(tmp_path, [('src/app/current', 'releases/2'), ('src/app/conf', 'current/conf.yml'), ('src/app/conf2', 'conf'), ('src/app/far', '../ext/in'), ('src/ext/in', '../app/releases')], ['src/app/releases/2/conf.yml', 'src/app/a', 'src/ext/b'])
	for move in ([], ['-rm', '-rf']):
		rc, output = run(sources + ['-d', 'out/', '-lt', '-e', 'releases'] + move, tmp_path)
		assert rc == 0 and b'Failed' not in output and names(tmp_path / 'out/app') == ['a', 'conf', 'conf2', 'current', 'far'], output[-2000:]


@pytest.mark.parametrize('text, exclude', [('cur/../cache', 'cache/'), ('cur/../lib/so', 'cur'), ('gen/../bin/f', 'gen')], ids=['the-target', 'a-link-on-the-way', 'a-folder-on-the-way'])
@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_what_an_exclude_leaves_out_of_a_way_that_goes_up_again_is_no_error(tmp_path, move, text, exclude):
	# (162: cache/ was asked of the folder that the link leads to as of a file, and nothing was asked of what a '..' leaves again.)
	_linked(tmp_path, [('src/app/cur', 'sw/1'), ('src/app/l', text), ('src/app/l2', 'l')], ['src/app/sw/cache/f', 'src/app/sw/lib/so', 'src/app/sw/1/g', 'src/app/gen/x', 'src/app/bin/f'])
	rc, output = run(['src/app', '-d', 'out/', '-lt', '-e', exclude] + move, tmp_path)
	assert rc == 0 and b'Failed' not in output and os.readlink(str(tmp_path / 'out/app/l')) == text, output[-2000:]
	assert not os.path.exists(str(tmp_path / 'out/app/l')) and os.readlink(str(tmp_path / 'out/app/l2')) == 'l'


@pytest.mark.parametrize('exclude', ['releases/*/secret.key', 'releases/5/secret.key', '{top}/src/app/releases/5/secret.key', 'releases/*', 'secret.key'])
@pytest.mark.parametrize('move', [[], ['-rme', '-rf']], ids=['copy', 'mirror'])
def test_what_an_exclude_leaves_out_by_the_name_behind_a_copied_link_is_no_error(tmp_path, move, exclude):
	# (conf leads through current to releases/5: the exclude was asked of current/secret.key alone, and conf was named at every run, 162, or 212 and a mirror cleaned nothing.)
	_linked(tmp_path, [('src/app/current', 'releases/5'), ('src/app/conf', 'current/secret.key')], ['src/app/releases/5/secret.key', 'src/app/releases/5/a', 'out/app/extra'])
	rc, output = run(['src/app', '-d', 'out/', '-lt', '-e', exclude.format(top=tmp_path)] + move, tmp_path)
	assert rc == 0 and b'Failed' not in output and os.readlink(str(tmp_path / 'out/app/conf')) == 'current/secret.key', output[-2000:]
	assert not os.path.exists(str(tmp_path / 'out/app/conf')) and os.path.exists(str(tmp_path / 'out/app/extra')) is not bool(move), names(tmp_path / 'out')


@pytest.mark.parametrize('text', ['../old/../shared/x', '../shared/x/', 'a/../m'], ids=['a-folder-that-is-gone', 'a-slash-behind-a-file', 'through-a-file'])
@pytest.mark.parametrize('move', [[], ['-rm', '-rf'], ['-rme', '-rf']], ids=['copy', 'move', 'mirror'])
def test_a_link_that_leads_nowhere_at_the_source_either_is_no_error(tmp_path, move, text):
	# (By its text it leads to a file that is there, and that comes; the kernel finds nothing, in the source or in the copy. It was named, 162 or 212 at each run; 10.10 ended 0.)
	_linked(tmp_path, [('src/app/l', text)], ['src/app/a', 'src/app/m', 'src/shared/x', 'out/app/extra'])
	assert not os.path.exists(str(tmp_path / 'src/app/l'))
	rc, output = run(['src/app', '-d', 'out/', '-lt'] + move, tmp_path)
	assert rc == 0 and b'Failed' not in output and os.readlink(str(tmp_path / 'out/app/l')) == text, output[-2000:]
	assert os.path.exists(str(tmp_path / 'src/app')) is ('-rm' not in move) and os.path.exists(str(tmp_path / 'out/app/extra')) is ('-rme' not in move)


def test_a_link_three_deep_to_what_is_left_out_is_no_error(tmp_path):
	# (Asked in the order in which the links were made, the first was asked before the second, which a linked folder had brought: 162.)
	_linked(tmp_path, [('src/app/l', '../ext/b'), ('src/ext/b', '../ext2/c'), ('src/ext2/c', '../app/releases')], ['src/app/a', 'src/app/releases/x'])
	rc, output = run(['src/app', '-d', 'out/', '-lt', '-e', 'releases'], tmp_path)
	assert rc == 0 and b'Failed' not in output and os.readlink(str(tmp_path / 'out/ext2/c')) == '../app/releases', output[-2000:]


def test_a_folder_that_a_destination_has_keeps_its_files_beside_another_destination(tmp_path):
	# (Where the other one had none: the folder that was begun there made this one count as begun too, and its f was replaced, exit code 0.)
	_linked(tmp_path, [('src/app/a', '../shared/x'), ('src/app/b', '../shared')], ['src/shared/f', 'src/shared/x', 'd1/shared/f', 'd2/old'])
	for _ in range(2):
		rc, output = run(['src/app', '-d', 'd1/', '-d', 'd2/', '-lt'], tmp_path)
		assert rc == 0 and (tmp_path / 'd1/shared/f').read_text() == 'd1/shared/f' and (tmp_path / 'd1/app/a').read_text() == 'src/shared/x', output[-2000:]


@pytest.mark.parametrize('move, expected', [([], 162), (['-rm', '-rf'], 212)], ids=['copy', 'move'])
def test_a_file_where_the_way_of_a_link_needs_a_folder_is_named(tmp_path, move, expected):
	# (Several -d: the link led to that file and sh/y was nowhere, exit code 0, and a move took app away. 10.10: 213.)
	_linked(tmp_path, [('app/a', '../sh/x'), ('app/b', '../sh')], ['app/f', 'sh/x', 'sh/y', 'o1/sh'])
	(tmp_path / 'o2').mkdir()
	rc, output = run(['app', '-d', 'o1/', '-d', 'o2/', '-lt'] + move, tmp_path)
	assert rc == expected and b'Failed to bring what a link leads to' in output and os.path.exists(str(tmp_path / 'app/b')), output[-2000:]


def test_a_file_that_is_there_stays_where_the_folder_of_the_link_is_not_there_yet(tmp_path):
	# (-nds: `..` of a folder that is not there leads nowhere, so shared/x counted as missing and was replaced, exit code 0.)
	_linked(tmp_path, [('src/app/d/l', '../../shared/x')], ['src/shared/x', 'src/app/a', 'out/shared/x'])
	rc, output = run(['src/app', '-d', 'out/', '-lt', '-nds'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/app/d/l').read_text() == 'out/shared/x', output[-2000:]


def test_an_absolute_link_that_is_what_a_link_leads_to_stays_one(tmp_path):
	os.makedirs(str(tmp_path / 'src/x'), 0o700)
	_linked(tmp_path, [('src/x/set', str(tmp_path / 'disk')), ('src/app/data', '../x/set')], ['disk/a'])
	rc, output = run(['src/app', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and _says(tmp_path / 'out', 'x/set') == {'x/set': str(tmp_path / 'disk')} and names(tmp_path / 'out') == ['app/data', 'x/set'], output[-2000:]
	assert (tmp_path / 'out/x').stat().st_mode & 0o777 == 0o700  # (0755: a folder made for such a link alone had the defaults)


def test_parts_of_two_folders_of_one_name_go_into_one(tmp_path):
	# (162: "p/shared/2 has its place", which there is not.)
	_linked(tmp_path, [('p/a/x', '../shared'), ('q/b/y', '../shared/2')], ['p/shared/1', 'q/shared/2', 'q/shared/3'])
	rc, output = run(['p/a', 'q/b', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['a/x', 'b/y', 'shared/1', 'shared/2'], output[-2000:]


def test_a_source_that_was_named_through_a_link_keeps_its_excludes(tmp_path):
	_linked(tmp_path, [('disk', 'real/deep'), ('real/deep/src/l', '../shared')], ['real/deep/shared/a.tmp', 'real/deep/shared/b'])
	rc, output = run(['disk/src', '-d', 'out/', '-lt', '-e', str(tmp_path / 'disk/shared/*.tmp')], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['shared/b', 'src/l'], output[-2000:]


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


def test_a_link_that_goes_deep_and_up_again_asks_about_each_folder_once(tmp_path, monkeypatch):
	# (Each `..` asked about all the folders above it anew: a second of CPU for one link of 4,000 characters.)
	_linked(tmp_path, [('app/l', '../x/' + 'd/' * 150 + '../' * 150 + 'f')], ['x/f'])  # (XFS takes 1,024 characters at most.)
	asked = []
	monkeypatch.setattr(hpcp, 'is_excluded', lambda path, *how, real=hpcp.is_excluded: asked.append(path) or real(path, *how))
	assert not hpcp._excluded_on_the_way(str(tmp_path / 'app/l'), hpcp.format_exclude(['nothing'])) and 150 <= len(asked) <= 301
	assert hpcp._excluded_on_the_way(str(tmp_path / 'app/l'), hpcp.format_exclude([str(tmp_path / 'x/d')]))


@pytest.mark.parametrize('links, source, dest, comes', [
	([('s/x/f/n', '../../x/q/w/f'), ('s/x/q/w', '..')], 's/x/f', 'out/', ['out/f/n', 'out/f/own', 'x/q/w/f/n', 'x/q/w/f/own']),
	([('s/app/rel/5/share/doc', '../../../current/share'), ('s/app/current', 'rel/5')], 's/app/rel/5/share', 'b/k/h/app/', ['b/k/current/share/doc', 'b/k/current/share/own', 'b/k/h/app/share/doc', 'b/k/h/app/share/own']),
], ids=['below-itself', 'in-each-folder-above'])
def test_a_linked_folder_with_a_link_that_leads_back_to_it_comes_once(tmp_path, links, source, dest, comes):
	# (Each copy of it brought the next one, in a new place: 980 of them, one below the other, or one in each folder above the destination up to '/', where a user may not write: 193.)
	_linked(tmp_path, links, [source + '/own'])
	rc, output = run([source, '-d', dest, '-lt'], tmp_path)
	assert [name for name in names(tmp_path) if not name.startswith('s/')] == comes and rc == 162 and output.count(b'Failed to bring what a link leads to') == 2, output[-2000:]


@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_an_exclude_of_all_that_a_linked_folder_holds_is_no_error(tmp_path, move):
	# (162 at each run, 212 for a move.)
	_linked(tmp_path, [('src/app/current', '../shared')], ['src/shared/new', 'src/app/a'])
	rc, output = run(['src/app', '-d', 'out/', '-lt', '-e', str(tmp_path / 'src/shared/*')] + move, tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['app/a', 'app/current', 'shared/'] and (tmp_path / 'out/app/current').is_dir(), output[-2000:]


# macOS's cp copies no socket ("cp: X is a socket (not copied)", exit 0).
_CP_AS_ON_A_MAC_WITH_A_SOCKET = '''#!/bin/sh
for last; do from=$to; to=$last; done
[ -S "$from" ] && exit 0
exec /bin/cp "$@"
'''


@pytest.mark.parametrize('move', [[], ['-rme', '-rf']], ids=['copy', 'mirror'])
def test_a_link_that_leads_to_a_socket_is_no_error_where_cp_copies_none(tmp_path, exec_dir, monkeypatch, move):
	# (With -lt it was named at every run, 162, 212 with -rme, where 10.10 ended with 0: the copy cannot have what it leads to.)
	if sys.platform != 'darwin':  # (there its own cp does this)
		write(exec_dir / 'cp', _CP_AS_ON_A_MAC_WITH_A_SOCKET)
		os.chmod(str(exec_dir / 'cp'), 0o755)
		monkeypatch.setenv('CP_PATH', str(exec_dir / 'cp'))
	_linked(tmp_path, [('src/app/conf', '../run/s'), ('src/app/other', 'conf')], ['src/app/a', 'src/run/f'])
	monkeypatch.chdir(tmp_path / 'src/run')  # (a socket's address holds about 100 bytes: bound by a short name)
	_a_socket('s')
	for _ in range(2):
		rc, output = _cli_as_macos_takes_a_socket(['src/app', '-d', 'out/', '-lt'] + move, tmp_path)
		assert rc == 0 and 'Failed to bring' not in output, output[-2000:]
	assert os.readlink(str(tmp_path / 'out/app/conf')) == '../run/s' and not os.path.lexists(str(tmp_path / 'out/run/s'))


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


@pytest.mark.parametrize('text', ['releases/2', '{top}/app/releases/2'], ids=['relative', 'absolute'])
@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_a_link_to_a_folder_onto_a_link_to_a_folder_replaces_it(tmp_path, move, text):
	# (`hpcp app/current -d app/previous`, a deploy that rotates: previous stayed as it was, a link was written into the release that it leads to, and a move took current. 10.10 replaced previous.)
	text = text.format(top=tmp_path)
	_linked(tmp_path, [('app/current', text), ('app/previous', 'releases/1')], ['app/releases/1/f', 'app/releases/2/f'])
	rc, output = run(['app/current', '-d', 'app/previous'] + move, tmp_path)
	assert rc == 0 and os.readlink(str(tmp_path / 'app/previous')) == text and names(tmp_path / 'app/releases') == ['1/f', '2/f'], output[-2000:]
	assert os.path.lexists(str(tmp_path / 'app/current')) is not bool(move)


# ---- such a source keeps the name that was typed, in every step

RELEASE = ['srv/rel[1]/f', 'srv/rel[1]/a.key', 'srv/rel[1]/k/s']


@pytest.mark.parametrize('exclude', ['current/k', 'current/*.key', '*/current/k', 'srv/current/k', './srv/current/k/', '{top}/srv/current/k', '{top}/srv/current/*.key', '{top}/srv/rel[1]/k'])
def test_an_exclude_holds_below_a_link_with_a_slash_by_the_name_that_was_typed(tmp_path, exclude):
	# (It was held against the name of the folder behind the link: a mirror removed what it names at the destination, and a comparison listed it.)
	_linked(tmp_path, [('srv/current', 'rel[1]')], RELEASE + ['out/k/old', 'out/b.key', 'out/extra'])
	kept, mine = ('a.key', 'b.key') if exclude.endswith('.key') else ('k/s', 'k/old')
	exclude = exclude.format(top=tmp_path)
	rc, output = run(['srv/current/', '-d', 'out/', '-e', exclude, '-dfl', 'rows'], tmp_path)
	rows = {line.split('\t')[1] for line in (tmp_path / 'rows').read_text().splitlines() if line[:2] in ('A\t', 'D\t', 'M\t')}
	assert rc == 0 and rows - {'k/'} == {'f', 'extra', 'k/s', 'k/old', 'a.key', 'b.key'} - {kept}, output[-2000:]  # (what the destination has of its own is listed)
	rc, output = run(['srv/current/', '-d', 'out/', '-e', exclude, '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == sorted({'f', 'k/s', 'a.key', mine} - {kept}), output[-2000:]


@pytest.mark.parametrize('exclude', ['current/cache', 'current/cache/', 'app/current/cache/*', 'current/*ache'])
def test_an_exclude_by_the_end_of_the_name_of_a_link_with_a_slash(tmp_path, exclude):
	# (It was held against the name of the folder alone: a mirror removed it at the destination.)
	_linked(tmp_path, [('srv/app/current', 'rel/1')], ['srv/app/rel/1/f', 'srv/app/rel/1/cache/new', 'out/cache/old', 'elsewhere/x'])
	source = str(tmp_path / 'srv/app/current') + '/'
	rc, output = run([source, '-d', str(tmp_path / 'out') + '/', '-rme', '-rf', '-e', exclude], tmp_path / 'elsewhere')
	assert rc == 0 and names(tmp_path / 'out') == ['cache/old', 'f'], output[-2000:]


@pytest.mark.parametrize('exclude', ['{top}/mnt/*', 'disk*', '.*'])
def test_an_exclude_of_where_a_link_with_a_slash_leads_says_nothing_of_it(tmp_path, exclude):
	# (`data/`, a link into /mnt, was left out by the '/mnt/*' of a general list: an empty backup, with exit code 0.)
	_linked(tmp_path, [('data', '.pool/disk1' if exclude == '.*' else 'mnt/disk1')], ['mnt/disk1/f', '.pool/disk1/f'])
	(tmp_path / 'out').mkdir()
	exclude = exclude.format(top=tmp_path)
	assert b'Added (in src, not in dest) count: 1' in run(['data/', '-d', 'out/', '-e', exclude, '-cfl'], tmp_path)[1]
	rc, output = run(['data/', '-d', 'out/', '-e', exclude], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['f'], output[-2000:]


@pytest.mark.parametrize('typed', ['app/current/', 'app/current/.', '{top}/app/current/.'])
def test_a_stored_list_of_a_link_with_a_slash_holds_the_folder_beside_an_exclude_of_the_link(tmp_path, typed):
	# (With `/.` behind it the list was written with no line at all, exit code 0: the exclude was held against the folder that is listed. As in 10.10, and as with a slash.)
	_linked(tmp_path, [('app/current', 'releases/2')], ['app/releases/2/f', 'app/releases/2/d/g'])
	rc, output = run([typed.format(top=tmp_path), '-fl', 'L', '-nhfl', '-e', 'app/current'], tmp_path)
	assert rc == 0 and (tmp_path / 'L').read_text().split() == ['./', 'd/', 'd/g', 'f'], output[-2000:]


@pytest.mark.parametrize('exclude', ['apps/current', 'current', 'curr*', '{top}/apps/current'])
def test_a_link_with_a_slash_that_an_exclude_names_is_left_out(tmp_path, exclude):
	# (The shell's `apps/*/` gives the link its slash. What it leads to was moved, or landed among the others.)
	_linked(tmp_path, [('apps/current', '../ext/x')], ['apps/one/1', 'ext/x/p', 'out/p'])
	exclude = exclude.format(top=tmp_path)
	rc, output = run(['apps/current/', 'apps/one/', '-d', 'out/', '-e', exclude, '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['1', 'p'] and (tmp_path / 'out/p').read_text() == 'out/p', output[-2000:]
	rc, output = run(['apps/current/', 'apps/one/', '-d', 'moved/', '-e', exclude, '-rm', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'moved') == ['1'] and names(tmp_path / 'ext') == ['x/p'] and names(tmp_path / 'apps') == ['current'], output[-2000:]


@pytest.mark.parametrize('there', ['folder', 'link'])
def test_a_source_behind_a_link_and_a_dot_dot_is_the_one_that_the_kernel_finds(tmp_path, there):
	# (home/proj/../data/ is scratch/data. It was read as home/data, a link to another folder: that one was copied, with exit code 0.)
	_linked(tmp_path, [('home/data', '../archive'), ('home/proj', '../scratch/proj')] + ([('scratch/data', 'v1')] if there == 'link' else []),
		['scratch/proj/x', 'scratch/{}/right'.format('v1' if there == 'link' else 'data'), 'archive/other'])
	rc, output = run(['home/proj/../data/', '-d', 'out/'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['right'] and names(tmp_path / 'archive') == ['other'], output[-2000:]


def test_a_mirror_leaves_the_link_that_is_its_source(tmp_path):
	# (It was extra in www, and went: the next run found no source.)
	_linked(tmp_path, [('www/current', '../data/1')], ['data/1/f', 'www/old'])
	for _ in range(2):
		rc, output = run(['www/current/', '-d', 'www/', '-rme', '-rf'], tmp_path)
		assert rc == 0 and names(tmp_path / 'www') == ['current', 'f'] and names(tmp_path / 'data') == ['1/f'], output[-2000:]


@pytest.mark.parametrize('sources', [['app/current/', 'app'], ['app', 'app/current/'], ['app/current/', 'app/releases/1'], ['app/current/', 'app/current'], ['app/current', 'app/current/'], ['app/current/', 'app/current/d']], ids=' '.join)
def test_a_link_with_a_slash_beside_a_source_that_it_shares_files_with(tmp_path, sources):
	_linked(tmp_path, [('app/current', 'releases/1'), ('app/releases/1/l', 'f'), ('app/releases/1/d/m', '../f')], ['app/releases/1/f', 'app/releases/1/d/g'])
	inside = ['d/g', 'd/m', 'f', 'l']
	beside = {'app': ['app/current'] + ['app/releases/1/' + name for name in inside], 'app/releases/1': ['1/' + name for name in inside], 'app/current': ['current']}
	for _ in range(2):
		rc, output = run(sources + ['-d', 'out/'], tmp_path)
		assert rc == 0 and names(tmp_path / 'out') == sorted(inside + [name for source in sources for name in beside.get(source, ())]), output[-2000:]


@pytest.mark.parametrize('sources', [['src/lb/x', 'src'], ['src/lb/x', 'src/lb']], ids=' '.join)
def test_a_source_that_is_reached_through_a_link_of_another_leaves_that_link(tmp_path, sources):
	# (The copy of the link became a folder that held a link which leads nowhere, with exit code 0.)
	_linked(tmp_path, [('src/lb', '../far'), ('far/x/l', 'g')], ['far/x/g'])
	for _ in range(2):
		rc, output = run(sources + ['-d', 'out/'], tmp_path)
		link = 'src/lb' if 'src' in sources else 'lb'
		assert rc == 0 and names(tmp_path / 'out') == sorted([link, 'x/g', 'x/l']) and os.readlink(str(tmp_path / 'out' / link)) == '../far', output[-2000:]


@pytest.mark.parametrize('by_path', [False, True], ids=['held', 'by-path'])
@pytest.mark.parametrize('mirror', [False, True], ids=['copy', 'mirror'])
def test_a_link_with_a_slash_that_is_led_elsewhere_while_it_is_copied_is_an_error(tmp_path, monkeypatch, capsys, reset_hpcp_globals, by_path, mirror):
	# (A deploy that ends meanwhile. By path, as on macOS, the copy could be of both releases.)
	_linked(tmp_path, [('current', '1')], ['1/a', '1/b', '2/a', '2/b', 'out/extra'])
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
	rc = hpcp.hpcp([str(tmp_path / 'current') + '/'], [str(tmp_path / 'out') + '/'], single_thread=True, remove_extra=mirror, remove_force=mirror)
	assert rc == (212 if mirror else 190) and 'leads elsewhere now' in capsys.readouterr().err and (tmp_path / 'out/extra').exists()


@pytest.mark.parametrize('source, at, own', [('app/current/', 'w/', ['w/e/g', 'w/e/up', 'w/e/x/f', 'w/e/x/up']), ('app/current/x/', '', ['w/e/f', 'w/e/up'])], ids=['the-link', 'below-it'])
def test_what_a_link_in_a_linked_source_leads_to_comes_as_the_folder_that_it_is(tmp_path, source, at, own):
	# (Where that was the folder behind the source's own link, that link was copied in its place, and the folder beside it.)
	_linked(tmp_path, [('app/current', 'rel/1'), ('app/rel/1/x/up', '../../1'), ('app/rel/1/up', '../2')], ['app/rel/1/x/f', 'app/rel/1/g', 'app/rel/2/h'])
	for _ in range(2):
		rc, output = run([source, '-d', 'q/w/e/', '-lt'], tmp_path)
		assert rc == 0 and names(tmp_path / 'q') == sorted(own + [at + name for name in ('1/g', '1/up', '1/x/f', '1/x/up', '2/h')]), (names(tmp_path / 'q'), output[-2000:])


def test_an_exclude_of_another_source_says_nothing_of_what_a_link_with_a_slash_leads_to(tmp_path):
	# (`runs/*/ -e r2/` with latest -> r2, as rsync has it: what latest/ holds goes by latest/.)
	_linked(tmp_path, [('runs/latest', 'r2')], ['runs/r1/a', 'runs/r2/b'])
	rc, output = run(['latest/', 'r1/', 'r2/', '-d', '../arch/', '-e', 'r2/'], tmp_path / 'runs')
	assert rc == 0 and names(tmp_path / 'arch') == ['a', 'b'], output[-2000:]
	assert run(['latest/', 'r1/', 'r2/', '-d', '../two/', '-e', 'r2/', '-e', 'latest'], tmp_path / 'runs')[0] == 0 and names(tmp_path / 'two') == ['a']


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


# ---- a move, an image and a source without a slash have the link

@pytest.mark.parametrize('sources, flags', [
	(['app/current/'], []), (['app/current/.'], []), (['app/current/'], ['-e', 'current/*.key']), (['app/current/'], ['-rme']),
	(['app/etc/', 'app/current/'], []), (['app/current/', 'app/etc/', 'app/releases/'], ['-e', 'r2/']), (['app', 'app/current/'], []),
], ids=lambda value: ' '.join(value) or '-')
def test_a_move_takes_nothing_away_behind_a_link_and_names_the_folder(tmp_path, sources, flags):
	# (As mv does. What was taken away through the link was another source's, or left out by name, or behind somebody else's link.)
	_linked(tmp_path, [('app/current', 'releases/r2')], ['app/releases/r1/a', 'app/releases/r2/b', 'app/releases/r2/x.key', 'app/etc/e', 'out/extra'])
	before = names(tmp_path / 'app')
	rc, output = run(sources + ['-d', 'out/', '-rm', '-rf'] + flags, tmp_path)
	assert rc in (212, 213) and names(tmp_path / 'app') == before and (tmp_path / 'out/extra').exists(), output[-2000:]
	assert b'For what it leads to, name that folder: ' + os.fsencode(os.path.realpath(str(tmp_path / 'app/releases/r2'))) + b'/' in output, output[-2000:]


def test_the_folder_that_is_named_for_a_link_to_the_root_is_the_root(tmp_path, monkeypatch, capsys, reset_hpcp_globals):
	# (The hint said `//`. Only what the run is told of the link is changed here: no run of a test goes by a link to the root.)
	_linked(tmp_path, [('app/current', 'r')], ['app/r/f'])
	real = hpcp._linked_folder
	def of_root(src):
		found = real(src)
		if found:
			found.leads_to = os.sep
		return found
	monkeypatch.setattr(hpcp, '_linked_folder', of_root)
	rc = hpcp.hpcp([str(tmp_path / 'app/current') + '/'], [str(tmp_path / 'out') + '/'], remove=True, remove_force=True, single_thread=True)
	assert rc == 212 and 'name that folder: /\n' in capsys.readouterr().err and (tmp_path / 'app/r/f').exists()


def test_a_move_of_a_folder_and_of_a_link_in_it_with_a_slash_moves_the_folder(tmp_path):
	# (As in 10.10: `current/` has no place of its own beside `app/`, and is no error.)
	_linked(tmp_path, [('app/current', 'r2')], ['app/r2/b', 'app/a'])
	rc, output = run(['app/current/', 'app/', '-d', 'out/', '-rm', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['a', 'current', 'r2/b'] and not (tmp_path / 'app').exists(), output[-2000:]


@pytest.mark.parametrize('dest', ['backup/', 'backup'])
@pytest.mark.parametrize('move', [False, True], ids=['copy', 'move'])
def test_a_link_with_a_slash_does_not_take_the_place_of_a_destination_that_is_a_link(tmp_path, dest, move):
	# (`hpcp /data/ -d /backup/`, links to two disks: 10.10 made backup a copy of the link data and ended with 0, and each run after it found nothing to copy.)
	_linked(tmp_path, [('data', 'disk1/data'), ('backup', 'disk2/backup')], ['disk1/data/f', 'disk2/backup/old'])
	rc, output = run(['data/', '-d', dest] + ['-rm', '-rf'] * move, tmp_path)
	assert rc == (212 if move else 0) and _says(tmp_path, 'data', 'backup') == {'data': 'disk1/data', 'backup': 'disk2/backup'}, output[-2000:]
	assert names(tmp_path / 'disk1') == ['data/f'] and names(tmp_path / 'disk2') == (['backup/old'] if move else ['backup/f', 'backup/old'])


def test_a_link_alone_is_the_link_that_it_was(tmp_path):
	_linked(tmp_path, [('app/current', 'releases/1')], ['app/releases/1/f'])
	rc, output = run(['app/current', '-d', 'new'], tmp_path)  # (`src -d new` is what src holds; the link in its place was a copy that leads nowhere, with exit code 0)
	assert rc == 162 and b'For what it leads to' in output and names(tmp_path / 'new') == [], output[-2000:]
	assert run(['app/current', '-d', 'out/'], tmp_path)[0] == 0 and os.readlink(str(tmp_path / 'out/current')) == 'releases/1'
	_linked(tmp_path, [], ['there/f'])
	rc, output = run(['app/current', '-d', 'there', '-cfl'], tmp_path)
	assert rc == 0 and b'Added (in src, not in dest) count: 0' in output and b'Deleted (in dest, not in src) count: 0' in output, output[-2000:]
	done = subprocess.run([sys.executable, hpcp.__file__, '-sfl', '-', '-d', 'listed/'], input=b'app/current/\n', cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
	assert done.returncode == 0 and names(tmp_path / 'listed') == ['app/current'], done.stdout
	rc, output = run(['-rf', 'app/current/'], tmp_path)
	assert rc == 0 and names(tmp_path / 'app') == ['releases/1/f'], output[-2000:]  # (a removal takes the link)


@pytest.mark.parametrize('source', ['nothere', 'nothere/'])
def test_a_source_that_is_not_there_is_named_from_a_removed_working_directory(tmp_path, source):
	# (Whether a source is a link typed with a slash is asked of one that is there: the full path of one that is not wants the working directory.)
	(tmp_path / 'gone').mkdir()
	done = subprocess.run(['sh', '-c', 'rmdir ../gone && exec "$@"', 'sh', sys.executable, hpcp.__file__, source, '-d', str(tmp_path / 'out') + '/'],
		cwd=str(tmp_path / 'gone'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
	assert done.returncode == 240 and b'Source path not found' in done.stdout and b'Traceback' not in done.stdout, done.stdout


@pytest.mark.parametrize('sources, files', [(['app/current/'], []), (['app', 'app/current/'], ['app/etc/e', 'app/releases/r2/b']), (['app/current/', 'app/etc/', 'app/releases/'], ['app/etc/e', 'app/releases/r2/b'])], ids=['alone', 'beside', 'glob'])
@pytest.mark.parametrize('move', [False, True], ids=['copy', 'move'])
def test_an_image_gets_a_link_with_a_slash_as_the_link(tmp_path, monkeypatch, capsys, reset_hpcp_globals, sources, files, move):
	_linked(tmp_path, [('app/current', 'releases/r2')], ['app/releases/r2/b', 'app/etc/e', 'x.img'])
	(tmp_path / 'mounted').mkdir()
	monkeypatch.setattr(hpcp, 'get_dest_from_image', lambda *args, **how: (str(tmp_path / 'mounted') + '/', str(tmp_path / 'mounted')))
	monkeypatch.setattr(hpcp.time, 'sleep', lambda seconds: None)  # (its pause for a runner who is not root)
	rc = hpcp.hpcp([str(tmp_path) + '/' + source for source in sources], dest_image=str(tmp_path / 'x.img'), single_thread=True, remove=move, remove_force=move)
	assert rc == 0 and names(tmp_path / 'mounted' / str(tmp_path)[1:]) == ['app/current'] + files
	assert ('For what it leads to' in capsys.readouterr().err) == (not files)  # (said where the image has no file at all)
	assert (tmp_path / 'app/releases/r2/b').exists() == (not (move and files)) and os.path.islink(str(tmp_path / 'app/current')) == (not move)


@pytest.mark.parametrize('typed, dest', [('data', 'new'), ('data/', 'out/')], ids=['no-slash', 'slash'])
def test_a_folder_that_a_link_replaces_while_the_run_goes_is_not_what_that_leads_to(tmp_path, monkeypatch, reset_hpcp_globals, typed, dest):
	# (`data -d new` is `data/ -d new/`: that slash of hpcp's own was taken for one that was typed, and the folder behind the link was copied, with exit code 0.)
	_linked(tmp_path, [('other', 'far')], ['data/f', 'far/secret'])
	named_ids = hpcp._named_ids
	def exchanged(*args):
		os.rename(str(tmp_path / 'data'), str(tmp_path / 'away'))
		os.rename(str(tmp_path / 'other'), str(tmp_path / 'data'))
		return named_ids(*args)
	monkeypatch.setattr(hpcp, '_named_ids', exchanged)
	monkeypatch.chdir(tmp_path)
	assert hpcp.hpcp([typed], [dest], single_thread=True) == 162 and names(tmp_path / dest) == []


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


@pytest.mark.parametrize('links, sources', [
	([('r/src/aaa/app/l', '../../sh')], ['src/aaa/app', 'src/aaa']),
	([('r/src/a/l', '../../sh')], ['src/a', 'src']),
	([('r/one/l', '../sh'), ('r/two/lib/l', '../../sh')], ['one', 'two/lib']),
], ids=['a-source-inside-first', 'the-source-inside-last-named', 'two-sources-to-one-folder'])
def test_what_lt_brings_to_two_places_gets_its_links_at_both(tmp_path, links, sources):
	# (A linked folder was copied to both, and its own links were made at one: exit code 0 and lib64 missing, or a link to a link dead at the first run.)
	shared = 'r/src/sh' if sources[0].startswith('src/aaa') else 'r/sh'
	_linked(tmp_path, links + [(shared + '/lib64', 'lib'), (shared + '/libx.so', 'libx.so.1'), (shared + '/cur', 'v1')], [shared + name for name in ('/lib/x', '/libx.so.1', '/v1/f')] + [link.rsplit('/', 1)[0] + '/f' for link, _ in links])
	for _ in range(2):
		rc, output = run(sources + ['-d', '../b/k/out/', '-lt'], tmp_path / 'r')
		assert rc == 0 and b'Failed' not in output, output[-2000:]
		brought = [path for path, directories, files in os.walk(str(tmp_path / 'b')) if os.path.basename(path) == 'sh']
		assert len(brought) == 2 or len(links) == 2 and brought, brought
		for path in brought:
			assert [os.path.exists(os.path.join(path, name)) for name in ('lib64/x', 'libx.so', 'cur/f')] == [True, True, True], (path, names(tmp_path / 'b'), output[-2000:])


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
	# (That of hpcp 10.11 and older names '../f' for f, as seen from s: all was shown as added and as deleted.)
	_linked(tmp_path, [('x/src/s/l', '../g'), ('x/src/m', 's/f:x')], ['x/src/s/f', 'x/src/g', 'x/src/s/in/h', 'x/gone'])
	cwd = tmp_path / 'x/src/s' if source == '..' else tmp_path
	top = 'src/' if source.endswith('../..') else ''
	lst = str(tmp_path / 'LIST')
	assert run([source, '-fl', lst], cwd)[0] == 0
	seen_from = 'src' if top else 's'
	older = [os.path.relpath(name, seen_from) + ('/' if name.endswith('/') else '') + colon + value for name, colon, value in (line.partition(':') for line in first_lines(lst))]
	assert './' in older and any(line.startswith('../') for line in older)
	write(lst, '\n'.join(older) + '\n')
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


@pytest.mark.parametrize('taken', [False, True], ids=['not-attached', 'a-name-is-taken'])
def test_a_new_image_that_goes_again_goes_from_the_folder_that_it_was_made_in(tmp_path, monkeypatch, reset_hpcp_globals, taken):
	# (It was removed by its path: a folder that had come to that path since the look lost its own file of that name.)
	def refuse(path, **how):
		raise RuntimeError('Command not found: losetup')
	monkeypatch.setattr(hpcp, 'create_loop_device', refuse)
	monkeypatch.setattr(hpcp, '_plan_dest_images', lambda size, room=0: (2, 1 << 20))
	write(tmp_path / 'other/patch.img', 'mine')
	(tmp_path / 'there').mkdir()
	if taken:
		write(tmp_path / 'there' / os.path.basename(hpcp._split_dest_image_name('patch.img', 1)), 'taken')
	samestat, moved = os.path.samestat, []
	def exchanged(one, two):
		alike = samestat(one, two)
		if alike and not moved:
			os.rename(str(tmp_path / 'there'), str(tmp_path / 'away'))
			moved.append(os.rename(str(tmp_path / 'other'), str(tmp_path / 'there')))
		return alike
	monkeypatch.setattr(os.path, 'samestat', exchanged)
	with pytest.raises(RuntimeError):
		hpcp.create_image(str(tmp_path / 'there/patch.img'), str(tmp_path), [], [], [], init_size=1000)
	assert moved and (tmp_path / 'there/patch.img').read_text() == 'mine' and not (tmp_path / 'away/patch.img').exists()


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


def test_the_volumes_of_a_split_image_go_again_where_the_descriptors_run_out(tmp_path):
	# (The folder to remove them in is opened: that failed too, and the first volumes stayed.)
	resource = pytest.importorskip('resource')
	limits, free = resource.getrlimit(resource.RLIMIT_NOFILE), os.open(str(tmp_path), os.O_RDONLY)
	os.close(free)
	resource.setrlimit(resource.RLIMIT_NOFILE, (free + 4, limits[1]))
	try:
		with pytest.raises(OSError, match='Too many open files'):
			hpcp._claim_volume_names(str(tmp_path / 'i.img'), 9)
	finally:
		resource.setrlimit(resource.RLIMIT_NOFILE, limits)
	assert os.listdir(str(tmp_path)) == []


# ---- a file that is shorter than it was at the look

@pytest.mark.parametrize('at', ['landing', 'source'])
def test_a_file_that_got_shorter_since_the_look_is_copied(tmp_path, monkeypatch, capsys, reset_hpcp_globals, at):
	# (A worker held a whole landing against its source while another of the run began to write it anew: a folder of 120 files given six times (`hpcp a/ a/. ...`) ended 3 of 60 runs of
	# 10.10 with 'Copy process crashed: Fatal Error ... Invalid argument', 191, and a move so with 212. So does a source that is emptied meanwhile, a log say.)
	_linked(tmp_path, [], ['src/f'])
	assert hpcp.hpcp([str(tmp_path / 'src/f')], [str(tmp_path / 'out') + '/'], single_thread=True) == 0
	identical, cut = hpcp.is_file_identical, []
	def shorter(src, dest, *args, **how):
		if not cut:
			cut.append(os.truncate(str(tmp_path / ('out/f' if at == 'landing' else 'src/f')), 0))
		return identical(src, dest, *args, **how)
	monkeypatch.setattr(hpcp, 'is_file_identical', shorter)
	assert hpcp.hpcp([str(tmp_path / 'src/f')], [str(tmp_path / 'out') + '/'], single_thread=True) == 0, capsys.readouterr()
	assert cut and (tmp_path / 'out/f').read_text() == (tmp_path / 'src/f').read_text() == ('src/f' if at == 'landing' else '')


# ---- a file that has become empty

# cp as macOS's writes over a file that is there: it cuts it off only behind bytes that it has copied, so from an empty source it gives the mode and the times and leaves the content.
_CP_AS_ON_A_MAC = '''#!/bin/sh
for last; do from=$to; to=$last; done
if [ -f "$from" ] && [ ! -s "$from" ] && [ -f "$to" ]; then
	case $1 in -a*) chmod --reference="$from" "$to" && touch -c -r "$from" "$to";; esac
	exit
fi
exec /bin/cp "$@"
'''


def _run_as_on_a_mac(args, cwd):
	'''run() with a copy of hpcp that takes cp for macOS's (_CP_LEAVES_OLD_OF_EMPTY): its workers have to know it too.'''
	code, there = open(hpcp.__file__, encoding='utf-8').read(), '_CP_LEAVES_OLD_OF_EMPTY = '
	assert code.count(there) == 1
	write(cwd / 'hpcp.py', code.replace(there, there + 'True or '))
	p = subprocess.run([sys.executable, 'hpcp.py'] + args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(cwd), timeout=120)
	return p.returncode, p.stdout.decode()


@pytest.mark.parametrize('flags', [[], ['-co'], ['-rm', '-rf']], ids=['copy', 'content-only', 'move'])
def test_a_file_that_has_become_empty_is_empty_in_the_copy(tmp_path, exec_dir, monkeypatch, flags):
	# (On macOS the old content stayed, with the source's time and exit code 0, at this run and every later one. A move ended with 213.)
	if sys.platform != 'darwin':  # (there its own cp does this)
		write(exec_dir / 'cp', _CP_AS_ON_A_MAC)
		os.chmod(str(exec_dir / 'cp'), 0o755)
		monkeypatch.setenv('CP_PATH', str(exec_dir / 'cp'))
	write(tmp_path / 'src/f', 'the old content')
	assert run(['src/', '-d', 'out/'], tmp_path)[0] == 0
	os.truncate(str(tmp_path / 'src/f'), 0)
	os.chmod(str(tmp_path / 'src/f'), 0o4750)  # (cutting a file off takes this bit: it comes from the source all the same)
	os.utime(str(tmp_path / 'src/f'), (1000000000, 1000000000))
	rc, output = _run_as_on_a_mac(['src/', '-d', 'out/'] + flags, tmp_path)
	assert rc == 0 and (tmp_path / 'out/f').read_bytes() == b'', output[-2000:]
	if '-co' not in flags:
		copy = os.stat(str(tmp_path / 'out/f'))
		assert copy.st_mtime == 1000000000 and stat.S_IMODE(copy.st_mode) == 0o4750
	assert os.path.exists(str(tmp_path / 'src/f')) is ('-rm' not in flags)


@pytest.mark.skipif(not os.path.exists('/proc/sys/kernel/hostname'), reason='Linux with /proc')
@pytest.mark.parametrize('mac', [False, True], ids=['here', 'as-on-a-mac'])
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['copy', 'content-only'])
def test_a_source_whose_size_says_0_keeps_what_it_holds_in_the_copy(tmp_path, flags, mac):
	# (A file of /proc says 0 bytes and holds some: taken for one that has become empty, its copy was emptied at every second run, exit code 0.)
	with open('/proc/sys/kernel/hostname', 'rb') as f:
		held = f.read()
	for _ in range(3):
		rc, output = (_run_as_on_a_mac if mac else run)(['/proc/sys/kernel/hostname', '-d', 'out/'] + flags, tmp_path)
		assert rc == 0 and (tmp_path / 'out/hostname').read_bytes() == held != b'', output[-2000:]


# ---- a stored list and links whose target has a `..`

_CLIMBING = [('app/lib/x/near', 'own'), ('app/lib/x/up1', '../x/own'), ('app/lib/x/doc', '../../share/doc/x'), ('app/lib/x/y/up3', '../../../share/doc/x/f'),
	('app/lib/x/y/z/up4', '../../../../share/doc/x/f'), ('app/lib/x/a:b', '../../share/doc/x/f'), ('app/lib/x/mid', 'y/../own'), ('app/lib/x/abs', '/etc/hosts'),
	('app/lib/x/abs2', '/nowhere/../../x'), ('app/lib/far', '../../../out'), ('app/top', '../elsewhere')]

# `hpcp app -fl L -hs 0` of that tree as 10.10 wrote it, byte for byte: 'path:target' trimmed as one path, so a '..' of the target took the link's own name away
# (app/lib/far is `app/out`, mid is the line of the file own, and three links share one line). OF_APP_SLASH: the list of `app/`; that of `.` lacks its './'.
_LIST_OF_10_10 = (b'app/\napp/lib/\napp/lib/x/\napp/lib/x/abs:/etc/hosts\napp/lib/x/near:own\napp/lib/x/own\napp/lib/x/own:\napp/lib/x/share/doc/x\napp/lib/x/share/doc/x/f\n'
	b'app/lib/x/up1:../x/own\napp/lib/x/x\napp/lib/x/y/\napp/lib/x/y/z/\napp/out\napp/share/\napp/share/doc/\napp/share/doc/x/\napp/share/doc/x/f:\napp/top:../elsewhere\n')
_LIST_OF_10_10_OF_APP_SLASH = (b'./\nlib/\nlib/x/\nlib/x/abs:/etc/hosts\nlib/x/near:own\nlib/x/own\nlib/x/own:\nlib/x/share/doc/x\nlib/x/share/doc/x/f\nlib/x/up1:../x/own\n'
	b'lib/x/x\nlib/x/y/\nlib/x/y/z/\nout\nshare/\nshare/doc/\nshare/doc/x/\nshare/doc/x/f:\ntop:../elsewhere\n')

_SPELLED = pytest.mark.parametrize('typed, cwd', [('app', ''), ('app/', ''), ('.', 'app'), ('{top}/app', 'elsewhere'), ('../app', 'elsewhere')], ids=['name', 'slash', 'dot', 'absolute', 'dot-dot'])


def _climbing_tree(tmp_path):
	_linked(tmp_path, _CLIMBING, ['app/share/doc/x/f', 'app/lib/x/own'])
	(tmp_path / 'elsewhere').mkdir()


def _clean(tmp_path, typed, cwd, flags):
	rc, output = run([typed, '-fl', str(tmp_path / 'L'), '-rme', '-rf'] + flags, tmp_path / cwd)
	assert rc == 0, output[-2000:]
	return sorted(name for name, _ in _CLIMBING if os.path.islink(str(tmp_path / name)))


@pytest.mark.parametrize('flags', [[], ['-pfl'], ['-nhfl'], ['-hs', '0'], ['-fh']], ids=lambda flags: ' '.join(flags) or 'hashed')
@_SPELLED
def test_a_clean_by_a_stored_list_of_an_unchanged_tree_removes_no_link(tmp_path, typed, cwd, flags):
	# (The list named a link whose target climbs two folders or more without its own name: -rme took it for extra and removed it, exit code 0.)
	_climbing_tree(tmp_path)
	typed = typed.format(top=tmp_path)
	rc, output = run([typed, '-fl', str(tmp_path / 'L')] + flags, tmp_path / cwd)
	assert rc == 0, output[-2000:]
	before = names(tmp_path / 'app')
	assert _clean(tmp_path, typed, cwd, flags) == sorted(name for name, _ in _CLIMBING) and names(tmp_path / 'app') == before
	# (What the list does not name goes, a link that climbs too.)
	_linked(tmp_path, [('app/lib/x/new', '../../share/doc')], ['app/lib/x/extra'])
	_clean(tmp_path, typed, cwd, flags)
	assert names(tmp_path / 'app') == before


@pytest.mark.parametrize('flags', [[], ['-pfl']], ids=lambda flags: ' '.join(flags) or 'hashed')
@_SPELLED
def test_a_clean_by_a_list_that_10_10_wrote_removes_no_link(tmp_path, typed, cwd, flags):
	_climbing_tree(tmp_path)
	old = _LIST_OF_10_10
	if typed in ('app/', '.'):
		old = _LIST_OF_10_10_OF_APP_SLASH if typed == 'app/' else _LIST_OF_10_10_OF_APP_SLASH.replace(b'./\n', b'', 1)
	write(tmp_path / 'L', old)
	before = names(tmp_path / 'app')
	_linked(tmp_path, [('app/lib/x/new', '../../share/doc')], ['app/lib/x/extra'])
	assert _clean(tmp_path, typed.format(top=tmp_path), cwd, flags) == sorted(name for name, _ in _CLIMBING) and names(tmp_path / 'app') == before


# `hpcp -sfl S -fl L -hs 0` of that tree as 10.10 wrote it, S naming every file and link: for a link that was named by itself, the '..' of its target stayed in the line.
_LIST_OF_10_10_OF_LISTED_SOURCES = (b'app/\napp/lib/\napp/lib/../out\napp/lib/x/\napp/lib/x/abs:/etc/hosts\napp/lib/x/near:own\napp/lib/x/own\napp/lib/x/own:\napp/lib/x/share/doc/x\n'
	b'app/lib/x/share/doc/x/f\napp/lib/x/up1:../x/own\napp/lib/x/x\napp/lib/x/y/\napp/lib/x/y/../share/doc/x/f\napp/lib/x/y/z/\napp/lib/x/y/z/../../share/doc/x/f\n'
	b'app/share/\napp/share/doc/\napp/share/doc/x/\napp/share/doc/x/f:\napp/top:../elsewhere\n')


@pytest.mark.parametrize('folders', [True, False], ids=['whole', 'without-folder-lines'])
def test_a_clean_by_a_list_that_10_10_made_of_listed_sources_removes_no_link(tmp_path, folders):
	# (The '..' that stayed in such a line was not found: the links went, exit code 0. So too where a script had taken the lines of the folders out.)
	_climbing_tree(tmp_path)
	write(tmp_path / 'L', b''.join(line for line in _LIST_OF_10_10_OF_LISTED_SOURCES.splitlines(True) if folders or not line.endswith(b'/\n')))
	before = names(tmp_path / 'app')
	_linked(tmp_path, [('app/lib/x/new', '../../share/doc')], ['app/lib/x/extra'])
	assert _clean(tmp_path, 'app', '', []) == sorted(name for name, _ in _CLIMBING) and names(tmp_path / 'app') == before


def test_a_clean_by_such_a_list_keeps_a_link_whose_target_ends_in_dots_or_that_lies_below_a_colon(tmp_path):
	# (`app/lib/x/.` is the line of two links, and below `a:b` the '..' stands behind a ':', as in a line that names its link. The three went, exit code 0. As 10.10 wrote it, byte for byte.)
	_linked(tmp_path, [('app/lib/x/up', '../..'), ('app/lib/x/dot', './..'), ('app/lib/x/doc', '../../share'), ('app/a:b/x/far', '../../../share/f')], ['app/share/f'])
	write(tmp_path / 'L', b'app/\napp/a:b/\napp/a:b/x/\napp/a:b/x/../share/f\napp/lib/\napp/lib/x/\napp/lib/x/.\napp/lib/x/share\napp/share/\napp/share/f:\n')
	before = names(tmp_path / 'app')
	_linked(tmp_path, [('app/lib/x/new', '../../other')], [])
	rc, output = run(['app', '-fl', 'L', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'app') == before, output[-2000:]


@pytest.mark.parametrize('listed', [False, True], ids=['folder', 'listed-sources'])
def test_a_clean_by_a_list_that_names_its_links_removes_one_added_beside_a_link_with_the_same_target(tmp_path, listed):
	links = [('app/lib/x/up', '../..'), ('app/lib/x/doc', '../../share/doc'), ('app/lib/x/mid', 'y/../own')]
	_linked(tmp_path, links, ['app/share/f', 'app/lib/x/own'])
	before = names(tmp_path / 'app')
	write(tmp_path / 'S', ''.join('app/' + name + '\n' for name in before if not name.endswith('/')))
	assert run((['-sfl', 'S'] if listed else ['app']) + ['-fl', 'L'], tmp_path)[0] == 0
	_linked(tmp_path, [(name + '2', target) for name, target in links], [])
	rc, output = run(['app', '-fl', 'L', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'app') == before, output[-2000:]


def test_a_list_of_names_alone_keeps_no_extra_link(tmp_path):
	# (What the older writer made of a link is asked of a list of hashes and targets alone: here each link's name and target together give a name that is listed.)
	_linked(tmp_path, [], ['app/d/f', 'app/d/lib.so'])
	assert run(['app', '-fl', 'L', '-nhfl'], tmp_path)[0] == 0
	_linked(tmp_path, [('app/d/old.so', '../../lib.so'), ('app/d/stale', 'gone/../f')], [])
	rc, output = run(['app', '-fl', 'L', '-nhfl', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'app') == ['d/f', 'd/lib.so'], output[-2000:]


@pytest.mark.parametrize('now', ['nothing', 'a file'])
def test_a_link_that_goes_while_a_clean_by_a_stored_list_looks_at_it_does_not_end_the_clean(tmp_path, monkeypatch, capsys, reset_hpcp_globals, now):
	# (A lock that is a link, say: between two looks at it the run ended with a traceback, 70, and nothing was removed.)
	_linked(tmp_path, [], ['app/f'])
	app, stored = str(tmp_path / 'app') + '/', str(tmp_path / 'L')
	assert hpcp.hpcp([app], target_file_list=stored, single_thread=True) == 0
	_linked(tmp_path, [('app/lock', 'host:1')], ['app/extra'])
	readlink, looks = os.readlink, []
	def gone(path, *args, **how):
		if str(path).endswith('/lock') and not looks:
			looks.append(os.unlink(str(path)))
			if now == 'a file':
				write(tmp_path / 'app/lock', 'x')
		return readlink(path, *args, **how)
	monkeypatch.setattr(os, 'readlink', gone)
	rc = hpcp.hpcp([app], target_file_list=stored, remove_extra=True, remove_force=True, single_thread=True)
	assert rc == 0 and looks and names(tmp_path / 'app') == ['f'], capsys.readouterr()


def test_a_stored_list_names_each_link_and_writes_every_other_line_as_before(tmp_path):
	_climbing_tree(tmp_path)
	rc, output = run(['app', '-fl', 'L', '-hs', '0'], tmp_path)
	assert rc == 0, output[-2000:]
	lost = {b'app/lib/x/own', b'app/lib/x/share/doc/x', b'app/lib/x/share/doc/x/f', b'app/lib/x/x', b'app/out'}
	named = {b'app/lib/x/doc:../../share/doc/x', b'app/lib/x/y/up3:../../../share/doc/x/f', b'app/lib/x/y/z/up4:../../../../share/doc/x/f', b'app/lib/x/a:b:../../share/doc/x/f',
		b'app/lib/x/mid:y/../own', b'app/lib/x/abs2:/nowhere/../../x', b'app/lib/far:../../../out'}
	assert sorted(map(os.fsencode, first_lines(tmp_path / 'L'))) == sorted((set(_LIST_OF_10_10.split(b'\n')[:-1]) - lost) | named)
	rc, output = run(['app', '-fl', 'L', '-cfl', '-hs', '0'], tmp_path)
	assert rc == 0 and b'Added (in src, not in dest) count: 0' in output and b'Deleted (in dest, not in src) count: 0' in output, output[-2000:]
