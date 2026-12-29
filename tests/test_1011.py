'''hpcp 10.11: a link that leads nowhere after -lt is an error, a source that is a link with a slash behind it, one source in another, and what a refused image leaves.'''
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


# ---- a source that an exclude leaves out in part

def _copy_of_an_app(tmp_path, monkeypatch, sources, image, exclude, move):
	'''Return code and the names that hold the copy of app/, current -> releases/r2 (image: a folder stands for the mounted image).'''
	_linked(tmp_path, [('app/current', 'releases/r2')], ['app/releases/r1/a', 'app/releases/r2/b', 'app/releases/r2/sub/s', 'app/releases/r2/cache/c', 'app/etc/e', 'x.img'])
	monkeypatch.chdir(tmp_path)
	how = {'dest_image': str(tmp_path / 'x.img')} if image else {'dest_paths': ['out/']}
	if image:
		(tmp_path / 'out').mkdir()
		monkeypatch.setattr(hpcp, 'get_dest_from_image', lambda *args, **how: (str(tmp_path / 'out') + '/', str(tmp_path / 'out')))
		monkeypatch.setattr(hpcp.time, 'sleep', lambda seconds: None)  # (its pause for a runner who is not root)
	rc = hpcp.hpcp(list(sources), exclude=[exclude.format(top=tmp_path)], single_thread=True, remove=move, remove_force=move, **how)
	return rc, names(tmp_path / 'out')


@pytest.mark.parametrize('sources', [['app/current/', 'app/etc/', 'app/releases/'], ['app/', 'app/current/']], ids=['glob', 'beside'])
@pytest.mark.parametrize('exclude', ['r2', 'r2/', 'releases/r2', 'r2/*', 'releases/r2/*', '{top}/app/releases/r2'])
@pytest.mark.parametrize('image', [False, True], ids=['d', 'di'])
@pytest.mark.parametrize('move', [False, True], ids=['copy', 'move'])
def test_what_an_exclude_leaves_out_of_another_source_does_not_come_through_a_link(tmp_path, monkeypatch, capsys, reset_hpcp_globals, sources, exclude, image, move):
	# (`app/*/ -rm -e r2/` with current -> releases/r2: r2 was left out of releases/, its files went through current/ all the same, and r2 was removed, exit code 0. 10.10 kept it.)
	rc, copied = _copy_of_an_app(tmp_path, monkeypatch, sources, image, exclude, move)
	assert rc == 0 and not [name for name in copied if name.rsplit('/', 1)[-1] in ('b', 's', 'c')], (copied, capsys.readouterr())
	assert [name.rsplit('/', 1)[-1] for name in names(tmp_path / 'app/releases/r2')] == ['b', 'c', 's']


@pytest.mark.parametrize('exclude', ['r1/', 'cache', 'releases/r2/sub'])
@pytest.mark.parametrize('move', [False, True], ids=['copy', 'move'])
def test_an_exclude_of_something_else_in_another_source_leaves_the_link_its_folder(tmp_path, monkeypatch, capsys, reset_hpcp_globals, exclude, move):
	rc, copied = _copy_of_an_app(tmp_path, monkeypatch, ['app/current/', 'app/etc/', 'app/releases/'], False, exclude, move)
	assert rc == 0 and 'b' in copied and 'r2/b' in copied, (copied, capsys.readouterr())  # (b: by current/, r2/b: by releases/)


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
