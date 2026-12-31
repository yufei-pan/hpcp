'''hpcp 10.14: files that went missing or landed elsewhere without a word.'''
import errno
import os

import pytest

import hpcp
from conftest import skip_unless_apart
from test_1006_names import names
from test_1010x import _linked
from test_1013 import _pooled
from test_landings import run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')


# ---- Several destinations of which one lies in the other

@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
@pytest.mark.parametrize('sources', [['app/', 'app'], ['app', 'app/']])
def test_a_link_that_two_sources_hold_is_there_for_both(tmp_path, sources, how):
	# (A place of both, out/app/l: the second source took the link away there that the first had just made.)
	_linked(tmp_path, [('app/l', 'gone'), ('app/m', 'f')], ['app/f'])
	rc, output = run(sources + ['-d', 'out/', '-d', 'out/app/'] + how, tmp_path)
	assert rc == 0, output[-2000:]
	assert [os.readlink(str(tmp_path / place)) for place in ('out/app/l', 'out/app/m')] == ['gone', 'f']
	assert not [name for name in names(tmp_path / 'out/app/app') if name[-1] in 'lm']  # (and at no place that nobody needs)


# ---- -lt: links that lead back

def test_a_link_to_the_folder_that_holds_the_destination_brings_it_once(tmp_path):
	# (The copy of `out` holds the copy itself, and `up` in it leads there again: brought anew at each turn, one folder deeper, until Python or the disk gave up.)
	_linked(tmp_path, [('s/l', '../out/t'), ('out/t/up', '../../out')], ['s/f', 'out/data', 'out/t/g'])
	(tmp_path / 'out/new').mkdir()
	rc, output = run(['s/', '-d', 'out/new/', '-lt'], tmp_path)
	assert rc == 0, output[-2000:]
	assert (tmp_path / 'out/new/l/g').read_text() == 'out/t/g' and (tmp_path / 'out/new/l/up/data').read_text() == 'out/data'
	assert not [name for name in names(tmp_path / 'out') if name.startswith('out/out/out/')]


@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
def test_a_folder_behind_a_link_that_came_as_a_link_is_brought_whole(tmp_path, how):
	# (`sh/cur` was brought for `app/b`, as the link that it is, and `sh/cur/v1`, there with one file for `app/a`, taken for whole with it: `g` was missing, and the next run ended with 0.)
	_linked(tmp_path, [('sh/cur', 'rel'), ('app/a', '../sh/cur/v1/f'), ('app/b', '../sh/cur'), ('app/c', '../sh/cur/v1')], ['app/own', 'sh/rel/v1/f', 'sh/rel/v1/g'])
	rc, output = run(['app', '-d', 'out/', '-lt'] + how, tmp_path)
	assert rc == 162 and b'cur' in output, output[-2000:]  # (a folder stands where the link sh/cur would go, as before)
	assert names(tmp_path / 'out/sh') == ['cur/v1/f', 'cur/v1/g'], output[-2000:]


# ---- -lt: Foo and foo of a linked folder, where the destination takes the two for one name

@pytest.mark.parametrize('one_name, code', [(True, 213), (False, 0)], ids=['folds', 'apart'])
@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
def test_two_names_of_a_linked_folder_are_a_clash_as_those_of_a_source(tmp_path, how, one_name, code):
	# (Stand-in: what the probe says of a volume that folds case. One of the two was written over the other, with exit code 0.)
	skip_unless_apart(tmp_path, ('Foo', 'foo'))
	_linked(tmp_path, [('app/all', '../sw')], ['app/own', 'sw/Foo', 'sw/foo', 'sw/x/g'])
	ask = 'hpcp._POOL_FROM = 0; hpcp._ask_names = lambda directory, names: ({name: names[0] if %r else name for name in names}, {})' % one_name
	rc, output = _pooled(['app', '-d', 'out/', '-lt'] + how, tmp_path, first=ask)
	assert rc == code and (b'Destination clash: ' in output) == one_name, output[-2000:]
	assert names(tmp_path / 'out/sw') == (['Foo', 'x/g'] if one_name else ['Foo', 'foo', 'x/g'])
	assert (tmp_path / 'out/sw/Foo').read_text() == 'sw/Foo' and os.readlink(str(tmp_path / 'out/app/all')) == '../sw'


# ---- A move: a source behind a link of another one, that an exclude names

@pytest.mark.parametrize('how', [['-s'], ['-j', '3']], ids=['serial', 'pool'])
def test_a_source_that_an_exclude_names_stays_behind_the_link_of_another_one(tmp_path, how):
	# (Its files were asked for through the link too, which the same move removes: 192 where that was still there, 0 where it had gone.)
	_linked(tmp_path, [('s/a/lb', '../../far')], ['s/b/f', 'far/q/g', 'far/q/h'])
	rc, output = run(['s/', 's/a/lb/q', '-d', 'out/', '-e', 'q', '-rm', '-rf'] + how, tmp_path)
	assert rc == 0 and b'Removing the 2 files and links' in output, output[-2000:]
	assert not (tmp_path / 's').exists() and names(tmp_path / 'far/q') == names(tmp_path / 'out/q') == ['g', 'h']


# ---- A clean by a stored list removes files alone


def test_a_clean_by_a_list_removes_files_and_leaves_the_folders(tmp_path):
	# (The folders that the list does not name went too before 10.14 was out, and with them folders that it did name, and ones made since.)
	for name in ('s/f', 's/kept/g'):
		write(tmp_path / name, name)
	for name in ('s/a\nb', 's/listed', 'd', 't/keep'):
		(tmp_path / name).mkdir(parents=True)
	write(tmp_path / 'd/f', 'f')
	assert run(['s/', '-fl', 'L', '-nhfl'], tmp_path)[0] == 0
	assert run(['.', '-fl', '../M'], tmp_path / 'd')[0] == 0
	assert run(['t/', '-fl', 'N'], tmp_path)[0] == 0
	(tmp_path / 'd/keep').mkdir()
	(tmp_path / 's/since/bare').mkdir(parents=True)
	write(tmp_path / 's/since/x', 'x')
	rc, output = run(['s/', '-fl', 'L', '-nhfl', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 's') == ['a\nb/', 'f', 'kept/g', 'listed/', 'since/bare/'], output[-2000:]
	rc, output = run(['.', '-fl', '../M', '-rme', '-rf'], tmp_path / 'd')
	assert rc == 0 and names(tmp_path / 'd') == ['f', 'keep/'], output[-2000:]
	rc, output = run(['t', '-fl', 'N', '-rme', '-rf'], tmp_path)  # (typed as the list was not made)
	assert (tmp_path / 't/keep').is_dir(), output[-2000:]


# ---- A comparison of a list: what it names behind a link is not in the destination, and a link to the destination is no entry

@pytest.mark.parametrize('dest, listed, link', [('out/', 'out/d/file', ('out/d', '../q')), ('way/', 'way', ('way', 'out'))], ids=['behind-a-link', 'the-destination-itself'])
def test_a_comparison_of_a_list_adds_nothing_that_the_copy_passes_over(tmp_path, dest, listed, link):
	# (Rows 'A d/' and 'A d/file', or 'A .' as a link, which a list for tar takes for the whole folder: what a patch made from the list would have applied.)
	for name in ('src/a', 'out/old', 'q/file'):
		write(tmp_path / name, name)
	os.symlink(link[1], str(tmp_path / link[0]))
	rc, output = run(['-d', dest, '-dfl', 'rows'], tmp_path, stdin=('src/a\n%s\n' % listed).encode())
	assert rc == 0, output[-2000:]
	assert not [row.path for row in hpcp.read_changes(str(tmp_path / 'rows')) if row.op == 'A' and not row.path.startswith('src')], (tmp_path / 'rows').read_bytes()


# ---- Several destinations: a file that cannot be written to the first goes to the next, and it is said

@pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='root writes there')
@pytest.mark.parametrize('how', [['-s'], ['-j', '4']], ids=['serial', 'pool'])
def test_a_file_that_a_destination_does_not_take_is_said_to_be_elsewhere(tmp_path, how):
	# (Exit code 0, and no word but with -v: a disk that fails looked as one that is in use.)
	_linked(tmp_path, [], ['app/f', 'app/g', 'app/d/h', 'one/d/old', 'two/old'])
	os.chmod(str(tmp_path / 'one'), 0o555)
	try:
		rc, output = run(['app/', '-nds', '-d', 'one/', '-d', 'two/'] + how, tmp_path)
	finally:
		os.chmod(str(tmp_path / 'one'), 0o755)
	assert rc == 0 and names(tmp_path / 'one') == ['d/h', 'd/old'] and names(tmp_path / 'two') == ['f', 'g', 'old'], output[-2000:]
	assert output.count(b'Note: a file that could not be written to %s went to another destination' % os.fsencode(str(tmp_path / 'one'))) == 1, output[-2000:]
	rc, output = run(['app/', '-nds', '-d', 'one/', '-d', 'two/'] + how, tmp_path)
	assert rc == 0 and b'Note: a file' not in output, output[-2000:]


@pytest.mark.skipif(hasattr(os, 'geteuid') and os.geteuid() == 0, reason='root writes there')
def test_with_one_destination_in_another_the_note_names_the_place_that_was_not_taken(tmp_path):
	# (It named `a/foo` for a file that `a/` did not take at `a/foo/f`, while `a/foo` had taken it, at `a/foo/foo/f`.)
	_linked(tmp_path, [], ['src/foo/f', 'a/foo/foo/old'])
	os.chmod(str(tmp_path / 'a/foo'), 0o555)
	try:
		rc, output = run(['src/', '-nds', '-s', '-d', 'a/', '-d', 'a/foo/'], tmp_path)
	finally:
		os.chmod(str(tmp_path / 'a/foo'), 0o755)
	assert rc == 0 and (tmp_path / 'a/foo/foo/f').read_text() == 'src/foo/f', output[-2000:]
	assert b'Note: a file that could not be written to %s went to another destination' % os.fsencode(str(tmp_path / 'a/foo/f')) in output, output[-2000:]


@pytest.mark.parametrize('misses, lies', [(1, 'one'), (2, 'two')], ids=['once', 'twice'])
@pytest.mark.parametrize('there', [False, True], ids=['new', 'rewritten'])
@pytest.mark.usefixtures('by_cp')
def test_a_cp_that_does_not_find_its_descriptor_is_asked_once_more(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, misses, lies, there):
	# (A Mac's cp, now and then, where a pool runs several. The file went to the next destination, exit code 0.)
	monkeypatch.chdir(tmp_path)
	_linked(tmp_path, [], ['app/f', 'one/old', 'two/old'] + ['one/f'] * there)
	write(tmp_path / 'app/f', 'new content')
	if hpcp_mod._held_route() is None:
		pytest.skip('cp writes no file that hpcp holds here')
	ask, asked = hpcp_mod.run_command_in_multicmd_with_path_check, []
	def missing(command, **how):
		if os.path.basename(command[0]) == 'cp':
			asked.append(command)
			if len(asked) <= misses:
				hpcp_mod.ERRORS.append('Task return code error: cp: %s: %s' % (command[-1], os.strerror(errno.EBADF)))
				raise RuntimeError(hpcp_mod.ERRORS[-1])
		return ask(command, **how)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', missing)
	monkeypatch.setattr(hpcp_mod, '_CP_LOSES_HELD', True)
	assert hpcp_mod.hpcp(['app/'], ['one/', 'two/'], single_thread=True) == 0, hpcp_mod.ERRORS
	assert len(asked) == misses + 1 and asked[0] == asked[1] and (tmp_path / lies / 'f').read_text() == 'new content'
	assert ('went to another destination' in capsys.readouterr().out) == (lies == 'two')
