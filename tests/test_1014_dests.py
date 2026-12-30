'''hpcp 10.14: files that went missing or landed elsewhere without a word.'''
import errno
import os

import pytest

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


# ---- A clean by a stored list takes the extra folders too

def _a_tree_and_its_list(top, source, more=()):
	for name in ('s/f', 's/d/g', 's/kept/h'):
		write(top / name, name)
	(top / 's/empty').mkdir()
	assert run([source, '-fl', 'L'] + list(more), top)[0] == 0
	for name in ('s/new/deep/x', 's/half/x', 's/d/more/y'):
		write(top / name, name)
	(top / 's/bare/in').mkdir(parents=True)
	os.unlink(str(top / 's/kept/h'))


@pytest.mark.parametrize('more', [[], ['-nhfl']], ids=['hashes', 'names'])
@pytest.mark.parametrize('source', ['s', 's/', './s/', '{}/s/'])
def test_a_clean_by_a_list_removes_the_folders_that_it_does_not_name(tmp_path, source, more):
	# (Their files went, and the empty folders stayed, though --help says files and folders.)
	source = source.format(tmp_path)
	_a_tree_and_its_list(tmp_path, source, more)
	rc, output = run([source, '-fl', 'L', '-rme'], tmp_path)
	assert rc == 147 and b'Directories in dest but not in src' in output and (tmp_path / 's/bare/in').is_dir(), output[-2000:]  # (named before the question; nobody answers it here)
	rc, output = run([source, '-fl', 'L', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 's') == ['d/g', 'empty/', 'f', 'kept/'], output[-2000:]


def test_a_clean_by_a_list_keeps_a_folder_with_something_in_it_that_stays(tmp_path):
	_a_tree_and_its_list(tmp_path, 's/')
	write(tmp_path / 's/new/deep/keep', 'k')
	os.mkfifo(str(tmp_path / 's/half/fifo'))
	rc, output = run(['s/', '-fl', 'L', '-rme', '-rf', '-e', 'keep', '-e', 'bare/'], tmp_path)
	assert rc == 0 and [name for name in names(tmp_path / 's') if name.startswith(('new', 'half', 'bare'))] == ['bare/in/', 'half/fifo', 'new/deep/keep'], output[-2000:]


@pytest.mark.parametrize('listed', ['', 's/f\n', 'other/\nother/f\n', 'f\n'], ids=['nothing', 'the-other-way', 'another-tree', 'no-folder'])
def test_a_clean_by_a_list_that_says_nothing_of_the_folders_leaves_them(tmp_path, listed):
	write(tmp_path / 's/f', 'f')
	(tmp_path / 's/empty').mkdir()
	(tmp_path / 'L').write_text(listed)
	rc, output = run(['s/', '-fl', 'L', '-rme', '-rf'], tmp_path)
	assert rc == (0 if listed == 'f\n' else 212) and names(tmp_path / 's') == ['empty/', 'f'], output[-2000:]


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


@pytest.mark.parametrize('misses, lies', [(1, 'one'), (2, 'two')], ids=['once', 'twice'])
@pytest.mark.parametrize('there', [False, True], ids=['new', 'rewritten'])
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
