'''hpcp 10.14: files that went missing or landed elsewhere without a word.'''
import os

import pytest

from conftest import skip_unless_apart
from test_1006_names import names
from test_1010x import _linked
from test_1013 import _pooled
from test_landings import run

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
