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
