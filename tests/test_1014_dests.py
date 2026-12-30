'''hpcp 10.14: files that went missing or landed elsewhere without a word.'''
import os

import pytest

import hpcp
from test_1006_names import names
from test_1010x import _linked
from test_landings import HPCP, run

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
