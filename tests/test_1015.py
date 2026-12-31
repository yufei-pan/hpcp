'''hpcp 10.15: what 10.14 left.'''
import os

import pytest

from test_1006_names import names
from test_1010x import _linked
from test_landings import run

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
		rc, output = run(sources + ['-d', dest, '-lt'] + how, tmp_path, timeout=20)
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
