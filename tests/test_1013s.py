'''hpcp 10.13: a list, a comparison and a clean by a list say what the copy of the same words does.'''
import os

import pytest

import hpcp
from test_1006_names import names
from test_landings import run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')


@pytest.fixture
def here(tmp_path, monkeypatch, reset_hpcp_globals):
	monkeypatch.chdir(tmp_path)
	return tmp_path


def _told(path='rows'):
	return sorted((row.op, row.path) for row in hpcp.read_changes(str(path)))


def _compared(sources, *args, **how):
	'''The rows of a comparison in this process, which ends with 0.'''
	assert hpcp.hpcp(sources, *args, diff_file_list='rows', hash_size=65536, **dict({'single_thread': True}, **how)) == 0, hpcp.ERRORS
	return _told()


# ---- what an exclude leaves out at the destination is not read

@pytest.mark.parametrize('how', [{'single_thread': True}, {'single_thread': False, 'max_workers': 2, 'parallel_file_listing': True}], ids=['walk', 'pool'])
@pytest.mark.parametrize('dest, excludes', [('srv/backup/', ['backup', 'lost+found']), ('srv/backup/', ['backup/', 'lost+found']), ('proj.bak/', ['*.bak', 'lost+found']), ('proj.bak/', ['*.bak']), ('link/', ['lost+found']),
	('link/', ['link', 'lost+found'])], ids=['its-name', 'its-name-for-folders', 'a-pattern', 'a-pattern-that-fits-below-too', 'a-link', 'a-link-by-its-name'])
def test_a_folder_that_an_exclude_leaves_out_at_the_destination_is_not_read(here, monkeypatch, dest, excludes, how):
	# (An exclude that fits the destination itself had all of it read: a lost+found that the runner may not read ended a right comparison with 209.)
	for name in ('srv/backup', 'proj.bak'):
		(here / name).mkdir(parents=True)
	os.symlink('srv/backup', 'link')
	write(here / 'srv/d/f')
	excludes = ['srv/backup'] + excludes
	assert hpcp.hpcp(['srv/'], [dest], exclude=excludes, single_thread=True) == 0 and names(here / dest) == ['d/f'], hpcp.ERRORS
	left_out = 'lost+found' if 'lost+found' in excludes else 'old.bak'
	write(here / dest / left_out / 'x')
	write(here / dest / 'extra')
	read, listed = [], hpcp._scan_dir
	monkeypatch.setattr(hpcp, '_scan_dir', lambda root, *label: read.append(str(root)) or listed(root, *label))
	assert _compared(['srv/'], [dest], exclude=excludes, **how) == [('D', 'extra')]
	assert (read or 'max_workers' in how) and not any(left_out in path for path in read), read  # (what a pool's worker reads is not seen here)


@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason='root reads every folder')
@pytest.mark.parametrize('how', [[], ['-pfl']], ids=['walk', 'pool'])
def test_a_folder_that_the_runner_may_not_read_and_an_exclude_leaves_out_ends_no_comparison(tmp_path, how):
	for name in ('srv/f', 'srv/d/g', 'srv/backup/lost+found/x'):
		write(tmp_path / name)
	words = ['srv/', '-d', 'srv/backup/', '-e', 'backup', '-e', 'lost+found'] + how
	assert run(words, tmp_path)[0] == 0 and names(tmp_path / 'srv/backup') == ['d/g', 'f', 'lost+found/x']
	os.chmod(str(tmp_path / 'srv/backup/lost+found'), 0)
	try:
		rc, output = run(words + ['-dfl', 'rows'], tmp_path)
	finally:
		os.chmod(str(tmp_path / 'srv/backup/lost+found'), 0o700)
	assert rc == 0 and _told(tmp_path / 'rows') == [], output[-2000:]
