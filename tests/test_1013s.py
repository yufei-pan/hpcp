'''hpcp 10.13: a list, a comparison and a clean by a list say what the copy of the same words does.'''
import os

import pytest

import hpcp
from conftest import skip_unless_apart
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


# ---- an image as the destination of a comparison

@pytest.mark.parametrize('exclude, rows', [('s', [('A', 'new'), ('M', 'f')]), ('{top}/s', [('A', 'new'), ('M', 'f')]), ('s*', []), ('s/', [])], ids=['its-name', 'its-path', 'a-pattern', 'its-name-for-folders'])
def test_an_exclude_that_fits_the_source_says_of_an_image_what_it_says_of_the_copy(here, exclude, rows):
	# (`hpcp s/ -di x.img -e s` copies the folder, as with -d: its comparison showed all of the image as deleted. No image can be mounted here: the store is a folder.)
	exclude = exclude.format(top=here)
	for name, content in (('s/f', 'other'), ('s/d/g', 'g'), ('s/new', 'n')):
		write(here / name, content)
	store = str(here / 'store') + os.sep
	assert hpcp.hpcp(['s/'], ['bk/'], exclude=[exclude], single_thread=True) == 0 and names(here / 'bk') == (['d/g', 'f', 'new'] if rows else []), hpcp.ERRORS
	held = 'store' + str(here / 's')
	write(held + '/f', 'was')
	write(held + '/d/g', 'g')
	os.utime(held + '/d/g', ns=(os.stat('s/d/g').st_mtime_ns,) * 2)
	hpcp.process_compare_file_list(['s/'], [store], max_workers=1, dest_image='x.img', diff_file_list='rows', exclude=hpcp.format_exclude([exclude]))
	below = str(here / 's')[1:] + '/'
	assert [(op, path[len(below):]) for op, path in _told() if path.startswith(below) and not path.endswith('/')] == rows


# ---- the sources of a list, beside the destination

@pytest.mark.parametrize('dest', ['out/', '{top}/out/', 'link/'], ids=['relative', 'absolute', 'by-a-link'])
def test_what_a_list_names_in_the_destination_is_no_part_of_a_comparison(tmp_path, dest):
	# (`find . -type f | hpcp -d out/ -cfl` right after that copy named each file of `out` as added.)
	for name in ('a', 'd/g', 'out/old'):
		write(tmp_path / 's' / name, name)
	os.symlink('out', str(tmp_path / 's/link'))
	top, words = tmp_path / 's', ['-d', dest.format(top=tmp_path / 's')]
	assert run(words, top, b'./a\n./d/g\n./out/old\n')[0] == 0 and names(top / 'out') == ['a', 'd/g', 'old']
	found = b'./a\n./d/g\n./out/a\n./out/d/g\n./out/old\n'
	rc, output = run(words + ['-dfl', str(tmp_path / 'rows')], top, found)
	assert rc == 0 and _told(tmp_path / 'rows') == [('D', 'old')], output[-2000:]
	write(top / 'a', 'other')
	write(top / 'd/new', 'n')
	rc, output = run(words + ['-dfl', str(tmp_path / 'rows')], top, found + b'./d/new\n')
	assert rc == 0 and _told(tmp_path / 'rows') == [('A', 'd/new'), ('D', 'old'), ('M', 'a')], output[-2000:]


def test_a_list_that_names_the_destination_s_own_files_alone_has_nothing_to_compare(tmp_path):
	write(tmp_path / 'out/f')
	rc, output = run(['-d', 'out/', '-dfl', 'rows'], tmp_path, b'out/f\n')
	assert rc == 0 and _told(tmp_path / 'rows') == [] and b'Nothing to compare' in output, output[-2000:]


def test_a_comparison_of_a_list_makes_nothing_in_the_destination(here, monkeypatch):
	# (The copy asks a folder by a probe whether it takes `S` and `s` for one name.)
	skip_unless_apart(here, ('S', 's'))
	write(here / 'S/out/f')
	write(here / 's/f')
	source = hpcp._ListedSource('s')
	source.landing = 's'
	monkeypatch.setattr(hpcp, '_ask_names', lambda *a: pytest.fail('a probe'))
	hpcp.process_compare_file_list([source], ['S/out/'], max_workers=1, diff_file_list='rows')
	assert ('A', 's/f') in _told()
