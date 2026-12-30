'''hpcp 10.13: a list, a comparison and a clean by a list say what the copy of the same words does.'''
import os
import re
import shlex
import shutil
import subprocess
import sys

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


def test_a_source_that_is_a_link_is_listed_by_its_folder_for_an_image(here):
	# (A FAT that is mounted below it is known by its real path: a guard.)
	write(here / 'real/f')
	os.symlink('real', 'link')
	assert hpcp.build_store_maps(str(here / 'link'), str(here / 'store'), max_workers=1)[0][str(here / 'link/f')[1:]] == os.path.realpath(str(here / 'real/f'))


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
	assert rc == 0 and _told(tmp_path / 'rows') == [], output[-2000:]  # (10.13: ('D', 'old'), which the list names and the copy leaves)
	write(top / 'a', 'other')
	write(top / 'd/new', 'n')
	rc, output = run(words + ['-dfl', str(tmp_path / 'rows')], top, found + b'./d/new\n')
	assert rc == 0 and _told(tmp_path / 'rows') == [('A', 'd/new'), ('M', 'a')], output[-2000:]


@pytest.mark.parametrize('typed, above', [('.', './'), ('{}/link/', './'), ('.', '{}/dest/'), ('.', '../dest/'), ('{}/dest', '{}/link/')], ids=['here', 'by-a-link', 'full-paths', 'from-above', 'full-paths-by-a-link'])
def test_what_a_list_names_where_it_is_stays_and_is_no_deletion(tmp_path, typed, above):
	# (`-d .` with the destination's own files beside one from elsewhere in the list: the copy leaves them, and the comparison showed them as deleted.)
	for name in ('dest/app', 'dest/local/keep', 'dest/local/more', 'dest/old', 'src/new'):
		write(tmp_path / name, name)
	os.symlink('dest', str(tmp_path / 'link'))  # (`-d "$PWD/"` in a folder that was entered by a link)
	for found in (b'./app\n./local/keep\n../src/new\n', b'./app\n./local\n../src/new\n'):
		lines = re.sub(rb'(?m)^\./', os.fsencode(above.format(tmp_path)), found)
		rc, output = run(['-d', typed.format(tmp_path), '-dfl', str(tmp_path / 'rows')], tmp_path / 'dest', lines)
		unnamed = [] if b'./local\n' in found else [('D', 'local/more')]  # (a folder named holds all below it)
		assert rc == 0 and _told(tmp_path / 'rows') == sorted(unnamed + [('A', 'src/'), ('A', 'src/new'), ('D', 'old')]), (rc, _told(tmp_path / 'rows'), output[-2000:])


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


# ---- two sources of one name

CLASHES = pytest.mark.parametrize('sources, says, kept, rest', [
	(['run1/output', 'run2/output'], '{}/output is already copied from {top}/run1/output, not copying {top}/run2/output over it', {'output': 'run1/output'}, []),
	(['both/', 'run2/output'], '{}/output is already copied from {top}/both/output, not copying {top}/run2/output over it', {'output': 'both/output'}, ['n/x']),
	(['run2/output', 'both/'], '{}/output is already copied from {top}/run2/output, not copying {top}/both/output over it', {'output': 'run2/output'}, ['n/x']),
	(['current/', 'run2/output'], '{}/output is already copied from {top}/current/output, not copying {top}/run2/output over it', {'output': 'both/output'}, ['n/x']),
	(['both/', 'n'], '{}/n is a directory of another source, not copying {top}/n over it', {'n/x': 'both/n/x'}, ['output']),
	(['n', 'both/'], '{}/n is a directory of another source, not copying {top}/n over it', {'n/x': 'both/n/x'}, ['output'])], ids=['files', 'a-folder-s-and-a-file', 'a-file-and-a-folder-s', 'a-linked-folder-s-and-a-file', 'a-folder-and-a-file', 'a-file-and-a-folder'])


def _two_of_one_name(top):
	for name in ('run1/output', 'run2/output', 'both/output', 'both/n/x', 'n'):
		write(top / name, name)
	os.symlink('both', str(top / 'current'))


@CLASHES
def test_two_sources_of_one_name_are_a_clash_in_a_list_as_in_the_copy(tmp_path, sources, says, kept, rest):
	# (The list held the last one alone and said nothing: a change of the first was never named.)
	_two_of_one_name(tmp_path)
	rc, output = run(sources + ['-d', 'out/'], tmp_path)
	assert rc == 213 and says.format('/out', top=tmp_path) in output.decode() and names(tmp_path / 'out') == sorted(list(kept) + rest)
	rc, output = run(sources + ['-fl', 'L'], tmp_path)
	# (Of a list, which is made where nothing is copied: 'listed', 'not listing'.)
	said = says.replace('copied', 'listed').replace('copying', 'listing').format('/L', top=tmp_path)
	assert rc == 213 and output.decode().count('\nDestination clash: ') == 1 and said in output.decode(), output[-2000:]
	assert run(sources + ['-fl', 'L', '-dfl', 'rows'], tmp_path)[0] == 213 and _told(tmp_path / 'rows') == []
	for name, path in kept.items():
		write(tmp_path / path, 'other')
		assert run(sources + ['-fl', 'L', '-dfl', 'rows'], tmp_path)[0] == 213 and _told(tmp_path / 'rows') == [('M', name)]


@CLASHES
def test_two_sources_of_one_name_are_a_clash_in_a_comparison_as_in_the_copy(tmp_path, sources, says, kept, rest):
	_two_of_one_name(tmp_path)
	assert run(sources + ['-d', 'out/'], tmp_path)[0] == 213
	rc, output = run(sources + ['-d', 'out/', '-dfl', 'rows'], tmp_path)
	assert rc == 213 and output.decode().count('\nDestination clash: ') == 1 and says.format('/out', top=tmp_path) in output.decode() and _told(tmp_path / 'rows') == [], output[-2000:]


@pytest.mark.parametrize('sources, holds', [(['a/', 'b/'], 'b/f'), (['b/', 'a/'], 'a/f'), (['a/', 'a/f'], 'a/f'), (['./a/', 'a/f', 'a/'], 'a/f'), (['b/', 'current/'], 'a/f')],
	ids=['folders', 'folders-the-other-way', 'a-file-of-a-folder', 'by-another-spelling', 'by-a-link'])
def test_two_sources_that_the_copy_merges_are_no_clash(tmp_path, sources, holds):
	for name in ('a/f', 'b/f', 'a/d/g', 'b/d/h'):
		write(tmp_path / name, name)
	os.symlink('a', str(tmp_path / 'current'))
	assert run(sources + ['-d', 'out/'], tmp_path)[0] == 0 and (tmp_path / 'out/f').read_text() == holds
	assert run(sources + ['-fl', 'L'], tmp_path)[0] == 0
	for words in (['-d', 'out/'], ['-fl', 'L']):
		rc, output = run(sources + words + ['-dfl', 'rows'], tmp_path)
		assert rc == 0 and _told(tmp_path / 'rows') == [], output[-2000:]
	write(tmp_path / holds, 'other')
	for words in (['-d', 'out/'], ['-fl', 'L']):
		assert run(sources + words + ['-dfl', 'rows'], tmp_path)[0] == 0 and _told(tmp_path / 'rows') == [('M', 'f')]


@pytest.mark.parametrize('sources, pattern, holds', [(['current/', 'run2/output'], 'current', ['./', 'output']), (['current/'], 'current', ['./', 'output']), (['current/.'], 'current', ['./', 'output']),
	(['apps/current/', 'apps/v1/'], 'current', ['./', 'app', 'lib', 'lib/', 'lib/y']), (['t/x.tmp/', 't/b'], '*.tmp', ['./', 'b/', 'b/x', 'x'])],
	ids=['with-a-file-of-its-name', 'alone', 'a-dot', 'beside-a-folder', 'by-a-pattern'])
def test_a_linked_source_that_an_exclude_names_makes_no_clash_in_a_list(tmp_path, sources, pattern, holds):
	# (The copy takes such a source for the link and leaves it out. The list took it for its folder in the look for a clash: 213 where the copy ends 0, and a file that
	# the copy takes missing from the list, which a clean by it then removed. The list holds what 10.12's held.)
	for name in ('v2/output', 'run2/output', 'apps/v1/app', 'apps/v1/lib', 'staging/lib/y', 'real/x', 't/b/x'):
		write(tmp_path / name, name)
	for link, target in (('current', 'v2'), ('apps/current', '../staging'), ('t/x.tmp', '../real')):
		os.symlink(target, str(tmp_path / link))
	words = sources + ['-e', pattern]
	rc, output = run(words + ['-d', 'out/'], tmp_path)
	assert rc == 0, output[-2000:]
	copied = names(tmp_path / 'out') if (tmp_path / 'out').is_dir() else []
	rc, output = run(words + ['-fl', 'L'], tmp_path)
	lines = (tmp_path / 'L').read_text().splitlines()
	assert rc == 0 and sorted(line.partition(':')[0] for line in lines if '\t' not in line) == holds, (rc, lines, output[-2000:])
	rc, output = run(words + ['-fl', 'L', '-dfl', 'rows'], tmp_path)
	assert rc == 0 and _told(tmp_path / 'rows') == [], output[-2000:]
	if copied:
		rc, output = run(['out/', '-fl', 'L', '-rme', '-rf'], tmp_path)
		assert rc == 0 and names(tmp_path / 'out') == copied, (rc, output[-2000:])


@pytest.mark.parametrize('sources', [['a.txt', 'd/', 'bk/'], ['a.txt', 'd/', 'link/'], ['bk/.', 'a.txt', 'd/']], ids=['last', 'by-a-link', 'first'])
def test_the_destination_named_among_the_sources_hides_nothing_that_another_brings(tmp_path, sources):
	# (`hpcp *.txt */ -d bk/` with bk among the folders: its own files were merged last, and the comparison said nothing, though the copy overwrites them.)
	for name in ('a.txt', 'd/f', 'bk/a.txt', 'bk/f', 'bk/own'):
		write(tmp_path / name, name)
	os.symlink('bk', str(tmp_path / 'link'))
	rc, output = run(sources + ['-d', 'bk/', '-dfl', 'rows'], tmp_path)
	assert rc == 0 and _told(tmp_path / 'rows') == [('M', 'a.txt'), ('M', 'f')], output[-2000:]
	assert run(sources + ['-d', 'bk/'], tmp_path)[0] == 0 and [(tmp_path / 'bk' / name).read_text() for name in ('a.txt', 'f', 'own')] == ['a.txt', 'd/f', 'bk/own']


def test_a_dangling_link_and_a_source_that_is_gone_end_no_comparison(tmp_path):
	# (The question whether a source lands on itself followed it: a dangling link as a source ended the run with a traceback, 70.)
	write(tmp_path / 'bk/f')
	write(tmp_path / 'bk/gone')
	os.symlink('nowhere', str(tmp_path / 'bk/dl'))
	rc, output = run(['bk/dl', 'bk/', '-d', 'bk/', '-dfl', 'rows'], tmp_path)
	assert rc == 0 and _told(tmp_path / 'rows') == [], (rc, output[-2000:])
	to = [str(tmp_path / 'bk') + os.sep]
	assert hpcp._lands_on_itself(str(tmp_path / 'bk/dl'), to) and not hpcp._lands_on_itself(str(tmp_path / 'gone'), to)


def test_sources_that_share_no_file_are_not_gone_through_for_a_clash(here, monkeypatch):
	# (That lists each of them again, and takes as long as the list.)
	for name in ('a/f', 'a/d/g', 'b/f', 'b/d/g', 'c/x/f', 'e'):
		write(here / name, name)
	monkeypatch.setattr(hpcp, '_settle_destinations', lambda *a, **k: pytest.fail('gone through'))
	(here / 'out').mkdir()
	for sources in (['a/'], ['a/', 'b/'], ['a', 'b/', 'c', 'e']):
		assert hpcp.hpcp(sources, target_file_list='L', single_thread=True) == 0, hpcp.ERRORS
		assert 'A' in {op for op, _ in _compared(sources, ['out/'])}


def test_a_file_named_through_a_link_that_is_a_source_too_is_a_clash_as_in_the_copy(tmp_path):
	write(tmp_path / 'd/x')
	os.symlink('d', str(tmp_path / 'link'))
	(tmp_path / 'out').mkdir()
	words = ['link', '-sfl', '-']
	rc, output = run(words + ['-d', 'out/'], tmp_path, b'link/x\n')
	assert rc == 213 and b'lies below' in output and names(tmp_path / 'out') == ['link'], output[-2000:]
	for more in (['-d', 'out/'], ['-fl', 'L']):
		assert more[0] == '-d' or run(words + more, tmp_path, b'link/x\n')[0] == 213
		rc, output = run(words + more + ['-dfl', 'rows'], tmp_path, b'link/x\n')
		assert rc == 213 and b'lies below' in output and _told(tmp_path / 'rows') == [], output[-2000:]


def test_a_clash_beside_a_source_that_holds_the_destination_is_the_copy_s(tmp_path):
	# (What the destination holds of an earlier copy is no source of this one: it would be one that the copy lands on.)
	for name in ('f', 'x/f'):
		write(tmp_path / name, name)
	words = ['./', 'x/f', '-d', 'out/']
	for more in ([], [], ['-dfl', str(tmp_path / 'out/rows')]):
		rc, output = run(words + more, tmp_path)
		assert rc == 213 and b'out/f is already copied from' in output and b'which is the source file' not in output, output[-2000:]
	assert _told(tmp_path / 'out/rows') == []


def test_a_list_with_a_clash_asks_no_folder_whether_two_spellings_are_one_name(here, monkeypatch):
	skip_unless_apart(here, ('Readme', 'README'))
	for name in ('x/a', 'x/Readme', 'y/a', 'y/README'):
		write(here / name, name)
	monkeypatch.setattr(hpcp, '_ask_names', lambda *a: pytest.fail('a probe'))
	assert hpcp.hpcp(['x/a', 'x/Readme', 'y/a', 'y/README'], target_file_list='L', single_thread=True) == 213
	assert [error for error in hpcp.ERRORS if 'README' in error] == []
	assert sorted(name for name in hpcp._parse_file_list_lines(hpcp.load_file_list('L'))) == ['README', 'Readme', 'a']


# ---- two links to folders

@pytest.mark.parametrize('source, dest, rows', [('current', 'previous', [('M', 'current')]), ('{top}/current', '{top}/previous', [('M', 'current')]), ('current/', 'previous', [('A', 'b'), ('M', 'a')]),
	('current/.', 'previous', [('A', 'b'), ('M', 'a')]), ('{top}/current/.', 'previous', [('A', 'b'), ('M', 'a')])], ids=['links', 'by-full-paths', 'a-slash', 'a-dot', 'a-dot-by-its-full-path'])
def test_a_comparison_of_two_links_to_folders_is_of_what_the_copy_takes(tmp_path, source, dest, rows):
	# (`hpcp current -d previous` makes previous the link that current is, and its comparison was of the two folders.)
	for name in ('v1/a', 'v2/a', 'v2/b'):
		write(tmp_path / name, name)
	os.symlink('v2', str(tmp_path / 'current'))
	os.symlink('v1', str(tmp_path / 'previous'))
	words = [source.format(top=tmp_path), '-d', dest.format(top=tmp_path)]
	rc, output = run(words + ['-dfl', 'rows'], tmp_path)
	assert rc == 0 and _told(tmp_path / 'rows') == rows and (b'lead to: hpcp ' + source.format(top=tmp_path).encode() + b'/ -d ' in output) == (len(rows) == 1), output[-2000:]
	if len(rows) == 1:
		# (The command named, run as printed, compares the folders: without -cfl it copied v2 over v1.)
		said = output.split(b'lead to: hpcp ')[1].splitlines()[0].decode()
		rc, output = run(shlex.split(said), tmp_path)
		assert rc == 0 and names(tmp_path / 'v1') == ['a'] and (tmp_path / 'v1/a').read_text() == 'v1/a' and b'v2/b' not in output, (rc, output[-2000:])
	assert run(words, tmp_path)[0] == 0 and (os.readlink(str(tmp_path / 'previous')), names(tmp_path / 'v1')) == (('v2', ['a']) if len(rows) == 1 else ('v1', ['a', 'b']))
	assert run(words + ['-dfl', 'rows'], tmp_path)[0] == 0 and _told(tmp_path / 'rows') == []


def test_a_comparison_of_a_link_with_a_folder_stays_one_of_two_folders(tmp_path):
	# (The copy refuses the pair, 162, and names what to write.)
	for name in ('v1/a', 'v2/a', 'v2/b'):
		write(tmp_path / name, name)
	os.symlink('v2', str(tmp_path / 'current'))
	rc, output = run(['current', '-d', 'v1', '-dfl', 'rows'], tmp_path)
	assert rc == 0 and _told(tmp_path / 'rows') == [('A', 'b'), ('M', 'a')], output[-2000:]


# ---- a list with hashes of another kind (xxhash on the machine that wrote it and none here, or the reverse)

@pytest.mark.parametrize('older', [False, True], ids=['new', 'without-size-and-time'])
@pytest.mark.parametrize('how', [{}, {'full_hash': True}], ids=['end', 'full-hash'])
def test_a_list_with_another_kind_of_hash_says_how_many_files_go_without_it(here, capfd, how, older):
	for name in ('s/f', 's/g', 's/a\nb'):
		write(here / name, name)
	os.symlink('f', 's/link')
	assert hpcp.hpcp(['s/'], target_file_list='L', single_thread=True, **how) == 0
	assert _compared(['s/'], target_file_list='L', **how) == [] and 'alone: the hashes' not in capfd.readouterr().out
	digest = '0' * (128 if hpcp.xxhash_available else 16)
	first, said, _ = hpcp._split_list(hpcp._read_list_entries('L', stored=True)[0])
	assert len(said) == 4
	with open('L') as f:
		rest = [line for line in f.read().splitlines() if line not in first]
	lines = [line.rpartition(':')[0] + ':' + digest if hpcp._LIST_DIGEST_RE.fullmatch(line.rpartition(':')[2]) else line for line in first]
	write(here / 'L', '\n'.join(lines + ([] if older else rest)) + '\n')
	was = os.stat('s/f').st_mtime_ns
	write(here / 's/f', 'S/F')
	os.utime('s/f', ns=(was, was))
	assert ('M', 'f') not in _compared(['s/'], target_file_list='L', **how)
	output = capfd.readouterr().out
	# (An older list knows the name with a line break by no line of its own.)
	assert output.count('{} alone: the hashes that L has for them are of '.format('2 file(s) compared by their names' if older else '3 file(s) compared by size and time')) == 1, output


def test_a_list_without_hashes_says_nothing_of_their_kind(here, capfd):
	write(here / 's/f')
	assert hpcp.hpcp(['s/'], target_file_list='L', single_thread=True, hash_size=0) == 0
	assert _compared(['s/'], target_file_list='L') == [] and 'alone: the hashes' not in capfd.readouterr().out


# ---- a clean by a stored list on a volume that folds case

def _list_and_copy(here, copy, listed, held):
	'''A list of names, and copy with the same files as the volume names them, an extra one beside them.'''
	for name in listed + ['plain', 'd/1']:
		write(here / 's' / name, name)
	assert hpcp.hpcp(['s/'], target_file_list='L', single_thread=True) == 0
	for name in held + ['plain', 'd/1', 'extra', 'd/2']:
		write(copy / name, name)


def _cleaned(copy):
	return hpcp.hpcp([str(copy) + os.sep], target_file_list='L', remove_extra=True, remove_force=True, single_thread=True)


def _folding(monkeypatch, alike=hpcp._folded):
	'''A volume that finds each name by every one that alike makes the same of (as for the Mac: test_1012).'''
	real, asked = os.path.lexists, []
	def lexists(path):
		asked.append(str(path))
		folder, name = os.path.split(str(path))
		if real(path) or not folder or folder == os.sep:
			return real(path)
		return lexists(folder) and any(alike(other) == alike(name) for other in _entries(folder))
	def _entries(folder):
		way = '/' if folder.startswith('/') else '.'
		for part in [part for part in folder.split('/') if part not in ('', '.')]:
			way = next(os.path.join(way, other) for other in os.listdir(way) if other == part or alike(other) == alike(part))
		return os.listdir(way)
	monkeypatch.setattr(os.path, 'lexists', lexists)
	return asked


def _ascii(name):
	return ''.join(letter.lower() if letter < '\x80' else letter for letter in name)


@pytest.mark.parametrize('platform', ['linux', 'darwin'])
@pytest.mark.parametrize('listed, held, alike', [('d/README', 'd/readme', hpcp._folded), ('D/f', 'd/f', hpcp._folded), ('caf\u00c9', 'caf\u00e9', hpcp._folded), ('\u0416', '\u0436', hpcp._folded),
	('\u0416/\u0416.TXT', '\u0416/\u0416.txt', _ascii),
	('d/A:1', 'd/a:1', hpcp._folded), ('A\tb', 'a\tb', hpcp._folded)], ids=['file', 'folder', 'letter', 'no-ascii', 'ascii-alone', 'a-colon', 'a-tab'])
def test_a_clean_keeps_a_file_that_the_volume_names_in_another_case(here, monkeypatch, platform, listed, held, alike):
	# (vfat, and ext4 with casefold: a file that was there keeps its case, and the clean by the source's list took it for extra, with exit code 0.)
	skip_unless_apart(here, ('A', 'a'))
	_list_and_copy(here, here / 'copy', [listed], [held])
	_folding(monkeypatch, alike)
	monkeypatch.setattr(hpcp.sys, 'platform', platform)
	assert _cleaned('copy') == 0 and names(here / 'copy') == sorted([held, 'plain', 'd/1']), hpcp.ERRORS


def test_a_volume_is_asked_by_the_letters_that_every_one_folds(here, monkeypatch):
	# (vfat folds ASCII, and other letters only where the charset of its mount has them.)
	skip_unless_apart(here, ('A', 'a'))
	extra = [chr(0x430 + number) for number in range(12)]
	_list_and_copy(here, here / 'copy', ['README'], ['readme'] + extra)
	_folding(monkeypatch, _ascii)
	assert _cleaned('copy') == 0 and names(here / 'copy') == ['d/1', 'plain', 'readme'], hpcp.ERRORS


def test_a_clean_reads_no_folder_but_once_each_where_a_listed_name_may_be_an_extra(here, monkeypatch):
	# (`d/README` and `d/DATA`, listed, are folders in the copy, `d/readme` and `d/data` files beside them: both names are asked of one reading of `d`, the other 50 of none.)
	skip_unless_apart(here, ('A', 'a'))
	_list_and_copy(here, here / 'copy', ['d/README', 'd/DATA'], ['d/readme', 'd/data'] + ['d/more{}'.format(number) for number in range(50)])
	(here / 'copy/d/README').mkdir()
	(here / 'copy/d/DATA').mkdir()
	real, read = hpcp._names_in, []
	monkeypatch.setattr(hpcp, '_names_in', lambda folder: read.append(folder) or real(folder))
	assert _cleaned('copy') == 0 and names(here / 'copy') == ['d/1', 'plain'], hpcp.ERRORS  # (the two folders go too, from 10.14 on: extra, and empty)
	assert read == [os.path.join('copy', 'd')], read


@pytest.mark.parametrize('listed, held, excluded, gone', [
	(['README'], ['readme', 'good'], [], []),
	(['README', 'k'], ['readme', 'k'], ['README'], ['readme']),
	(['data'], ['DATA', 'data/good'], [], [])], ids=['a-folder-of-the-name', 'an-excluded-file', 'a-folder-and-a-file'])
def test_a_clean_takes_no_name_that_lies_beside_another_in_other_letters(here, listed, held, excluded, gone):
	# (`README` and `readme`, side by side on an ordinary volume, passed for one file that the volume folds: a wrong list then matched, and the good files went with
	# exit code 0; or an extra stayed, unsaid. 10.12 said that the list matches nothing.)
	skip_unless_apart(here, ('A', 'a'))
	for name in listed:
		write(here / 's' / name, name)
	assert hpcp.hpcp(['s/'], target_file_list='L', single_thread=True) == 0
	for name in held:
		write(here / 'copy' / name, name)
	# (Each name of the first two cases has its other case in the folder: the look asked for one of them, whichever came first.)
	if 'good' in held:
		(here / 'copy/README').mkdir()
		(here / 'copy/GOOD').mkdir()
	elif excluded:
		write(here / 'copy/README', 'README')
	before = names(here / 'copy')
	rc = hpcp.hpcp(['copy/'], target_file_list='L', remove_extra=True, remove_force=True, exclude=excluded or None, single_thread=True)
	assert rc == (0 if gone else 212) and sorted(set(before) - set(names(here / 'copy'))) == gone, (rc, hpcp.ERRORS)


def test_a_clean_folds_no_line_of_the_list_that_is_no_file_s_name(here, monkeypatch):
	# (Of a million listed files it folded two and more strings each, the second lines and `name:hash`, and took seconds longer than 10.12.)
	listed = ['d/{}'.format(number) for number in range(30)]
	_list_and_copy(here, here / 'copy', listed + ['gone'], listed)
	real, folded = hpcp._folded, []
	monkeypatch.setattr(hpcp, '_folded', lambda path: folded.append(path) or real(path))
	assert _cleaned('copy') == 0 and 'extra' not in names(here / 'copy'), hpcp.ERRORS
	assert len(folded) <= 8, folded


def test_a_listed_name_is_another_spelling_where_no_folder_holds_both(here):
	held = {'.': ['copy', 'README', 'readme', 'dir'], os.path.join('.', 'dir'): ['f']}
	spelled = lambda name, file: hpcp._another_spelling(name, file, '.', lambda folder: frozenset(held.get(folder, ())))
	assert spelled('Dir/f', 'dir/f') and spelled('copy/x', 'Copy/x')  # (a folder, and a destination, typed otherwise than the volume names them)
	assert not spelled('README', 'readme') and not spelled('copy/x', 'copy/x')
	assert spelled('gone/F', 'gone/f')  # (a folder that cannot be read: the file is kept)


def test_a_clean_keeps_what_the_list_spells_as_the_volume_where_the_destination_is_typed_otherwise(here, monkeypatch):
	# (`Copy` for a folder that a volume that folds case names `copy`: the listed `copy/1` has each part as the volume has it, and is the `Copy/1` that the listing shows.)
	skip_unless_apart(here, ('A', 'a'))
	for name in ('1', 'README'):
		write(here / 's/copy' / name, name)
	assert hpcp.hpcp(['s/copy'], target_file_list='L', single_thread=True) == 0
	# (Stood in by two folders: `Copy`, what a listing of the typed name shows, and `copy`, the name that the volume holds it by.)
	for name in ('copy/1', 'copy/readme', 'Copy/1', 'Copy/readme', 'Copy/extra'):
		write(here / name, name)
	_folding(monkeypatch)
	real = hpcp._names_in
	monkeypatch.setattr(hpcp, '_names_in', lambda folder: real(folder) - {'Copy'})
	assert hpcp.hpcp(['Copy'], target_file_list='L', remove_extra=True, remove_force=True, single_thread=True) == 0, hpcp.ERRORS
	assert sorted(os.listdir('Copy')) == ['1', 'readme']


def test_a_plain_name_is_folded_as_by_the_whole_way(monkeypatch):
	# (A name in ASCII that no dot ends is lowered alone: of a million listed files a clean folds two million names, nearly all such.)
	names = [form.format(chr(code)) for code in range(1, 128) if chr(code) != os.sep for form in ('{}', 'A{}b', '{}.', 'a.{}', 'd/{}./F', 'D{}/x')]
	short = [hpcp._folded(name) for name in names]
	monkeypatch.setattr(hpcp, '_is_ascii', lambda name: False)  # (the whole way for each)
	assert short == [hpcp._folded(name) for name in names]


@pytest.mark.root
@pytest.mark.loop
@pytest.mark.skipif(not sys.platform.startswith('linux') or os.geteuid() != 0, reason='needs root to mount an image (a VM)')
@pytest.mark.parametrize('kind, options', [('vfat', []), ('ext4', ['-O', 'casefold'])])
def test_a_clean_keeps_a_file_in_another_case_on_a_volume_that_folds_it(here, kind, options):
	mkfs = shutil.which('mkfs.' + kind) or shutil.which('/usr/sbin/mkfs.' + kind) or shutil.which('/sbin/mkfs.' + kind)
	if not mkfs:
		pytest.skip('needs mkfs.' + kind)
	write(here / 'image', b'')
	os.truncate('image', 32 << 20)
	if subprocess.run([mkfs] + options + ['image'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).returncode:
		pytest.skip('mkfs.{} refused'.format(kind))
	(here / 'volume').mkdir()
	if subprocess.run(['mount', '-o', 'loop', 'image', 'volume'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).returncode:
		pytest.skip('this kernel does not mount it')
	try:
		copy = here / 'volume/copy'
		copy.mkdir()
		if kind == 'ext4' and subprocess.run(['chattr', '+F', str(copy)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).returncode:
			pytest.skip('chattr +F refused')
		listed, held = ['d/README', 'D2/f'], ['d/readme', 'd2/f']
		if kind == 'ext4':  # (vfat takes other letters by the charset of its mount)
			listed, held = listed + ['caf\u00c9'], held + ['caf\u00e9']
		_list_and_copy(here, copy, listed, held)
		assert _cleaned(copy) == 0 and names(copy) == sorted(held + ['plain', 'd/1']), hpcp.ERRORS
	finally:
		subprocess.run(['umount', 'volume'])
