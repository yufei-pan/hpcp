'''hpcp 10.12: a stored list (-fl) holds each file's size and time beside its hash, in lines that every older version passes over.'''
import os
import random
import shutil
import stat
import subprocess
import sys

import pytest

import hpcp
from test_1006_names import first_lines, names
from test_1010x import _linked
from test_1011 import _climbing_tree
from test_landings import run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')

T = 1700000000 * 10**9
LARGE = 100000  # (above HASH_SIZE: a hash of its end alone)

MODES = pytest.mark.parametrize('mode', [{'single_thread': True}, {'max_workers': 2}, {'max_workers': 2, 'parallel_file_listing': True}], ids=['serial', 'pool', 'pfl'])


def _file(path, content='x', ns=T + 123456789):
	write(path, content)
	os.utime(str(path), ns=(ns, ns))


def _many(folder):
	# (The hashes of fewer files than 256 are read without a pool.)
	for number in range(260):
		_file(folder / 'f{}'.format(number), str(number))


def _hash(path):
	return hpcp.hash_file.__wrapped__(str(path), os.path.getsize(str(path)))


@pytest.fixture
def here(tmp_path, monkeypatch, reset_hpcp_globals):
	monkeypatch.chdir(tmp_path)
	return tmp_path


def _store(source, lst='L', **how):
	assert hpcp.hpcp([source] if isinstance(source, str) else source, target_file_list=lst, **dict({'single_thread': True, 'hash_size': 65536}, **how)) == 0, hpcp.ERRORS


def _rows(source, lst='L', rows='rows', **how):
	assert hpcp.hpcp([source] if isinstance(source, str) else source, target_file_list=lst, diff_file_list=rows, **dict({'single_thread': True, 'hash_size': 65536}, **how)) == 0, hpcp.ERRORS
	return [(row.op, row.path) for row in hpcp.read_changes(rows)]


def _clean(source, lst='L', **how):
	return hpcp.hpcp([source], target_file_list=lst, remove_extra=True, remove_force=True, **dict({'single_thread': True, 'hash_size': 65536}, **how))


def _older(lst='L', to='L'):
	"""The list as hpcp 10.11 wrote it: without the second lines."""
	write(os.path.abspath(to), b''.join(os.fsencode(line) + b'\n' for line in first_lines(lst)))


# ---- the lines of a list

@MODES
def test_a_list_is_the_older_ones_lines_and_one_more_for_each_file_and_link(here, mode):
	_file(here / 's/big', b'A' * LARGE, T)
	_file(here / 's/sub/deep/f')
	_file(here / 's/top', 'y', T + 5)
	os.symlink('../a', str(here / 's/ln'))
	_many(here / 's/z')
	_store('s', **mode)
	first = [b's/', b's/big:' + _hash(here / 's/big').encode(), b's/ln:../a', b's/sub/', b's/sub/deep/', b's/sub/deep/f:' + _hash(here / 's/sub/deep/f').encode(),
		b's/top:' + _hash(here / 's/top').encode(), b's/z/'] + ['s/z/f{}:{}'.format(n, _hash(here / 's/z/f{}'.format(n))).encode() for n in range(260)]
	second = [b's/:big\t100000\t1700000000000000000', b's/:ln\t-\t-\t../a\t-', b's/:sub/deep/f\t1\t1700000000123456789', b's/:top\t1\t1700000000000000005'] + [
		's/:z/f{}\t{}\t1700000000123456789'.format(n, len(str(n))).encode() for n in range(260)]
	assert (here / 'L').read_bytes() == b'\n'.join(first + second) + b'\n'
	assert _rows('s', **mode) == []
	_store('s/', **mode)
	lines = (here / 'L').read_bytes().split(b'\n')
	assert lines[0] == b'./' and b'top:' + _hash(here / 's/top').encode() in lines and b'./:top\t1\t1700000000000000005' in lines and b'sub/:deep/f\t1\t1700000000123456789' in lines
	assert _rows('s/', **mode) == []


@pytest.mark.parametrize('how', [{'append_hash_to_file_list': False}, {'hash_size': 0}], ids=['names-alone', 'without-a-hash'])
def test_a_list_of_names_alone_stays_one_and_one_without_hashes_has_size_and_time(here, how):
	_file(here / 's/f')
	_store('s/', **how)
	assert (here / 'L').read_bytes() == (b'./\nf\n' if 'hash_size' not in how else b'./\nf:\n./:f\t1\t1700000000123456789\n')


# ---- what a comparison with a list says

@MODES
@pytest.mark.parametrize('source', ['s', 's/'])
def test_a_large_file_written_again_with_the_same_end_is_named(here, mode, source):
	# (The list held a hash of the last 64 KiB alone: nothing was said of the file, exit code 0.)
	top = '' if source.endswith('/') else 's/'
	_file(here / 's/d/big', b'A' * LARGE)
	_file(here / 's/d/same', b'A' * LARGE)
	_file(here / 's/other', b'A' * LARGE)
	_many(here / 's/z')
	_store(source, **mode)
	_file(here / 's/d/big', b'B' + b'A' * (LARGE - 1), T + 60 * 10**9)
	_file(here / 's/other', b'A' * (LARGE + 1))  # (another size, at the same time)
	assert _rows(source, **mode) == [('M', top + 'd/big'), ('M', top + 'other')]


def test_a_touched_file_is_named(here):
	_file(here / 's/f')
	_file(here / 's/g')
	_store('s')
	os.utime(str(here / 's/f'), ns=(T, T + 10**12))
	os.chmod(str(here / 's/g'), 0o600)
	assert _rows('s') == [('M', 's/f')]  # (as beside a copy, which a run would write again; a mode is not in the list)


@pytest.mark.parametrize('fat', [False, True], ids=['', 'fat'])
def test_times_that_are_whole_seconds(here, monkeypatch, fat):
	monkeypatch.setattr(hpcp, '_keeps_even_seconds_only', lambda path, dev: fat)
	_file(here / 's/big', b'A' * LARGE, T)
	_file(here / 's/small', 'x', T)
	_store('s/')
	found = []
	for seconds in range(4):
		_file(here / 's/big', b'B' + b'A' * (LARGE - 1), T + seconds * 10**9)
		os.utime(str(here / 's/small'), ns=(T, T + seconds * 10**9))
		found.append([path for _, path in _rows('s/')])
	assert found == [[], [] if fat else ['big'], ['big'], ['big', 'small']]


def test_without_a_hash_size_and_time_are_compared(here):
	_file(here / 's/f', 'one')
	_file(here / 's/g', 'one')
	_file(here / 's/to-link')
	_file(here / 's/same')
	os.symlink('f', str(here / 's/to-file'))
	_store('s/', hash_size=0)
	assert _rows('s/', hash_size=0) == []
	_file(here / 's/f', 'other')
	_file(here / 's/g', 'two', T + 10**12)
	os.unlink(str(here / 's/to-link'))
	os.symlink('f', str(here / 's/to-link'))
	os.unlink(str(here / 's/to-file'))
	_file(here / 's/to-file')
	assert _rows('s/', hash_size=0) == [('M', name) for name in ('f', 'g', 'to-file', 'to-link')]


ODD_NAMES = [' ', ' lead', 'trail ', 'tab\tin', 'cr\r', 'two\nlines', 'two\\nlines', 'back\\slash', ':', ':x', 'x:', 'a:b', 'a:b:0123456789abcdef', '0123456789abcdef', '-dash', '\u00fc',
	':b\t1\t2', ':b\t1\t2\t3', ':b\\t1\\t2\\t3', os.fsdecode(b'latin\xe9')]


@pytest.mark.parametrize('where', ['s/', 's/d/', 's/d/e/'])
@pytest.mark.parametrize('kind', ['file', 'link', 'folder'])
def test_any_name_reads_back(here, kind, where):
	made = []
	for name in ODD_NAMES:
		path = here / (where + name)
		try:
			if kind == 'file':
				_file(path, name.encode('utf-8', 'surrogateescape'))
			elif kind == 'link':
				_linked(here, [(where + name, 'a:b')], [])
			else:
				_file(path / 'f')
		except OSError:
			continue  # (a filesystem that takes UTF-8 names alone)
		made.append(name)
	assert len(made) >= len(ODD_NAMES) - 1
	before = names(here / 's')
	for source in ('s', 's/'):
		_store(source)
		assert _rows(source) == []
		assert _clean(source) == 0 and names(here / 's') == before
	# (Each is told from the others: one that goes is named, and no other.)
	for name in made:
		gone = here / (where + name)
		os.rename(str(gone), str(here / 'aside'))
		rows = _rows('s/')
		assert rows and all(op == 'D' and ('s/' + path).startswith(where + name) for op, path in rows), (name, rows)
		os.rename(str(here / 'aside'), str(gone))


@pytest.mark.parametrize('target, other', [('../../x', '../x'), ('a/../b', 'b'), ('x//y', 'x/y'), ('./f', 'f'), ('a:b', 'a:c'), ('sha:0123456789abcdef', 'sha:0123456789abcdee'),
	('0123456789abcdef', '0123456789abcdee'), ('tab\tin', 'tab'), ('two\nlines', 'two'), ('x:', 'x')])
def test_any_target_reads_back(here, target, other):
	_file(here / 's/d/f')
	links = ['s/d/l', 's/l', 's/d/l:m']
	_linked(here, [(link, target) for link in links], [])
	for how in ({}, {'hash_size': 0}):
		_store('s', **how)
		assert _rows('s', **how) == []
		for link in links:
			os.unlink(str(here / link))
			os.symlink(other, str(here / link))
			assert _rows('s', **how) == [('M', link)]
			os.unlink(str(here / link))
			os.symlink(target, str(here / link))


def test_a_target_that_lost_or_got_its_last_slash_is_named(here):
	# (A line of a list that ends in a slash is a folder's, so the slash went as the line was written, and a comparison said nothing.)
	_file(here / 's/d/f')
	links = [('s/a', 'd/'), ('s/b', 'd'), ('s/c', '/'), ('s/e', 'x '), ('s/g', '../s//'), ('s/h:i', 'd/')]
	_linked(here, links, [])
	_store('s/')
	assert [line for line in (here / 'L').read_text().splitlines() if 'd/' in line and '\t' in line] == ['./:a\t-\t-\td/\t-', 'd/:f\t1\t1700000000123456789', './:h:i\t-\t-\td/\t-']
	assert _rows('s/') == []
	for link, target in links:
		os.unlink(link)
		os.symlink('d' if target == 'd/' else 'd/' if target == 'd' else target.rstrip('/ ') or 'root', link)
	assert _rows('s/') == [('M', link[2:]) for link, _ in links]


def test_a_list_of_links_alone_names_each_exactly(here):
	# (With a second line for some links only, such a list passed for an older one: `D b:../y`, and nothing of the slash.)
	_linked(here, [('s/a', 'x'), ('s/b', '../y'), ('s/c', 'z')], [])
	_store('s/')
	assert _rows('s/') == []
	for name in 'ab':
		os.unlink('s/' + name)
	os.symlink('x/', 's/a')
	assert _rows('s/') == [('D', 'b'), ('M', 'a')]


@pytest.mark.parametrize('target, other', [('b:c', 'a:b'), ('b:0123456789abcdef', None)], ids=['two-links', 'a-link-and-a-file'])
def test_a_link_whose_line_reads_as_another_is_told_by_its_second_line(here, target, other):
	# (The line of a -> b:c is that of a:b -> c too. An unchanged tree showed `A a`, and a link a that went was not named.)
	_file(here / 's/plain')
	_linked(here, [('s/a', target)] + ([(('s/' + other), 'c')] if other else []), [] if other else ['s/a:b'])
	_store('s/')
	assert _rows('s/') == []
	os.unlink('s/a')
	assert _rows('s/') == [('D', 'a')]


def test_a_list_joined_to_an_older_one_or_cut_short_keeps_the_colon_in_a_file_name(here):
	# (As 10.11: a file of the older part, or one whose second line was cut off, was read as a link: `D log-10` and `A log-10:00:00`.)
	_file(here / 'one/log-10:00:00')
	_file(here / 'two/f')
	_store('one', 'L1')
	_older('L1', 'L1')
	_store('two', 'L2')
	write(here / 'L', (here / 'L1').read_bytes() + (here / 'L2').read_bytes())
	assert _rows(['one', 'two']) == []
	_store(['one', 'two'])
	write(here / 'L', b''.join(line for line in (here / 'L').read_bytes().splitlines(True) if b'\t' not in line or b':f\t' in line))
	assert _rows(['one', 'two']) == []


def test_a_link_of_an_older_part_of_a_list_is_told_by_the_tree(here):
	# (As 10.11: `D runs/10` and `A runs/10:00:00/latest` where a list of 10.11 and a new one were joined, or the end of a list was cut off.)
	_linked(here, [('one/10:00:00/latest', '../x'), ('one/a:b', 'c'), ('two/ln', 'f')], ['two/f'])
	_store('one', 'L1')
	_older('L1', 'L1')
	_store('two', 'L2')
	write(here / 'L', (here / 'L1').read_bytes() + (here / 'L2').read_bytes())
	assert _rows(['one', 'two']) == []


def test_list_and_tree_say_the_same(here):
	# (One set of changes, asked of the list and of a copy that was made with it.)
	how = random.Random(1012)
	for number in range(60):
		_file(here / 's/d{}/f{}'.format(number % 7, number), b'A' * how.choice([0, 5, LARGE]), T + how.choice([0, 123456789]))
	for number in range(10):
		os.symlink('f{}'.format(number), str(here / 's/d{}/l{}'.format(number % 7, number)))
	subprocess.check_call(['cp', '-a', 's', 'copy'])
	_store('s/')
	for path, _, files in list(os.walk('s')):
		for name in sorted(files):
			path_, what = os.path.join(path, name), how.randrange(10)
			if what == 0:
				os.unlink(path_)
			elif what == 1:
				os.unlink(path_)
				os.symlink('elsewhere', path_)
			elif what == 2:
				os.unlink(path_)
				_file(here / path_, 'new')
			elif os.path.islink(path_):
				continue
			elif what in (3, 4, 5):
				time = os.stat(path_).st_mtime_ns + {3: 0, 4: 10**9, 5: 10**11}[what]
				content = open(path_, 'rb').read()
				_file(here / path_, b'B' + content[1:] if what != 5 else content, time)
	_file(here / 's/d1/more')
	def said(rows):  # (a file where a link was is two rows beside a tree, one beside a list; a folder's time and mode are not in a list)
		by_name = {}
		for op, name in rows:
			by_name.setdefault(name, set()).add(op)
		return {(name, 'M' if len(ops) > 1 else min(ops)) for name, ops in by_name.items() if not name.endswith('/')}
	by_list = said(_rows('s/'))
	assert hpcp.hpcp(['s/'], ['copy/'], compare_file_list=True, diff_file_list='rows', single_thread=True, hash_size=65536) == 0
	assert by_list == said((row.op, row.path) for row in hpcp.read_changes('rows')) and len(by_list) > 20


# ---- a list that hpcp 10.11 or older wrote

@pytest.mark.parametrize('how, says', [({}, 1), ({'full_hash': True}, 0), ({'append_hash_to_file_list': False}, 0), ({'hash_size': 0}, 0)], ids=['hashed', 'full-hash', 'names-alone', 'without-a-hash'])
def test_an_older_list_says_once_that_it_has_no_size_and_time(here, capsys, how, says):
	_file(here / 's/big', b'A' * LARGE)
	_file(here / 's/big2', b'A' * LARGE)
	_file(here / 's/small')
	_store('s/', **how)
	assert _rows('s/', **how) == [] and 'has no size and time' not in capsys.readouterr().out
	if 'append_hash_to_file_list' not in how:
		_older()
	os.utime(str(here / 's/small'), ns=(T, T + 60 * 10**9))
	assert _rows('s/', **how) == []
	captured = capsys.readouterr()
	assert captured.out.count('2 file(s) above 65536 bytes compared by their last 65536 bytes alone: L has no size and time for them') == says
	assert captured.out.count('has no size and time') == says and 'no size' not in captured.err


def test_an_older_list_of_small_files_says_nothing_of_it(here, capsys):
	# (As 10.11: a guard.)
	_file(here / 's/small')
	_store('s/')
	_older()
	assert _rows('s/') == [] and 'no size' not in capsys.readouterr().out


# ---- a clean by a list

@pytest.mark.parametrize('flags', [[], ['-pfl'], ['-nhfl'], ['-hs', '0']], ids=lambda flags: ' '.join(flags) or 'hashed')
@pytest.mark.parametrize('typed, cwd', [('app', ''), ('app/', ''), ('.', 'app'), ('app/lib/../', '')], ids=lambda value: value or '-')
def test_an_unchanged_tree_loses_nothing_by_its_own_list(tmp_path, typed, cwd, flags):
	_climbing_tree(tmp_path)
	_linked(tmp_path, [], ['app/lib/lib/x/own', 'app/a:b', 'app/two\nlines'])  # (names that the folder below has too)
	lst = str(tmp_path / 'L')
	before = names(tmp_path / 'app')
	assert run([typed, '-fl', lst] + flags, tmp_path / cwd)[0] == 0
	rc, output = run([typed, '-fl', lst, '-rme', '-rf'] + flags, tmp_path / cwd)
	assert rc == 0 and names(tmp_path / 'app') == before, output[-2000:]
	rc, output = run([typed, '-fl', lst, '-dfl', str(tmp_path / 'rows')] + flags, tmp_path / cwd)
	if '-nhfl' not in flags:  # (a name with a line break is two lines of such a list)
		assert rc == 0 and hpcp.read_changes(str(tmp_path / 'rows')) == [], output[-2000:]
	_linked(tmp_path, [('app/lib/x/new', '../../share/doc')], ['app/lib/x/extra', 'app/extra'])
	rc, output = run([typed, '-fl', lst, '-rme', '-rf'] + flags, tmp_path / cwd)
	assert rc == 0 and names(tmp_path / 'app') == before, output[-2000:]


@pytest.mark.parametrize('made, used', [('w', 'w/'), ('w/', 'w')])
def test_the_other_spelling_of_a_folder_that_holds_itself_removes_nothing(here, made, used):
	# (As 10.11: a guard for the form that names each file's second line by './' alone, with which 10.10 and 10.11 removed 3 of 6 files.)
	for number in range(3):
		_file(here / 'w/f{}'.format(number), str(number))
	_store(made)
	shutil.copytree('w', 'copy')
	os.rename('copy', 'w/w')
	before = names(here / 'w')
	_clean(used)
	assert names(here / 'w') == before


@pytest.mark.parametrize('listed, held', [('caf\u00e9', 'cafe\u0301'), ('README', 'readme')], ids=['composed', 'case'])
def test_a_clean_on_a_mac_keeps_a_file_that_the_volume_names_in_another_spelling(here, monkeypatch, listed, held):
	# (FAT and HFS+ keep a composed letter decomposed, and a file that was there keeps its case: the clean by the source's list took the copy's file for extra.)
	_file(here / 's/d' / listed)
	_file(here / 's/plain')
	_store('s/')
	_file(here / 'copy/d' / held)
	_file(here / 'copy/plain')
	_file(here / 'copy/extra')
	real = os.path.lexists
	def volume(path):  # (a Mac's volume: one file for both forms of a name, and both cases)
		folder, name = os.path.split(str(path))
		return real(path) or real(folder or '.') and any(hpcp._folded(other) == hpcp._folded(name) for other in os.listdir(folder or '.'))
	monkeypatch.setattr(os.path, 'lexists', volume)
	monkeypatch.setattr(sys, 'platform', 'darwin')
	assert _clean('copy/') == 0 and names(here / 'copy') == ['d/' + held, 'plain']


# ---- a source by every spelling

def test_a_file_and_a_link_as_sources(here):
	# (A comparison looked for what a folder holds: `D file`, and a link was read as its folder.)
	_file(here / 'one')
	_file(here / 'd/f')
	os.symlink('d', str(here / 'ln'))
	sources = ['one', 'ln', 'd']
	_store(sources)
	assert _rows(sources) == []
	_file(here / 'one', 'other')
	os.unlink('ln')
	os.symlink('e', 'ln')
	assert _rows(sources) == [('M', 'ln'), ('M', 'one')]
	os.unlink('ln')
	os.symlink('d', 'ln')
	assert hpcp.hpcp(sources, ['out/'], single_thread=True) == 0
	assert hpcp.hpcp(sources, ['out/'], compare_file_list=True, diff_file_list='rows', single_thread=True, hash_size=65536) == 0
	assert [row for row in hpcp.read_changes('rows') if not row.path.endswith('/')] == []


SPELLED = [('x/', ''), ('x/s/..', ''), ('x/s/../', ''), ('.', 'x'), ('..', 'x/s'), ('{top}/x/', ''), ('{top}/x/s/..', '')]


@pytest.mark.parametrize('made', SPELLED, ids=lambda pair: ':'.join(pair))
def test_dot_dot_by_every_spelling(tmp_path, made):
	# (A list of 'x/s/..' named its entries as seen from s, and was compared right with that very source alone.)
	_linked(tmp_path, [('x/s/l', '../g')], ['x/s/f', 'x/s/s/f', 'x/g', 'x/h/i'])
	lst, rows = str(tmp_path / 'L'), str(tmp_path / 'rows')
	assert run([made[0].format(top=tmp_path), '-fl', lst], tmp_path / made[1])[0] == 0
	os.unlink(str(tmp_path / 'x/g'))
	for typed, cwd in SPELLED:
		rc, output = run([typed.format(top=tmp_path), '-fl', lst, '-dfl', rows], tmp_path / cwd)
		assert rc == 0 and [(row.op, row.path) for row in hpcp.read_changes(rows)] == [('D', 'g')], (typed, output[-2000:])


@pytest.mark.parametrize('flags', [[], ['-nhfl'], ['-hs', '0']], ids=lambda flags: ' '.join(flags) or 'hashed')
@pytest.mark.parametrize('typed, cwd', [('x/x/..', ''), ('..', 'x/x'), ('../..', 'x/x/x')])
def test_a_clean_takes_no_source_that_ends_in_dot_dot(tmp_path, typed, cwd, flags):
	# (A list names what 'x/s/..' holds as the folder does, one of 10.11 as seen from s. Each rule that told the two apart took good files somewhere, exit code 0.)
	_linked(tmp_path, [('x/x/l', '../g')], ['x/x/f', 'x/x/x/f', 'x/g'])
	lst = str(tmp_path / 'L')
	good = names(tmp_path / 'x')
	assert run([typed, '-fl', lst] + flags, tmp_path / cwd)[0] == 0
	write(tmp_path / 'x/x/g')
	rc, output = run([typed, '-fl', lst, '-rme', '-rf'] + flags, tmp_path / cwd)
	folder = os.path.realpath(str(tmp_path / 'x')) + '/'
	assert rc == 212 and 'name the folder itself: {}. '.format(folder).encode() in output and names(tmp_path / 'x') == sorted(good + ['x/g']), output[-2000:]
	assert run([folder, '-fl', lst, '-rme', '-rf'] + flags, tmp_path)[0] == 0 and names(tmp_path / 'x') == good


@pytest.mark.parametrize('typed, cwd', [('x/', ''), ('x', ''), ('.', 'x'), ('x/s/../', ''), ('{top}/x/s/..', ''), ('x/s/..', '')])
@pytest.mark.parametrize('listed', ['../README:{0}\n./\nREADME:{0}\nrun:{0}\n', '../README:\n./\nREADME:\nrun:\n', '../\n../README\n./\nREADME\nrun\n', '../README\n../d/\n./\nREADME\nrun\n', '../README:{0}\r\n./\r\nREADME:{0}\r\n'],
	ids=['hashed', 'hs-0', 'names-alone', 'a-folder', 'crlf'])
def test_a_clean_takes_no_list_that_an_older_hpcp_made_of_dot_dot(tmp_path, typed, cwd, listed):
	# (`cd x/s; hpcp .. -fl L` by 10.11, and `hpcp x/ -fl L -rme -rf`: x/README was taken for the one of s, and all the others were removed, exit code 0.)
	_linked(tmp_path, [], ['x/README', 'x/s/README', 'x/s/run', 'x/d/f'])
	write(tmp_path / 'L', listed.format('0123456789abcdef'))
	before = names(tmp_path / 'x')
	rc, output = run([typed.format(top=tmp_path), '-fl', str(tmp_path / 'L'), '-rme', '-rf'], tmp_path / cwd)
	assert rc == 212 and b'no list that hpcp 10.11 or older made of one' in output and names(tmp_path / 'x') == before, output[-2000:]


def test_a_clean_takes_an_older_list_with_a_link_that_leads_out_of_the_tree(here):
	# (hpcp 10.10 wrote such a link as `../f`, as it wrote f in a list of names alone of 'x/s/..'.)
	_linked(here, [('x/out', '../../../f'), ('x/d/out', '../../../../f/')], ['x/f'])
	write(here / 'L', '../f\n./\nd/\nf:\n')
	before = names(here / 'x')
	_file(here / 'x/extra')
	assert _clean('x/') == 0 and names(here / 'x') == before


# ---- a comparison of two trees

@pytest.mark.parametrize('cwd, source, pattern', [('home', 'u1/', '{home}/*/.cache'), ('home', 'u1', '{home}/*/.cache'), ('home', 'u1/', '{home}/u*/.cache/*'),
	('home/u1', 'proj/run1/', './proj/*.log')], ids=['folder', 'by-name', 'contents', 'relative'])
def test_a_comparison_of_two_trees_goes_by_the_excludes_of_the_copy(tmp_path, cwd, source, pattern):
	# (It listed the source as typed, where the copy lists its full path: the files that such an exclude left out were all named as added.)
	for name in ('doc', '.cache/a', '.cache/b', 'proj/run1/x.log', 'proj/run1/y', 'proj/z.log'):
		write(tmp_path / 'home/u1' / name, name)
	words = [source, '-d', str(tmp_path / 'bk') + '/', '-e', pattern.format(home=tmp_path / 'home')]
	assert run(words, tmp_path / cwd)[0] == 0
	rc, output = run(words + ['-dfl', str(tmp_path / 'rows')], tmp_path / cwd)
	assert rc == 0 and hpcp.read_changes(str(tmp_path / 'rows')) == [], output[-2000:]


@pytest.mark.parametrize('sources', [['u1/'], ['u2', 'u1/'], ['u2/f', 'u1/']], ids=' '.join)
def test_a_comparison_of_two_trees_with_a_source_left_out_says_nothing(tmp_path, sources):
	# (The copy takes nothing of u1: the comparison named its files as added, or the destination's own folder as deleted.)
	write(tmp_path / 'u1/d/doc', 'x')
	write(tmp_path / 'u2/f', 'y')
	(tmp_path / 'bk').mkdir()
	words = sources + ['-d', 'bk/', '-e', 'u1/']
	assert run(words, tmp_path)[0] == 0
	rc, output = run(words + ['-dfl', 'rows'], tmp_path)
	assert rc == 0 and hpcp.read_changes(str(tmp_path / 'rows')) == [], output[-2000:]


@pytest.mark.parametrize('source', ['current', 'current/', 'current/.'])
def test_a_comparison_of_two_trees_takes_a_link_as_the_copy_does(tmp_path, source):
	# (Without a slash the link, with one what its folder holds: as 10.11 had the second, a guard.)
	_linked(tmp_path, [('app/current', 'r5')], ['app/r5/f', 'app/r5/d/g'])
	words = [source, '-d', str(tmp_path / 'bk') + '/']
	assert run(words, tmp_path / 'app')[0] == 0
	rc, output = run(words + ['-dfl', str(tmp_path / 'rows')], tmp_path / 'app')
	assert rc == 0 and hpcp.read_changes(str(tmp_path / 'rows')) == [], output[-2000:]


def test_a_comparison_of_two_trees_leaves_out_a_link_that_an_exclude_names_typed_with_a_slash(tmp_path):
	# (The copy takes nothing of it, as of a link typed without the slash: each file of the folder it leads to was named as added.)
	write(tmp_path / 'apps/v1/f', 'x')
	os.symlink('v1', str(tmp_path / 'apps/current'))
	(tmp_path / 'out').mkdir()
	words = ['apps/current/', '-d', 'out/', '-e', 'apps/current']
	assert run(words, tmp_path)[0] == 0 and os.listdir(str(tmp_path / 'out')) == []
	rc, output = run(words + ['-dfl', 'rows'], tmp_path)
	assert rc == 0 and hpcp.read_changes(str(tmp_path / 'rows')) == [], output[-2000:]


def test_a_folder_that_is_a_source_and_an_exclude_is_compared_as_it_was_copied(tmp_path):
	# (`hpcp * -d bk/ -e d` copies the folder d, a source itself: each file of it was named as added, where 10.11 named `d/`.)
	for name in ('d/f', 'd/g/h', 'x/d/f', 'x/y'):
		write(tmp_path / name, name)
	words = ['d', 'x', '-d', 'bk/', '-e', 'd']
	assert run(words, tmp_path)[0] == 0 and names(tmp_path / 'bk') == ['d/f', 'd/g/h', 'x/y']
	write(tmp_path / 'd/f', 'other')
	write(tmp_path / 'd/new', 'n')
	rc, output = run(words + ['-dfl', 'rows'], tmp_path)
	told = [(row.op, row.path) for row in hpcp.read_changes(str(tmp_path / 'rows'))]
	assert rc == 0 and [row for row in told if not row[1].endswith('/')] == [('A', 'd/new'), ('M', 'd/f')] and 'A' not in {op for op, path in told if path.endswith('/')}, output[-2000:]


@pytest.mark.parametrize('sources, dest, pattern', [('srv/', 'srv/backup/', 'backup'), ('srv/', 'srv/backup/', 'srv/backup/'), ('srv/', '{top}/srv/backup/', 'backup/'), ('srv/', 'bk/', 'bk'),
	('srv/f srv/d', 'proj.bak/', '*.bak'), ('srv/f srv/d', 'bk/', 'bk/*')], ids=['inside', 'inside-by-path', 'inside-with-a-slash', 'beside', 'one-by-one', 'all-that-is-in-it'])
def test_an_exclude_that_fits_the_destination_itself_says_nothing_of_what_the_copy_holds(tmp_path, sources, dest, pattern):
	# (The destination's listing was empty by it: right after the copy each file was named as added.)
	for name in ('f', 'd/g', 'd/h'):
		write(tmp_path / 'srv' / name, name)
	dest = dest.format(top=tmp_path)
	(tmp_path / dest).mkdir()
	words = sources.split() + ['-d', dest, '-e', pattern]
	def rows():
		rc, output = run(words + ['-dfl', str(tmp_path / 'rows')], tmp_path)
		assert rc == 0, output[-2000:]
		return [(row.op, row.path) for row in hpcp.read_changes(str(tmp_path / 'rows'))]
	assert run(words, tmp_path)[0] == 0 and names(tmp_path / dest) == ['d/g', 'd/h', 'f']
	assert rows() == []
	write(tmp_path / 'srv/d/g', 'other')
	write(tmp_path / 'srv/d/new', 'n')
	write(tmp_path / dest / 'd/extra', 'e')
	assert sorted(rows()) == [('A', 'd/new')] + [('D', 'd/extra')] * (pattern != 'bk/*') + [('M', 'd/g')]


@pytest.mark.parametrize('exclude', [[], ['-e', 'backup']], ids=['no-exclude', 'its-name'])
@pytest.mark.parametrize('sources, dest', [(['./'], 'backup/'), (['a', 'backup', 'd'], 'backup/'), (['a', 'backup', 'd'], '../here/backup/')], ids=['holds-it', 'among-the-sources', 'by-a-link'])
def test_a_destination_that_lies_in_a_source_or_is_one_is_no_part_of_what_is_compared(tmp_path, sources, dest, exclude):
	# (`hpcp * -d backup/`: the copy leaves the backup out of itself, and the comparison named what it holds as added.)
	for name in ('a', 'd/f', 'backup/a', 'backup/old/f'):
		write(tmp_path / 's' / name, name)
	os.symlink('s', str(tmp_path / 'here'))
	words = sources + ['-d', dest] + exclude
	assert run(words, tmp_path / 's')[0] == 0 and names(tmp_path / 's/backup') == ['a', 'd/f', 'old/f']
	rc, output = run(words + ['-dfl', str(tmp_path / 'rows')], tmp_path / 's')
	assert rc == 0 and sorted((row.op, row.path) for row in hpcp.read_changes(str(tmp_path / 'rows'))) == [('D', 'old/'), ('D', 'old/f')], output[-2000:]


@pytest.mark.parametrize('sources, dest', [(['./'], 'bk/'), (['../l/'], 'bk/'), (['a', 'bk', 'd'], 'bk/'), (['a', 'bk', 'd'], '../real/')], ids=['holds-it', 'holds-it-by-a-link', 'among-the-sources', 'by-its-own-name'])
def test_a_link_to_the_destination_is_no_part_of_what_is_compared(tmp_path, sources, dest):
	for name in ('s/a', 's/d/f', 'real/old'):
		write(tmp_path / name, name)
	os.symlink('../real', str(tmp_path / 's/bk'))
	os.symlink('s', str(tmp_path / 'l'))
	words = sources + ['-d', dest]
	assert run(words, tmp_path / 's')[0] == 0 and names(tmp_path / 'real') == ['a', 'd/f', 'old']
	rc, output = run(words + ['-dfl', str(tmp_path / 'rows')], tmp_path / 's')
	assert rc == 0 and [(row.op, row.path) for row in hpcp.read_changes(str(tmp_path / 'rows'))] == [('D', 'old')], output[-2000:]


@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason='root reads every folder')
@pytest.mark.parametrize('how', [[], ['-pfl']], ids=['walk', 'pool'])
def test_a_folder_that_an_exclude_keeps_unread_at_the_destination_stays_unread_beside_an_exclude_for_folders_that_fits_it(tmp_path, how):
	# (-e backup/ lists the destination with the excludes, as up to 10.11: a lost+found there ended the comparison with 209.)
	write(tmp_path / 's/d/f', 'x')
	write(tmp_path / 'backup/lost+found/f', 'x')
	words = ['s/', '-d', 'backup/', '-e', 'backup/', '-e', 'lost+found'] + how
	assert run(words, tmp_path)[0] == 0 and names(tmp_path / 'backup') == ['d/f', 'lost+found/f']
	os.chmod(str(tmp_path / 'backup/lost+found'), 0)
	try:
		rc, output = run(words + ['-dfl', 'rows'], tmp_path)
	finally:
		os.chmod(str(tmp_path / 'backup/lost+found'), 0o700)
	assert rc == 0 and hpcp.read_changes(str(tmp_path / 'rows')) == [], output[-2000:]


@pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='FIFOs')
@pytest.mark.parametrize('pattern', ['zz', 'bk/a', 'bk/pipe'], ids=['unrelated', 'the-folder-above', 'the-fifo'])
def test_a_comparison_of_two_trees_with_an_exclude_names_what_is_not_the_same_thing(tmp_path, pattern):
	# (Whatever stood at the path counted as the entry where any -e was given: no row for a FIFO where the source has a file, none as added below a link where it has a folder.)
	write(tmp_path / 's/pipe')
	write(tmp_path / 's/a/d/f')
	write(tmp_path / 'bk/e/f')
	(tmp_path / 'bk/a').mkdir()
	os.symlink('../e', str(tmp_path / 'bk/a/d'))
	os.mkfifo(str(tmp_path / 'bk/pipe'))
	rc, output = run(['s/', '-d', 'bk/', '-e', pattern, '-dfl', 'rows'], tmp_path)
	told = [(row.op, row.path) for row in hpcp.read_changes(str(tmp_path / 'rows'))]
	assert rc == 0 and {('A', 'pipe'), ('A', 'a/d/'), ('A', 'a/d/f')} <= set(told), (told, output[-2000:])


def test_a_comparison_of_two_trees_with_an_exclude_names_both_spellings_on_a_volume_that_takes_them_for_one(here, monkeypatch):
	# (Such a volume lists one spelling and answers for the other: with any -e Readme was not named as added, so README read as deleted alone.)
	for path in ('s/Readme', 'bk/README', 'bk/Readme'):
		_file(here / path)
	listed = hpcp._scan_dir
	monkeypatch.setattr(hpcp, '_scan_dir', lambda *args: (entry for entry in listed(*args) if not entry.path.endswith('bk/Readme')))
	assert hpcp.hpcp(['s/'], ['bk/'], diff_file_list='rows', exclude=['zz'], single_thread=True) == 0, hpcp.ERRORS
	assert sorted((row.op, row.path) for row in hpcp.read_changes('rows')) == [('A', 'Readme'), ('D', 'README')]


# ---- small: what a script or an older hpcp meets

@pytest.mark.skipif(os.name != 'posix' or os.geteuid() == 0, reason='root reads every file')
@pytest.mark.parametrize('how', [{'single_thread': True}, {'max_workers': 2}], ids=['serial', 'pool'])
def test_a_file_that_a_list_cannot_read_is_a_listing_error_as_before(here, capfd, how):
	# (`Entry state error: cannot read s/no` where 10.11 said `Listing error: s/no`: a script that looks for the words found nothing.)
	_many(here / 's')  # (the hashes of 256 files and more are read by a pool)
	_file(here / 's/no')
	os.chmod('s/no', 0)
	assert hpcp.hpcp(['s/'], target_file_list='L', **how) == 209
	assert "Listing error: s/no: [Errno 13] Permission denied: 's/no'" in capfd.readouterr().err


@pytest.mark.parametrize('what', ['s/d/f', 's/e'], ids=['file', 'folder'])
def test_what_goes_while_a_list_is_made_keeps_its_name_and_is_a_note(here, monkeypatch, capfd, what):
	# (A tree in use loses files at any time: the list is hashed only when all of it is listed, and each such run ended with 209.)
	for name in ('s/a', 's/d/f', 's/z'):
		_file(here / name)
	os.mkdir('s/e')
	state = hpcp.get_entry_state
	def late(path, *args, **how):
		if os.path.exists(what):
			os.rename(what, 'gone')
		return state(path, *args, **how)
	monkeypatch.setattr(hpcp, 'get_entry_state', late)
	assert hpcp.hpcp(['s/'], target_file_list='L', single_thread=True) == 0
	assert 'Gone since it was listed: {}: [Errno 2]'.format(what) in capfd.readouterr().err
	lines = (here / 'L').read_text().splitlines()
	assert 'd/f:' in lines if what == 's/d/f' else 'e/' in lines


def test_a_source_that_goes_while_its_list_is_made_is_an_error(here, monkeypatch, capfd):
	# (Every name of it stood in the list without a hash, with exit code 0: a comparison with that list names no file that was written again. Up to 10.11 as here.)
	_file(here / 's/a')
	_file(here / 's/b')
	state = hpcp.get_entry_state
	def late(path, *args, **how):
		if os.path.exists('s'):
			os.rename('s', 'gone')
		return state(path, *args, **how)
	monkeypatch.setattr(hpcp, 'get_entry_state', late)
	assert hpcp.hpcp(['s/'], target_file_list='L', single_thread=True) == 209
	assert 'has gone while L was made' in capfd.readouterr().err


def test_a_tab_is_written_as_it_is_where_the_line_would_not_pass_for_a_second_one(here):
	# (Each tab of such a name was written `\t`, and hpcp 10.11 and older removed the file by that list (-rme).)
	for name in (':t\ty', ':a\t1\t2', ':a\t1\t2\t3'):
		_file(here / 's' / name)
	_store('s')
	lines = {line.rpartition(b':')[0] for line in (here / 'L').read_bytes().split(b'\n')}
	assert {b's/:t\ty', b's/:a\t1\t2', b's/:a\\t1\\t2\\t3'} <= lines and b's/:a\t1\t2\t3' not in lines
	assert _rows('s') == [] and _clean('s') == 0 and len(names(here / 's')) == 3


def test_a_new_list_beside_a_private_one_is_private_while_it_is_written(here, monkeypatch):
	# (The new list lay beside an old one of mode 0600 as 0644 until all of it was written.)
	_file(here / 's/f')
	write(here / 'L', 'old\n')
	os.chmod('L', 0o600)
	seen, fchmod = [], os.fchmod
	monkeypatch.setattr(os, 'fchmod', lambda fd, mode: seen.append(stat.S_IMODE(os.fstat(fd).st_mode)) or fchmod(fd, mode))
	umask = os.umask(0o022)
	try:
		_store('s/')
	finally:
		os.umask(umask)
	assert seen == [0o600] and stat.S_IMODE(os.stat('L').st_mode) == 0o600


# ---- what a script does with a list

def test_lines_that_were_cut_or_filtered(here):
	for name in ('big', 'gone', 'other'):
		_file(here / ('s/' + name), b'A' * LARGE)
	_store('s/')
	lines = (here / 'L').read_bytes().splitlines(True)
	def compared(kept):
		(here / 'L').write_bytes(b''.join(kept))
		return _rows('s/')
	assert compared(line for line in lines if not line.startswith(b'gone:')) == [('A', 'gone')]  # (an entry's first line says that it is in the list)
	assert compared(line.replace(b'\n', b'\r\n') for line in lines) == []
	assert compared(reversed(lines)) == []
	os.utime('s/big', ns=(T, T + 60 * 10**9))
	assert compared(lines) == [('M', 'big')]
	assert compared(line for line in lines if b'\t' not in line) == []  # (the older list)
	assert compared(line if b'\t' not in line else line.rpartition(b'\t')[0] + b'\n' for line in lines) == []


def test_a_later_field_is_skipped(here):
	_file(here / 's/f')
	_file(here / 's/g')
	_store('s/')
	(here / 'L').write_bytes(b''.join(line.replace(b'\n', b'\tmore:x/y\tz\n') if b'\t' in line else line for line in (here / 'L').read_bytes().splitlines(True)))
	assert _rows('s/') == []
	os.utime('s/f', ns=(T, T + 60 * 10**9))
	assert _rows('s/') == [('M', 'f')] and _clean('s/') == 0 and names(here / 's') == ['f', 'g']


def test_a_list_from_stdin_and_to_stdout(tmp_path):
	_file(tmp_path / 's/big', b'A' * LARGE)
	rc, output = run(['s/', '-fl', '/dev/stdout'], tmp_path)
	assert rc == 0 and b'\n./:big\t100000\t1700000000123456789\n' in output, output
	assert run(['s/', '-fl', 'L'], tmp_path)[0] == 0
	stored = (tmp_path / 'L').read_bytes()
	os.utime(str(tmp_path / 's/big'), ns=(T, T + 60 * 10**9))
	rc, output = run(['s/', '-fl', '-', '-cfl'], tmp_path, stdin=stored)
	assert rc == 0 and b'Modified count: 1' in output, output


# ---- while the files are read

def test_the_pace_holds_while_the_files_are_read(here, monkeypatch):
	_many(here / 's')
	taken = []
	real = hpcp._file_list_rate_limit
	monkeypatch.setattr(hpcp, '_file_list_rate_limit', lambda limiter, increment=1: taken.append(bool(limiter)) or real(limiter, increment))
	_store('s', single_thread=False, max_workers=2, files_rate_limit=100000)
	assert taken.count(True) >= 2 * 260  # (the listing and the reading, each at the rate)


@pytest.mark.parametrize('workers', [1, 2])
def test_a_line_shows_while_files_are_read(here, monkeypatch, workers):
	_many(here / 's')
	paths = [str(here / 's' / name) for name in os.listdir('s')]
	shown = []
	wait, looks = hpcp._wait, []
	# (A wait can end with nothing done yet: the line shows then too.)
	monkeypatch.setattr(hpcp, '_wait', lambda *args: wait(*args) if looks else looks.append(1) or set())
	monkeypatch.setattr(hpcp, '_LINE_INTERVAL', 0)
	monkeypatch.setattr(hpcp, '_show_listing', lambda path, seconds, files, *rest: shown.append(files))
	hpcp._states_for_paths(paths, max_workers=workers)
	assert shown and shown == sorted(shown) and shown[-1] == 260


# ---- a clean: which links are extra, and whose links it goes by

def test_a_clean_goes_by_the_first_lines_of_a_list(here):
	# (An entry whose first line was taken out by hand is in the list no more: a comparison named it as added, and a clean kept it, by its second line, with exit code 0.)
	for name in ('keep', 'gone', 'd/gone', 'd/two\nlines', 'd/:tab\tin'):
		_file(here / 's' / name)
	_store('s/')
	(here / 'L').write_bytes(b''.join(line for line in (here / 'L').read_bytes().splitlines(True) if not line.startswith((b'gone:', b'd/gone:'))))
	assert _rows('s/') == [('A', 'd/gone'), ('A', 'gone')]
	assert _clean('s/') == 0 and names(here / 's') == ['d/:tab\tin', 'd/two\nlines', 'keep']


def test_a_clean_by_an_older_and_a_new_list_joined_keeps_a_link_that_climbs(here):
	# (hpcp 10.10 wrote the link as a/x/share/doc. As one line of the list had size and time, the older part was not asked, and the link was removed, exit code 0.)
	_linked(here, [('app/a/x/doc', '../../share/doc'), ('app/b/new', '../share/doc')], ['app/a/x/so', 'app/share/doc', 'app/b/f'])
	os.chdir('app')
	_store('b', '../L')
	os.chdir('..')
	write(here / 'L', b'a/\na/x/\na/x/share/doc\na/x/so:\nshare/\nshare/doc:\n' + (here / 'L').read_bytes())
	os.symlink('../share/doc', 'app/b/extra')
	assert _clean('app/') == 0 and names(here / 'app') == ['a/x/doc', 'a/x/so', 'b/f', 'b/new', 'share/doc']


@pytest.mark.parametrize('hashed', [True, False], ids=['hashed', 'names-alone'])
def test_a_name_in_the_form_of_a_second_line_is_kept(here, hashed):
	# (10.11 lists such a name as any other. It was taken for a second line: the clean by that very list removed the file, exit code 0, and took an older list for a new one.)
	odd = ['u/:b\t1\t2', 'u/:b\t1\t2\t3', 'u/:b\t1\t2\tz']
	_linked(here, [('app/a/x/doc', '../../share/doc')], ['app/share/doc', 'app/a/x/so'] + ['app/' + name for name in odd])
	link, tail = ('a/x/share/doc', ':') if hashed else ('a/x/doc', '')  # (10.10's line of that link: it lost its name)
	lines = ['a/', 'a/x/', link, 'a/x/so' + tail, 'share/', 'share/doc' + tail, 'u/'] + [name + tail for name in odd]
	write(here / 'L', ''.join(line + '\n' for line in lines))
	before = names(here / 'app')
	assert _clean('app/', append_hash_to_file_list=hashed) == 0 and names(here / 'app') == before


def test_a_clean_keeps_an_extra_link_whose_older_line_is_one_of_the_list(here):
	# (What the line of a link could be is asked of every list: nothing in one says for sure which hpcp wrote a line of it.)
	_file(here / 's/own')
	_store('s/', hash_size=0)
	os.symlink('gone/../own:', str(here / 's/new'))
	assert _clean('s/') == 0 and names(here / 's') == ['new', 'own']


def test_a_clean_on_windows_looks_for_the_names_as_the_tree_has_them(here, monkeypatch):
	# (A list has '/' in its names since 10.12, on Windows too, where the tree's are d\f: each file in a folder would be extra.)
	_file(here / 's/d/f')
	_store('s/')
	given = []
	monkeypatch.setattr(hpcp, 'remove_extra_files', lambda known, *args, **how: given.append(known))
	with monkeypatch.context() as windows, pytest.raises(hpcp._Finished):
		windows.setattr(os, 'sep', '\\')
		hpcp.store_file_list('L', ['s/'], remove_extra=True)
	assert 'd\\f' in given[0]


@pytest.mark.parametrize('others', ['app/current', 'hop'])
def test_a_clean_goes_through_a_link_that_another_account_made(here, monkeypatch, others):
	# (As 10.11: a nightly clean of a tree behind a colleague's link, or a deploy account's, is carried out.)
	_linked(here, [('app/current', '../hop'), ('hop', 'app/r2')], ['app/r2/f'])
	_store('app/r2/')
	_file(here / 'app/r2/extra')
	lstat = os.lstat
	def owned(path, *args, **how):
		st = lstat(path, *args, **how)
		if str(path) == str(here / others):
			return os.stat_result(st[:4] + (st.st_uid + 1,) + st[5:])
		return st
	monkeypatch.setattr(os, 'lstat', owned)
	assert _clean('app/current/') == 0 and names(here / 'app/r2') == ['f']


# ---- sources that lie in one another

@pytest.mark.parametrize('sources, holds', [(['app/r2/', 'app/', 'b/'], 'b'), (['app/', 'app/r2/', 'b/'], 'b'), (['b/', 'app/r2/', 'app/'], 'r2'), (['app/r2/', 'b/', 'app/r2/', 'app/'], 'r2'),
	(['app/r2/', 'b/'], 'b')], ids=' '.join)
@pytest.mark.parametrize('dests', [['out/'], ['out/', 'spill/']], ids=len)
def test_a_file_that_a_later_source_replaced_is_no_clash_where_another_copy_of_it_is(tmp_path, sources, holds, dests):
	# (213, `out/f is one file with out/f (from b/f)`, though `hpcp app/r2/ b/ -d out/` alone said 0: the later source has the place.)
	for name in ('app/r2/f', 'app/r2/g', 'app/top', 'b/f'):
		write(tmp_path / name, name.rsplit('/', 1)[0].rsplit('/', 1)[-1])
	rc, output = run(sources + [word for dest in dests for word in ('-d', dest)], tmp_path)
	assert rc == 0 and b'clash' not in output, output[-2000:]
	assert (tmp_path / 'out/f').read_text() == holds and ('app/' not in sources or (tmp_path / 'out/r2/f').read_text() == 'r2')


def test_a_source_given_twice_whose_file_a_later_source_replaced_is_no_clash(tmp_path):
	# (`app/f` is at out/app/f too, so nothing is lost by b/f at out/f: 213 up to 10.11.)
	write(tmp_path / 'app/f', 'app')
	write(tmp_path / 'b/f', 'b')
	rc, output = run(['app', 'app/', 'b/', '-d', 'out/'], tmp_path)
	assert rc == 0 and b'clash' not in output, output[-2000:]
	assert (tmp_path / 'out/f').read_text() == 'b' and (tmp_path / 'out/app/f').read_text() == 'app'


def test_the_files_that_an_overlay_replaced_are_not_gone_through_for_the_check(here):
	# (`a/ b/ -d out/`: a set and a path were made for each replaced file, which nothing read: 31 MB more for 100,000 of them.)
	class Unread(set):
		def __iter__(self):
			raise AssertionError('gone through')
	for name in ('a/f', 'b/f', 'out/f'):
		write(here / name, name[0])
	dropped = {(str(here / 'a') + '/', (str(here / 'out') + '/',)): Unread([str(here / 'a/f')])}
	assert hpcp._not_held([str(here / 'b/f')], ['a/', 'b/'], ['out/'], move=False, dropped=dropped) == {}


@pytest.mark.parametrize('dest', ['out/', 'bk/'])
def test_a_link_and_the_folder_that_it_leads_to_are_no_clash_at_a_destination_that_is_a_link(tmp_path, dest):
	_linked(tmp_path, [('app/current', 'r1'), ('app/previous', 'r2'), ('bk', 'far')], ['app/r1/f', 'app/r2/f', 'far/old'])
	rc, output = run(['app/', 'app/current/', 'app/previous/', '-d', dest], tmp_path)
	assert rc == 0 and b'clash' not in output, output[-2000:]
	assert (tmp_path / dest / 'f').read_text() == 'app/r2/f' and os.readlink(str(tmp_path / dest / 'current')) == 'r1'
