"""Sources from a list (-sfl FILE, -sfl -, implicit stdin) keep their tree; same-name clashes never overwrite silently."""
import builtins
import errno
import io
import os
import pty
import re
import select
import shlex
import shutil
import signal
import stat
import string
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata

import pytest

from conftest import BY_CP, folds_case, held_target, same_name, skip_unless_apart, skip_unless_takes, takes_name

# The test's own names need a UTF-8 filesystem encoding to be made (Python 3.6 with LANG unset has ASCII); hpcp's side of
# such a locale is test_landings' test_a_non_ascii_name_copies_with_lang_unset.
utf8_names = pytest.mark.skipif(sys.getfilesystemencoding().lower().replace('-', '') != 'utf8',
	reason='needs a UTF-8 filesystem encoding for its own non-ASCII names')


def _find_run(command, **kwargs):
	"""subprocess.run of a find command line, skipped where the image has no find (EL8's minimal one): the tests feed hpcp
	what find lists, and hpcp itself never runs it."""
	if shutil.which('find') is None:
		pytest.skip('no find here')
	return subprocess.run(command, **kwargs)


HPCP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hpcp.py')


def run(args, cwd, stdin=b'', env=None):
	"""The CLI, stdin given as bytes (never a tty): (return code, stdout + stderr as bytes)."""
	full_env = dict(os.environ, **(env or {}))
	# Its own session: no controlling terminal, wherever the tests run, so a prompt cannot reach a person's.
	task = subprocess.run([sys.executable, BY_CP if 'CP_PATH' in full_env else HPCP] + args, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
		cwd=str(cwd), env=full_env, timeout=600, start_new_session=True)
	return task.returncode, task.stdout


def files(root):
	"""{path below root: content} for every file, and link -> target for every symlink, below root, as bytes."""
	found = {}
	root = os.fsencode(root)
	for dirpath, dirnames, filenames in os.walk(root):
		for name in filenames + [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]:
			path = os.path.join(dirpath, name)
			rel = os.path.relpath(path, root)
			if os.path.islink(path):
				found[rel] = b'-> ' + os.readlink(path)
			else:
				with open(path, 'rb') as f:
					found[rel] = f.read()
	return found


def write(path, content='x'):
	path = os.fsencode(path)
	os.makedirs(os.path.dirname(path), exist_ok=True)
	with open(path, 'wb') as f:
		f.write(content if isinstance(content, bytes) else content.encode())


@pytest.fixture
def work(tmp_path):
	"""work/src/a/x.txt ('one'), work/src/b/x.txt ('two'), work/src/a/deep/y.log ('three'); commands run in work."""
	write(tmp_path / 'src/a/x.txt', 'one')
	write(tmp_path / 'src/b/x.txt', 'two')
	write(tmp_path / 'src/a/deep/y.log', 'three')
	return tmp_path


TREE = {b'src/a/x.txt': b'one', b'src/b/x.txt': b'two', b'src/a/deep/y.log': b'three'}
FILES = b'src/a/x.txt\nsrc/b/x.txt\nsrc/a/deep/y.log\n'


# ---- 1: paths from a list keep their tree ----

def test_implicit_stdin_keeps_the_tree(work):
	rc, _ = run(['-d', 'out'], work, FILES)
	assert rc == 0 and files(work / 'out') == TREE


def test_explicit_stdin_keeps_the_tree(work):
	rc, _ = run(['-sfl', '-', '-d', 'out'], work, FILES)
	assert rc == 0 and files(work / 'out') == TREE


def test_list_file_keeps_the_tree(work):
	(work / 'list.txt').write_bytes(FILES)
	rc, _ = run(['-sfl', 'list.txt', '-d', 'out'], work)
	assert rc == 0 and files(work / 'out') == TREE


def test_real_find_from_inside_the_source_leaves_it_out(work):
	listing = _find_run(['find', '.', '-type', 'f'], cwd=str(work / 'src'), stdout=subprocess.PIPE).stdout
	rc, _ = run(['-d', str(work / 'out')], work / 'src', listing)
	assert rc == 0 and files(work / 'out') == {b'a/x.txt': b'one', b'b/x.txt': b'two', b'a/deep/y.log': b'three'}


def test_absolute_path_lands_without_its_leading_slash(work):
	entry = str(work / 'src/a/x.txt')
	rc, _ = run(['-d', 'out'], work, entry.encode() + b'\n')
	assert rc == 0 and files(work / 'out') == {os.fsencode(entry.lstrip('/')): b'one'}


@pytest.mark.parametrize('entry, landing', [
	(b'../x/a', b'x/a'),
	(b'../../top/x/a', b'top/x/a'),
	(b'./../x/./a', b'x/a'),
	(b'sub/../../x/a', b'x/a'),
])
def test_dotdot_never_leaves_the_destination(tmp_path, entry, landing):
	write(tmp_path / 'top/x/a', 'data')
	(tmp_path / 'top/cwd/sub').mkdir(parents=True)
	rc, output = run(['-d', str(tmp_path / 'out')], tmp_path / 'top/cwd', entry + b'\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {landing: b'data'}
	assert sorted(os.listdir(str(tmp_path))) == ['out', 'top']
	assert sorted(os.listdir(str(tmp_path / 'top'))) == ['cwd', 'x']


def test_landing_is_normalised(hpcp_mod):
	landing = hpcp_mod._list_landing
	assert landing('/a/b') == 'a/b' and landing('./a//b/') == 'a/b' and landing('//a') == 'a'
	assert landing('../x/a') == 'x/a' and landing('a/../../b') == 'b'
	assert landing('.') == landing('/') == landing('..') == landing('../..') == ''
	assert landing('..a/b...') == '..a/b...'


# ---- 2: a list always means the destination is a directory ----

def test_one_entry_list_with_a_missing_destination(work):
	rc, _ = run(['-d', 'out'], work, b'src/a/x.txt\n')
	assert rc == 0 and (work / 'out').is_dir() and files(work / 'out') == {b'src/a/x.txt': b'one'}


def test_one_entry_directory_list_lands_at_its_path(work):
	rc, _ = run(['-d', 'out'], work, b'src/b\n')
	assert rc == 0 and files(work / 'out') == {b'src/b/x.txt': b'two'}


def test_destination_that_is_a_file_fails_and_stays(work):
	write(work / 'out', 'mine')
	rc, _ = run(['-d', 'out'], work, b'src/a/x.txt\n')
	assert rc != 0 and (work / 'out').read_text() == 'mine'


# ---- 3: directories in a list ----

def test_directory_in_a_list_copies_recursively(work):
	rc, _ = run(['-d', 'out'], work, b'src/a\nsrc/b/\n')
	assert rc == 0 and files(work / 'out') == TREE


def test_plain_find_gives_a_complete_tree_copying_nothing_twice(work):
	(work / 'src/empty').mkdir()
	os.symlink('a/x.txt', str(work / 'src/link'))
	listing = _find_run(['find', 'src'], cwd=str(work), stdout=subprocess.PIPE).stdout
	rc, output = run(['-d', 'out'], work, listing)
	assert rc == 0
	assert files(work / 'out') == {b'src/link': b'-> a/x.txt', b'src/a/x.txt': b'one', b'src/b/x.txt': b'two', b'src/a/deep/y.log': b'three'}
	assert (work / 'out/src/empty').is_dir()
	# 'src' covers every other entry: one source.
	assert b"Copying from ['src'] to" in output


def test_find_dot_with_directories(work):
	listing = _find_run(['find', '.'], cwd=str(work / 'src'), stdout=subprocess.PIPE).stdout
	rc, _ = run(['-d', str(work / 'out')], work / 'src', listing)
	assert rc == 0 and files(work / 'out') == {b'a/x.txt': b'one', b'b/x.txt': b'two', b'a/deep/y.log': b'three'}


def test_top_level_find_copies_directories_to_their_paths(work):
	listing = _find_run(['find', 'src', '-mindepth', '1', '-maxdepth', '1'], cwd=str(work), stdout=subprocess.PIPE).stdout
	rc, _ = run(['-d', 'out'], work, listing)
	assert rc == 0 and files(work / 'out') == TREE


def test_covered_entries_go_and_repeats_too(tmp_path, hpcp_mod, monkeypatch):
	(tmp_path / 'd/e').mkdir(parents=True)
	(tmp_path / 'g').mkdir()
	(tmp_path / 'd/e/f').write_text('x')
	(tmp_path / 'g/h').write_text('x')
	os.symlink('d', str(tmp_path / 'ln'))
	monkeypatch.chdir(tmp_path)
	(tmp_path / 'list').write_bytes(b'd/e/f\nd/e\n./d/e/\ng/h\ng/h\nln\nln/e\n')
	kept = hpcp_mod._without_covered_sources(hpcp_mod.load_source_list('list'))
	# A later ancestor covers an earlier entry; a repeat goes whatever its spelling; a symlink covers nothing, but one
	# with entries below it (find -L) goes: they land in a directory of its name.
	assert kept == ['d/e', 'g/h', 'ln/e']
	(tmp_path / 'list').write_bytes(b'ln\n')
	assert hpcp_mod._without_covered_sources(hpcp_mod.load_source_list('list')) == ['ln']


def test_a_positional_directory_does_not_cover_a_list_entry(work):
	rc, _ = run(['src/b', '-sfl', '-', '-d', 'out'], work, b'src/b/x.txt\n')
	assert rc == 0 and files(work / 'out') == {b'b/x.txt': b'two', b'src/b/x.txt': b'two'}


def test_parent_directories_take_their_sources_metadata(work):
	# as cp --parents: a private directory stays private
	os.chmod(str(work / 'src/a'), 0o700)
	os.chmod(str(work / 'src'), 0o750)
	rc, _ = run(['-d', 'out'], work, b'src/a/x.txt\n')
	assert rc == 0
	assert stat.S_IMODE(os.stat(str(work / 'out/src/a')).st_mode) == 0o700
	assert stat.S_IMODE(os.stat(str(work / 'out/src')).st_mode) == 0o750


def test_no_directory_sync_leaves_parents_at_defaults(work):
	os.chmod(str(work / 'src/a'), 0o700)
	rc, _ = run(['-d', 'out', '-nds'], work, b'src/a/x.txt\n')
	assert rc == 0 and stat.S_IMODE(os.stat(str(work / 'out/src/a')).st_mode) != 0o700
	assert (work / 'out/src/a/x.txt').read_text() == 'one'


def test_dangling_symlink_in_a_list_is_copied(work):
	os.symlink('nowhere', str(work / 'src/dead'))
	rc, _ = run(['-d', 'out'], work, b'src/dead\nsrc/a/x.txt\n')
	assert rc == 0 and files(work / 'out') == {b'src/dead': b'-> nowhere', b'src/a/x.txt': b'one'}


def test_symlink_to_a_directory_in_a_list_is_copied_as_a_link(work):
	os.symlink('a', str(work / 'src/ln'))
	rc, _ = run(['-d', 'out'], work, b'src/ln\n')
	assert rc == 0 and os.readlink(str(work / 'out/src/ln')) == 'a'


# ---- 4: positional arguments keep today's layout ----

def test_positional_files_stay_flat(work):
	rc, _ = run(['src/a/x.txt', 'src/a/deep/y.log', '-d', 'out'], work)
	assert rc == 0 and files(work / 'out') == {b'x.txt': b'one', b'y.log': b'three'}


def test_positional_directory_copies_its_contents(work):
	rc, _ = run(['src', '-d', 'out'], work)
	assert rc == 0 and files(work / 'out') == {b'a/x.txt': b'one', b'b/x.txt': b'two', b'a/deep/y.log': b'three'}


def test_positional_one_file_to_a_missing_destination_names_it(work):
	rc, _ = run(['src/a/x.txt', '-d', 'out'], work)
	assert rc == 0 and (work / 'out').read_text() == 'one'


def test_each_source_follows_its_own_rule(work):
	rc, _ = run(['src/b/x.txt', '-sfl', '-', '-d', 'out'], work, b'src/a/x.txt\n')
	assert rc == 0 and files(work / 'out') == {b'x.txt': b'two', b'src/a/x.txt': b'one'}


# ---- 5: same-name clashes ----

@pytest.mark.parametrize('flags', [[], ['-s'], ['-nb'], ['-s', '-nb']], ids=['parallel', 'serial', 'sequential', 'serial-sequential'])
def test_positional_files_clash_first_wins(work, flags):
	write(work / 'src/c.txt', 'other')
	rc, output = run(['src/a/x.txt', 'src/b/x.txt', 'src/c.txt', '-d', 'out'] + flags, work)
	assert rc == 213
	assert files(work / 'out') == {b'x.txt': b'one', b'c.txt': b'other'}
	assert b'Destination clash' in output and b'src/b/x.txt' in output


def test_order_decides_which_file_wins(work):
	rc, _ = run(['src/b/x.txt', 'src/a/x.txt', '-d', 'out'], work)
	assert rc == 213 and (work / 'out/x.txt').read_text() == 'two'


@pytest.mark.parametrize('flags', [[], ['-s']], ids=['parallel', 'serial'])
def test_list_entries_landing_on_one_path_clash_first_wins(tmp_path, flags):
	cwd = tmp_path / 'top/cwd'
	write(cwd / 'x/a', 'inside')
	write(tmp_path / 'top/x/a', 'outside')
	write(cwd / 'y', 'rest')
	rc, output = run(['-d', str(tmp_path / 'out')] + flags, cwd, b'../x/a\nx/a\ny\n')
	assert rc == 213 and b'Destination clash' in output
	assert files(tmp_path / 'out') == {b'x/a': b'outside', b'y': b'rest'}
	(tmp_path / 'out/x/a').unlink()
	rc, _ = run(['-d', str(tmp_path / 'out')] + flags, cwd, b'x/a\n../x/a\ny\n')
	assert rc == 213 and (tmp_path / 'out/x/a').read_text() == 'inside'


MODES = [[], ['-s'], ['-nb'], ['-s', '-nb']]
MODE_IDS = ['parallel', 'serial', 'sequential', 'serial-sequential']


def _overlay(tmp_path, count=400):
	for index in range(count):
		write(tmp_path / ('base/d%d/f%d' % (index % 7, index)), 'base')
		write(tmp_path / ('overlay/d%d/f%d' % (index % 7, index)), 'overlay')
		write(tmp_path / ('base/only_base/f%d' % index), 'base')
		write(tmp_path / ('overlay/only_overlay/f%d' % index), 'overlay')


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_merged_directories_later_source_wins_in_every_mode(tmp_path, flags):
	# Enough files that the parallel path runs many jobs at once: 'later' cannot depend on who finishes last.
	count = 400 if not flags else 60
	_overlay(tmp_path, count)
	rc, output = run(['base/', 'overlay/', '-d', 'out'] + flags, tmp_path)
	assert rc == 0, output[-2000:]
	got = files(tmp_path / 'out')
	assert len(got) == 3 * count
	assert {content for path, content in got.items() if path.startswith(b'd')} == {b'overlay'}
	assert b'Destination clash' not in output
	assert output.count(b'Merged directories: %d file(s) replaced by a later source' % count) == 1


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_merged_directories_order_decides(tmp_path, flags):
	_overlay(tmp_path, 40)
	rc, _ = run(['overlay/', 'base/', '-d', 'out'] + flags, tmp_path)
	assert rc == 0
	assert {content for path, content in files(tmp_path / 'out').items() if path.startswith(b'd')} == {b'base'}


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_same_named_directories_merge_with_the_later_winning(tmp_path, flags):
	write(tmp_path / 'a/conf/same', 'from a')
	write(tmp_path / 'a/conf/only_a', 'A')
	write(tmp_path / 'b/conf/same', 'from b')
	write(tmp_path / 'b/conf/only_b', 'B')
	rc, output = run(['a/conf', 'b/conf', '-d', 'out'] + flags, tmp_path)
	assert rc == 0 and b'Destination clash' not in output
	assert files(tmp_path / 'out') == {b'conf/same': b'from b', b'conf/only_a': b'A', b'conf/only_b': b'B'}
	assert b'1 file(s) replaced' in output


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_three_directories_the_last_wins_and_all_count(tmp_path, flags):
	for name in 'abc':
		write(tmp_path / name / 'x', name)
	rc, output = run(['a/', 'b/', 'c/', '-d', 'out'] + flags, tmp_path)
	assert rc == 0 and files(tmp_path / 'out') == {b'x': b'c'} and b'2 file(s) replaced' in output


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_symlinks_in_merged_directories_follow_the_same_rule(tmp_path, flags):
	write(tmp_path / 'a/ln1', 'file')
	(tmp_path / 'b').mkdir()
	os.symlink('target', str(tmp_path / 'b/ln1'))
	os.symlink('target', str(tmp_path / 'a/ln2'))
	write(tmp_path / 'b/ln2', 'file')
	os.symlink('first', str(tmp_path / 'a/ln3'))
	os.symlink('second', str(tmp_path / 'b/ln3'))
	rc, output = run(['a/', 'b/', '-d', 'out'] + flags, tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'ln1': b'-> target', b'ln2': b'file', b'ln3': b'-> second'}


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_listed_directories_merge_with_the_later_winning(tmp_path, flags):
	cwd = tmp_path / 'top/cwd'
	write(cwd / 'x/same', 'inside')
	write(tmp_path / 'top/x/same', 'outside')
	rc, output = run(['-d', str(tmp_path / 'out')] + flags, cwd, b'../x\nx\n')
	assert rc == 0 and files(tmp_path / 'out') == {b'x/same': b'inside'} and b'1 file(s) replaced' in output


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_directly_named_file_and_a_directorys_file_clash_either_way(tmp_path, flags):
	write(tmp_path / 'd/x', 'from dir')
	write(tmp_path / 'd/other', 'other')
	write(tmp_path / 'f/x', 'named')
	rc, output = run(['d/', 'f/x', '-d', 'o1'] + flags, tmp_path)
	assert rc == 213 and b'Destination clash' in output
	assert files(tmp_path / 'o1') == {b'x': b'from dir', b'other': b'other'}
	rc, output = run(['f/x', 'd/', '-d', 'o2'] + flags, tmp_path)
	assert rc == 213 and b'Destination clash' in output
	assert files(tmp_path / 'o2') == {b'x': b'named', b'other': b'other'}


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_move_of_merged_directories_lands_the_later_file_and_removes_nothing(tmp_path, flags):
	write(tmp_path / 'a/x', 'early')
	write(tmp_path / 'a/only_a', 'A')
	write(tmp_path / 'b/x', 'late')
	rc, output = run(['a/', 'b/', '-d', 'out', '-rf', '-rm'] + flags, tmp_path)
	assert rc == 212 and b'Remove skipped' in output and b'only copy' in output
	assert files(tmp_path / 'out') == {b'x': b'late', b'only_a': b'A'}
	assert (tmp_path / 'a/x').read_text() == 'early' and (tmp_path / 'b/x').read_text() == 'late'


def test_a_move_of_directories_that_share_no_file_removes_them(tmp_path):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b/y', 'B')
	rc, output = run(['a/', 'b/', '-d', 'out', '-rf', '-rm'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'x': b'A', b'y': b'B'}
	assert not (tmp_path / 'a/x').exists() and not (tmp_path / 'b/y').exists()


@pytest.mark.parametrize('sequential', [False, True], ids=['batch', 'sequential'])
def test_rme_goes_on_after_a_merge_win(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, sequential):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/x', 'early')
	write(tmp_path / 'b/x', 'late')
	write(tmp_path / 'out/stale', 'gone')
	assert hpcp_mod.hpcp(['a/', 'b/'], dest_paths=[str(tmp_path / 'out')], single_thread=True, batch=not sequential, remove_extra=True) == 0
	assert files(tmp_path / 'out') == {b'x': b'late'}


@pytest.mark.parametrize('enes', [False, True], ids=['nb', 'nb-enes'])
def test_sequential_files_named_one_after_another_share_a_turn(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, enes):
	"""-nb started a pool for each file of a list, about 23 ms each (2,000 files: 46 s). A directory has a turn of its own, and
	under -enes, which asks for the room that is left, so has each file."""
	tree = {b'one': b'1', b'two': b'2', b'd/x': b'x', b'three': b'3'}
	for name, content in tree.items():
		write(os.path.join(os.fsencode(tmp_path / 'src'), name), content)
	turns = []
	real = hpcp_mod.copy_files_parallel_batch
	def copy(jobs, *args, **kwargs):
		turns.append([os.path.basename(src.rstrip(os.sep)) for src, _ in jobs])
		return real(jobs, *args, **kwargs)
	monkeypatch.setattr(hpcp_mod, 'copy_files_parallel_batch', copy)
	assert hpcp_mod.hpcp([str(tmp_path / 'src' / name) for name in ('one', 'two', 'd', 'three')], dest_paths=[str(tmp_path / 'out') + os.sep],
		max_workers=2, batch=False, exit_not_enough_space=enes) == 0
	assert turns == ([['one'], ['two'], ['d'], ['three']] if enes else [['one', 'two'], ['d'], ['three']])
	assert files(tmp_path / 'out') == tree


def test_a_file_loses_to_a_directory_before_it(tmp_path):
	write(tmp_path / 'a/x', 'from dir')
	write(tmp_path / 'b/a/x', 'from file')
	rc, _ = run(['a', 'b/a/x', '-d', 'out/'], tmp_path)
	# 'a' lands at out/a, the file at out/x: no clash.
	assert rc == 0
	(tmp_path / 'c').mkdir()
	write(tmp_path / 'c/x', 'third')
	rc, _ = run(['a/', 'c/x', '-d', 'out2/'], tmp_path)
	assert rc == 213 and (tmp_path / 'out2/x').read_text() == 'from dir'


def test_symlinks_clash_like_files(tmp_path):
	(tmp_path / 'a').mkdir()
	(tmp_path / 'b').mkdir()
	os.symlink('first', str(tmp_path / 'a/ln'))
	os.symlink('second', str(tmp_path / 'b/ln'))
	rc, output = run(['a/ln', 'b/ln', '-d', 'out'], tmp_path)
	assert rc == 213 and b'Destination clash' in output
	assert os.readlink(str(tmp_path / 'out/ln')) == 'first'


def test_a_file_before_a_symlink_keeps_its_place(tmp_path):
	write(tmp_path / 'a/ln', 'file')
	(tmp_path / 'b').mkdir()
	os.symlink('second', str(tmp_path / 'b/ln'))
	rc, _ = run(['a/ln', 'b/ln', '-d', 'out'], tmp_path)
	assert rc == 213 and (tmp_path / 'out/ln').read_text() == 'file' and not (tmp_path / 'out/ln').is_symlink()


def test_the_same_source_twice_is_no_clash(work):
	rc, output = run(['src/a/x.txt', 'src/a/x.txt', '-d', 'out'], work)
	assert rc == 0 and b'Destination clash' not in output and (work / 'out/x.txt').read_text() == 'one'


def test_identical_content_still_clashes_as_cp_does(tmp_path):
	write(tmp_path / 'a/x', 'same')
	write(tmp_path / 'b/x', 'same')
	rc, _ = run(['a/x', 'b/x', '-d', 'out'], tmp_path)
	assert rc == 213


def test_a_move_with_a_clash_removes_no_source(work):
	rc, output = run(['src/a/x.txt', 'src/b/x.txt', '-d', 'out', '-rf', '-rm'], work)
	assert rc == 213 and b'Remove skipped' in output
	assert (work / 'src/a/x.txt').exists() and (work / 'src/b/x.txt').exists()


def test_a_missing_name_among_good_ones_is_still_207(work):
	rc, output = run(['-d', 'out'], work, b'src/a/x.txt\nnope\nsrc/b/x.txt\n')
	assert rc == 207 and b'nope' in output and files(work / 'out') == {b'src/a/x.txt': b'one', b'src/b/x.txt': b'two'}


def test_empty_stdin_has_no_sources(work):
	rc, _ = run(['-d', 'out'], work, b'')
	assert rc == 240 and not (work / 'out').exists()


# ---- 6: parsing ----

def parsed(hpcp_mod, tmp_path, data):
	path = tmp_path / 'the-list'
	path.write_bytes(data)
	return hpcp_mod.load_source_list(str(path))


def test_list_order_is_kept(hpcp_mod, tmp_path):
	assert parsed(hpcp_mod, tmp_path, b'z\na\nm\nb\n') == ['z', 'a', 'm', 'b']


def test_nul_separated_names_are_exact(hpcp_mod, tmp_path):
	assert parsed(hpcp_mod, tmp_path, b'a b \0 lead\0new\nline\0\0last') == ['a b ', ' lead', 'new\nline', 'last']


def test_lines_split_on_newline_only(hpcp_mod, tmp_path):
	# Not str.splitlines: \v, \f, \x85, U+2028 are parts of names.
	assert parsed(hpcp_mod, tmp_path, b'a\x0bb\nc\x0cd\ne\xe2\x80\xa8f\n') == ['a\x0bb', 'c\x0cd', os.fsdecode(b'e\xe2\x80\xa8f')]


def test_crlf_lines_drop_the_cr(hpcp_mod, tmp_path):
	assert parsed(hpcp_mod, tmp_path, b'a\r\nb\n\r\nc\r\n') == ['a', 'b', 'c']


def test_surrounding_whitespace_exact_name_first(hpcp_mod, tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	(tmp_path / 'trail ').write_text('x')
	(tmp_path / 'plain').write_text('x')
	assert parsed(hpcp_mod, tmp_path, b'trail \n plain \n   \n') == ['trail ', 'plain']


def test_any_bytes_decode_under_any_locale(hpcp_mod, tmp_path):
	assert parsed(hpcp_mod, tmp_path, b'latin\xe9\n') == [os.fsdecode(b'latin\xe9')]


def test_stored_lists_are_still_sets_of_stripped_lines(hpcp_mod, tmp_path):
	path = tmp_path / 'stored'
	path.write_bytes(b'./\n a.txt:abc \n\nlatin\xe9\n')
	assert hpcp_mod.load_file_list(str(path)) == frozenset(['./', 'a.txt:abc', os.fsdecode(b'latin\xe9')])


@pytest.mark.parametrize('flags', [['-nhfl'], []], ids=['names', 'digests'])
def test_a_name_with_surrounding_whitespace_compares_as_itself_with_a_stored_list(tmp_path, flags):
	"""Its line was stripped: an Added and a Deleted row for a file that had not changed (with digests for a leading blank only).
	A blank a person added round a name is still no part of it."""
	for name in ('trail ', ' lead', ' d /f ', 'plain'):
		write(tmp_path / 's' / name, name)
	assert run(['s/', '-fl', 'stored'] + flags, tmp_path)[0] == 0
	(tmp_path / 'stored').write_bytes((tmp_path / 'stored').read_bytes().replace(b'\nplain', b'\n  plain'))
	rc, output = run(['s/', '-fl', 'stored', '-cfl'] + flags, tmp_path)
	assert rc == 0, output[-2000:]
	assert [line for line in output.splitlines() if b' count: ' in line] == [b'Added (in src, not in dest) count: 0', b'Modified count: 0',
		b'Deleted (in dest, not in src) count: 0'], output[-2000:]


@pytest.mark.parametrize('source', ['.', './'])
@pytest.mark.parametrize('listing', [[], ['-pfl']], ids=['serial', 'pool'])
def test_a_list_of_the_working_directory_compares_clean(tmp_path, source, listing):
	"""A list made of ./ has a line for the directory itself and one made of . has none (as to 10.06): compared with either spelling,
	neither shows the directory as added or deleted."""
	write(tmp_path / 's/sub/a', 'a')
	assert run([source, '-fl', str(tmp_path / 'stored')] + listing, tmp_path / 's')[0] == 0
	assert (b'./' in (tmp_path / 'stored').read_bytes().split(b'\n')) is (source == './')
	for other in ('.', './'):
		rc, output = run([other, '-fl', str(tmp_path / 'stored'), '-cfl'] + listing, tmp_path / 's')
		assert rc == 0 and b'Added (in src, not in dest) count: 0' in output and b'Deleted (in dest, not in src) count: 0' in output, output[-2000:]


def test_a_list_of_the_working_directory_moves_what_it_names_alone(tmp_path):
	"""A line './' stands for the whole folder with -sfl: a list made of . holds none, so what was made since is left."""
	write(tmp_path / 'p/a', 'a')
	write(tmp_path / 'p/sub/b', 'b')
	assert run(['.', '-nhfl', '-fl', str(tmp_path / 'L')], tmp_path / 'p')[0] == 0
	write(tmp_path / 'p/newfile', 'new')
	rc, output = run(['-rf', '-sfl', str(tmp_path / 'L'), '-d', str(tmp_path / 'out') + '/'], tmp_path / 'p')
	assert rc == 0 and (tmp_path / 'p/newfile').exists() and not (tmp_path / 'out/newfile').exists(), output[-2000:]
	assert (tmp_path / 'out/sub/b').read_text() == 'b' and not (tmp_path / 'p/a').exists(), output[-2000:]


@pytest.mark.parametrize('flags', [[], ['-s'], ['-nb']], ids=['pool', 'serial', 'no-batch'])
def test_the_files_discovered_are_counted_before_they_are_told(tmp_path, flags):
	"""'Total files discovered: 0' stood under every copy: the line came before its files were added."""
	for name in ('a', 'b', 'sub/c'):
		write(tmp_path / 's' / name, name)
	rc, output = run(['s/', '-d', 'out/'] + flags, tmp_path)
	assert rc == 0 and [line for line in output.splitlines() if line.startswith(b'Total files discovered')] == [b'Total files discovered: 3'], output[-2000:]


def test_list_bytes_the_filesystem_encoding_refuses_use_the_locale(hpcp_mod, tmp_path, monkeypatch):
	# Windows: os.fsdecode is strict UTF-8 there, and a list from other tools is in the locale's encoding. Windows itself
	# is not run: the decoder is stood in for.
	real = os.fsdecode
	def strict(name):
		return name.decode('utf-8') if isinstance(name, bytes) else real(name)
	monkeypatch.setattr(hpcp_mod.os, 'fsdecode', strict)
	monkeypatch.setattr(hpcp_mod.locale, 'getpreferredencoding', lambda do_setlocale=True: 'cp1252')
	assert parsed(hpcp_mod, tmp_path, b'caf\xe9\nplain\n') == ['caf\xe9', 'plain']


def test_missing_list_file_reports(work):
	rc, output = run(['-sfl', 'nope.txt', '-d', 'out'], work)
	assert rc == 240 and b'File list not found' in output


# ---- 7: odd names end to end ----

ODD_NAMES = [b'latin\xe9', b'trail ', b' lead', b'ls\xe2\x80\xa8x', b'new\nline', b'star*[x]?', b'colon:name', b'cr\rname']

@pytest.mark.parametrize('env', [{}, {'PYTHONIOENCODING': 'utf-8:strict'}, {'LC_ALL': 'C'}, {'LC_ALL': 'C', 'PYTHONUTF8': '0', 'PYTHONCOERCECLOCALE': '0'}],
	ids=['default', 'strict', 'c-locale', 'c-locale-plain'])
@pytest.mark.parametrize('flags', [[], ['-s'], ['-v']], ids=['parallel', 'serial', 'verbose'])
def test_odd_names_copy_and_print_end_to_end(tmp_path, env, flags):
	names = [name for name in ODD_NAMES if takes_name(tmp_path, name)]  # APFS refuses latin\xe9: the rest go end to end
	for name in names:
		write(os.path.join(os.fsencode(str(tmp_path)), b's', name), name)
	listing = _find_run(['find', 's', '-type', 'f', '-print0'], cwd=str(tmp_path), stdout=subprocess.PIPE).stdout
	rc, output = run(['-d', 'out'] + flags, tmp_path, listing, env)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {os.path.join(b's', name): name for name in names}
	assert b'Traceback' not in output


@pytest.mark.parametrize('name', [b'latin\xe9', b'trail ', b'ls\xe2\x80\xa8x', b'cr\rname'], ids=['latin1', 'trailing-space', 'u2028', 'inner-cr'])
def test_odd_names_work_on_newline_lists_too(tmp_path, name):
	skip_unless_takes(tmp_path, name)
	write(os.path.join(os.fsencode(str(tmp_path)), b's', name), name)
	rc, output = run(['-d', 'out'], tmp_path, b's/' + name + b'\n', {'PYTHONIOENCODING': 'utf-8:strict'})
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b's/' + name: name}


def test_ascii_stdout_takes_what_it_cannot_show(hpcp_mod, monkeypatch):
	# Python 3.6 in the C locale: ASCII, surrogateescape. The progress bar's block characters ended the copy (rc 70).
	buffer = io.BytesIO()
	monkeypatch.setattr(sys, 'stdout', io.TextIOWrapper(buffer, encoding='ascii', errors='surrogateescape'))
	monkeypatch.setattr(hpcp_mod, '_STRICT_STDOUT', None)
	hpcp_mod._escape_unencodable_stdout()
	print('\u2582 ' + os.fsdecode(b'latin\xe9'))
	sys.stdout.flush()
	assert b'\\u2582' in buffer.getvalue()


def test_missing_odd_name_is_reported_not_a_crash(tmp_path):
	write(tmp_path / 'good', 'x')
	rc, output = run(['-d', 'out'], tmp_path, b'gone\xe9\ngood\n', {'PYTHONIOENCODING': 'utf-8:strict'})
	assert rc == 207 and b'Traceback' not in output and (tmp_path / 'out/good').exists()


def test_clash_with_odd_names_is_reported_not_a_crash(tmp_path):
	skip_unless_takes(tmp_path, b'latin\xe9')
	base = os.fsencode(str(tmp_path))
	write(os.path.join(base, b'a', b'latin\xe9'), 'one')
	write(os.path.join(base, b'b', b'latin\xe9'), 'two')
	rc, output = run(['-d', 'out', '-sfl', '-'], tmp_path, b'a\n', {'PYTHONIOENCODING': 'utf-8:strict'})
	assert rc == 0
	task = subprocess.run([sys.executable, HPCP, os.path.join(b'a', b'latin\xe9').decode('utf-8', 'surrogateescape'),
		os.path.join(b'b', b'latin\xe9').decode('utf-8', 'surrogateescape'), '-d', 'o2'], cwd=str(tmp_path),
		stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING='utf-8:strict'), timeout=120)
	assert task.returncode == 213 and b'Traceback' not in task.stdout


# ---- modes: -rme ----

@pytest.fixture
def at_a_tty(monkeypatch):
	"""-rme asks first: answer yes, as an operator at a terminal."""
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	monkeypatch.setattr(builtins, 'input', lambda *a: 'y')


def hpcp_list(hpcp_mod, tmp_path, entries, dest='out', positional=(), **options):
	(tmp_path / 'the-list').write_bytes(entries)
	return hpcp_mod.hpcp(list(positional), dest_paths=[str(tmp_path / dest)] if dest else [], source_file_list=str(tmp_path / 'the-list'), single_thread=True, **options)


def test_rme_with_listed_files_deletes_nothing(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(work)
	write(work / 'out/x.txt', 'an earlier flat copy')
	write(work / 'out/other/keep', 'not from this list')
	assert hpcp_list(hpcp_mod, work, b'src/a/x.txt\n', remove_extra=True) == 0
	assert files(work / 'out') == {b'x.txt': b'an earlier flat copy', b'other/keep': b'not from this list', b'src/a/x.txt': b'one'}


@pytest.mark.parametrize('entry', [b'out/b/sub/f', b'out/b/sub', b'out/b/sub/'])
def test_rme_never_removes_a_list_entry_left_in_place_inside_the_destination(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, entry):
	# out/b/sub/f is named, and stays where it is ('Skipped 1 list entries inside the destination'); b lands at out/b and has no
	# sub. 9.84 at a1d61e8 built its guard after the entry was dropped, and removed out/b/sub/f, its only copy, with exit 0.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'b/f', 'F')
	write(tmp_path / 'out/b/sub/f', 'only copy')
	write(tmp_path / 'out/b/stale', 'gone')
	# An empty directory named in the list is a source too.
	os.makedirs(str(tmp_path / 'out/b/empty'))
	os.makedirs(str(tmp_path / 'out/b/stale-dir'))
	assert hpcp_list(hpcp_mod, tmp_path, entry + b'\nout/b/empty\nb\n', remove_extra=True) == 0
	assert files(tmp_path / 'out') == {b'b/f': b'F', b'b/sub/f': b'only copy'}
	assert (tmp_path / 'out/b/empty').is_dir() and not (tmp_path / 'out/b/stale-dir').exists()


def test_rme_cleans_only_below_listed_directories(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(work)
	write(work / 'out/src/a/stale', 'gone')
	write(work / 'out/src/a/stale_dir/f', 'gone')
	write(work / 'out/src/b/not_listed', 'stays')
	write(work / 'out/other/keep', 'stays')
	write(work / 'out/flat.txt', 'stays')
	assert hpcp_list(hpcp_mod, work, b'src/a\n', remove_extra=True) == 0
	assert files(work / 'out') == {b'src/a/x.txt': b'one', b'src/a/deep/y.log': b'three', b'src/b/not_listed': b'stays', b'other/keep': b'stays', b'flat.txt': b'stays'}
	assert not (work / 'out/src/a/stale_dir').exists()
	assert (work / 'out/other').is_dir()


def test_rme_listed_directory_keeps_a_listed_file_nested_in_its_copy(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	# '../x' and 'x/y' share out/x: each is its own source, and what either brought is not extra.
	cwd = tmp_path / 'top/cwd'
	write(tmp_path / 'top/x/own', 'A')
	write(cwd / 'x/y/f', 'B')
	monkeypatch.chdir(cwd)
	write(tmp_path / 'out/x/stale', 'gone')
	(tmp_path / 'top/cwd/the-list').write_bytes(b'../x\nx/y/f\n')
	assert hpcp_mod.hpcp([], dest_paths=[str(tmp_path / 'out')], source_file_list='the-list', single_thread=True, remove_extra=True) == 0
	assert files(tmp_path / 'out') == {b'x/own': b'A', b'x/y/f': b'B'}


def test_rme_with_a_positional_too_stays_scoped(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(work)
	write(work / 'out/b/stale', 'gone')
	write(work / 'out/keep', 'stays')
	assert hpcp_list(hpcp_mod, work, b'src/a/x.txt\n', positional=['src/b'], remove_extra=True) == 0
	assert files(work / 'out') == {b'b/x.txt': b'two', b'src/a/x.txt': b'one', b'keep': b'stays'}


def test_rme_with_the_list_on_stdin_and_no_terminal_refuses_saying_why(work):
	write(work / 'out/src/a/stale', 'stays')
	rc, output = run(['-d', 'out', '-rme'], work, b'src/a\n')
	assert rc == 147 and (work / 'out/src/a/stale').exists() and b'no terminal can be opened' in output


def test_rme_with_a_list_of_files_says_it_checked_nothing(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, capsys):
	monkeypatch.chdir(work)
	write(work / 'out/keep', 'stays')
	assert hpcp_list(hpcp_mod, work, b'src/a/x.txt\n', remove_extra=True) == 0
	output = capsys.readouterr().out
	assert output.count('-rme checked nothing') == 1 and 'printf "src\\n" | hpcp -d out -rme' in output
	assert (work / 'out/keep').exists()


def test_rme_says_nothing_of_the_kind_when_a_directory_is_named(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, capsys):
	monkeypatch.chdir(work)
	assert hpcp_list(hpcp_mod, work, b'src/a\nsrc/b/x.txt\n', remove_extra=True) == 0
	assert '-rme checked nothing' not in capsys.readouterr().out


def test_rme_says_nothing_of_the_kind_after_a_failed_copy(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, capsys):
	monkeypatch.chdir(work)
	write(work / 'other/a/x.txt', 'zzz')
	(work / 'the-list').write_bytes(b'src/a/x.txt\n')
	rc = hpcp_mod.hpcp(['src/b/x.txt', 'other/a/x.txt'], dest_paths=[str(work / 'out')], source_file_list='the-list', single_thread=True, remove_extra=True)
	assert rc != 0 and '-rme checked nothing' not in capsys.readouterr().out


def test_rme_says_nothing_of_the_kind_without_a_list(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, capsys):
	monkeypatch.chdir(work)
	assert hpcp_mod.hpcp(['src/a/'], dest_paths=[str(work / 'out') + os.sep], single_thread=True, remove_extra=True) == 0
	assert '-rme checked nothing' not in capsys.readouterr().out


def test_rme_positional_alone_still_judges_the_whole_destination(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(work)
	write(work / 'out/stale', 'gone')
	write(work / 'out/stale_dir/f', 'gone')
	assert hpcp_mod.hpcp(['src'], dest_paths=[str(work / 'out')], single_thread=True, remove_extra=True) == 0
	assert files(work / 'out') == {b'a/x.txt': b'one', b'b/x.txt': b'two', b'a/deep/y.log': b'three'}
	assert not (work / 'out/stale_dir').exists()


def test_rme_after_a_clash_deletes_nothing(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(work)
	write(work / 'out/src/stale', 'stays')
	(work / 'other/a').mkdir(parents=True)
	write(work / 'other/a/x.txt', 'zzz')
	rc = hpcp_mod.hpcp(['src/a/x.txt', 'other/a/x.txt'], dest_paths=[str(work / 'out')], single_thread=True, remove_extra=True)
	assert rc != 0 and (work / 'out/src/stale').exists()


def test_rme_listed_dir_with_exclude_keeps_the_excluded_copy(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(work)
	write(work / 'out/src/a/deep/old', 'stays')
	write(work / 'out/src/a/stale', 'gone')
	assert hpcp_list(hpcp_mod, work, b'src/a\n', remove_extra=True, exclude=['*/deep']) == 0
	got = files(work / 'out')
	assert b'src/a/deep/old' in got and b'src/a/stale' not in got and b'src/a/x.txt' in got


def test_expected_paths_are_linear_in_the_sources(hpcp_mod, tmp_path, reset_hpcp_globals):
	sources = ['/s/d%d/f%05d' % (i % 100, i) for i in range(30000)]
	start = time.process_time()
	got = hpcp_mod._expected_dest_paths(sources, sources, ['/o/'])
	assert time.process_time() - start < 3
	assert len(got) == 30000 and '/o/f00007' in got


def test_nested_sources_each_keep_their_copy(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	# Both copied a/deep/y.log, each to its own place: neither copy is extra.
	monkeypatch.chdir(work)
	assert hpcp_mod.hpcp(['src/a', 'src/a/deep'], dest_paths=[str(work / 'out')], single_thread=True, remove_extra=True) == 0
	assert (work / 'out/a/deep/y.log').exists() and (work / 'out/deep/y.log').exists()


# ---- modes: -rm ----

def test_rm_with_a_list_removes_the_listed_paths(work):
	(work / 'keep').write_text('stays')
	rc, _ = run(['-rf', '-rm'], work, b'src/a\nsrc/b/x.txt\n')
	assert rc == 0
	assert not (work / 'src/a').exists() and not (work / 'src/b/x.txt').exists()
	assert (work / 'src/b').is_dir() and (work / 'keep').exists()


def test_rm_with_a_nul_list_removes_exact_names(tmp_path):
	base = os.fsencode(str(tmp_path))
	latin = takes_name(tmp_path, b'latin\xe9')  # APFS refuses it: there 'trail ' alone
	if latin:
		write(os.path.join(base, b'latin\xe9'), 'x')
	write(os.path.join(base, b'trail '), 'x')
	write(os.path.join(base, b'trail'), 'stays')
	rc, output = run(['-rf', '-rm'], tmp_path, (b'latin\xe9\0' if latin else b'') + b'trail \0', {'PYTHONIOENCODING': 'utf-8:strict'})
	assert rc == 0, output[-2000:]
	assert sorted(os.listdir(base)) == [b'trail']


def test_rm_with_a_list_refuses_without_a_terminal_or_rf(work):
	rc, _ = run(['-rm'], work, b'src/a\n')
	assert rc == 147 and (work / 'src/a/x.txt').exists()


def test_rm_of_a_dangling_link_in_a_list(tmp_path):
	os.symlink('nowhere', str(tmp_path / 'dead'))
	rc, _ = run(['-rf', '-rm'], tmp_path, b'dead\n')
	assert rc == 0 and not os.path.lexists(str(tmp_path / 'dead'))


def test_move_with_a_list_lands_the_tree_and_removes_the_sources(work):
	rc, output = run(['-rf', '-rm', '-d', 'out'], work, FILES)
	assert rc == 0, output[-2000:]
	assert files(work / 'out') == TREE
	assert not (work / 'src/a/x.txt').exists() and not (work / 'src/b/x.txt').exists()


def test_move_onto_itself_with_a_list_is_refused(work):
	# A listed directory that holds the destination: moving it would put the destination inside itself.
	rc, output = run(['-rf', '-rm', '-d', 'src/out'], work, b'src\n')
	assert rc == 241 and (work / 'src/a/x.txt').read_text() == 'one' and files(work / 'src/out') == {}


# ---- prompts when stdin held the list (a real terminal) ----

def in_a_terminal(command, cwd, answer):
	"""Run a shell pipeline with a pty as its controlling terminal, its output to a file so that only the prompt reaches
	the terminal or the log. Answer the first '(y/n)'. (exit status, what the terminal showed.)"""
	log = os.path.join(str(cwd), 'log')
	pid, fd = pty.fork()
	if pid == 0:
		os.chdir(str(cwd))
		os.execvp('sh', ['sh', '-c', command + ' >log 2>&1'])
	shown = b''
	answered = False
	deadline = time.monotonic() + 90
	try:
		while time.monotonic() < deadline:
			ready, _, _ = select.select([fd], [], [], 0.2)
			if not ready:
				# A prompt on stdin at the terminal goes to stdout, which is the log here.
				if not answered and os.path.exists(log) and b'(y/n)' in open(log, 'rb').read():
					os.write(fd, answer + b'\n')
					answered = True
				continue
			try:
				chunk = os.read(fd, 4096)
			except OSError:
				break
			if not chunk:
				break
			shown += chunk
			if not answered and b'(y/n)' in shown:
				os.write(fd, answer + b'\n')
				answered = True
		else:
			os.kill(pid, signal.SIGKILL)
			pytest.fail('no end in 90 s; the terminal showed %r' % shown)
	finally:
		os.close(fd)
	return os.WEXITSTATUS(os.waitpid(pid, 0)[1]), shown


def hpcp_command(args):
	return ' '.join(shlex.quote(part) for part in [sys.executable, HPCP] + args)


@pytest.mark.parametrize('answer, kept', [(b'y', False), (b'n', True)], ids=['yes', 'no'])
def test_rme_with_the_list_on_stdin_asks_the_terminal(work, answer, kept):
	write(work / 'out/src/a/stale', 'x')
	rc, shown = in_a_terminal("printf 'src/a\\n' | " + hpcp_command(['-d', 'out', '-rme']), work, answer)
	assert b'delete them? (y/n)' in shown
	assert rc == (147 if kept else 0)
	assert (work / 'out/src/a/stale').exists() == kept
	assert (work / 'out/src/a/x.txt').exists()


@pytest.mark.parametrize('answer, kept', [(b'y', False), (b'n', True)], ids=['yes', 'no'])
def test_rm_with_the_list_on_stdin_asks_the_terminal(work, answer, kept):
	rc, shown = in_a_terminal("printf 'src/a\\n' | " + hpcp_command(['-rm']), work, answer)
	assert b'continue? (y/n)' in shown and rc == (147 if kept else 0)
	assert (work / 'src/a/x.txt').exists() == kept


@pytest.mark.parametrize('answer, kept', [(b'y', False), (b'n', True)], ids=['yes', 'no'])
def test_move_with_the_list_on_stdin_asks_the_terminal(work, answer, kept):
	rc, shown = in_a_terminal("printf 'src/a/x.txt\\n' | " + hpcp_command(['-rm', '-d', 'out']), work, answer)
	assert b'continue? (y/n)' in shown and rc == (147 if kept else 0)
	assert (work / 'src/a/x.txt').exists() == kept
	assert (work / 'out/src/a/x.txt').read_text() == 'one'


def test_explicit_dash_on_stdin_asks_the_terminal_too(work):
	write(work / 'out/src/a/stale', 'x')
	rc, shown = in_a_terminal("printf 'src/a\\n' | " + hpcp_command(['-sfl', '-', '-d', 'out', '-rme']), work, b'y')
	assert b'(y/n)' in shown and rc == 0 and not (work / 'out/src/a/stale').exists()


def test_a_list_file_with_stdin_at_the_terminal_asks_as_ever(work):
	(work / 'the-list').write_bytes(b'src/a\n')
	write(work / 'out/src/a/stale', 'x')
	rc, shown = in_a_terminal(hpcp_command(['-sfl', 'the-list', '-d', 'out', '-rme']) + ' </dev/tty', work, b'y')
	assert rc == 0 and not (work / 'out/src/a/stale').exists()


def test_stdin_not_the_list_and_not_a_terminal_refuses_as_ever(work):
	# A terminal exists, but stdin was not the list: no asking it.
	(work / 'the-list').write_bytes(b'src/a\n')
	write(work / 'out/src/a/stale', 'x')
	rc, shown = in_a_terminal(hpcp_command(['-sfl', 'the-list', '-d', 'out', '-rme']) + ' </dev/null', work, b'y')
	assert rc == 147 and b'(y/n)' not in shown and (work / 'out/src/a/stale').exists()
	assert b'stdin is not a tty' in (work / 'log').read_bytes()


# ---- modes: excludes, -do, several destinations, -fl, -cfl, -dfl, hash modes ----

def test_exclude_drops_a_listed_file_without_touching_the_rest(work):
	rc, _ = run(['-d', 'out', '-e', '*/deep/*'], work, FILES)
	assert rc == 0 and files(work / 'out') == {b'src/a/x.txt': b'one', b'src/b/x.txt': b'two'}


def test_exclude_prunes_below_a_directory_that_covers_entries(work):
	listing = _find_run(['find', 'src'], cwd=str(work), stdout=subprocess.PIPE).stdout
	rc, _ = run(['-d', 'out', '-e', '*/deep'], work, listing)
	assert rc == 0 and files(work / 'out') == {b'src/a/x.txt': b'one', b'src/b/x.txt': b'two'}


def test_directory_only_makes_the_tree_without_files(work):
	rc, _ = run(['-d', 'out', '-do'], work, b'src/a\n')
	assert rc == 0 and (work / 'out/src/a/deep').is_dir() and files(work / 'out') == {}


def test_several_destinations_spread_list_sources(work):
	rc, _ = run(['-d', 'o1', '-d', 'o2'], work, FILES)
	assert rc == 0
	got = files(work / 'o1')
	got.update(files(work / 'o2'))
	assert got == TREE


@pytest.mark.parametrize('flags', [['-hs', '0'], ['-fh'], ['-co']], ids=['no-hash', 'full-hash', 'content-only'])
def test_hash_modes_skip_or_copy_as_ever(work, flags):
	rc, _ = run(['-d', 'out'] + flags, work, FILES)
	assert rc == 0 and files(work / 'out') == TREE
	rc, _ = run(['-d', 'out'] + flags, work, FILES)
	assert rc == 0 and files(work / 'out') == TREE


def rows_of(path):
	return {tuple(line.split('\t')[:2]) if '\t' in line else line for line in path.read_text().splitlines()}


def test_compare_with_a_destination_keys_a_list_by_its_tree(work, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(work)
	assert run(['-d', 'out'], work, b'src/a/x.txt\nsrc/b\n')[0] == 0
	write(work / 'src/a/x.txt', 'changed!')
	write(work / 'src/b/new', 'new')
	diff = work / 'diff.txt'
	hpcp_list(hpcp_mod, work, b'src/a/x.txt\nsrc/b\n', compare_file_list=True, diff_file_list=str(diff))
	rows = {(row.op, row.path) for row in hpcp_mod.read_changes(str(diff))}
	assert ('M', 'src/a/x.txt') in rows and ('A', 'src/b/new') in rows
	# './' is the destination itself, which no list entry names.
	assert not any(op == 'D' and path != './' for op, path in rows), rows


def test_stored_list_of_a_list_keeps_its_tree_and_all_clashing_names(work, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(work)
	stored = work / 'stored.txt'
	(work / 'the-list').write_bytes(b'src/a/x.txt\nsrc/b/x.txt\nsrc/a/deep\n.\n')
	hpcp_mod.hpcp([], source_file_list='the-list', target_file_list=str(stored), append_hash_to_file_list=False, single_thread=True)
	names = stored.read_text().splitlines()
	assert 'src/a/x.txt' in names and 'src/b/x.txt' in names and 'src/a/deep/y.log' in names


def test_stored_list_of_listed_files_keeps_each_name(work, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(work)
	stored = work / 'stored.txt'
	(work / 'the-list').write_bytes(b'src/a/x.txt\nsrc/b/x.txt\nsrc/a/deep\n')
	hpcp_mod.hpcp([], source_file_list='the-list', target_file_list=str(stored), append_hash_to_file_list=False, single_thread=True)
	assert set(stored.read_text().splitlines()) == {'src/', 'src/a/', 'src/b/', 'src/a/x.txt', 'src/b/x.txt', 'src/a/deep/', 'src/a/deep/y.log'}


def test_stored_list_with_hashes_compares_against_itself(work, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(work)
	stored = work / 'stored.txt'
	diff = work / 'diff.txt'
	(work / 'the-list').write_bytes(b'src/a/x.txt\nsrc/b\n')
	hpcp_mod.hpcp([], source_file_list='the-list', target_file_list=str(stored), single_thread=True)
	hpcp_mod.hpcp([], source_file_list='the-list', target_file_list=str(stored), compare_file_list=True, diff_file_list=str(diff), single_thread=True)
	assert not hpcp_mod.read_changes(str(diff))


def test_stored_list_holds_a_name_that_is_not_utf8(tmp_path, hpcp_mod):
	skip_unless_takes(tmp_path, b'latin\xe9')
	base = os.fsencode(str(tmp_path))
	write(os.path.join(base, b's', b'latin\xe9'), 'x')
	rc, output = run(['s/', '-fl', 'stored', '-nhfl'], tmp_path, b'', {'PYTHONIOENCODING': 'utf-8:strict'})
	assert rc == 0, output[-2000:]
	assert b'latin\xe9' in (tmp_path / 'stored').read_bytes()
	rc, output = run(['s/', '-fl', 'stored', '-cfl', '-nhfl'], tmp_path, b'', {'PYTHONIOENCODING': 'utf-8:strict'})
	assert rc == 0, output[-2000:]


def test_stored_list_rme_with_a_listed_source_deletes_nothing(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	# The stored names keep the list's tree, so that comparison would take everything for extra.
	monkeypatch.chdir(work)
	stored = work / 'stored.txt'
	(work / 'the-list').write_bytes(b'src/a\n')
	hpcp_mod.hpcp([], source_file_list='the-list', target_file_list=str(stored), append_hash_to_file_list=False, single_thread=True)
	hpcp_mod.hpcp([], source_file_list='the-list', target_file_list=str(stored), remove_extra=True, single_thread=True)
	assert (work / 'src/a/x.txt').exists() and (work / 'src/a/deep/y.log').exists()


def test_stored_list_on_stdin_rme_keeps_a_name_with_surrounding_whitespace(tmp_path):
	# stdin can be read once: both spellings have to come from that one read. Here no terminal: refused, nothing deleted.
	write(tmp_path / 'r/trail ', 'x')
	write(tmp_path / 'r/plain', 'x')
	rc, output = run(['r', '-fl', '-', '-rme'], tmp_path, b'r/\nr/plain\nr/trail \n')
	assert b'No extra files found' in output and sorted(os.listdir(str(tmp_path / 'r'))) == ['plain', 'trail ']


def test_stored_list_rme_keeps_a_name_with_surrounding_whitespace(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'r/trail ', 'x')
	write(tmp_path / 'r/plain', 'x')
	write(tmp_path / 'r/stale', 'x')
	(tmp_path / 'stored').write_bytes(b'r/\nr/plain\nr/trail \n')
	hpcp_mod.hpcp(['r'], target_file_list='stored', remove_extra=True, single_thread=True)
	assert sorted(os.listdir('r')) == ['plain', 'trail ']


def test_auto_diff_name_of_a_long_list_is_short(work, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(work)
	assert run(['-d', 'out'], work, FILES)[0] == 0
	hpcp_list(hpcp_mod, work, FILES, diff_file_list='auto')
	assert [name for name in os.listdir(str(work)) if name.startswith('DIFF_source_list_TO_out_')]


def test_list_output_stays_quiet(tmp_path):
	for index in range(50):
		write(tmp_path / ('s/f%d' % index))
	listing = _find_run(['find', 's', '-type', 'f'], cwd=str(tmp_path), stdout=subprocess.PIPE).stdout
	rc, output = run(['-d', 'out'], tmp_path, listing)
	assert rc == 0 and b'Getting file list' not in output and b'not writable' not in output and b's/f7' not in output
	assert b'Copying from 50 sources' in output


def test_help_and_readme_tell_the_layout():
	help_text = subprocess.run([sys.executable, HPCP, '-h'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60).stdout
	assert b'find src -type f | hpcp' in help_text and b'-print0' in help_text
	assert b'cd src && find . | hpcp -d ../out' in b' '.join(help_text.split())
	with open(os.path.join(os.path.dirname(HPCP), 'README.md'), encoding='utf-8') as f:
		readme = f.read()
	assert '## Upgrading to 9.81' in readme and 'find . ' in readme and '-print0' in readme


# ---- fixes after the review of 9.81 ----

def find_in(directory, *args):
	return _find_run(['find'] + list(args), cwd=str(directory), stdout=subprocess.PIPE).stdout


# F1: a list entry inside the destination stays where it is.

def test_nightly_archive_run_twice_keeps_each_days_log(tmp_path):
	data = tmp_path / 'data'
	write(data / 'app/app.log', 'day1')
	write(data / 'other.log', 'other')
	for day in (b'day1', b'day2'):
		write(data / 'app/app.log', day)
		rc, output = run(['-d', 'archive/', '-rf'], data, find_in(data, '.', '-name', '*.log'))
		assert rc == 0, output[-2000:]
	assert files(data / 'archive') == {b'app/app.log': b'day2', b'other.log': b'other'}
	assert not (data / 'archive/archive').exists()
	assert b'inside the destination' in output and b'not copied or moved' in output


def test_entries_inside_the_destination_stay_and_the_rest_lands(tmp_path):
	write(tmp_path / 'a/x', 'NEW')
	write(tmp_path / 'out/a/x', 'OLD')
	rc, output = run(['-d', 'out', '-rf'], tmp_path, b'out/a/x\na/x\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'a/x': b'NEW'} and not (tmp_path / 'out/out').exists()


def test_a_listed_directory_inside_the_destination_stays_too(tmp_path):
	write(tmp_path / 'a/x', 'N')
	write(tmp_path / 'out/a/x', 'O')
	write(tmp_path / 'out/a/y', 'Y')
	rc, output = run(['-d', 'out', '-rf'], tmp_path, b'a\nout/a\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'a/x': b'N', b'a/y': b'Y'} and not (tmp_path / 'out/out').exists()


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_listed_directory_that_holds_the_destination_leaves_it_out(tmp_path, flags):
	write(tmp_path / 'src/a', 'one')
	write(tmp_path / 'src/sub/b', 'two')
	(tmp_path / 'src/empty').mkdir()
	for _ in range(2):
		rc, output = run(['-d', 'out'] + flags, tmp_path / 'src', find_in(tmp_path / 'src', '.'))
		assert rc == 0, output[-2000:]
		assert files(tmp_path / 'src/out') == {b'a': b'one', b'sub/b': b'two'}
		assert not (tmp_path / 'src/out/out').exists() and (tmp_path / 'src/out/empty').is_dir()


def test_a_listed_directory_that_holds_the_destination_by_a_symlink(tmp_path):
	write(tmp_path / 'real/src/a', 'one')
	os.symlink('real', str(tmp_path / 'link'))
	for _ in range(2):
		rc, output = run(['-d', str(tmp_path / 'real/src/out')], tmp_path, b'link/src\n')
		assert rc == 0, output[-2000:]
		assert files(tmp_path / 'real/src/out') == {b'link/src/a': b'one'}
		assert sorted(os.listdir(str(tmp_path / 'real/src/out/link/src'))) == ['a']


def test_a_list_of_everything_below_the_working_directory_with_no_destination_skips_it_all(tmp_path):
	write(tmp_path / 'src/a/x', 'one')
	os.symlink('a', str(tmp_path / 'src/l'))
	before = files(tmp_path)
	rc, output = run([], tmp_path, find_in(tmp_path, 'src'))
	assert rc == 0, output[-2000:]
	assert files(tmp_path) == before and b'inside the destination' in output


def test_a_move_of_a_listed_directory_that_holds_the_destination_is_refused(tmp_path):
	write(tmp_path / 'src/a', 'one')
	rc, output = run(['-d', 'out', '-rf'], tmp_path / 'src', find_in(tmp_path / 'src', '.'))
	assert rc == 241 and (tmp_path / 'src/a').read_text() == 'one' and files(tmp_path / 'src/out') == {}


def test_a_skipped_directory_entry_is_no_listed_directory_for_rme(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, capsys):
	monkeypatch.chdir(work)
	write(work / 'out/gone/stale', 'stays')
	assert hpcp_list(hpcp_mod, work, b'out/gone\nsrc/a/x.txt\n', remove_extra=True) == 0
	output = capsys.readouterr().out
	assert (work / 'out/gone/stale').exists() and '-rme checked nothing' in output and 'inside the destination' in output


@pytest.mark.parametrize('entries', [b'out\nb\n', b'out/\nb\n', b'./out\n./b\n', b'b\nout/b/sub/f\nout\n'], ids=['name', 'slash', 'dot-slash', 'with-an-entry-inside'])
def test_a_list_that_names_the_destination_checks_nothing_as_an_argument_does(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, capsys, entries):
	# hpcp out b -d out -rme keeps all of out, with one note; a list naming out (or ./out) is the same source. 9.84 at 3c7dcc9
	# walked out/b and printed "Not removing" for each extra instead (a1d61e8 and 9.83 deleted them).
	monkeypatch.chdir(tmp_path)
	def build():
		shutil.rmtree('out', ignore_errors=True)
		write(tmp_path / 'b/f', 'F')
		write(tmp_path / 'out/b/stale', 'S')
		write(tmp_path / 'out/b/sub/f', 'only copy')
		write(tmp_path / 'out/other', 'O')
	build()
	assert hpcp_mod.hpcp(['out', 'b'], dest_paths=['out'], single_thread=True, remove_extra=True) == 0
	positional = capsys.readouterr().out, files(tmp_path / 'out')
	build()
	assert hpcp_list(hpcp_mod, tmp_path, entries, remove_extra=True) == 0
	listed = capsys.readouterr().out, files(tmp_path / 'out')
	assert listed[1] == positional[1] and set(listed[1]) >= {b'b/stale', b'b/sub/f', b'other', b'b/f'}
	for output, _ in (positional, listed):
		assert output.count('-rme checked nothing: a source is or holds the destination') == 1 and 'Not removing' not in output


@pytest.mark.skipif(os.name == 'nt', reason='symlinks')
@pytest.mark.parametrize('named', ['list', 'argument', 'absolute link'])
def test_a_link_to_the_destination_is_the_destination(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, capsys, named):
	# outl -> out: 9.84 copied it in as out/outl, a link to its own directory, and -rme printed "Not removing" for each extra.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'b/f', 'F')
	write(tmp_path / 'out/b/stale', 'S')
	write(tmp_path / 'out/other', 'O')
	os.symlink(str(tmp_path / 'out') if named == 'absolute link' else 'out', 'outl')
	if named == 'argument':
		assert hpcp_mod.hpcp(['outl', 'b'], dest_paths=['out'], single_thread=True, remove_extra=True) == 0
	else:
		assert hpcp_list(hpcp_mod, tmp_path, b'outl\nb\n', remove_extra=True) == 0
	output = capsys.readouterr().out
	assert output.count('-rme checked nothing: a source is or holds the destination') == 1 and 'Not removing' not in output
	assert not os.path.lexists('out/outl') and files(tmp_path / 'out') == {b'b/f': b'F', b'b/stale': b'S', b'other': b'O'}
	assert os.path.islink('outl')


@pytest.mark.skipif(os.name == 'nt' or (hasattr(os, 'geteuid') and os.geteuid() == 0), reason='symlinks, and a mode root ignores')
@pytest.mark.parametrize('form', ['lnk', 'lnk b', 'flnk', 'list'])
def test_a_named_link_into_a_directory_that_cannot_be_searched_is_copied_as_a_link(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, form):
	# 9.85 at b339895 asked where each named link leads, and refused the whole run (213) at a directory it could not search.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'locked/x/f', 'X')
	write(tmp_path / 'b/f', 'B')
	os.makedirs('out')
	os.symlink('locked/x', 'lnk')
	os.symlink('locked/x/f', 'flnk')
	os.chmod('locked', 0)
	try:
		if form == 'list':
			assert hpcp_list(hpcp_mod, tmp_path, b'lnk\nb\n') == 0
		else:
			assert hpcp_mod.hpcp(form.split(), dest_paths=['out/'], single_thread=True) == 0
	finally:
		os.chmod('locked', 0o755)
	name = 'flnk' if form == 'flnk' else 'lnk'
	assert os.readlink(str(tmp_path / 'out' / name)) == os.readlink(name)


def test_a_list_entry_inside_the_destination_that_is_not_the_destination_is_still_judged_and_kept(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, capsys):
	# The entry out/b/sub/f is named and kept; extras around it go, as before the destination itself was a list entry's question.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'b/f', 'F')
	write(tmp_path / 'out/b/sub/f', 'only copy')
	write(tmp_path / 'out/b/stale', 'S')
	assert hpcp_list(hpcp_mod, tmp_path, b'out/b/sub/f\nb\n', remove_extra=True) == 0
	output = capsys.readouterr().out
	assert files(tmp_path / 'out') == {b'b/f': b'F', b'b/sub/f': b'only copy'} and '-rme checked nothing' not in output


# A source that is another source's destination.

def test_a_source_that_another_source_would_overwrite_is_a_clash(tmp_path):
	write(tmp_path / 'a/sub/x', 'from a')
	write(tmp_path / 'out/sub/x', 'mine')
	rc, output = run(['a/', 'out/sub/x', '-d', 'out/'], tmp_path)
	# Refused whole (_settle_destinations), before anything is copied: nothing of the rest is copied either.
	assert rc == 213 and b'Destination clash' in output and b'is the source file' in output
	assert files(tmp_path) == {b'a/sub/x': b'from a', b'out/sub/x': b'mine'}


def test_a_move_that_would_overwrite_a_source_is_refused_before_any_copy(tmp_path):
	write(tmp_path / 'a/sub/x', 'from a')
	write(tmp_path / 'a/y', 'y')
	write(tmp_path / 'out/sub/x', 'mine')
	rc, output = run(['a/', 'out/sub/x', '-d', 'out/', '-rm', '-rf'], tmp_path)
	assert rc == 213 and not (tmp_path / 'out/y').exists()
	assert (tmp_path / 'a/sub/x').read_text() == 'from a' and (tmp_path / 'out/sub/x').read_text() == 'mine'


# F2: a source met again wins back what it lost.

@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_the_last_of_a_repeated_directory_wins(tmp_path, flags):
	write(tmp_path / 'a/f', 'A')
	write(tmp_path / 'b/f', 'B')
	write(tmp_path / 'a/only_a', 'a')
	for sources, winner in ((['a/', 'b/', 'a/'], b'A'), (['a/', 'b/', './a/'], b'A'), (['b/', 'a/', 'b/'], b'B'), (['a/', 'b/', 'a/', 'b/'], b'B')):
		shutil.rmtree(str(tmp_path / 'out'), ignore_errors=True)
		rc, output = run(sources + ['-d', 'out'] + flags, tmp_path)
		assert rc == 0, (sources, output[-2000:])
		assert files(tmp_path / 'out') == {b'f': winner, b'only_a': b'a'}, sources
		assert b'1 file(s) replaced' in output, sources


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_four_directories_with_the_first_repeated(tmp_path, flags):
	for name in 'abc':
		write(tmp_path / name / 'f', name.upper())
	rc, output = run(['a/', 'b/', 'c/', 'a/', '-d', 'out'] + flags, tmp_path)
	assert rc == 0 and files(tmp_path / 'out') == {b'f': b'A'} and b'2 file(s) replaced' in output


def test_a_repeated_directory_keeps_the_existing_file_with_rme(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/f', 'A')
	write(tmp_path / 'b/f', 'B')
	write(tmp_path / 'out/f', 'old')
	write(tmp_path / 'out/stale', 'gone')
	assert hpcp_mod.hpcp(['a/', 'b/', 'a/'], dest_paths=[str(tmp_path / 'out')], single_thread=True, remove_extra=True) == 0
	assert files(tmp_path / 'out') == {b'f': b'A'}


# F3, F4: -fl STORED -rme.

def stored_rme(directory, stored='stored', extra=()):
	"""hpcp src -fl STORED -rme, answering yes: (rc, what the terminal showed)."""
	return in_a_terminal(hpcp_command(['src', '-fl', stored, '-rme'] + list(extra)), directory, b'y')


def test_a_stored_list_is_not_split_on_nul(tmp_path):
	write(tmp_path / 'src/one', '1')
	write(tmp_path / 'src/two', '2')
	assert run(['src', '-nhfl', '-fl', 'stored'], tmp_path)[0] == 0
	with open(str(tmp_path / 'stored'), 'ab') as f:
		f.write(b'\0')
	stored_rme(tmp_path)
	assert files(tmp_path / 'src') == {b'one': b'1', b'two': b'2'}


def test_a_stored_list_with_digests_deletes_only_what_it_does_not_know(tmp_path):
	write(tmp_path / 'src/one', '1')
	write(tmp_path / 'src/sub/two', '2')
	os.symlink('one', str(tmp_path / 'src/lnk'))
	assert run(['src', '-fl', 'stored'], tmp_path)[0] == 0
	write(tmp_path / 'src/stale', 'x')
	rc, shown = stored_rme(tmp_path)
	assert rc == 0 and files(tmp_path / 'src') == {b'one': b'1', b'sub/two': b'2', b'lnk': b'-> one'}


def test_a_stored_list_keeps_a_name_with_a_colon(tmp_path):
	write(tmp_path / 'src/a:b', '1')
	write(tmp_path / 'src/c:d:e', '2')
	assert run(['src', '-fl', 'stored'], tmp_path)[0] == 0
	write(tmp_path / 'src/stale', 'x')
	stored_rme(tmp_path)
	assert files(tmp_path / 'src') == {b'a:b': b'1', b'c:d:e': b'2'}


def test_a_missing_stored_list_removes_nothing(tmp_path):
	write(tmp_path / 'src/one', '1')
	rc, shown = stored_rme(tmp_path, 'MISSING')
	assert rc == 208 and files(tmp_path / 'src') == {b'one': b'1'} and b'(y/n)' not in shown


def test_a_stored_list_cannot_tell_a_line_break_in_a_name_from_a_separator(tmp_path):
	base = os.fsencode(str(tmp_path))
	write(os.path.join(base, b'src', b'new\nline'), 'n')
	write(os.path.join(base, b'src', b'ends\r'), 'c')
	write(tmp_path / 'src/plain', 'p')
	assert run(['src', '-nhfl', '-fl', 'stored'], tmp_path)[0] == 0
	write(tmp_path / 'src/stale', 'x')
	rc, shown = stored_rme(tmp_path)
	assert files(tmp_path / 'src') == {b'new\nline': b'n', b'ends\r': b'c', b'plain': b'p'}


# F5: a file meeting a directory at one destination path.

def _clash_in_every_mode(tmp_path, flags, sources, dest='out'):
	rc, output = run(sources + ['-d', dest] + flags, tmp_path)
	assert rc == 213, output[-2000:]
	assert b'Destination clash' in output
	return output


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_file_onto_an_existing_directory_is_a_clash_and_nothing_nests(tmp_path, flags):
	write(tmp_path / 'a/x', 'file')
	write(tmp_path / 'a/y', 'y')
	write(tmp_path / 'out/x/keep', 'k')
	os.chmod(str(tmp_path / 'a/x'), 0o640)
	_clash_in_every_mode(tmp_path, flags, ['a/'])
	assert files(tmp_path / 'out') == {b'x/keep': b'k', b'y': b'y'}
	assert (tmp_path / 'a/x').read_text() == 'file' and stat.S_IMODE(os.stat(str(tmp_path / 'a/x')).st_mode) == 0o640


def test_a_move_of_a_file_onto_a_directory_removes_nothing(tmp_path):
	write(tmp_path / 'a/x', 'file')
	write(tmp_path / 'a/y', 'y')
	write(tmp_path / 'out/x/keep', 'k')
	rc, output = run(['a/', '-d', 'out', '-rm', '-rf'], tmp_path)
	assert rc == 213 and (tmp_path / 'a/x').read_text() == 'file' and (tmp_path / 'a/y').exists()
	assert files(tmp_path / 'out') == {b'x/keep': b'k', b'y': b'y'}


def test_rme_after_a_file_met_a_directory_is_skipped(tmp_path, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/x', 'file')
	write(tmp_path / 'out/x/keep', 'k')
	write(tmp_path / 'out/stale', 's')
	assert hpcp_mod.hpcp(['a/'], dest_paths=[str(tmp_path / 'out')], single_thread=True, remove=True, remove_force=True, remove_extra=True) != 0
	assert (tmp_path / 'a/x').read_text() == 'file' and (tmp_path / 'out/x/keep').exists() and (tmp_path / 'out/stale').exists()


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_file_and_a_directory_of_two_sources_keep_the_directory(tmp_path, flags):
	write(tmp_path / 'a/x', 'file')
	write(tmp_path / 'b/x/y', 'deep')
	write(tmp_path / 'b/z', 'z')
	_clash_in_every_mode(tmp_path, flags, ['a/', 'b/'])
	assert files(tmp_path / 'out') == {b'x/y': b'deep', b'z': b'z'}
	shutil.rmtree(str(tmp_path / 'out'), ignore_errors=True)
	_clash_in_every_mode(tmp_path, flags, ['b/', 'a/'], 'out')
	assert files(tmp_path / 'out') == {b'x/y': b'deep', b'z': b'z'}


def test_list_entries_that_make_a_file_and_a_directory_of_one_path(tmp_path):
	write(tmp_path / 'top/d/x/y', 'deep')
	(tmp_path / 'top/cwd').mkdir()
	write(tmp_path / 'top/cwd/d/x', 'file')
	rc, output = run(['-d', str(tmp_path / 'out')], tmp_path / 'top/cwd', b'd/x\n../d/x/y\n')
	assert rc == 213 and b'Destination clash' in output
	assert files(tmp_path / 'out') == {b'd/x/y': b'deep'}


def test_a_list_entry_file_onto_an_existing_directory(tmp_path):
	write(tmp_path / 'a/x', 'file')
	write(tmp_path / 'out/a/x/keep', 'k')
	rc, output = run(['-d', 'out', '-rf'], tmp_path, b'a/x\n')
	assert rc == 213 and (tmp_path / 'a/x').read_text() == 'file' and files(tmp_path / 'out') == {b'a/x/keep': b'k'}


def test_a_symlink_onto_a_directory_is_still_refused(tmp_path):
	os.makedirs(str(tmp_path / 'a'))
	os.symlink('t', str(tmp_path / 'a/x'))
	write(tmp_path / 'out/x/keep', 'k')
	rc, output = run(['a/', '-d', 'out'], tmp_path)
	assert rc == 162 and files(tmp_path / 'out') == {b'x/keep': b'k'}
	rc, output = run(['a/', '-d', 'out', '-rm', '-rf'], tmp_path)
	assert rc == 212 and os.path.islink(str(tmp_path / 'a/x'))


# F6: only directories this run makes take the source's metadata.

def test_an_existing_parent_keeps_its_mode(tmp_path):
	write(tmp_path / 'overlay/etc/app/c.conf', 'conf')
	os.chmod(str(tmp_path / 'overlay/etc'), 0o700)
	os.chmod(str(tmp_path / 'overlay/etc/app'), 0o700)
	os.makedirs(str(tmp_path / 'root/etc'))
	os.chmod(str(tmp_path / 'root/etc'), 0o755)
	rc, output = run(['-d', '../root'], tmp_path / 'overlay', find_in(tmp_path / 'overlay', 'etc', '-type', 'f'))
	assert rc == 0, output[-2000:]
	assert stat.S_IMODE(os.stat(str(tmp_path / 'root/etc')).st_mode) == 0o755
	assert stat.S_IMODE(os.stat(str(tmp_path / 'root/etc/app')).st_mode) == 0o700


def test_a_parent_that_is_a_symlink_is_replaced_and_its_target_left_alone(tmp_path):
	# 9.85: an implied parent that is a link below the destination is replaced by the directory, with a note; 9.84 wrote x into
	# target through it.
	write(tmp_path / 'src/d/x', 'x')
	os.chmod(str(tmp_path / 'src/d'), 0o700)
	os.makedirs(str(tmp_path / 'target'))
	os.chmod(str(tmp_path / 'target'), 0o711)
	os.makedirs(str(tmp_path / 'out/src'))
	os.symlink('../../target', str(tmp_path / 'out/src/d'))
	rc, output = run(['-d', 'out'], tmp_path, b'src/d/x\n')
	assert rc == 0, output[-2000:]
	assert stat.S_IMODE(os.stat(str(tmp_path / 'target')).st_mode) == 0o711 and os.listdir(str(tmp_path / 'target')) == []
	assert not os.path.islink(str(tmp_path / 'out/src/d')) and (tmp_path / 'out/src/d/x').read_text() == 'x'
	assert stat.S_IMODE(os.stat(str(tmp_path / 'out/src/d')).st_mode) == 0o700 and b'was a link to ../../target' in output


def test_a_parent_that_is_a_file_keeps_its_mode(tmp_path):
	write(tmp_path / 'src/d/x', 'x')
	os.chmod(str(tmp_path / 'src/d'), 0o755)
	write(tmp_path / 'out/src/d', 'file')
	os.chmod(str(tmp_path / 'out/src/d'), 0o644)
	rc, output = run(['-d', 'out'], tmp_path, b'src/d/x\n')
	assert rc != 0 and stat.S_IMODE(os.stat(str(tmp_path / 'out/src/d')).st_mode) == 0o644 and (tmp_path / 'out/src/d').read_text() == 'file'


def test_a_listed_directory_still_copies_its_metadata(tmp_path):
	write(tmp_path / 'src/d/x', 'x')
	os.chmod(str(tmp_path / 'src/d'), 0o750)
	os.makedirs(str(tmp_path / 'out/src/d'))
	os.chmod(str(tmp_path / 'out/src/d'), 0o700)
	rc, _ = run(['-d', 'out'], tmp_path, b'src/d\n')
	assert rc == 0 and stat.S_IMODE(os.stat(str(tmp_path / 'out/src/d')).st_mode) == 0o750


@pytest.mark.root
@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0, reason='needs root')
def test_an_existing_parent_keeps_its_owner(tmp_path):
	write(tmp_path / 'overlay/etc/app/c.conf', 'conf')
	for path in ('overlay/etc', 'overlay/etc/app'):
		os.chown(str(tmp_path / path), 1000, 1000)
		os.chmod(str(tmp_path / path), 0o700)
	os.makedirs(str(tmp_path / 'root/etc'))
	os.chmod(str(tmp_path / 'root/etc'), 0o755)
	rc, output = run(['-d', '../root'], tmp_path / 'overlay', find_in(tmp_path / 'overlay', 'etc', '-type', 'f'))
	assert rc == 0, output[-2000:]
	st = os.stat(str(tmp_path / 'root/etc'))
	assert (st.st_uid, stat.S_IMODE(st.st_mode)) == (0, 0o755)
	st = os.stat(str(tmp_path / 'root/etc/app'))
	assert (st.st_uid, stat.S_IMODE(st.st_mode)) == (1000, 0o700)


@pytest.mark.root
@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0, reason='needs root')
def test_a_mounted_parent_and_a_symlinked_parent_keep_their_metadata_as_root(tmp_path):
	write(tmp_path / 'src/m/x', 'x')
	write(tmp_path / 'src/s/y', 'y')
	os.chown(str(tmp_path / 'src/m'), 1000, 1000)
	os.chmod(str(tmp_path / 'src/m'), 0o700)
	os.chown(str(tmp_path / 'src/s'), 1000, 1000)
	os.chmod(str(tmp_path / 'src/s'), 0o700)
	os.makedirs(str(tmp_path / 'out/src/m'))
	os.makedirs(str(tmp_path / 'target'))
	os.chmod(str(tmp_path / 'target'), 0o711)
	os.symlink('../../target', str(tmp_path / 'out/src/s'))
	subprocess.run(['mount', '-t', 'tmpfs', '-o', 'mode=1777', 'tmpfs', str(tmp_path / 'out/src/m')], check=True)
	try:
		rc, output = run(['-d', 'out'], tmp_path, b'src/m/x\nsrc/s/y\n')
		assert rc == 0, output[-2000:]
		st = os.stat(str(tmp_path / 'out/src/m'))
		assert (st.st_uid, stat.S_IMODE(st.st_mode)) == (0, 0o1777)
		st = os.stat(str(tmp_path / 'target'))
		assert (st.st_uid, stat.S_IMODE(st.st_mode)) == (0, 0o711)
	finally:
		subprocess.run(['umount', str(tmp_path / 'out/src/m')])


# F7, F9: the advice the tool gives works.

def test_rme_advice_to_list_the_directory_itself_works(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch, capsys):
	monkeypatch.chdir(work)
	write(work / 'out/src/gone/x', 'gone')
	write(work / 'out/src/stray', 'gone')
	write(work / 'out/src/a/stray', 'gone')
	write(work / 'out/elsewhere', 'stays')
	assert hpcp_list(hpcp_mod, work, b'src/a\nsrc/b/x.txt\n', remove_extra=True) == 0
	output = capsys.readouterr().out
	assert (work / 'out/src/stray').exists() and not (work / 'out/src/a/stray').exists() and 'checked nothing' not in output
	assert hpcp_list(hpcp_mod, work, b'src\n', remove_extra=True) == 0
	assert files(work / 'out') == {b'src/a/x.txt': b'one', b'src/b/x.txt': b'two', b'src/a/deep/y.log': b'three', b'elsewhere': b'stays'}
	assert not (work / 'out/src/gone').exists()


def test_the_readme_gives_the_same_advice():
	with open(os.path.join(os.path.dirname(HPCP), 'README.md'), encoding='utf-8') as f:
		readme = f.read()
	assert "mindepth" not in readme and "printf 'src\\n' | hpcp -d out -rme" in readme
	assert 'cd src && find . | hpcp -d ../out' in ' '.join(readme.split())


# F8: -do copies no file.

def test_directory_only_with_two_file_sources_is_no_clash(tmp_path):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b/x', 'B')
	rc, output = run(['a/x', 'b/x', '-d', 'out', '-do'], tmp_path)
	assert rc == 0 and b'Destination clash' not in output and not (tmp_path / 'out/x').exists()


# F10: sources whose destinations cannot meet are not settled.

def test_settling_compares_no_file_when_destinations_cannot_meet(hpcp_mod, monkeypatch):
	listings = {'/data/source_a/': (frozenset(['/data/source_a/f']), frozenset(), 0, frozenset(['/data/source_a/'])),
		'/data/source_b/': (frozenset(['/data/source_b/g']), frozenset(), 0, frozenset(['/data/source_b/']))}
	monkeypatch.setattr(hpcp_mod, 'get_file_list', lambda path, **kwargs: listings[path])
	real = hpcp_mod._RealPlaces.landing
	def fail(self, root, path, whole=False):
		# Where a directory lands is no file compared.
		if not whole:
			raise AssertionError('compared')
		return real(self, root, path, whole)
	monkeypatch.setattr(hpcp_mod._RealPlaces, 'landing', fail)
	monkeypatch.setattr(hpcp_mod.os.path, 'isdir', lambda path: path.startswith('/data/source'))
	assert hpcp_mod._settle_destinations(['/data/source_a', '/data/source_b'], ['/o/out/'], None, False, None, 4, False)[:2] == ({}, 0)


def test_settling_lists_when_destinations_overlap(hpcp_mod, monkeypatch):
	listings = {'/data/source_a/': (frozenset(['/data/source_a/f']), frozenset(), 0, frozenset(['/data/source_a/'])),
		'/data/source_b/': (frozenset(['/data/source_b/f']), frozenset(), 0, frozenset(['/data/source_b/']))}
	monkeypatch.setattr(hpcp_mod, 'get_file_list', lambda path, **kwargs: listings[path])
	monkeypatch.setattr(hpcp_mod.os.path, 'isdir', lambda path: path.startswith('/data/source'))
	dropped, replaced = hpcp_mod._settle_destinations(['/data/source_a', '/data/source_b'], ['/o/out'], None, False, None, 4, False)[:2]
	assert (dropped, replaced) == ({('/data/source_a/', ('/o/out',)): {'/data/source_a/f'}}, 1)


def test_roots_overlap(hpcp_mod):
	overlap = hpcp_mod._roots_overlap
	assert not overlap(['/o/a', '/o/b', '/o/a-b', '/o/c.d'])
	assert overlap(['/o/a', '/o/b', '/o/a']) and overlap(['/o/a-b', '/o/a', '/o/a/c']) and overlap(['/o/a/', '/o/a/c/d'])
	assert not overlap([]) and not overlap(['/o'])


# F11: a link whose destination is the link itself survives.

@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_links_landing_on_themselves_survive(tmp_path, flags):
	write(tmp_path / 'src/sub/f', 'one')
	os.symlink('f', str(tmp_path / 'src/sub/l'))
	os.symlink('/nonexist', str(tmp_path / 'src/d'))
	os.symlink('sub', str(tmp_path / 'src/dirlink'))
	expected = files(tmp_path / 'src')
	for stdin, args, cwd in ((find_in(tmp_path, 'src', '!', '-type', 'd'), [], tmp_path),
			(find_in(tmp_path / 'src', '.', '-type', 'l'), ['-d', '.'], tmp_path / 'src'),
			(b'src/dirlink\n', [], tmp_path)):
		rc, output = run(args + flags, cwd, stdin)
		assert rc == 0, output[-2000:]
		assert files(tmp_path / 'src') == expected
	for args, cwd in ((['src/d', '-d', 'src/'], tmp_path), (['src/sub/l', '-d', 'src/sub/'], tmp_path), (['.', '-d', './'], tmp_path / 'src'),
			(['sub/l', '-d', 'sub/'], tmp_path / 'src')):
		rc, output = run(args + flags, cwd)
		assert rc == 0, (args, output[-2000:])
		assert files(tmp_path / 'src') == expected, args


def test_a_link_copied_to_another_place_still_works(tmp_path):
	os.makedirs(str(tmp_path / 'src'))
	os.symlink('f', str(tmp_path / 'src/l'))
	rc, _ = run(['src', '-d', 'out'], tmp_path)
	assert rc == 0 and os.readlink(str(tmp_path / 'out/l')) == 'f'
	os.remove(str(tmp_path / 'out/l'))
	os.symlink('other', str(tmp_path / 'out/l'))
	rc, _ = run(['src', '-d', 'out'], tmp_path)
	assert rc == 0 and os.readlink(str(tmp_path / 'out/l')) == 'f'


# ---- the second review of 9.81 ----

# R1: a named file into an existing directory lands inside it (9.80 did), in every mode.

def _dir_and_file(tmp_path):
	write(tmp_path / 'a/x', 'X')
	os.makedirs(str(tmp_path / 'd'))
	return tmp_path


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
@pytest.mark.parametrize('how', ['positional', 'dash-d', 'dot', 'dotdot', 'link'])
def test_a_named_file_lands_inside_an_existing_directory(tmp_path, flags, how):
	_dir_and_file(tmp_path)
	cwd, args = tmp_path, None
	if how == 'positional':
		args = ['a/x', 'd']
	elif how == 'dash-d':
		args = ['a/x', '-d', 'd']
	elif how == 'dot':
		cwd, args = tmp_path / 'd', ['../a/x', '-d', '.']
	elif how == 'dotdot':
		os.makedirs(str(tmp_path / 'd/sub'))
		cwd, args = tmp_path / 'd/sub', ['../../a/x', '-d', '..']
	else:
		os.symlink('d', str(tmp_path / 'lnk'))
		args = ['a/x', '-d', 'lnk']
	rc, output = run(args + flags, cwd)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'd').get(b'x') == b'X'
	assert files(tmp_path / 'a') == {b'x': b'X'}
	if how == 'link':
		assert os.path.islink(str(tmp_path / 'lnk')) and not os.path.exists(str(tmp_path / 'lnk/lnk'))


def test_a_named_file_lands_inside_an_existing_directory_from_the_library(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	_dir_and_file(tmp_path)
	monkeypatch.chdir(tmp_path)
	assert hpcp_mod.hpcp(['a/x'], ['d'], single_thread=True) == 0
	assert files(tmp_path / 'd') == {b'x': b'X'}


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_named_file_moves_into_an_existing_directory(tmp_path, flags):
	_dir_and_file(tmp_path)
	rc, output = run(['a/x', '-d', 'd', '-rm', '-rf'] + flags, tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path) == {b'd/x': b'X'}


def test_rme_keeps_the_file_it_just_copied_into_an_existing_directory(tmp_path):
	_dir_and_file(tmp_path)
	write(tmp_path / 'd/stale', 'S')
	rc, shown = in_a_terminal(hpcp_command(['a/x', '-d', 'd', '-rme']), tmp_path, b'y')
	# 9.81 deleted the other files of d; a named file says nothing of them (see the third review, below).
	assert rc == 0 and files(tmp_path / 'd') == {b'x': b'X', b'stale': b'S'}


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_named_file_still_renames_and_overwrites_a_file(tmp_path, flags):
	_dir_and_file(tmp_path)
	write(tmp_path / 'f', 'old')
	assert run(['a/x', '-d', 'new'] + flags, tmp_path)[0] == 0
	assert run(['a/x', '-d', 'f'] + flags, tmp_path)[0] == 0
	assert files(tmp_path) == {b'a/x': b'X', b'new': b'X', b'f': b'X'}


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_named_file_onto_a_directory_of_its_name_is_still_a_clash(tmp_path, flags):
	_dir_and_file(tmp_path)
	write(tmp_path / 'd/x/inner', 'I')
	rc, output = run(['a/x', '-d', 'd'] + flags, tmp_path)
	assert rc == 213 and files(tmp_path / 'd') == {b'x/inner': b'I'}


def test_a_symlink_source_lands_inside_an_existing_directory(tmp_path):
	_dir_and_file(tmp_path)
	os.symlink('x', str(tmp_path / 'a/l'))
	rc, output = run(['a/l', '-d', 'd'], tmp_path)
	assert rc == 0 and files(tmp_path / 'd') == {b'l': b'-> x'}


# R3: a link spelling of a file entry is judged by its real parent directory.

@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_symlink_spelling_of_an_entry_inside_the_destination_stays(tmp_path, flags):
	os.makedirs(str(tmp_path / 'archive/a'))
	write(tmp_path / 'a/x', 'NEW')
	write(tmp_path / 'archive/a/x', 'OLD')
	os.symlink('archive', str(tmp_path / 'cur'))
	rc, output = run(['-d', 'archive', '-rf'] + flags, tmp_path, b'cur/a/x\na/x\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'archive') == {b'a/x': b'NEW'}


def test_find_dash_l_run_twice_does_not_nest(tmp_path):
	write(tmp_path / 'logs/one.log', '1')
	write(tmp_path / 'logs/sub/two.log', '2')
	os.makedirs(str(tmp_path / 'archive'))
	os.symlink('../archive', str(tmp_path / 'logs/arch'))
	for _ in range(2):
		listing = _find_run(['find', '-L', '.', '-name', '*.log'], cwd=str(tmp_path / 'logs'), stdout=subprocess.PIPE).stdout
		rc, output = run(['-d', '../archive/', '-rf'], tmp_path / 'logs', listing)
		assert rc == 0, output[-2000:]
	assert files(tmp_path / 'archive') == {b'one.log': b'1', b'sub/two.log': b'2'}


# R4: the scope of -rme is decided before entries inside the destination are dropped.

def test_rme_with_a_positional_and_an_entry_inside_the_destination_stays_scoped(tmp_path):
	write(tmp_path / 'p/f', 'P')
	write(tmp_path / 'out/keep', 'K')
	write(tmp_path / 'out/stale', 'S')
	write(tmp_path / 'out/d/z', 'Z')
	(tmp_path / 'L').write_bytes(b'out/keep\n')
	rc, shown = in_a_terminal(hpcp_command(['p', '-sfl', 'L', '-d', 'out/', '-rme']), tmp_path, b'y')
	assert rc == 0 and files(tmp_path / 'out') == {b'keep': b'K', b'stale': b'S', b'd/z': b'Z', b'p/f': b'P'}


# R5: a symlink source is not removed by a move onto its own place.

def _link_in_a_directory(tmp_path, kind='file'):
	write(tmp_path / 'src/t', 'T')
	os.makedirs(str(tmp_path / 'src/sub/dir'))
	target = {'file': '../t', 'dangling': '/nonexist', 'dir': 'dir'}[kind]
	os.symlink(target, str(tmp_path / 'src/sub/l'))
	return tmp_path


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
@pytest.mark.parametrize('kind', ['file', 'dangling', 'dir'])
def test_a_move_of_a_link_onto_its_own_place_keeps_it(tmp_path, flags, kind):
	_link_in_a_directory(tmp_path, kind)
	before = files(tmp_path)
	rc, output = run(['src/sub/l', '-d', 'src/sub/', '-rf'] + flags, tmp_path)
	assert rc == 241, output[-2000:]
	assert os.path.islink(str(tmp_path / 'src/sub/l')) and files(tmp_path) == before


def test_a_move_of_a_link_onto_its_own_place_by_a_linked_directory_keeps_it(tmp_path):
	_link_in_a_directory(tmp_path)
	os.symlink('src/sub', str(tmp_path / 'viadir'))
	rc, output = run(['src/sub/l', '-d', 'viadir/', '-rf'], tmp_path)
	assert rc == 241 and os.path.islink(str(tmp_path / 'src/sub/l'))


def test_a_move_of_a_link_onto_its_own_place_asks_nothing_and_keeps_it(tmp_path):
	_link_in_a_directory(tmp_path)
	rc, shown = in_a_terminal(hpcp_command(['src/sub/l', '-d', 'src/sub/', '-rm']), tmp_path, b'y')
	assert rc == 241 and os.path.islink(str(tmp_path / 'src/sub/l'))


def test_a_move_of_a_link_elsewhere_still_moves_it(tmp_path):
	_link_in_a_directory(tmp_path)
	rc, output = run(['src/sub/l', '-d', 'out/', '-rf', '-rm'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'l': b'-> ../t'} and not os.path.lexists(str(tmp_path / 'src/sub/l'))


def test_a_move_of_a_hard_linked_link_still_moves_it(tmp_path):
	_link_in_a_directory(tmp_path)
	os.makedirs(str(tmp_path / 'out'))
	os.link(str(tmp_path / 'src/sub/l'), str(tmp_path / 'out/l'), follow_symlinks=False)
	rc, output = run(['src/sub/l', '-d', 'out/', '-rf', '-rm'], tmp_path)
	assert rc == 0, output[-2000:]
	assert os.path.islink(str(tmp_path / 'out/l')) and not os.path.lexists(str(tmp_path / 'src/sub/l'))


# Call 1: a directory source meeting a file at the destination changes nothing about that file.

@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_directory_onto_a_file_is_a_clash_and_leaves_its_mode(tmp_path, flags):
	write(tmp_path / 'a/x/in', 'in')
	write(tmp_path / 'out/x', 'KEEP')
	os.chmod(str(tmp_path / 'out/x'), 0o600)
	rc, output = run(['a/x', '-d', 'out/'] + flags, tmp_path)
	assert rc == 213, output[-2000:]
	assert files(tmp_path / 'out') == {b'x': b'KEEP'} and stat.S_IMODE(os.stat(str(tmp_path / 'out/x')).st_mode) == 0o600


def test_a_directory_onto_a_link_to_a_private_file_replaces_the_link_and_leaves_the_file(tmp_path):
	# 9.85: a link below a destination is a name of the tree; the directory replaces it, with a note (9.84 refused, 213).
	write(tmp_path / 'a/x/in', 'in')
	write(tmp_path / 'private', 'KEEP')
	os.chmod(str(tmp_path / 'private'), 0o600)
	os.makedirs(str(tmp_path / 'out'))
	os.symlink('../private', str(tmp_path / 'out/x'))
	rc, output = run(['a/x', '-d', 'out/'], tmp_path)
	assert rc == 0, output[-2000:]
	assert stat.S_IMODE(os.stat(str(tmp_path / 'private')).st_mode) == 0o600 and (tmp_path / 'private').read_text() == 'KEEP'
	assert files(tmp_path / 'out') == {b'x/in': b'in'} and b'Note: ' + str(tmp_path / 'out/x').encode() + b' was a link to ../private' in output


# -rf with every entry inside the destination.

@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_move_of_entries_all_inside_the_destination_keeps_them_and_says_so(tmp_path, flags):
	write(tmp_path / 'out/one', '1')
	rc, output = run(['-d', 'out', '-rf'] + flags, tmp_path, b'out/one\n')
	assert rc == 0 and files(tmp_path) == {b'out/one': b'1'} and b'inside the destination' in output


# R2: a relative entry is copied when the working directory lies strictly inside the destination.

def _overlay_dir(tmp_path):
	write(tmp_path / 't/overlay/etc/conf', 'C')
	write(tmp_path / 't/overlay/etc/sub/more', 'M')
	return tmp_path / 't/overlay'


@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_entries_below_a_working_directory_inside_the_destination_are_copied(tmp_path, flags):
	overlay = _overlay_dir(tmp_path)
	listing = _find_run(['find', 'etc', '-type', 'f'], cwd=str(overlay), stdout=subprocess.PIPE).stdout
	rc, output = run(['-d', '..'] + flags, overlay, listing)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 't') == {b'overlay/etc/conf': b'C', b'overlay/etc/sub/more': b'M', b'etc/conf': b'C', b'etc/sub/more': b'M'}


def test_entries_are_copied_to_an_absolute_parent_of_the_working_directory(tmp_path):
	overlay = _overlay_dir(tmp_path)
	rc, output = run(['-d', str(tmp_path / 't')], overlay, b'etc/conf\n')
	assert rc == 0 and files(tmp_path / 't').get(b'etc/conf') == b'C'


def test_entries_are_copied_to_a_destination_reached_through_a_link(tmp_path):
	overlay = _overlay_dir(tmp_path)
	os.symlink('t', str(tmp_path / 'viat'))
	rc, output = run(['-d', str(tmp_path / 'viat')], overlay, b'etc/conf\n')
	assert rc == 0 and files(tmp_path / 't').get(b'etc/conf') == b'C'


def test_entries_are_moved_to_a_parent_of_the_working_directory(tmp_path):
	overlay = _overlay_dir(tmp_path)
	rc, output = run(['-d', '..', '-rf'], overlay, b'etc/conf\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 't') == {b'etc/conf': b'C', b'overlay/etc/sub/more': b'M'}


def test_a_listed_directory_is_copied_to_a_parent_of_the_working_directory(tmp_path):
	overlay = _overlay_dir(tmp_path)
	rc, output = run(['-d', '..'], overlay, b'etc\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 't').get(b'etc/sub/more') == b'M' and files(tmp_path / 't').get(b'etc/conf') == b'C'


def test_entries_that_land_on_themselves_still_stay(tmp_path):
	overlay = _overlay_dir(tmp_path)
	before = files(tmp_path)
	for args, stdin in ((['-d', '.'], b'etc/conf\n'), ([], b'etc/conf\n'), (['-d', '.', '-rf'], b'etc\n')):
		rc, output = run(args, overlay, stdin)
		assert rc == 0 and files(tmp_path) == before, (args, output[-2000:])


def test_find_dot_into_a_directory_below_still_leaves_that_directory_out(tmp_path):
	write(tmp_path / 'src/a', '1')
	write(tmp_path / 'src/out/old', 'o')
	listing = _find_run(['find', '.', '-type', 'f'], cwd=str(tmp_path / 'src'), stdout=subprocess.PIPE).stdout
	rc, output = run(['-d', 'out'], tmp_path / 'src', listing)
	assert rc == 0 and files(tmp_path / 'src/out') == {b'a': b'1', b'old': b'o'}


def test_absolute_entries_inside_the_destination_stay(tmp_path):
	overlay = _overlay_dir(tmp_path)
	before = files(tmp_path)
	rc, output = run(['-d', str(tmp_path / 't')], overlay, (str(overlay / 'etc/conf') + '\n').encode())
	assert rc == 0 and files(tmp_path) == before


@pytest.mark.root
@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0, reason='needs root: it writes below /')
def test_a_relative_entry_is_copied_to_the_root_directory_and_an_absolute_one_stays(tmp_path):
	write(tmp_path / 'hpcp_r2_probe/f', 'F')
	try:
		rc, output = run(['-d', '/'], tmp_path, b'hpcp_r2_probe/f\n')
		assert rc == 0, output[-2000:]
		assert files('/hpcp_r2_probe') == {b'f': b'F'}
		shutil.rmtree('/hpcp_r2_probe')
		rc, output = run(['-d', '/'], tmp_path, (str(tmp_path / 'hpcp_r2_probe/f') + '\n').encode())
		assert rc == 0 and not os.path.exists('/hpcp_r2_probe') and b'inside the destination' in output
	finally:
		shutil.rmtree('/hpcp_r2_probe', ignore_errors=True)


# Stored list: a list that shares no name with the tree is nothing known, as a missing list.

def _nothing_known(directory, said=True):
	"""The run's output (in_a_terminal writes it to log) asked nothing, and said the list matches nothing (or did not)."""
	log = (directory / 'log').read_bytes()
	return b'(y/n)' not in log and (b'matches nothing' in log) == said


def _tree_and_list(tmp_path, content):
	write(tmp_path / 'src/one', '1')
	write(tmp_path / 'src/sub/two', '2')
	(tmp_path / 'stored').write_bytes(content)
	return files(tmp_path / 'src')


@pytest.mark.parametrize('content', [b'', b'\0', b'\n', b'unrelated:abc\nother\n'], ids=['empty', 'nul', 'newline', 'other-names'])
def test_a_stored_list_that_matches_nothing_deletes_nothing(tmp_path, content):
	before = _tree_and_list(tmp_path, content)
	rc, shown = stored_rme(tmp_path)
	assert rc == 212 and files(tmp_path / 'src') == before and _nothing_known(tmp_path) and b'Remove skipped' in (tmp_path / 'log').read_bytes()


def test_dev_null_as_a_stored_list_deletes_nothing(tmp_path):
	before = _tree_and_list(tmp_path, b'')
	rc, shown = in_a_terminal(hpcp_command(['src', '-fl', '/dev/null', '-rme']), tmp_path, b'y')
	assert rc == 212 and files(tmp_path / 'src') == before and _nothing_known(tmp_path)


@pytest.mark.parametrize('made, used', [('src/', 'src'), ('src', 'src/')], ids=['slash-then-bare', 'bare-then-slash'])
def test_a_list_stored_under_the_other_spelling_matches_nothing_and_deletes_nothing(tmp_path, made, used):
	write(tmp_path / 'src/a', '1')
	write(tmp_path / 'src/b', '2')
	assert run([made, '-fl', 'stored'], tmp_path)[0] == 0
	write(tmp_path / 'src/stale', 'x')
	rc, shown = in_a_terminal(hpcp_command([used, '-fl', 'stored', '-rme']), tmp_path, b'y')
	assert rc == 212 and files(tmp_path / 'src') == {b'a': b'1', b'b': b'2', b'stale': b'x'}
	assert _nothing_known(tmp_path)


@pytest.mark.parametrize('made, used', [('s/', 's'), ('s', 's/'), ('.', 's')], ids=['slash-then-bare', 'bare-then-slash', 'dot-then-bare'])
def test_a_list_stored_under_the_other_spelling_that_shares_a_name_deletes_nothing(tmp_path, made, used):
	"""s/a is a name of s, and of s/ where s/s/a is: 10.05 took the list for this spelling's, and -rf deleted the rest unasked.
	With the spelling it was made with, the list still deletes what it does not know."""
	for name in ('a', 'b', 's/a'):
		write(tmp_path / 's' / name, name)
	assert run([made, '-fl', str(tmp_path / 'stored')], tmp_path / 's' if made == '.' else tmp_path)[0] == 0
	write(tmp_path / 's/stale', 'x')
	tree = {b'a': b'a', b'b': b'b', b's/a': b's/a', b'stale': b'x'}
	rc, output = run([used, '-fl', 'stored', '-rme', '-rf'], tmp_path)
	named = os.fsencode(str(tmp_path / 's')) if used == 's/' else b's/'
	assert rc == 212 and files(tmp_path / 's') == tree and b'to remove them, name it ' + named + b'\n' in output, output[-2000:]
	del tree[b'stale']
	rc, output = run([made, '-fl', str(tmp_path / 'stored'), '-rme', '-rf'], tmp_path / 's' if made == '.' else tmp_path)
	assert rc == 0 and files(tmp_path / 's') == tree, output[-2000:]


@pytest.mark.parametrize('made, used', [('s/', 's'), ('s', 's/')], ids=['slash-then-bare', 'bare-then-slash'])
@pytest.mark.parametrize('listed', ['', 's'], ids=['above', 'below'])
def test_a_tree_copied_into_itself_is_cleaned_only_by_the_spelling_its_list_was_made_with(tmp_path, made, used, listed):
	"""s/a and s/b, and s/s/a and s/s/b beside them: as many names fit either spelling of s where one of the two pairs is
	listed. The other pair is extra, and with the wrong spelling the listed one was."""
	for name in ('a', 'b'):
		write(tmp_path / 's' / listed / name, 'listed')
	assert run([made, '-fl', 'stored'], tmp_path)[0] == 0
	for name in ('a', 'b'):
		write(tmp_path / 's' / ('s' if not listed else '') / name, 'extra')
	tree = files(tmp_path / 's')
	assert len(tree) == 4
	rc, output = run([used, '-fl', 'stored', '-rme', '-rf'], tmp_path)
	assert files(tmp_path / 's') == tree and rc == 212, output[-2000:]
	rc, output = run([made, '-fl', 'stored', '-rme', '-rf'], tmp_path)
	assert rc == 0 and files(tmp_path / 's') == {name: content for name, content in tree.items() if content == b'listed'}, output[-2000:]


def test_a_stored_list_with_one_matching_name_still_deletes_the_extras(tmp_path):
	write(tmp_path / 'src/one', '1')
	write(tmp_path / 'src/stale', 'x')
	(tmp_path / 'stored').write_bytes(b'src/one\n')
	rc, shown = stored_rme(tmp_path)
	assert rc == 0 and files(tmp_path / 'src') == {b'one': b'1'}


def test_a_stored_list_and_an_empty_tree_report_no_such_note(tmp_path):
	os.makedirs(str(tmp_path / 'src'))
	(tmp_path / 'stored').write_bytes(b'')
	rc, shown = stored_rme(tmp_path)
	assert rc == 0 and _nothing_known(tmp_path, False)


# ---- the third review of 9.81 ----

# -rme with only named files or links checks nothing, as a list of files does.

def _rme_in_a_terminal(tmp_path, args):
	"""hpcp ARGS -rme, answering yes: (rc, the whole output). A prompt would be answered, so a kept file proves none ran."""
	rc, _ = in_a_terminal(hpcp_command(args + ['-rme']), tmp_path, b'y')
	return rc, (tmp_path / 'log').read_bytes()


def _but_log(tree):
	return {name: content for name, content in tree.items() if os.path.basename(name) != b'log'}


def _a_merge_out_of_the_destination(tmp_path):
	write(tmp_path / 'out/sub/x', 'S')
	write(tmp_path / 'b/x', 'B')
	return ['out/sub/', 'b/', '-d', 'out/', '-rf']


def test_safe_remove_skipped_says_every_source_stays(tmp_path):
	rc, output = run(_a_merge_out_of_the_destination(tmp_path), tmp_path)
	assert rc == 212 and b'every source stays' in output, output[-2000:]
	assert files(tmp_path) == {b'out/sub/x': b'S', b'b/x': b'B', b'out/x': b'B'}


def test_rme_before_a_skipped_removal_leaves_the_source_inside_the_destination(tmp_path):
	# -rme runs first: out/sub/x is a source, the only copy of what b/x replaced at out/x. 9.83 took it for extra.
	rc, output = _rme_in_a_terminal(tmp_path, _a_merge_out_of_the_destination(tmp_path) + ['-rm'])
	assert rc == 212 and b'every source stays' in output, output[-2000:]
	assert _but_log(files(tmp_path)) == {b'out/sub/x': b'S', b'b/x': b'B', b'out/x': b'B'}


def test_rme_with_a_named_file_into_its_own_directory_checks_nothing(tmp_path):
	write(tmp_path / 'a/x', 'X')
	write(tmp_path / 'a/other', 'O')
	rc, output = _rme_in_a_terminal(tmp_path, ['a/x', '-d', 'a'])
	assert rc == 0, output[-2000:]
	assert _but_log(files(tmp_path)) == {b'a/x': b'X', b'a/other': b'O'} and b'-rme checked nothing' in output and b'(y/n)' not in output


def test_rme_with_a_link_into_the_working_directory_deletes_nothing(tmp_path):
	write(tmp_path / 'w/target', 'T')
	write(tmp_path / 'w/precious', 'P')
	write(tmp_path / 'w/sub/q', 'Q')
	os.symlink('target', str(tmp_path / 'w/lf'))
	before = files(tmp_path)
	rc, output = _rme_in_a_terminal(tmp_path / 'w', ['lf', '-d', '.'])
	assert rc == 0, output[-2000:]
	assert _but_log(files(tmp_path)) == before and b'-rme checked nothing' in output


@pytest.mark.parametrize('dest', ['d', 'd/'])
def test_rme_with_a_named_file_copies_it_and_leaves_the_rest_of_the_destination(tmp_path, dest):
	write(tmp_path / 'a/x', 'X')
	write(tmp_path / 'd/keep', 'K')
	write(tmp_path / 'd/sub/s', 'S')
	rc, output = _rme_in_a_terminal(tmp_path, ['a/x', '-d', dest])
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'd') == {b'keep': b'K', b'sub/s': b'S', b'x': b'X'} and b'-rme checked nothing' in output


def test_rme_with_two_named_files_and_a_dangling_link_deletes_nothing(tmp_path):
	write(tmp_path / 'a/x', 'X')
	write(tmp_path / 'a/y', 'Y')
	os.symlink('nowhere', str(tmp_path / 'a/dg'))
	write(tmp_path / 'd/keep', 'K')
	rc, output = _rme_in_a_terminal(tmp_path, ['a/x', 'a/y', 'a/dg', '-d', 'd'])
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'd') == {b'keep': b'K', b'x': b'X', b'y': b'Y', b'dg': b'-> nowhere'} and b'-rme checked nothing' in output


def test_rme_with_a_link_to_a_directory_deletes_nothing(tmp_path):
	write(tmp_path / 'a/x', 'X')
	os.symlink('a', str(tmp_path / 'ld'))
	write(tmp_path / 'd/keep', 'K')
	rc, output = _rme_in_a_terminal(tmp_path, ['ld', '-d', 'd'])
	assert files(tmp_path / 'd').get(b'keep') == b'K' and b'(y/n)' not in output
	assert files(tmp_path / 'a') == {b'x': b'X'}


def test_rme_with_a_file_and_a_directory_still_cleans(tmp_path):
	write(tmp_path / 'a/x', 'X')
	write(tmp_path / 'e/z', 'Z')
	write(tmp_path / 'd/keep', 'K')
	rc, output = _rme_in_a_terminal(tmp_path, ['a/x', 'e/', '-d', 'd'])
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'd') == {b'x': b'X', b'z': b'Z'} and b'-rme checked nothing' not in output


def test_rme_with_a_directory_alone_still_cleans(tmp_path):
	write(tmp_path / 'e/z', 'Z')
	write(tmp_path / 'd/keep', 'K')
	rc, output = _rme_in_a_terminal(tmp_path, ['e/', '-d', 'd'])
	assert rc == 0 and files(tmp_path / 'd') == {b'z': b'Z'} and b'-rme checked nothing' not in output


# R2, the tighter rule: a relative entry is copied only when it and the working directory part strictly inside
# every destination that holds it, and its landing is neither the entry nor below it.

def _nest(tmp_path):
	write(tmp_path / 't/a/f', '1')
	write(tmp_path / 't/a/b/g', '2')
	write(tmp_path / 't/a/c/h', '3')
	os.symlink('..', str(tmp_path / 't/a/b/up'))
	os.symlink('a', str(tmp_path / 't/viaa'))
	return tmp_path


@pytest.mark.parametrize('entry', ['../../a', '../../a/', './../../a/.', '../../../t/a', '../../a/c', '../c', '../f', 'up/f'],
	ids=['name', 'slash', 'dot', 'through-t', 'sibling-dir', 'sibling', 'file-above', 'link-up'])
@pytest.mark.parametrize('dest', ['..', 'abs', 'link'])
def test_an_entry_that_is_or_is_below_the_destination_stays_and_a_rerun_agrees(tmp_path, entry, dest):
	_nest(tmp_path)
	cwd = tmp_path / 't/a/b'
	target = {'..': '..', 'abs': str(tmp_path / 't/a'), 'link': str(tmp_path / 't/viaa')}[dest]
	before = files(tmp_path)
	for _ in range(2):
		rc, output = run(['-d', target], cwd, (entry + '\n').encode())
		assert rc == 0, output[-2000:]
		assert files(tmp_path) == before, (entry, dest, output[-2000:])


def test_find_of_the_destination_run_twice_adds_nothing(tmp_path):
	_nest(tmp_path)
	cwd = tmp_path / 't/a/b'
	before = files(tmp_path)
	after = []
	for _ in range(2):
		listing = _find_run(['find', '../../a', '-type', 'f'], cwd=str(cwd), stdout=subprocess.PIPE).stdout
		rc, output = run(['-d', '..'], cwd, listing)
		assert rc == 0, output[-2000:]
		after.append(files(tmp_path))
	# The file below the working directory (a/b/g) is copied once, as an entry that parts from the destination at b; the
	# files directly in the destination stay, and the second run finds nothing new.
	assert after[0] == after[1] and set(after[0]) - set(before) == {b't/a/a/b/g'}


def test_a_repeated_name_run_twice_does_not_nest(tmp_path):
	write(tmp_path / 't/b/b/f', '1')
	before = files(tmp_path)
	for _ in range(2):
		rc, output = run(['-d', '..'], tmp_path / 't/b/b', b'../../b/b\n')
		assert rc == 0 and files(tmp_path) == before, output[-2000:]


def test_two_destinations_one_holding_the_entry_keeps_it_and_copies_the_other(tmp_path):
	write(tmp_path / 't/a/o/log', 'L')
	write(tmp_path / 't/a/new', 'N')
	rc, output = run(['-d', 'o', '-d', '..', '-rf'], tmp_path / 't/a', b'o/log\nnew\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 't') == {b'a/o/log': b'L', b'a/o/new': b'N'}


def test_entries_below_the_working_directory_still_copy_to_its_parent(tmp_path):
	overlay = _overlay_dir(tmp_path)
	listing = _find_run(['find', 'etc', '-type', 'f'], cwd=str(overlay), stdout=subprocess.PIPE).stdout
	for _ in range(2):
		rc, output = run(['-d', '..'], overlay, listing)
		assert rc == 0, output[-2000:]
	assert files(tmp_path / 't') == {b'overlay/etc/conf': b'C', b'overlay/etc/sub/more': b'M', b'etc/conf': b'C', b'etc/sub/more': b'M'}


def test_the_landing_rule_survives_mixed_drives(hpcp_mod, monkeypatch):
	spellings = ('/t/a/b/g', '/t/a/b/g')
	assert hpcp_mod._lands_elsewhere(spellings, 'a/b/g', {'/t/a'}, '/t/a/b')
	def other_drive(paths):
		raise ValueError("Paths don't have the same drive")
	monkeypatch.setattr(os.path, 'commonpath', other_drive)
	assert not hpcp_mod._lands_elsewhere(spellings, 'a/b/g', {'/t/a'}, '/t/a/b')


# An entry inside a destination by its given path, outside it by its real path (through a link), still parts from the
# destination at the working directory, or it stays.

@pytest.mark.parametrize('flags', [[], ['-rf']], ids=['copy', 'move'])
def test_an_entry_through_a_link_that_leaves_the_destination_stays_when_it_does_not_part(tmp_path, flags):
	write(tmp_path / 'data/x', 'D')
	os.makedirs(str(tmp_path / 'home/u'))
	os.symlink('../../data', str(tmp_path / 'home/u/scratch'))
	before = files(tmp_path)
	for _ in range(2):
		rc, output = run(['-d', 'home'] + flags, tmp_path, b'home/u/scratch/x\n')
		assert rc == 0, output[-2000:]
		assert files(tmp_path) == before and not os.path.exists(str(tmp_path / 'home/home'))


def test_find_dash_l_through_a_link_out_of_the_destination_adds_no_nested_copy(tmp_path):
	write(tmp_path / 'ext/x', 'E')
	write(tmp_path / 'out/own', 'O')
	os.symlink('../ext', str(tmp_path / 'out/lk'))
	listing = _find_run(['find', '-L', '.', '-type', 'f'], cwd=str(tmp_path), stdout=subprocess.PIPE).stdout
	rc, output = run(['-d', 'out'], tmp_path, listing)
	assert rc == 0, output[-2000:]
	assert not os.path.exists(str(tmp_path / 'out/out')) and files(tmp_path / 'ext') == {b'x': b'E'}


@pytest.mark.parametrize('entry', [b'a/l/x', b'a/l/sub', b'a/l'], ids=['file', 'directory-below-link', 'link'])
def test_an_entry_below_a_link_in_the_destination_stays(tmp_path, entry):
	write(tmp_path / 'o/x', 'X')
	write(tmp_path / 'o/sub/y', 'Y')
	os.makedirs(str(tmp_path / 't/a'))
	os.symlink('../../o', str(tmp_path / 't/a/l'))
	before = files(tmp_path)
	rc, output = run(['-d', 'a'], tmp_path / 't', entry + b'\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path) == before and not os.path.exists(str(tmp_path / 't/a/a'))


def test_find_dash_l_into_a_directory_with_a_link_out_of_it_run_with_a_move_keeps_everything(tmp_path):
	write(tmp_path / 'o/x', 'X')
	os.makedirs(str(tmp_path / 't/a'))
	os.symlink('../../o', str(tmp_path / 't/a/l'))
	before = files(tmp_path)
	listing = _find_run(['find', '-L', 'a', '-type', 'f'], cwd=str(tmp_path / 't'), stdout=subprocess.PIPE).stdout
	rc, output = run(['-d', 'a/', '-rf'], tmp_path / 't', listing)
	assert rc == 0, output[-2000:]
	assert files(tmp_path) == before


@pytest.mark.parametrize('flags', [[], ['-rf']], ids=['copy', 'move'])
def test_a_link_out_of_the_overlay_still_copies_where_the_path_parts_from_the_destination(tmp_path, flags):
	overlay = _overlay_dir(tmp_path)
	write(tmp_path / 'o2/x', 'L')
	os.symlink('../../../o2', str(overlay / 'etc/l'))
	listing = _find_run(['find', '-L', 'etc', '-type', 'f'], cwd=str(overlay), stdout=subprocess.PIPE).stdout
	rc, output = run(['-d', '..'] + flags, overlay, listing)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 't').get(b'etc/l/x') == b'L' and files(tmp_path / 't').get(b'etc/conf') == b'C'
	assert os.path.exists(str(tmp_path / 'o2/x')) == (not flags)


# ---- a source's landing is another source's path (refused before anything changes, exit 213) ----

def _race_tree(tmp_path):
	"""w/c/r = OUT and w/D/c/r = IN; commands run in w/D/c: '../../c/r' lands at w/D/c/r, which is the other entry."""
	write(tmp_path / 'w/c/r', 'OUT')
	write(tmp_path / 'w/D/c/r', 'IN')
	return tmp_path / 'w/D/c'


@pytest.mark.parametrize('flags', [['-rf'], [], ['-s'], ['-nb'], ['-rf', '-nb'], ['-rf', '-s']], ids=lambda flags: ' '.join(flags) or 'copy')
def test_a_list_entry_that_lands_on_another_entry_is_refused_before_anything_changes(tmp_path, flags):
	# 9.81 left a 0-byte w/D/r in about 1 run in 20 (exit 0, sources removed); with -s or -nb IN was always lost.
	cwd = _race_tree(tmp_path)
	rc, output = run(['-d', '..'] + flags, cwd, b'../../c/r\nr\n')
	assert rc == 213, output[-2000:]
	assert files(tmp_path / 'w') == {b'c/r': b'OUT', b'D/c/r': b'IN'}
	assert str(tmp_path / 'w/c/r').encode() in output and str(tmp_path / 'w/D/c/r').encode() in output
	assert b'nothing is copied or removed' in output


@pytest.mark.parametrize('flags', [['-rf'], []], ids=['move', 'copy'])
def test_a_directory_that_lands_on_another_source_is_refused_before_anything_changes(tmp_path, flags):
	# d1/x=A and d2/d1/x=B: the second source's contents land in d2/, the first's directory on the second's path.
	write(tmp_path / 'd1/x', 'A')
	write(tmp_path / 'd2/d1/x', 'B')
	rc, output = run(['d1', 'd2/d1/', '-d', 'd2/'] + flags, tmp_path)
	assert rc == 213, output[-2000:]
	assert files(tmp_path) == {b'd1/x': b'A', b'd2/d1/x': b'B'}
	assert str(tmp_path / 'd1').encode() in output and str(tmp_path / 'd2/d1').encode() in output


@pytest.mark.parametrize('flags', [['-rf'], []], ids=['move', 'copy'])
def test_a_directory_that_holds_another_source_and_has_its_file_is_refused(tmp_path, flags):
	# a lands at out/a, which holds the source out/a/x; a/x would overwrite it.
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'out/a/x', 'B')
	rc, output = run(['a', 'out/a/x', '-d', 'out/'] + flags, tmp_path)
	assert rc == 213, output[-2000:]
	assert files(tmp_path) == {b'a/x': b'A', b'out/a/x': b'B'}
	assert b'is the source file' in output


def test_a_landing_inside_a_source_directory_is_refused(tmp_path):
	write(tmp_path / 'out/p/q', 'B')
	write(tmp_path / 'src/p/q', 'A')
	rc, output = run(['-sfl', '-', str(tmp_path / 'out/p') + '/', '-d', str(tmp_path / 'out')], tmp_path / 'src', b'p/q\n')
	assert rc == 213 and b'is the source file' in output
	assert str(tmp_path / 'out/p/q').encode() in output and str(tmp_path / 'src/p/q').encode() in output
	# Nothing there yet: a file added to the other source's tree loses nothing.
	os.remove(tmp_path / 'out/p/q')
	rc, output = run(['-sfl', '-', str(tmp_path / 'out/p') + '/', '-d', str(tmp_path / 'out')], tmp_path / 'src', b'p/q\n')
	assert rc == 0 and (tmp_path / 'out/p/q').read_text() == 'A'


def test_an_excluded_source_is_no_clash(tmp_path):
	cwd = _race_tree(tmp_path)
	rc, output = run(['-d', '..', '-e', '*/D/c/r'], cwd, b'../../c/r\nr\n')
	assert b'would land on' not in output


# The forms around it that stay as they are.

def test_find_dot_into_a_directory_below_it_still_runs(tmp_path):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b', 'B')
	rc, output = run(['-d', 'out'], tmp_path, b'.\n./a\n./a/x\n./b\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'a/x': b'A', b'b': b'B'}


def test_a_source_holding_the_destination_with_another_source_still_runs(tmp_path):
	write(tmp_path / 's/a', 'A')
	write(tmp_path / 'x', 'X')
	rc, output = run(['.', 'x', '-d', 'out'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out')[b'x'] == b'X' and files(tmp_path / 'out')[b's/a'] == b'A'


def test_a_landing_on_a_path_that_is_not_a_source_overwrites_it_as_before(tmp_path):
	cwd = _race_tree(tmp_path)
	write(tmp_path / 'w/D/other', 'O')
	rc, output = run(['-d', '..'], cwd, b'../../c/r\n../other\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'w/D')[b'c/r'] == b'OUT'


def test_a_source_that_lands_on_itself_with_another_source_is_no_clash(tmp_path):
	write(tmp_path / 'out/x', 'X')
	write(tmp_path / 'y', 'Y')
	rc, output = run(['out/x', 'y', '-d', 'out'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'x': b'X', b'y': b'Y'}


def test_a_directory_that_lands_on_itself_and_holds_another_source_still_runs(tmp_path):
	# a copies nothing (it is its own landing), so it overwrites nothing of a/x, which lands at ./x.
	write(tmp_path / 'a/x', 'A')
	rc, output = run(['a/x', 'a', '-d', '.'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path) == {b'a/x': b'A', b'x': b'A'}


def test_a_named_file_that_is_the_destination_is_not_landed_on(tmp_path):
	write(tmp_path / 'a/x', 'A')
	os.symlink('a', tmp_path / 'ldir')
	rc, output = run(['a/x', 'ldir/', '-d', 'a/x'], tmp_path)
	assert rc == 213 and b'Destination clash' in output, output[-2000:]
	assert files(tmp_path) == {b'a/x': b'A', b'ldir': b'-> a'}


def test_a_directory_that_holds_another_source_without_its_file_still_runs(tmp_path):
	write(tmp_path / 'a/f', 'F')
	write(tmp_path / 'out/a/x', 'B')
	rc, output = run(['a', 'out/a/x', '-d', 'out/'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out')[b'a/f'] == b'F' and files(tmp_path / 'out')[b'x'] == b'B'


# ---- the one rule: a file landing on the place of a file the run still takes from there ----
# Tests named test_safe_ pin forms that must stay safe, and also pass before the rule; every other test here fails there.

MOVE_AND_COPY = pytest.mark.parametrize('flags', [['-rf'], [], ['-s'], ['-nb'], ['-pfl'], ['-rf', '-s'], ['-rf', '-nb']], ids=lambda flags: ' '.join(flags) or 'copy')


def _own_tree(tmp_path):
	"""p/q/x = OUTER and p/q/q/x = INNER: p/q/ flattened into p/ lands the inner file on the outer one."""
	write(tmp_path / 'p/q/x', 'OUTER')
	write(tmp_path / 'p/q/q/x', 'INNER')
	return {b'p/q/x': b'OUTER', b'p/q/q/x': b'INNER'}


@MOVE_AND_COPY
def test_a_source_landing_over_its_own_tree_is_refused(tmp_path, flags):
	tree = _own_tree(tmp_path)
	rc, output = run(['p/q/', '-d', 'p/'] + flags, tmp_path)
	assert rc == 213 and files(tmp_path) == tree, output[-2000:]
	assert str(tmp_path / 'p/q/q/x').encode() in output and str(tmp_path / 'p/q/x').encode() in output


@pytest.mark.parametrize('listing', [b'.\n./x\n./q\n./q/x\n', b'.\n'], ids=['find', 'dot'])
def test_a_list_landing_over_its_own_tree_is_refused(tmp_path, listing):
	tree = _own_tree(tmp_path)
	rc, output = run(['-d', '..', '-rf'], tmp_path / 'p/q', listing)
	assert rc == 213 and files(tmp_path) == tree, output[-2000:]


def test_safe_file_entries_landing_over_each_other_stay_refused(tmp_path):
	tree = _own_tree(tmp_path)
	rc, output = run(['-d', '..', '-rf'], tmp_path / 'p/q', b'./x\n./q/x\n')
	assert rc == 213 and files(tmp_path) == tree, output[-2000:]


def test_safe_a_flatten_that_lands_on_no_file_keeps_working(tmp_path):
	write(tmp_path / 'p/q/q/only', 'I')
	write(tmp_path / 'p/q/top', 'T')
	rc, output = run(['p/q/', '-d', 'p/', '-rf'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path) == {b'p/top': b'T', b'p/q/only': b'I'}


def _linked_pair(tmp_path):
	write(tmp_path / 'd1/x', 'A')
	write(tmp_path / 'd2/d1/x', 'B')
	os.symlink('d2', tmp_path / 'l2')
	return {b'd1/x': b'A', b'd2/d1/x': b'B', b'l2': b'-> d2'}


@pytest.mark.parametrize('flags', [['-rf'], []], ids=['move', 'copy'])
@pytest.mark.parametrize('args', [['d1', 'l2/d1/', '-d', 'd2/'], ['d1', 'd2/d1/', '-d', 'l2/']], ids=['source-link', 'dest-link'])
def test_a_link_in_the_path_hides_no_clash(tmp_path, args, flags):
	tree = _linked_pair(tmp_path)
	rc, output = run(args + flags, tmp_path)
	assert rc == 213 and files(tmp_path) == tree, output[-2000:]


@pytest.mark.parametrize('listing, dest', [(b'../../c/r\n../../lnk/c/r\n', '..'), (b'../../c/r\nr\n', '../../lnk')], ids=['entry-link', 'dest-link'])
def test_a_link_in_a_list_path_hides_no_clash(tmp_path, listing, dest):
	cwd = _race_tree(tmp_path)
	os.symlink('D', tmp_path / 'w/lnk')
	rc, output = run(['-d', dest, '-rf'], cwd, listing)
	assert rc == 213 and files(tmp_path / 'w') == {b'c/r': b'OUT', b'D/c/r': b'IN', b'lnk': b'-> D'}, output[-2000:]


# 9.85: a link below a destination is a name of the tree, never a way. What the source has there replaces it, so the
# moves below land in the destination and remove their sources; 9.84 refused each (213) because the copy wrote through.

def test_a_link_in_the_destination_is_replaced_by_a_listed_directory(tmp_path):
	write(tmp_path / 'p/x', 'A')
	write(tmp_path / 'src/p/x', 'B')
	os.makedirs(tmp_path / 'out')
	os.symlink('../src/p', tmp_path / 'out/p')
	rc, output = run(['-d', 'out', '-rf'], tmp_path, b'p/x\nsrc/p\n')
	assert rc == 0 and files(tmp_path) == {b'out/p/x': b'A', b'out/src/p/x': b'B'}, output[-2000:]


def test_a_directory_link_in_the_destination_is_replaced(tmp_path):
	# out/e -> ../src/d: src/e/x lands in a directory out/e, never onto src/d/x.
	write(tmp_path / 'src/d/x', 'D')
	write(tmp_path / 'src/e/x', 'E')
	os.makedirs(tmp_path / 'out')
	os.symlink('../src/d', tmp_path / 'out/e')
	rc, output = run(['src/', '-d', 'out/', '-rf'], tmp_path)
	assert rc == 0 and files(tmp_path) == {b'out/d/x': b'D', b'out/e/x': b'E'}, output[-2000:]


def test_a_move_onto_a_link_to_its_own_file_replaces_the_link(tmp_path):
	write(tmp_path / 'a/x', 'A')
	os.makedirs(tmp_path / 'out')
	os.symlink('../a/x', tmp_path / 'out/x')
	rc, output = run(['a/', '-d', 'out/', '-rf'], tmp_path)
	assert rc == 0 and files(tmp_path) == {b'out/x': b'A'}, output[-2000:]


def test_a_file_link_in_the_destination_is_replaced(tmp_path):
	write(tmp_path / 'a/y', 'A')
	write(tmp_path / 'b/x', 'B')
	os.makedirs(tmp_path / 'out')
	os.symlink('../b/x', tmp_path / 'out/y')
	rc, output = run(['a/', 'b/', '-d', 'out/', '-rf'], tmp_path)
	assert rc == 0 and files(tmp_path) == {b'out/y': b'A', b'out/x': b'B'}, output[-2000:]


def test_safe_a_link_source_replaces_a_link_at_its_landing(tmp_path):
	# A link is copied as a link: it replaces what is there, and writes through nothing.
	write(tmp_path / 'b/x', 'B')
	os.makedirs(tmp_path / 'a')
	os.makedirs(tmp_path / 'out')
	os.symlink('elsewhere', tmp_path / 'a/y')
	os.symlink('../b/x', tmp_path / 'out/y')
	rc, output = run(['a/', 'b/', '-d', 'out/'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'y': b'-> elsewhere', b'x': b'B'} and (tmp_path / 'b/x').read_text() == 'B'


def test_a_link_beside_its_target_directory_is_a_landing_of_its_own(tmp_path):
	# out/l -> real: 9.84 landed both entries on out/real/x (213). 9.85 replaces the link, so each has its own landing.
	write(tmp_path / 'l/x', 'A')
	write(tmp_path / 'real/x', 'B')
	os.makedirs(tmp_path / 'out/real')
	os.symlink('real', tmp_path / 'out/l')
	rc, output = run(['-d', 'out', '-rf'], tmp_path, b'l/x\nreal/x\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path) == {b'out/l/x': b'A', b'out/real/x': b'B'}


def test_safe_a_landing_in_a_later_destination_counts(tmp_path):
	# A file goes to one destination of several, whichever has room: each landing has to be safe.
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'd2/a/x', 'B')
	rc, output = run(['a', 'd2/a/x', '-d', 'd1/', '-d', 'd2/', '-rf'], tmp_path)
	assert rc == 213 and (tmp_path / 'a/x').read_text() == 'A' and (tmp_path / 'd2/a/x').read_text() == 'B', output[-2000:]


# '..' lands where '.' does: a landing never leaves its destination.

@pytest.mark.parametrize('flags', [[], ['-s']], ids=['parallel', 'serial'])
def test_dot_dot_lands_in_the_destination_as_dot_does(tmp_path, flags):
	write(tmp_path / 'w/t', 'T')
	write(tmp_path / 'w/sub/s', 'S')
	rc, output = run(['..', '-d', 'out/'] + flags, tmp_path / 'w/sub')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'w/sub/out') == {b't': b'T', b'sub/s': b'S'}
	assert files(tmp_path / 'w') == {b't': b'T', b'sub/s': b'S', b'sub/out/t': b'T', b'sub/out/sub/s': b'S'}


def test_dot_dot_and_dot_give_the_same_landing(hpcp_mod):
	land = hpcp_mod._source_dest
	assert land('..', '/o/out/') == land('.', '/o/out/') == land('../', '/o/out/') == land('a/..', '/o/out/') == land('a/../..', '/o/out/') == '/o/out'
	assert land('sub', '/o/out/') == '/o/out/sub' and land('sub', '/o/out') == '/o/out'


def test_a_move_leaves_a_dot_dot_out_and_moves_the_rest(tmp_path):
	# w/x = X, w/c/x = C, the run in w/c/s. A move takes no '..' (w/c): x moves into it, as mv moves it.
	write(tmp_path / 'w/x', 'X')
	write(tmp_path / 'w/c/x', 'C')
	os.makedirs(tmp_path / 'w/c/s')
	rc, output = run(['../../x', '..', '-d', '../', '-rf'], tmp_path / 'w/c/s')
	assert rc == 212 and files(tmp_path / 'w') == {b'c/x': b'X'}, output[-2000:]


# A directory that lands on itself copies nothing, so it neither reads nor writes.

@pytest.mark.parametrize('flags', MODES, ids=MODE_IDS)
def test_a_directory_landing_on_itself_takes_the_update(tmp_path, flags):
	# A glob rerun: hpcp */conf -d merged/.
	write(tmp_path / 'a/conf/x', 'A')
	write(tmp_path / 'merged/conf/x', 'old')
	write(tmp_path / 'merged/conf/keep', 'K')
	rc, output = run(['a/conf', 'merged/conf', '-d', 'merged/'] + flags, tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'merged') == {b'conf/x': b'A', b'conf/keep': b'K'} and b'Merged directories' not in output


@pytest.mark.parametrize('args, source', [(['d1', 'd2/d1', '-d', 'd2/'], 'd1/x'), (['a/', 'd2/d1', '-d', 'd2/'], 'a/d1/x')], ids=['named', 'contents'])
def test_another_source_landing_on_a_directory_that_lands_on_itself_runs(tmp_path, args, source):
	write(tmp_path / source, 'A')
	write(tmp_path / 'd2/d1/x', 'B')
	write(tmp_path / 'd2/d1/k', 'K')
	rc, output = run(args, tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'd2') == {b'd1/x': b'A', b'd1/k': b'K'}


def test_a_directory_at_a_sources_place_is_no_clash(tmp_path):
	# Only a file at another source's place is: out/a/s has no z, so a/s/z lands on nothing there.
	write(tmp_path / 'a/y', 'Y')
	write(tmp_path / 'a/s/z', 'Z')
	write(tmp_path / 'out/a/s/o', 'O')
	rc, output = run(['a', 'out/a/s', '-d', 'out/'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'a/y': b'Y', b'a/s/z': b'Z', b'a/s/o': b'O', b's/o': b'O'}


def test_safe_a_move_onto_itself_stays_refused(tmp_path):
	write(tmp_path / 'merged/conf/x', 'M')
	write(tmp_path / 'a/conf/x', 'A')
	rc, output = run(['a/conf', 'merged/conf', '-d', 'merged/', '-rf'], tmp_path)
	assert rc == 241 and files(tmp_path) == {b'merged/conf/x': b'M', b'a/conf/x': b'A'}, output[-2000:]


def test_a_source_holding_the_destination_leaves_it_out(tmp_path):
	# As a list does. Its copy would read out/x while ./x overwrites it, into a nested copy nobody asked for.
	write(tmp_path / 'x', 'X')
	write(tmp_path / 's/a', 'A')
	for _ in range(2):
		rc, output = run(['.', '-d', 'out/'], tmp_path)
		assert rc == 0, output[-2000:]
		assert files(tmp_path / 'out') == {b'x': b'X', b's/a': b'A'}


@pytest.mark.parametrize('source', [['.'], ['-sfl', 'names']], ids=['argument', 'list'])
def test_rme_takes_nothing_from_a_destination_a_source_holds(tmp_path, source):
	# d/keep was left out of the copy of '.', so it looks extra there, and it is a source file.
	write(tmp_path / 'x', 'X')
	write(tmp_path / 'd/keep', 'K')
	write(tmp_path / 'names', '.\n')
	rc, output = _rme_in_a_terminal(tmp_path, source + ['-d', 'd/'])
	assert rc == 0 and b'-rme checked nothing: a source is or holds the destination' in output and b'(y/n)' not in output, output[-2000:]
	assert (tmp_path / 'd/keep').read_text() == 'K' and (tmp_path / 'd/x').read_text() == 'X'


def test_dot_dot_holding_the_destination_runs_twice_the_same(tmp_path):
	write(tmp_path / 'w/t', 'T')
	write(tmp_path / 'w/sub/s', 'S')
	for _ in range(2):
		rc, output = run(['..', '-d', 'out/'], tmp_path / 'w/sub')
		assert rc == 0, output[-2000:]
		assert files(tmp_path / 'w/sub/out') == {b't': b'T', b'sub/s': b'S'}


def test_safe_a_move_of_a_source_holding_the_destination_stays_refused(tmp_path):
	write(tmp_path / 'x', 'X')
	rc, output = run(['.', '-d', 'out/', '-rf'], tmp_path)
	assert rc == 241 and (tmp_path / 'x').read_text() == 'X', output[-2000:]


def test_safe_a_named_file_that_lands_on_itself_is_not_overwritten(tmp_path):
	# Only a directory that lands on itself gives way: a file named directly was asked for as it is.
	write(tmp_path / 'x', 'mine')
	write(tmp_path / 'y/x', 'other')
	for args in (['x', 'y/x', '-d', './'], ['y/x', 'x', '-d', './']):
		rc, output = run(args, tmp_path)
		assert rc == 213 and files(tmp_path) == {b'x': b'mine', b'y/x': b'other'}, output[-2000:]


@pytest.mark.parametrize('spelling', ['merged/conf', 'lm/conf'], ids=['plain', 'through-a-link'])
def test_a_directory_landing_on_itself_runs_no_copy(hpcp_mod, reset_hpcp_globals, tmp_path, monkeypatch, spelling):
	# Another source may be writing its files right now: reading one (a hash, a size) fails, and cp would fail on the same file.
	write(tmp_path / 'a/conf/x', 'A')
	write(tmp_path / 'merged/conf/x', 'old')
	write(tmp_path / 'merged/conf/keep', 'K')
	os.symlink('merged', tmp_path / 'lm')
	monkeypatch.chdir(tmp_path)
	copied = []
	real_copy = hpcp_mod.copy_file
	monkeypatch.setattr(hpcp_mod, 'copy_file', lambda src, *args, **kwargs: copied.append(src) or real_copy(src, *args, **kwargs))
	assert hpcp_mod.hpcp(['a/conf', spelling], dest_paths=['merged/'], single_thread=True, batch=True) == 0
	assert copied == [str(tmp_path / 'a/conf/x')] and (tmp_path / 'merged/conf/x').read_text() == 'A'


def test_rme_knows_the_files_of_a_directory_that_lands_on_itself(tmp_path):
	write(tmp_path / 'a/sub/x', 'A')
	write(tmp_path / 'out/sub/k', 'K')
	os.symlink('k', tmp_path / 'out/sub/lk')
	os.makedirs(tmp_path / 'out/sub/empty')
	write(tmp_path / 'out/stale', 'gone')
	rc, output = _rme_in_a_terminal(tmp_path, ['a/', 'out/sub', '-d', 'out/'])
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'sub/x': b'A', b'sub/k': b'K', b'sub/lk': b'-> k'} and (tmp_path / 'out/sub/empty').is_dir()


# The rule judges what is really copied: the listing's files, not what happens to exist.

def test_an_excluded_entry_lands_nowhere(tmp_path):
	# a/b is left out per entry, so nothing lands on out/b, the other source.
	write(tmp_path / 'a/b', 'A')
	write(tmp_path / 'a/y', 'Y')
	write(tmp_path / 'out/b/x', 'B')
	rc, output = run(['a/', 'out/b/', '-d', 'out/', '-e', '*/a/b'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'y': b'Y', b'x': b'B', b'b/x': b'B'}


def test_safe_an_excluded_file_is_not_read_so_landing_there_is_no_clash(tmp_path):
	# out/d/x is left out of its source: it is an ordinary destination file for a/d/x.
	write(tmp_path / 'a/d/x', 'A')
	write(tmp_path / 'out/d/x', 'old')
	write(tmp_path / 'out/d/y', 'Y')
	rc, output = run(['a', 'out/d/', '-d', 'out/', '-e', '*/out/d/x'], tmp_path)
	assert b'would land on' not in output and rc == 0, output[-2000:]


@pytest.mark.parametrize('kind', ['fifo', 'socket'])
def test_a_special_file_lands_nowhere(tmp_path, monkeypatch, kind):
	# The listing skips it, so a/b lands nowhere, whatever lies at out/b.
	import socket
	write(tmp_path / 'a/y', 'Y')
	write(tmp_path / 'out/b/x', 'B')
	monkeypatch.chdir(tmp_path)
	if kind == 'fifo':
		os.mkfifo('a/b')
	else:
		sock = socket.socket(socket.AF_UNIX)
		sock.bind('a/b')
		sock.close()
	rc, output = run(['a/', 'out/b/', '-d', 'out/'], tmp_path)
	assert rc == 0 and b'would land on' not in output, output[-2000:]
	assert files(tmp_path / 'out') == {b'y': b'Y', b'x': b'B', b'b/x': b'B'}


@pytest.mark.parametrize('flags', [[], ['-rf']], ids=['copy', 'move'])
def test_safe_no_working_directory_is_needed(tmp_path, flags):
	# Absolute entries with the working directory gone: nothing here may ask for it.
	write(tmp_path / 'a', 'A')
	write(tmp_path / 'out/keep', 'K')
	os.mkdir(tmp_path / 'gone')
	code = ('import os, subprocess, sys\n'
		'os.chdir(sys.argv[1]); os.rmdir(sys.argv[1])\n'
		'task = subprocess.run([sys.executable] + sys.argv[2:], input=sys.stdin.buffer.read(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)\n'
		'sys.stdout.buffer.write(task.stdout); sys.exit(task.returncode)\n')
	listing = (str(tmp_path / 'a') + '\n' + str(tmp_path / 'out/keep') + '\n').encode()
	rc, output = run_python(code, [str(tmp_path / 'gone'), HPCP, '-d', str(tmp_path / 'out') + '/'] + flags, listing)
	assert rc == 0 and b'Traceback' not in output, output[-2000:]
	assert (tmp_path / 'out/keep').read_text() == 'K' and os.path.lexists(tmp_path / 'a') == (not flags)
	assert (tmp_path / 'out' / str(tmp_path / 'a').lstrip(os.sep)).read_text() == 'A'


def test_safe_a_relative_destination_without_a_working_directory_lands_nowhere(tmp_path):
	# Leaving a removed working directory (Python 3.14's workers ask for one) must not turn this into a path under /.
	write(tmp_path / 'a', 'A')
	os.mkdir(tmp_path / 'gone')
	code = ('import os, subprocess, sys\n'
		'os.chdir(sys.argv[1]); os.rmdir(sys.argv[1])\n'
		'sys.exit(subprocess.run([sys.executable] + sys.argv[2:], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode)\n')
	rc, _ = run_python(code, [str(tmp_path / 'gone'), HPCP, str(tmp_path / 'a'), '-d', 'hpcp_relative_landing/'], b'')
	assert rc != 0 and not os.path.lexists('/hpcp_relative_landing')


def run_python(code, args, stdin):
	task = subprocess.run([sys.executable, '-c', code] + args, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600, start_new_session=True)
	return task.returncode, task.stdout


# Cost: a directory is looked at once, and no file gets a stat.

def test_real_places_look_at_each_directory_once(hpcp_mod, tmp_path, monkeypatch):
	# Below a destination nothing is followed (a link there is replaced) and nothing is listed; a source path is followed.
	for name in range(50):
		write(tmp_path / 'out/d' / f'f{name}', 'x')
	os.symlink('d', tmp_path / 'out/l')
	scans, stats = [], []
	real_scandir, real_lstat = os.scandir, os.lstat
	monkeypatch.setattr(hpcp_mod.os, 'scandir', lambda path: scans.append(path) or real_scandir(path))
	monkeypatch.setattr(hpcp_mod.os, 'lstat', lambda path, **kwargs: stats.append(str(path)) or real_lstat(path, **kwargs))
	places = hpcp_mod._RealPlaces()
	root = os.path.realpath(tmp_path)
	for name in range(50):
		assert places.landing(root + '/out', root + f'/out/l/f{name}') == root + f'/out/l/f{name}'
		assert places.landing(root + '/out', root + f'/out/d/f{name}') == root + f'/out/d/f{name}'
		assert places.place(root + f'/out/l/f{name}') == root + f'/out/d/f{name}'
	# (by its name: macOS's temporary directory lies below /private/var/folders)
	assert scans == [] and not [path for path in stats if re.match(r'f[0-9]+$', os.path.basename(path))]


def test_real_places_agree_with_realpath(hpcp_mod, tmp_path):
	write(tmp_path / 'r/d/f', 'x')
	os.symlink('d', tmp_path / 'r/one')
	os.symlink('../r/one', tmp_path / 'r/two')
	os.symlink('nowhere', tmp_path / 'r/dangling')
	places = hpcp_mod._RealPlaces()
	root = os.path.realpath(tmp_path)
	for path in ('r/two', 'r/two/f', 'r/one/missing/deeper', 'r/dangling', 'r/dangling/x', 'r/d/f', 'nothing/here'):
		assert places.directory(root + '/' + path) == os.path.realpath(root + '/' + path)


def test_safe_a_copy_into_a_new_destination_reads_its_source_once(hpcp_mod, reset_hpcp_globals, tmp_path, monkeypatch):
	# The check before the copy lists it, to compare the names, and the copy reuses that listing.
	write(tmp_path / 'src/d/x', 'x')
	scans = []
	real = hpcp_mod.get_file_list_serial
	monkeypatch.setattr(hpcp_mod, 'get_file_list_serial', lambda *args, **kwargs: scans.append(args[0]) or real(*args, **kwargs))
	assert hpcp_mod.hpcp([str(tmp_path / 'src/')], [str(tmp_path / 'new') + '/'], single_thread=True, max_workers=1, batch=True) == 0
	assert len(scans) == 1 and (tmp_path / 'new/src/d/x').exists()


def test_a_copy_onto_an_existing_tree_lists_no_directory_and_stats_no_file(hpcp_mod, tmp_path, monkeypatch):
	for name in range(30):
		write(tmp_path / 'src/d' / f'f{name}', 'x')
		write(tmp_path / 'out/d' / f'f{name}', 'x')
	scans = []
	real_scandir, real_lstat = os.scandir, os.lstat
	monkeypatch.chdir(tmp_path)
	hpcp_mod.get_file_list(str(tmp_path / 'src') + '/', parallel_file_listing=False, max_workers=1)
	monkeypatch.setattr(hpcp_mod.os, 'scandir', lambda path: scans.append(path) or real_scandir(path))
	lstats = []
	monkeypatch.setattr(hpcp_mod.os, 'lstat', lambda path, **kwargs: lstats.append(path) or real_lstat(path, **kwargs))
	try:
		assert hpcp_mod._settle_destinations(['src/'], ['out/'], max_workers=1)[:2] == ({}, 0)
	finally:
		hpcp_mod._get_file_list_cache.clear()
	# 9.84 listed out and out/d, one by one, for links (the deferred serial scan); nothing below a destination is followed now.
	assert scans == []
	assert not [path for path in lstats if re.match(r'f[0-9]+$', os.path.basename(str(path)))]  # not /private/var/folders


# ---- a link entry whose directory nobody made, and a link to a directory in the list ----

def _linked_tree(root):
	write(root / 'f0', 'X')
	os.makedirs(root / 'real')
	os.symlink('../f0', root / 'real/l')
	os.symlink('real', root / 'lnk')


@pytest.mark.parametrize('args, stdin, expected', [
	(['-d', 'out'], b'lnk/l\n', {b'lnk/l': b'-> ../f0'}),
	(['-d', 'out', '-nds'], b'real/l\n', {b'real/l': b'-> ../f0'}),
	(['-d', 'out', '-rf'], b'lnk/l\n', {b'lnk/l': b'-> ../f0'}),
	(['-d', 'out'], b'lnk/l\nlnk\n', {b'lnk/l': b'-> ../f0'}),
], ids=['through a link', '-nds', 'move', 'the link listed too'])
def test_a_link_entry_gets_its_directory(tmp_path, args, stdin, expected):
	_linked_tree(tmp_path)
	rc, output = run(args, tmp_path, stdin)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == expected


def test_find_with_links_followed_copies_every_link_entry(tmp_path):
	_linked_tree(tmp_path)
	listing = _find_run(['find', '-L', '.', '-type', 'f'], cwd=str(tmp_path), stdout=subprocess.PIPE).stdout
	rc, output = run(['-d', 'out'], tmp_path, listing)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'f0': b'X', b'lnk/l': b'-> ../f0', b'real/l': b'-> ../f0'}


def test_a_link_in_a_subdirectory_gets_its_directory_without_directory_sync(tmp_path):
	# -nds makes no directory, and a directory holding only links gets none from a file's copy either: 9.80 exited 162.
	write(tmp_path / 'f0', 'X')
	os.makedirs(tmp_path / 'real/sub')
	os.symlink('../../f0', tmp_path / 'real/sub/m')
	rc, output = run(['real', '-d', 'out/', '-nds'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'real/sub/m': b'-> ../../f0'}


def test_a_directory_is_not_made_for_a_link_when_directories_are_not_to_be(tmp_path):
	_linked_tree(tmp_path)
	rc, output = run(['-d', 'out', '-ncd'], tmp_path, b'lnk/l\n')
	assert rc != 0 and not os.path.exists(tmp_path / 'out/lnk')


def test_a_directory_reached_through_a_link_keeps_the_mode_of_the_real_one(tmp_path):
	write(tmp_path / 'real/f', 'F')
	os.chmod(tmp_path / 'real', 0o700)
	os.symlink('real', tmp_path / 'lnk')
	for name in ('lnk', 'real'):
		rc, output = run(['-d', 'out_' + name], tmp_path, name.encode() + b'/f\n')
		assert rc == 0, output[-2000:]
		assert stat.S_IMODE(os.stat(tmp_path / ('out_' + name) / name).st_mode) == 0o700


@pytest.mark.parametrize('flags', [[], ['-rf']], ids=['copy', 'move'])
def test_find_following_a_link_to_a_directory_copies_its_files(tmp_path, flags):
	write(tmp_path / 'd/a', 'A')
	os.symlink('d', tmp_path / 'lnk')
	rc, output = run(['-d', 'out'] + flags, tmp_path, b'lnk\nlnk/a\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'lnk/a': b'A'}
	assert os.path.isdir(tmp_path / 'out/lnk') and not os.path.islink(tmp_path / 'out/lnk')
	if flags:
		assert not os.path.exists(tmp_path / 'd/a')


def test_a_link_to_a_directory_listed_alone_is_still_copied_as_a_link(tmp_path):
	write(tmp_path / 'd/a', 'A')
	os.symlink('d', tmp_path / 'lnk')
	rc, output = run(['-d', 'out'], tmp_path, b'lnk\n')
	assert rc == 0, output[-2000:]
	assert files(tmp_path / 'out') == {b'lnk': b'-> d'}


# ---- modes: -di (needs root and loop devices: VM 901) ----

@pytest.mark.root
@pytest.mark.loop
@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0, reason='needs root and loop devices')
def test_dest_image_keeps_absolute_paths_and_a_list_only_cleans_its_directories(work, hpcp_mod, reset_hpcp_globals, at_a_tty, monkeypatch):
	monkeypatch.chdir(work)
	image = str(work / 'dest.img')
	mount = str(work / 'mnt')
	os.mkdir(mount)
	try:
		assert hpcp_list(hpcp_mod, work, b'src/a\nsrc/b/x.txt\n', dest=None, dest_image=image, dest_image_size=80 * 1024 * 1024) == 0
		subprocess.run(['mount', '-o', 'loop', image, mount], check=True)
		inside = mount + str(work)
		assert (open(inside + '/src/a/deep/y.log').read(), open(inside + '/src/b/x.txt').read()) == ('three', 'two')
		write(mount + '/elsewhere/keep', 'stays')
		write(inside + '/src/a/stale', 'gone')
		subprocess.run(['umount', mount], check=True)
		assert hpcp_list(hpcp_mod, work, b'src/a\nsrc/b/x.txt\n', dest=None, dest_image=image, remove_extra=True) == 0
		subprocess.run(['mount', '-o', 'loop', image, mount], check=True)
		assert os.path.exists(mount + '/elsewhere/keep') and not os.path.exists(inside + '/src/a/stale')
	finally:
		subprocess.run(['umount', mount], stderr=subprocess.DEVNULL)


@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0, reason='needs root and loop devices')
def test_an_image_mounted_inside_its_source_takes_a_rerun(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# hpcp / -di in small: the source reads what the last run put in the image, and that is no clash.
	write(tmp_path / 'src/x', 'X')
	os.mkdir(tmp_path / 'src/tmp')
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path / 'src/tmp'))
	for _ in range(2):
		assert hpcp_mod.hpcp(['src/'], dest_image=str(tmp_path / 'dest.img'), dest_image_size=80 * 1024 * 1024, batch=True) == 0


def test_a_source_that_holds_the_image_is_compared_with_nothing(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# hpcp / -di in small: an image is a tree of its own, so nothing it holds counts as a clash.
	write(tmp_path / 'src/x', 'X')
	write(tmp_path / 'src/tmp/x', 'earlier run')
	real = hpcp_mod._RealPlaces.landing
	def compared(self, root, path, whole=False):
		# Where a directory lands is no file compared.
		if not whole:
			raise AssertionError('compared')
		return real(self, root, path, whole)
	monkeypatch.setattr(hpcp_mod._RealPlaces, 'landing', compared)
	got = hpcp_mod._settle_destinations([str(tmp_path / 'src')], [str(tmp_path / 'src/tmp')], dest_image=str(tmp_path / 'dest.img'))
	assert got == ({}, 0, set(), 0)


def test_sources_that_meet_in_an_image_are_no_clash_with_what_it_holds(tmp_path, hpcp_mod, reset_hpcp_globals):
	# An image keeps full paths, so src and src/sub land in each other and the files are compared; src/x landing on what the
	# last run put there is no clash.
	source, mount = str(tmp_path / 'src'), str(tmp_path / 'src/tmp')
	write(tmp_path / 'src/x', 'X')
	write(tmp_path / 'src/sub/y', 'Y')
	os.makedirs(mount + source)
	with open(mount + source + '/x', 'w') as earlier:
		earlier.write('earlier run')
	got = hpcp_mod._settle_destinations([source, source + '/sub'], [mount], dest_image=str(tmp_path / 'dest.img'))
	assert got[2] == set()


# ---- a directory job judged as a whole; a hard link at the landing; a source that is the destination ----


def test_a_link_in_the_destination_onto_a_source_directory_is_replaced_and_the_source_kept(tmp_path):
	# out/d -> ../src/d: 9.84 refused (213), as src/d/x would land on itself through it. The link is replaced now, and b/d/x,
	# the later source, lands in the new out/d; src/d/x is never written.
	write(tmp_path / 'src/d/x', 'S')
	write(tmp_path / 'b/d/x', 'B')
	os.makedirs(tmp_path / 'out')
	os.symlink('../src/d', tmp_path / 'out/d')
	rc, output = run(['src/', 'b/', '-d', 'out/'], tmp_path)
	assert rc == 0 and files(tmp_path) == {b'src/d/x': b'S', b'b/d/x': b'B', b'out/d/x': b'B'}, output[-2000:]


def test_a_link_in_the_destination_onto_a_source_file_is_replaced_and_the_source_kept(tmp_path):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b/x', 'B')
	os.makedirs(tmp_path / 'out')
	os.symlink('../a/x', tmp_path / 'out/x')
	rc, output = run(['a/', 'b/', '-d', 'out/'], tmp_path)
	assert rc == 0 and files(tmp_path) == {b'a/x': b'A', b'b/x': b'B', b'out/x': b'B'}, output[-2000:]


def test_safe_one_source_over_a_link_to_itself_copies_nothing_and_runs(tmp_path):
	write(tmp_path / 'src/d/x', 'S')
	os.makedirs(tmp_path / 'out')
	os.symlink('../src/d', tmp_path / 'out/d')
	rc, output = run(['src/', '-d', 'out/'], tmp_path)
	assert rc == 0 and (tmp_path / 'src/d/x').read_text() == 'S', output[-2000:]


def test_content_only_writes_no_source_through_a_hard_link(tmp_path):
	# cp -f rewrites the inode, and b/y is that inode too.
	write(tmp_path / 'a/x', 'A' * 5000)
	write(tmp_path / 'b/y', 'B' * 3000)
	os.makedirs(tmp_path / 'out')
	os.link(tmp_path / 'b/y', tmp_path / 'out/x')
	rc, output = run(['a/x', '-d', 'out/', '-co'], tmp_path)
	assert rc == 0, output[-2000:]
	assert (tmp_path / 'b/y').read_text() == 'B' * 3000 and (tmp_path / 'out/x').read_text() == 'A' * 5000


def test_content_only_writes_no_source_through_a_symlink_and_a_hard_link(tmp_path):
	write(tmp_path / 'a/x', 'A' * 5000)
	write(tmp_path / 'b/y', 'B' * 3000)
	os.makedirs(tmp_path / 'out')
	os.link(tmp_path / 'b/y', tmp_path / 't')
	os.symlink('../t', tmp_path / 'out/x')
	rc, output = run(['a/x', '-d', 'out/', '-co'], tmp_path)
	assert rc == 0, output[-2000:]
	assert (tmp_path / 'b/y').read_text() == 'B' * 3000 and (tmp_path / 'out/x').read_text() == 'A' * 5000


@pytest.mark.parametrize('sources, link, landing', [
	(['a/'], 'a/y', 'out/x'),
	(['a/', 'b/'], 'b/x', 'out/y'),
], ids=['own-file', 'another-source'])
def test_a_content_only_move_keeps_every_file_through_a_hard_link(tmp_path, sources, link, landing):
	for attempt in range(4):
		root = tmp_path / str(attempt)
		write(root / 'a/x', 'X' * 200000)
		write(root / 'a/y', 'Y' * 200000)
		write(root / 'b/x', 'B' * 200000)
		os.makedirs(root / 'out')
		os.link(root / link, root / landing)
		rc, output = run(sources + ['-d', 'out/', '-co', '-rf'] + (['-s'] if attempt else []), root)
		wanted = {b'X' * 200000, b'Y' * 200000} | ({b'B' * 200000} if len(sources) > 1 else set())
		assert wanted <= set(files(root).values()), (rc, output[-2000:])


@pytest.mark.parametrize('route', [[], ['-wb']], ids=['default', 'write-beside'])
def test_safe_content_only_keeps_a_plain_destination_s_mode(tmp_path, route):
	# By default -co writes the file in place, as 9.84 did: the inode, and its mode, stay. Under -wb a new file beside the old
	# one gets the old one's mode, owner and xattrs (a new inode), as in 9.85.
	write(tmp_path / 'a/x', 'new')
	write(tmp_path / 'a/y', 'made')
	write(tmp_path / 'out/x', 'old')
	os.chmod(tmp_path / 'out/x', 0o640)
	inode = os.stat(tmp_path / 'out/x').st_ino
	rc, output = run(['a/', '-d', 'out/', '-co'] + route, tmp_path)
	assert rc == 0, output[-2000:]
	assert (tmp_path / 'out/x').read_text() == 'new' and (tmp_path / 'out/y').read_text() == 'made'
	assert (os.stat(tmp_path / 'out/x').st_ino == inode) == (route == []) and stat.S_IMODE(os.stat(tmp_path / 'out/x').st_mode) == 0o640


@pytest.mark.parametrize('sources, dest, nested', [
	(['a', 'b', 'backup'], 'backup/', 'backup/backup'),
	(['a'], 'a/', 'a/a'),
	(['a', 'b'], 'b/', 'b/b'),
], ids=['glob', 'alone', 'last'])
def test_a_source_that_is_the_destination_is_left_out_on_every_run(tmp_path, sources, dest, nested):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b/y', 'B')
	os.makedirs(tmp_path / 'backup')
	for _ in range(3):
		rc, output = run(sources + ['-d', dest], tmp_path)
		assert rc == 0 and b'list entries' not in output, output[-2000:]
		assert not os.path.lexists(tmp_path / nested)


def test_a_move_leaves_out_the_source_that_is_the_destination(tmp_path):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b/y', 'B')
	rc, output = run(['a', 'b', '-d', 'b/', '-rf'], tmp_path)
	assert rc == 0, output[-2000:]
	assert files(tmp_path) == {b'b/a/x': b'A', b'b/y': b'B'}


def test_a_move_of_the_destination_alone_moves_nothing(tmp_path):
	write(tmp_path / 'a/x', 'A')
	rc, output = run(['a', '-d', 'a/', '-rf'], tmp_path)
	assert rc == 0 and b'Nothing to copy' in output, output[-2000:]
	assert files(tmp_path) == {b'a/x': b'A'}


def test_rme_takes_nothing_from_a_source_left_out_as_the_destination(tmp_path):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b/y', 'B')
	rc, output = _rme_in_a_terminal(tmp_path, ['a', 'b', '-d', 'b/'])
	assert rc == 0 and b'-rme checked nothing' in output and b'(y/n)' not in output, output[-2000:]
	assert (tmp_path / 'b/y').read_text() == 'B' and (tmp_path / 'b/a/x').read_text() == 'A'


@pytest.mark.parametrize('dests', [['a/'], ['a/', 'out/']], ids=['one', 'two'])
@pytest.mark.parametrize('sources', [['a/', 'b/'], ['a/', 'a', 'b/']], ids=['alone', 'beside-its-named-twin'])
def test_safe_a_source_that_lands_on_itself_is_not_left_out(tmp_path, dests, sources):
	# 'a/' has no name to land under: it is the landing, not something to move into it, and b/x would land on a/x.
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b/x', 'B')
	os.makedirs(tmp_path / 'out')
	tree = files(tmp_path)
	rc, output = run(sources + [arg for dest in dests for arg in ('-d', dest)] + ['-rf'], tmp_path)
	assert rc == 241 and files(tmp_path) == tree, output[-2000:]


# ---- what a landing directory can and cannot answer ----


def test_a_source_that_is_the_destination_through_a_link_is_left_out(tmp_path):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b/x', 'B')
	os.symlink('a', tmp_path / 'la')
	rc, output = run(['a', 'b/', '-d', 'la/', '-rf'], tmp_path)
	assert rc == 0 and files(tmp_path) == {b'a/x': b'B', b'la': b'-> a'}, output[-2000:]


no_permissions_as_root = pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='root reads every directory')


def _link_at_a_landing(tmp_path, mode):
	"""a/y would write through out/y onto b/x, in an out of that mode. (out's mode comes back when the test ends.) 9.85
	replaces the link; a/x and b/x merge (the later wins), so a move keeps both sources (212)."""
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'a/y', 'C')
	write(tmp_path / 'b/x', 'B')
	os.makedirs(tmp_path / 'out')
	os.symlink('../b/x', tmp_path / 'out/y')
	tree = files(tmp_path)
	os.chmod(tmp_path / 'out', mode)
	return tree


@pytest.fixture
def out_back(tmp_path):
	yield
	if os.path.isdir(tmp_path / 'out'):
		os.chmod(tmp_path / 'out', 0o700)


# 9.84 listed each landing directory for links, and refused (213) where it could not; 9.85 follows none, so nothing hides.

_MERGED = {b'a/x': b'A', b'a/y': b'C', b'b/x': b'B', b'out/x': b'B', b'out/y': b'C'}


@no_permissions_as_root
def test_a_link_at_a_landing_in_a_directory_that_cannot_be_listed_is_replaced(tmp_path, out_back):
	_link_at_a_landing(tmp_path, 0o300)
	rc, output = run(['a/', 'b/', '-d', 'out/', '-rf'], tmp_path)
	os.chmod(tmp_path / 'out', 0o700)
	assert rc == 212 and files(tmp_path) == _MERGED, output[-2000:]


@no_permissions_as_root
def test_safe_a_directory_that_cannot_be_listed_still_takes_a_safe_copy(tmp_path, out_back):
	write(tmp_path / 'a/x', 'A')
	os.makedirs(tmp_path / 'out')
	os.chmod(tmp_path / 'out', 0o300)
	rc, output = run(['a/', '-d', 'out/', '-rf'], tmp_path)
	os.chmod(tmp_path / 'out', 0o700)
	assert rc == 0, output[-2000:]
	assert files(tmp_path) == {b'out/x': b'A'}


@no_permissions_as_root
@pytest.mark.parametrize('mode', [0o000, 0o600], ids=['nothing', 'read-only'])
def test_a_link_at_a_landing_in_a_directory_that_cannot_be_searched_is_replaced(tmp_path, out_back, mode):
	_link_at_a_landing(tmp_path, mode)
	rc, output = run(['a/', 'b/', '-d', 'out/', '-rf'], tmp_path)
	os.chmod(tmp_path / 'out', 0o700)
	assert rc == 212 and files(tmp_path) == _MERGED, output[-2000:]


@no_permissions_as_root
def test_a_landing_in_a_directory_that_answers_nothing_takes_the_copy(tmp_path, out_back):
	# The directory sync gives out a/'s mode before the files land, as for any destination.
	write(tmp_path / 'a/x', 'A')
	os.makedirs(tmp_path / 'out')
	os.chmod(tmp_path / 'out', 0o000)
	rc, output = run(['a/', '-d', 'out/', '-rf'], tmp_path)
	os.chmod(tmp_path / 'out', 0o700)
	assert rc == 0 and files(tmp_path) == {b'out/x': b'A'}, output[-2000:]


@no_permissions_as_root
def test_safe_a_directory_that_can_be_listed_needs_no_search_to_answer(tmp_path, out_back):
	# chmod 600 out: the listing says no link is there, and the run's own directory sync lets the copy in.
	write(tmp_path / 'a/x', 'A')
	os.makedirs(tmp_path / 'out')
	os.chmod(tmp_path / 'out', 0o600)
	rc, output = run(['a/', '-d', 'out/', '-rf'], tmp_path)
	os.chmod(tmp_path / 'out', 0o700)
	assert rc == 0 and files(tmp_path) == {b'out/x': b'A'}, output[-2000:]


def _unlock(root):
	for path, directories, _ in os.walk(str(root)):
		for name in directories:
			if not os.path.islink(os.path.join(path, name)):
				os.chmod(os.path.join(path, name), 0o700)


@no_permissions_as_root
@pytest.mark.parametrize('made, modes', [
	(['a/locked/'], [('a/locked', 0o600)]),
	(['a/locked/'], [('a/locked', 0o000)]),
	(['a/locked/f'], [('a/locked', 0o600)]),
	(['a/locked/f'], [('a/locked', 0o000)]),
	(['a/s/f', 'a/s/t/g'], [('a/s/t', 0o644), ('a/s', 0o644)]),
], ids=['empty-600', 'empty-000', 'full-600', 'full-000', 'chmod-R-644'])
def test_safe_a_directory_no_file_lands_in_does_not_stop_a_rerun(tmp_path, made, modes):
	# Nothing lands there, so what is in it cannot matter: every run goes as the first did, and the rest stays updated.
	for path in made:
		if path.endswith('/'):
			os.makedirs(tmp_path / path)
		else:
			write(tmp_path / path, 'F')
	for path, mode in modes:
		os.chmod(tmp_path / path, mode)
	codes = []
	try:
		for number in range(1, 4):
			write(tmp_path / 'a/ok', 'K' * number)
			rc, output = run(['a/', '-d', 'out/'], tmp_path)
			codes.append(rc)
			assert rc != 213 and (tmp_path / 'out/ok').read_text() == 'K' * number, output[-2000:]
		assert len(set(codes)) == 1
	finally:
		_unlock(tmp_path)


@no_permissions_as_root
@pytest.mark.parametrize('mode', [0o000, 0o100, 0o200, 0o300, 0o400, 0o500, 0o600], ids=oct)
@pytest.mark.parametrize('link, name', [('../b/x', 'a/y'), ('../b', 'a/y/x')], ids=['link', 'middle-link'])
def test_a_link_at_a_landing_is_replaced_at_every_mode(tmp_path, out_back, mode, link, name):
	# b/x is never written through out/y: it lands at out/x, and the move removes every source.
	write(tmp_path / 'a/k', 'K')
	write(tmp_path / name, 'C')
	write(tmp_path / 'b/x', 'B')
	os.makedirs(tmp_path / 'out')
	os.symlink(link, tmp_path / 'out/y')
	os.chmod(tmp_path / 'out', mode)
	rc, output = run(['a/', 'b/', '-d', 'out/', '-rf'], tmp_path)
	os.chmod(tmp_path / 'out', 0o700)
	assert rc == 0 and files(tmp_path) == {b'out/k': b'K', ('out/' + name[2:]).encode(): b'C', b'out/x': b'B'}, output[-2000:]


@no_permissions_as_root
def test_one_source_over_a_link_in_a_directory_that_cannot_be_listed_replaces_it(tmp_path, out_back):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'a/y', 'C')
	os.makedirs(tmp_path / 'out')
	os.symlink('../a/x', tmp_path / 'out/y')
	os.chmod(tmp_path / 'out', 0o300)
	rc, output = run(['a/', '-d', 'out/', '-rf'], tmp_path)
	os.chmod(tmp_path / 'out', 0o700)
	assert rc == 0 and files(tmp_path) == {b'out/x': b'A', b'out/y': b'C'}, output[-2000:]


def _a_big_directory(root, entries):
	os.makedirs(root)
	for number in range(entries):
		os.close(os.open(os.path.join(str(root), f'e{number}'), os.O_CREAT | os.O_WRONLY))


def test_safe_a_link_in_a_big_directory_is_replaced(tmp_path):
	_a_big_directory(tmp_path / 'out', 10100)
	write(tmp_path / 'a/y', 'A')
	write(tmp_path / 'b/x', 'B')
	os.symlink('../b/x', tmp_path / 'out/y')
	rc, output = run(['a/', 'b/', '-d', 'out/', '-rf'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/y').read_text() == 'A' and (tmp_path / 'out/x').read_text() == 'B', output[-2000:]
	assert not os.path.islink(tmp_path / 'out/y') and not (tmp_path / 'a/y').exists() and not (tmp_path / 'b/x').exists()


def test_one_source_over_a_link_in_a_big_directory_replaces_it(tmp_path):
	_a_big_directory(tmp_path / 'out', 10100)
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'a/y', 'C')
	os.symlink('../a/x', tmp_path / 'out/y')
	rc, output = run(['a/', '-d', 'out/', '-rf'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/x').read_text() == 'A' and (tmp_path / 'out/y').read_text() == 'C', output[-2000:]


def test_safe_a_run_past_the_listing_limit_copies(tmp_path):
	_a_big_directory(tmp_path / 'out', 10100)
	write(tmp_path / 'a/y', 'A')
	write(tmp_path / 'b/x', 'B')
	rc, output = run(['a/', 'b/', '-d', 'out/', '-rf'], tmp_path)
	assert rc == 0, output[-2000:]
	assert (tmp_path / 'out/y').read_text() == 'A' and (tmp_path / 'out/x').read_text() == 'B'


def test_one_file_into_a_big_directory_reads_none_of_it(hpcp_mod, reset_hpcp_globals, tmp_path, monkeypatch):
	_a_big_directory(tmp_path / 'out', 20000)
	write(tmp_path / 'f', 'F')
	read = []
	real_scandir = os.scandir

	class Counted:
		def __init__(self, path):
			self.entries = real_scandir(path)
		def __enter__(self):
			return self
		def __exit__(self, *args):
			self.entries.close()
		def __iter__(self):
			for entry in self.entries:
				read.append(entry.name)
				yield entry

	monkeypatch.setattr(os, 'scandir', Counted)
	monkeypatch.chdir(tmp_path)
	places = hpcp_mod._RealPlaces()
	assert places.landing(str(tmp_path / 'out'), str(tmp_path / 'out/f')) == str(tmp_path / 'out/f')
	# 9.84 read up to 10,001 entries for links; nothing below a destination is followed now.
	assert read == []


def test_two_paths_of_one_directory_are_one_place(hpcp_mod, tmp_path, monkeypatch):
	# What a bind mount or a casefolded name shows: the same directory by another name.
	os.makedirs(tmp_path / 'one')
	os.makedirs(tmp_path / 'two')
	real_lstat = os.lstat
	seen = real_lstat(tmp_path / 'one')

	def lstat(path, **kwargs):
		found = real_lstat(path, **kwargs)
		if os.path.basename(str(path)) != 'two':
			return found
		return os.stat_result(found[:1] + (seen.st_ino, seen.st_dev) + found[3:])

	monkeypatch.setattr(os, 'lstat', lstat)
	places = hpcp_mod._RealPlaces()
	assert places.directory(str(tmp_path / 'one')) == places.directory(str(tmp_path / 'two'))
	assert places.place(str(tmp_path / 'two/x')) == str(tmp_path / 'one/x')


# ---- a failed copy takes only what it changed ----


@no_permissions_as_root
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'content-only'])
@pytest.mark.parametrize('source', ['a/', 'a/x'], ids=['directory', 'file'])
def test_a_source_that_cannot_be_read_leaves_the_destination_alone(tmp_path, source, flags):
	write(tmp_path / 'a/x', 'new and longer')
	write(tmp_path / 'out/x', 'good')
	os.chmod(tmp_path / 'a/x', 0o000)
	try:
		rc, output = run([source, '-d', 'out/'] + flags, tmp_path)
	finally:
		os.chmod(tmp_path / 'a/x', 0o600)
	assert rc != 0 and (tmp_path / 'out/x').read_text() == 'good', output[-2000:]


@no_permissions_as_root
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'content-only'])
def test_a_source_that_cannot_be_read_leaves_a_hard_linked_destination_alone(tmp_path, flags):
	write(tmp_path / 'a/x', 'new and longer')
	write(tmp_path / 'out/x', 'good')
	os.link(tmp_path / 'out/x', tmp_path / 'other')
	os.chmod(tmp_path / 'a/x', 0o000)
	try:
		rc, output = run(['a/', '-d', 'out/'] + flags, tmp_path)
	finally:
		os.chmod(tmp_path / 'a/x', 0o600)
	assert rc != 0 and (tmp_path / 'out/x').read_text() == 'good', output[-2000:]


def _cp_writing_a_part(hpcp_mod, monkeypatch, fails):
	"""A cp that dies part way through its write to each path in fails, to the file held open at one (a first copy, a
	rewrite in place and the beside route's new file give cp /proc/self/fd/N, macOS /dev/fd/N: held_target names it), or to a
	temporary name beside one, and works elsewhere."""
	real = hpcp_mod.run_command_in_multicmd_with_path_check
	beside = {os.path.dirname(path) for path in fails}
	def cp(command, *args, **kwargs):
		target = held_target(command[-1])
		if target in fails or (os.path.basename(target).startswith('.hpcp_tmp_') and os.path.dirname(target) in beside):
			with open(command[-1], 'w') as target:
				target.write('par')
			raise RuntimeError('cp: write error: No space left on device')
		return real(command, *args, **kwargs)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', cp)


@pytest.mark.usefixtures('by_cp')
def test_a_cp_that_wrote_nothing_leaves_the_destination_alone(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	write(tmp_path / 'a/x', 'new and longer')
	write(tmp_path / 'out/x', 'good')
	def cp(*args, **kwargs):
		raise RuntimeError('cp: Too many open files')
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', cp)
	hpcp_mod.copy_file(str(tmp_path / 'a/x'), [str(tmp_path / 'out/x')])
	assert (tmp_path / 'out/x').read_text() == 'good'


@pytest.mark.parametrize('route', ['default', 'write-beside'])
@pytest.mark.parametrize('there', [None, 'old content'], ids=['new', 'over-a-file'])
@pytest.mark.usefixtures('by_cp')
def test_a_part_of_a_copy_goes_before_the_next_destination(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, there, route):
	write(tmp_path / 'a/x', 'the whole file')
	first, second = str(tmp_path / 'one/x'), str(tmp_path / 'two/x')
	os.makedirs(tmp_path / 'two')
	if there:
		write(tmp_path / 'one/x', there)
	monkeypatch.setattr(hpcp_mod, 'WRITE_BESIDE', route == 'write-beside')
	_cp_writing_a_part(hpcp_mod, monkeypatch, [first])
	hpcp_mod.copy_file(str(tmp_path / 'a/x'), [first, second])
	# Written in place (9.84, and 9.86 by default), the part goes with the old file it tore; under -wb the old file is never
	# written into: its copy went beside it, and that part is gone.
	kept = there and route == 'write-beside'
	assert (open(first).read() == there if kept else not os.path.exists(first)) and (tmp_path / 'two/x').read_text() == 'the whole file'
	assert not [name for name in os.listdir(str(tmp_path / 'one')) if name.startswith('.hpcp_tmp_')] if there else True


@pytest.mark.usefixtures('by_cp')
def test_a_part_of_a_copy_goes_when_no_destination_takes_it(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	write(tmp_path / 'a/x', 'the whole file')
	first, second = str(tmp_path / 'one/x'), str(tmp_path / 'two/x')
	_cp_writing_a_part(hpcp_mod, monkeypatch, [first, second])
	hpcp_mod.copy_file(str(tmp_path / 'a/x'), [first, second])
	assert not os.path.exists(first) and not os.path.exists(second)


@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'content-only'])
def test_a_link_loop_at_a_landing_ends_without_a_traceback(tmp_path, flags):
	# cp 8.22 (EL7) fails with ELOOP where a newer one replaces the link; either way nothing is lost and no traceback shows.
	write(tmp_path / 'a/x', 'A')
	os.makedirs(tmp_path / 'out')
	os.symlink('x', tmp_path / 'out/x')
	rc, output = run(['a/', '-d', 'out/'] + flags, tmp_path)
	assert b'Traceback' not in output, output[-2000:]
	assert (tmp_path / 'a/x').read_text() == 'A'


@pytest.mark.usefixtures('by_cp')
def test_a_cp_that_fails_says_so_in_lines_and_shows_no_traceback(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	write(tmp_path / 'a/x', 'A')
	def cp(*args, **kwargs):
		raise RuntimeError('cp: cannot create regular file: Too many levels of symbolic links')
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', cp)
	assert hpcp_mod.copy_file(str(tmp_path / 'a/x'), [str(tmp_path / 'out/x')])[0] == 0
	captured = capsys.readouterr()
	assert 'Copy failed' in captured.err and 'Too many levels' in captured.err
	assert 'Traceback' not in captured.out + captured.err


@pytest.mark.parametrize('error, verbose, traceback_shown', [
	(OSError(5, 'Input/output error', 'a/x'), False, False),
	(OSError(5, 'Input/output error', 'a/x'), True, True),
	(TypeError('a bug'), False, True),
], ids=['an OSError is one line', 'an OSError under -v has its traceback', 'anything else keeps its traceback'])
def test_a_copy_that_crashes_shows_a_traceback_only_for_what_is_not_an_oserror_or_under_verbose(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, error, verbose, traceback_shown):
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'out/x', 'A')
	def identical(*args, **kwargs):
		raise error
	monkeypatch.setattr(hpcp_mod, 'is_file_identical', identical)
	assert hpcp_mod.copy_file(str(tmp_path / 'a/x'), [str(tmp_path / 'out/x')], verbose=verbose)[0] == 0
	captured = capsys.readouterr()
	assert 'Copy process crashed' in captured.err
	assert ('Traceback' in captured.out) == traceback_shown


@no_permissions_as_root
@pytest.mark.parametrize('flags', [[], ['-rf']], ids=['copy', 'move'])
@pytest.mark.parametrize('through_a_link', [False, True], ids=['hard-link', 'link-to-a-hard-link'])
def test_content_only_never_writes_through_a_hard_link_it_could_not_leave(tmp_path, out_back, through_a_link, flags):
	# A read-only destination directory: the name cannot go, so that file fails; no retry may open the inode behind it.
	write(tmp_path / 'a/x', 'X' * 5000)
	write(tmp_path / 'a/y', 'Y' * 3000)
	os.makedirs(tmp_path / 'out')
	if through_a_link:
		os.makedirs(tmp_path / 't')
		os.link(tmp_path / 'a/y', tmp_path / 't/h')
		os.symlink('../t/h', tmp_path / 'out/x')
	else:
		os.link(tmp_path / 'a/y', tmp_path / 'out/x')
	os.chmod(tmp_path / 'out', 0o555)
	rc, output = run(['a/', '-d', 'out/', '-co'] + flags, tmp_path)
	os.chmod(tmp_path / 'out', 0o700)
	assert rc != 0 and (tmp_path / 'a/y').read_text() == 'Y' * 3000 and (tmp_path / 'a/x').read_text() == 'X' * 5000, output[-2000:]


def test_a_source_the_real_uid_cannot_read_is_still_copied_when_it_opens(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# A backup service with CAP_DAC_READ_SEARCH, a setuid wrapper: access() answers for the real uid, cp runs with more.
	write(tmp_path / 'a/x', 'new')
	monkeypatch.setattr(os, 'access', lambda *args, **kwargs: False)
	hpcp_mod.copy_file(str(tmp_path / 'a/x'), [str(tmp_path / 'out/x')])
	assert (tmp_path / 'out/x').read_text() == 'new'


def test_a_source_that_does_not_open_gets_no_cp(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	write(tmp_path / 'a/x', 'new and longer')
	write(tmp_path / 'out/x', 'good')
	real_open, source = os.open, str(tmp_path / 'a/x')
	def refusing(path, *args, **kwargs):
		if path == source:
			raise PermissionError(13, 'Permission denied', path)
		return real_open(path, *args, **kwargs)
	ran = []
	monkeypatch.setattr(os, 'open', refusing)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda *args, **kwargs: ran.append(args))
	hpcp_mod.copy_file(source, [str(tmp_path / 'out/x')])
	assert not ran and (tmp_path / 'out/x').read_text() == 'good'


def _setpriv_has_ambient_caps():
	# util-linux 2.23 (EL7) has no --ambient-caps
	try:
		return b'--ambient-caps' in subprocess.run(['setpriv', '--help'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT).stdout
	except OSError:
		return False


@pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0 or not shutil.which('setpriv') or not _setpriv_has_ambient_caps(),
	reason='needs root to hand out a capability, and a setpriv that has --ambient-caps')
def test_a_service_with_read_capability_copies_what_it_cannot_read_by_mode(tmp_path):
	write(tmp_path / 'a/x', 'X')
	os.chmod(tmp_path / 'a/x', 0o000)
	os.makedirs(tmp_path / 'out')
	os.chown(tmp_path / 'out', 65534, 65534)
	task = subprocess.run(['setpriv', '--reuid=65534', '--regid=65534', '--clear-groups', '--inh-caps=+dac_read_search', '--ambient-caps=+dac_read_search',
		sys.executable, HPCP, 'a/', '-d', 'out/'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(tmp_path), env=dict(os.environ, HOME='/tmp'),
		stdin=subprocess.DEVNULL, timeout=120)
	assert task.returncode == 0 and (tmp_path / 'out/x').exists(), task.stdout[-2000:]


@no_permissions_as_root
@pytest.mark.parametrize('mode', [0o000, 0o644], ids=oct)
def test_a_fifo_is_no_read_so_its_mode_stops_nothing(tmp_path, mode):
	# cp -a makes a new one, reading nothing. And asking must not hang on it: no writer is coming.
	# The exit is 0 for both modes since 9.85: a FIFO the operator names is a source, copied as cp -a copies it (9.80 to 9.84
	# made the node and exited 200, "Source path type error").
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p', mode)
	task = subprocess.run([sys.executable, HPCP, 'a/p', '-d', 'out/'], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
		cwd=str(tmp_path), timeout=60, start_new_session=True)
	assert stat.S_ISFIFO(os.lstat(tmp_path / 'out/p').st_mode) and task.returncode == 0, task.stdout[-2000:]


_FIFO_WRITER = 'import os, sys; print("ready", flush=True); os.write(os.open(sys.argv[1], os.O_WRONLY), b"x")'


def test_a_fifo_with_a_waiting_writer_is_not_disturbed_by_being_named(tmp_path):
	# Opening it to ask wakes the writer, and its write then fails with a broken pipe where it waited before.
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	writer = subprocess.Popen([sys.executable, '-c', _FIFO_WRITER, str(tmp_path / 'a/p')], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
	try:
		assert writer.stdout.readline() == b'ready\n'
		time.sleep(0.3)
		task = subprocess.run([sys.executable, HPCP, 'a/p', '-d', 'out/'], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
			cwd=str(tmp_path), timeout=60, start_new_session=True)
		assert stat.S_ISFIFO(os.lstat(tmp_path / 'out/p').st_mode) and task.returncode == 0, task.stdout[-2000:]
		with pytest.raises(subprocess.TimeoutExpired):
			writer.wait(timeout=1)
	finally:
		writer.kill()
		writer.wait()
		writer.stdout.close()


def _run_bounded(args, cwd, stdin=b'', seconds=30):
	"""The CLI with a limit: a run that hangs fails the test, its whole process group killed, instead of stalling the suite."""
	task = subprocess.Popen([sys.executable, HPCP] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
		cwd=str(cwd), start_new_session=True)
	try:
		output = task.communicate(stdin, timeout=seconds)[0]
	except subprocess.TimeoutExpired:
		os.killpg(task.pid, signal.SIGKILL)
		task.communicate()
		pytest.fail('hung on a rerun: ' + ' '.join(args))
	return task.returncode, output


def test_a_named_fifo_run_twice_ends_both_times(tmp_path):
	# The identical-file check hashed it: both sizes 0, mtimes alike, and opening a FIFO waits for a writer.
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	for attempt in range(2):
		rc, output = _run_bounded(['a/p', '-d', 'out/'], tmp_path, seconds=30)
		assert rc == 0 and stat.S_ISFIFO(os.lstat(tmp_path / 'out/p').st_mode), (attempt, rc, output[-2000:])


def test_a_list_holding_a_fifo_run_twice_ends_both_times(tmp_path):
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	write(tmp_path / 'a/f', 'F')
	for attempt in range(2):
		rc, output = _run_bounded(['-d', 'out/'], tmp_path, stdin=b'a/p\na/f\n')
		assert rc == 0 and stat.S_ISFIFO(os.lstat(tmp_path / 'out/a/p').st_mode) and (tmp_path / 'out/a/f').read_text() == 'F', (attempt, rc, output[-2000:])


def test_a_move_of_a_list_holding_a_fifo_moves_it_on_a_rerun(tmp_path):
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	write(tmp_path / 'a/f', 'F')
	_run_bounded(['-d', 'out/'], tmp_path, stdin=b'a/p\na/f\n')
	rc, output = _run_bounded(['-d', 'out/', '-rf'], tmp_path, stdin=b'a/p\na/f\n')
	# 9.85: a named FIFO is a source, and the move takes it (9.80 to 9.84: 212, every source kept).
	assert rc == 0 and not os.path.lexists(tmp_path / 'a/p') and not (tmp_path / 'a/f').exists(), (rc, output[-2000:])
	assert stat.S_ISFIFO(os.lstat(tmp_path / 'out/a/p').st_mode) and (tmp_path / 'out/a/f').read_text() == 'F'


@pytest.mark.parametrize('fifo_is', ['source', 'destination'])
def test_a_fifo_is_never_hashed_to_find_it_identical(tmp_path, hpcp_mod, monkeypatch, fifo_is):
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	write(tmp_path / 'a/f', '')
	os.utime(tmp_path / 'a/f', ns=(os.lstat(tmp_path / 'a/p').st_atime_ns, os.lstat(tmp_path / 'a/p').st_mtime_ns))
	def no_hash(*args, **kwargs):
		raise AssertionError('opened to hash: %r' % (args,))
	monkeypatch.setattr(hpcp_mod, '_same_from', no_hash)
	pair = (str(tmp_path / 'a/p'), str(tmp_path / 'a/f'))
	assert hpcp_mod.is_file_identical(*(pair if fifo_is == 'source' else pair[::-1]), 0) is False


def test_two_fifos_are_identical_without_a_hash(tmp_path, hpcp_mod, monkeypatch):
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	os.mkfifo(tmp_path / 'a/q')
	os.utime(tmp_path / 'a/q', ns=(os.lstat(tmp_path / 'a/p').st_atime_ns, os.lstat(tmp_path / 'a/p').st_mtime_ns))
	def no_hash(*args, **kwargs):
		raise AssertionError('opened to hash: %r' % (args,))
	monkeypatch.setattr(hpcp_mod, '_same_from', no_hash)
	assert hpcp_mod.is_file_identical(str(tmp_path / 'a/p'), str(tmp_path / 'a/q'), 0) is True


needs_root = pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() != 0, reason='needs root to make a device node')


def _device_node(path, minor, like):
	"""A character device (1, minor) at path with the times of like."""
	os.mknod(path, 0o600 | stat.S_IFCHR, os.makedev(1, minor))
	st = os.lstat(like)
	os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


@needs_root
def test_two_nodes_for_one_device_are_identical_and_for_another_are_not(tmp_path, hpcp_mod, monkeypatch):
	def no_hash(*args, **kwargs):
		raise AssertionError('opened to hash: %r' % (args,))
	monkeypatch.setattr(hpcp_mod, '_same_from', no_hash)
	_device_node(str(tmp_path / 'null'), 3, str(tmp_path))
	_device_node(str(tmp_path / 'null2'), 3, str(tmp_path / 'null'))
	_device_node(str(tmp_path / 'zero'), 5, str(tmp_path / 'null'))
	assert hpcp_mod.is_file_identical(str(tmp_path / 'null'), str(tmp_path / 'null2'), 0) is True
	assert hpcp_mod.is_file_identical(str(tmp_path / 'null'), str(tmp_path / 'zero'), 0) is False


@pytest.mark.parametrize('kind', ['fifo', pytest.param('device', marks=needs_root)])
def test_content_only_leaves_a_matching_pair_of_nodes_to_no_cp(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, kind):
	# cp -f reads a node to its end and writes it through the one at the destination: a device, the disk behind it.
	os.makedirs(tmp_path / 'a')
	os.makedirs(tmp_path / 'out')
	if kind == 'fifo':
		os.mkfifo(tmp_path / 'a/n')
		os.mkfifo(tmp_path / 'out/n')
		os.utime(tmp_path / 'out/n', ns=(os.lstat(tmp_path / 'a/n').st_atime_ns, os.lstat(tmp_path / 'a/n').st_mtime_ns))
	else:
		_device_node(str(tmp_path / 'a/n'), 3, str(tmp_path))
		_device_node(str(tmp_path / 'out/n'), 3, str(tmp_path / 'a/n'))
	before = os.lstat(tmp_path / 'out/n')
	ran = []
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda *args, **kwargs: ran.append(args))
	hpcp_mod.CONTENT_ONLY = True
	hpcp_mod.copy_file(str(tmp_path / 'a/n'), [str(tmp_path / 'out/n')])
	after = os.lstat(tmp_path / 'out/n')
	assert not ran and (after.st_ino, after.st_mode, after.st_mtime_ns) == (before.st_ino, before.st_mode, before.st_mtime_ns)


def test_a_content_only_rerun_over_the_fifo_a_plain_run_made_ends(tmp_path):
	# cp -f onto the FIFO it made reads it, and waits for a writer.
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	for flags in ([], ['-co']):
		rc, output = _run_bounded(['a/p', '-d', 'out/'] + flags, tmp_path)
		assert rc == 0 and stat.S_ISFIFO(os.lstat(tmp_path / 'out/p').st_mode), (flags, rc, output[-2000:])


def test_a_content_only_first_run_makes_the_fifo_without_opening_it(tmp_path):
	# cp -f read the source FIFO and waited for a writer that never comes, on 9.80 as well. Exit 0 since 9.85 (200 before).
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	rc, output = _run_bounded(['a/p', '-d', 'out/', '-co'], tmp_path, seconds=15)
	assert rc == 0 and stat.S_ISFIFO(os.lstat(tmp_path / 'out/p').st_mode), (rc, output[-2000:])


def test_a_content_only_fifo_over_a_hard_linked_file_takes_the_name_and_ends(tmp_path):
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	write(tmp_path / 'out/p', 'old')
	os.link(tmp_path / 'out/p', tmp_path / 'other')
	rc, output = _run_bounded(['a/p', '-d', 'out/', '-co'], tmp_path, seconds=15)
	assert rc == 0 and stat.S_ISFIFO(os.lstat(tmp_path / 'out/p').st_mode), (rc, output[-2000:])
	assert (tmp_path / 'other').read_text() == 'old'


def test_a_content_only_fifo_with_a_waiting_writer_is_not_disturbed(tmp_path):
	os.makedirs(tmp_path / 'a')
	os.mkfifo(tmp_path / 'a/p')
	writer = subprocess.Popen([sys.executable, '-c', _FIFO_WRITER, str(tmp_path / 'a/p')], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
	try:
		assert writer.stdout.readline() == b'ready\n'
		time.sleep(0.3)
		rc, output = _run_bounded(['a/p', '-d', 'out/', '-co'], tmp_path, seconds=15)
		assert rc == 0 and stat.S_ISFIFO(os.lstat(tmp_path / 'out/p').st_mode), (rc, output[-2000:])
		with pytest.raises(subprocess.TimeoutExpired):
			writer.wait(timeout=1)
	finally:
		writer.kill()
		writer.wait()
		writer.stdout.close()


@pytest.mark.parametrize('content_only, kind, flags', [(True, 'file', '-f'), (True, 'fifo', '-af'), (False, 'file', '-af'), (False, 'fifo', '-af')],
	ids=['co-file', 'co-fifo', 'plain-file', 'plain-fifo'])
@pytest.mark.usefixtures('by_cp')
def test_only_a_regular_file_goes_through_cp_f_on_every_attempt(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, content_only, kind, flags):
	os.makedirs(tmp_path / 'a')
	if kind == 'fifo':
		os.mkfifo(tmp_path / 'a/n')
	else:
		write(tmp_path / 'a/n', 'N')
	ran = []
	def cp_fails(command, *args, **kwargs):
		ran.append(command)
		raise RuntimeError('no')
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', cp_fails)
	hpcp_mod.CONTENT_ONLY = content_only
	hpcp_mod.copy_file(str(tmp_path / 'a/n'), [str(tmp_path / 'out/n')])
	if content_only and kind == 'file' and sys.platform == 'darwin':
		flags += 'X'  # 9.98: macOS's cp copies no xattr but the quarantine mark; hpcp gives the content's (test_998_co.py)
	if not content_only and kind == 'file' and hpcp_mod._PATH_FDS and hpcp_mod._held_route():
		flags += 'L'  # 10.06: cp gets the descriptor hpcp holds the source by, which it follows
	assert len(ran) >= 2 and {command[1] for command in ran} == {flags}, ran


def test_a_source_that_is_gone_is_left_to_cp_under_content_only(tmp_path, hpcp_mod, reset_hpcp_globals):
	hpcp_mod.CONTENT_ONLY = True
	assert hpcp_mod._cp_flags(str(tmp_path / 'nosuch')) == '-f'


@needs_root
@pytest.mark.parametrize('matching_mtime', [True, False], ids=['same-mtime', 'other-mtime'])
def test_content_only_makes_the_device_node_and_never_reads_the_source(tmp_path, matching_mtime):
	# 9.85: a device the operator names is a source, exit 0 (200 before: 'Source path type error').
	# cp -f read /dev/zero's number to no end and wrote it through out/n. A read of a real disk ends, but writes the other disk.
	os.makedirs(tmp_path / 'a')
	os.makedirs(tmp_path / 'out')
	_device_node(str(tmp_path / 'a/n'), 5, str(tmp_path))
	_device_node(str(tmp_path / 'out/n'), 3, str(tmp_path / 'a/n'))
	if not matching_mtime:
		os.utime(tmp_path / 'out/n', (1, 1))
	rc, output = _run_bounded(['a/n', '-d', 'out/', '-co'], tmp_path, seconds=15)
	st = os.lstat(tmp_path / 'out/n')
	assert rc == 0 and stat.S_ISCHR(st.st_mode) and st.st_rdev == os.makedev(1, 5), (rc, output[-2000:])


@needs_root
def test_content_only_first_run_makes_the_device_node_and_a_rerun_leaves_it(tmp_path):
	# 9.85: a device the operator names is a source, exit 0 (200 before: 'Source path type error').
	os.makedirs(tmp_path / 'a')
	_device_node(str(tmp_path / 'a/n'), 5, str(tmp_path))
	inodes = set()
	for attempt in range(2):
		rc, output = _run_bounded(['a/n', '-d', 'out/', '-co'], tmp_path, seconds=15)
		st = os.lstat(tmp_path / 'out/n')
		assert rc == 0 and stat.S_ISCHR(st.st_mode) and st.st_rdev == os.makedev(1, 5), (attempt, rc, output[-2000:])
		inodes.add(st.st_ino)
	assert len(inodes) == 1


_DEVICE_FLAGS = [[], ['-co'], ['-rf'], ['-co', '-rf'], ['-nb'], ['-co', '-s']]


@needs_root
@pytest.mark.parametrize('flags', _DEVICE_FLAGS, ids=' '.join)
@pytest.mark.parametrize('kind', ['device', 'fifo'])
def test_a_device_the_destination_names_is_never_unlinked(tmp_path, flags, kind):
	# cp -a unlinks what is there for a node, so `hpcp /dev/sda -d /dev/sdb` took /dev/sdb's name.
	os.makedirs(tmp_path / 'a')
	if kind == 'fifo':
		os.mkfifo(tmp_path / 'a/n')
	else:
		_device_node(str(tmp_path / 'a/n'), 5, str(tmp_path))
	_device_node(str(tmp_path / 'bare'), 3, str(tmp_path / 'a/n'))
	before = os.lstat(tmp_path / 'bare')
	rc, output = _run_bounded(['a/n', '-d', 'bare'] + flags, tmp_path, seconds=15)
	after = os.lstat(tmp_path / 'bare')
	assert (after.st_ino, after.st_mode, after.st_rdev) == (before.st_ino, before.st_mode, before.st_rdev), output[-2000:]
	assert rc == 213 and b'Destination clash' in output, (rc, output[-2000:])
	assert os.path.lexists(tmp_path / 'a/n')


@needs_root
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'co'])
def test_a_device_with_another_name_keeps_this_name_when_the_destination_names_it(tmp_path, flags):
	# Under -co _leave_hard_links, under -a cp itself, would take a name with others away first.
	write(tmp_path / 'a/f', 'F')
	_device_node(str(tmp_path / 'bare'), 3, str(tmp_path))
	os.link(tmp_path / 'bare', tmp_path / 'other')
	before = os.lstat(tmp_path / 'bare')
	rc, output = _run_bounded(['a/f', '-d', 'bare'] + flags, tmp_path, seconds=15)
	after = os.lstat(tmp_path / 'bare')
	assert rc == 213 and (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode), (rc, output[-2000:])


@needs_root
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'co'])
def test_a_failed_write_through_a_device_the_destination_names_leaves_the_node(tmp_path, flags):
	# /dev/full: cp fails with ENOSPC, and the cleanup of a failed copy must see that the node is what was there.
	write(tmp_path / 'a/f', 'F')
	os.mknod(tmp_path / 'bare', 0o600 | stat.S_IFCHR, os.makedev(1, 7))
	before = os.lstat(tmp_path / 'bare')
	rc, output = _run_bounded(['a/f', '-d', 'bare'] + flags, tmp_path, seconds=30)
	after = os.lstat(tmp_path / 'bare')
	assert rc != 0 and (after.st_ino, after.st_rdev) == (before.st_ino, before.st_rdev), (rc, output[-2000:])
	assert (tmp_path / 'a/f').read_text() == 'F'


@needs_root
@pytest.mark.parametrize('where', ['named', 'tree'])
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'co'])
def test_a_regular_file_onto_a_device_node_named_writes_through_and_in_a_tree_is_replaced(tmp_path, flags, where):
	# Named with -d: written through as cp does, the node kept as it was (cp -f; cp -a gives it the source's mode). In a tree
	# (since 9.85): replaced by the file, never opened (9.84 wrote the file into the device).
	write(tmp_path / 'a/f', 'F')
	os.chmod(tmp_path / 'a/f', 0o640)
	os.makedirs(tmp_path / 'out')
	node = tmp_path / ('bare' if where == 'named' else 'out/f')
	_device_node(str(node), 3, str(tmp_path))
	os.utime(node, (1, 1))
	before = os.lstat(node)
	rc, output = _run_bounded(['a/f', '-d', str(node) if where == 'named' else 'out/'] + flags, tmp_path, seconds=30)
	after = os.lstat(node)
	if where == 'tree':
		assert rc == 0 and stat.S_ISREG(after.st_mode) and node.read_text() == 'F', (rc, output[-2000:])
		return
	assert rc == 0 and (after.st_ino, after.st_rdev) == (before.st_ino, before.st_rdev) and stat.S_ISCHR(after.st_mode), (rc, output[-2000:])
	if flags:
		assert (after.st_mode, after.st_mtime_ns) == (before.st_mode, before.st_mtime_ns)


def _cannot_make_a_node(tmp_path):
	"""True when this user may not make a device node (not root): the case cp -a unlinks the old file for."""
	probe = str(tmp_path / 'probe-node')
	try:
		os.mknod(probe, 0o600 | stat.S_IFCHR, os.makedev(1, 3))
	except OSError:
		return True
	os.unlink(probe)
	return False


@pytest.mark.skipif(not os.path.exists('/dev/null'), reason='needs /dev/null as a device source')
@pytest.mark.parametrize('flags', [[], ['-co'], ['-nb']], ids=['plain', 'co', 'nb'])
@pytest.mark.parametrize('how', ['arg', 'list'])
def test_a_device_source_a_user_cannot_make_keeps_the_old_file(tmp_path, flags, how):
	# cp -a unlinks the old file, then its mknod fails (not root): the old file was gone and nothing took its place.
	if not _cannot_make_a_node(tmp_path):
		pytest.skip('this user can make a device node: the failure needs a user who cannot')
	landing = b'null' if how == 'arg' else b'dev/null'
	write(os.path.join(os.fsencode(str(tmp_path)), b'out', landing), 'old')
	rc, output = _run_bounded(['/dev/null', '-d', 'out/'] + flags, tmp_path, seconds=30) if how == 'arg' else \
		_run_bounded(['-sfl', '-', '-d', 'out/'] + flags, tmp_path, stdin=b'/dev/null\n', seconds=30)
	assert files(tmp_path / 'out') == {landing: b'old'} and rc != 0, (rc, output[-2000:])


@pytest.mark.skipif(not os.path.exists('/dev/null'), reason='needs /dev/null as a device source')
def test_a_device_source_a_user_cannot_make_keeps_the_old_file_of_every_destination(tmp_path):
	if not _cannot_make_a_node(tmp_path):
		pytest.skip('this user can make a device node: the failure needs a user who cannot')
	write(tmp_path / 'out/null', 'old')
	rc, output = _run_bounded(['/dev/null', '-d', 'out/', '-d', 'o2/'], tmp_path, seconds=30)
	assert (tmp_path / 'out/null').read_text() == 'old' and not os.path.lexists(tmp_path / 'o2/null'), (rc, output[-2000:])


@pytest.mark.skipif(not os.path.exists('/dev/null'), reason='needs /dev/null as a device source')
def test_a_node_the_user_cannot_make_is_asked_by_making_one_beside_the_old_file(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# Also as root: mknod is made to answer PermissionError, and no cp may run.
	write(tmp_path / 'out/null', 'old')
	asked = []
	def refuse(path, *args, **kwargs):
		asked.append(path)
		raise PermissionError(1, 'Operation not permitted')
	monkeypatch.setattr(hpcp_mod.os, 'mknod', refuse)
	ran = []
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', lambda *args, **kwargs: ran.append(args))
	assert hpcp_mod._can_make_node('/dev/null', [str(tmp_path / 'out/null')]) is False
	assert len(asked) == 1 and os.path.dirname(asked[0]) == str(tmp_path / 'out') and not os.path.exists(asked[0])
	hpcp_mod.copy_file('/dev/null', [str(tmp_path / 'out/null')])
	assert not ran and (tmp_path / 'out/null').read_text() == 'old' and os.listdir(str(tmp_path / 'out')) == ['null']
	assert any('cannot make a device node' in error for error in hpcp_mod.ERRORS)


@pytest.mark.skipif(not os.path.exists('/dev/null'), reason='needs /dev/null as a device source')
def test_the_probe_node_is_removed_and_nothing_is_made_when_nothing_is_at_risk(tmp_path, hpcp_mod, monkeypatch):
	write(tmp_path / 'out/null', 'old')
	write(tmp_path / 'f', 'regular')
	made = []
	def make(path, mode, device):
		made.append((path, stat.S_IFMT(mode), device))
		open(path, 'w').close()
	monkeypatch.setattr(hpcp_mod.os, 'mknod', make)
	assert hpcp_mod._can_make_node('/dev/null', [str(tmp_path / 'out/null')]) is True
	assert hpcp_mod._can_make_node('/dev/null', [str(tmp_path / 'out/null')]) is True
	assert [m[1:] for m in made] == [(stat.S_IFCHR, os.stat('/dev/null').st_rdev)] * 2 and made[0][0] != made[1][0]
	assert os.listdir(str(tmp_path / 'out')) == ['null']
	del made[:]
	# nothing at the destination to lose, a source that is no device, a source that is gone, and an mknod that fails otherwise
	assert hpcp_mod._can_make_node('/dev/null', [str(tmp_path / 'out/none')]) is True
	assert hpcp_mod._can_make_node(str(tmp_path / 'f'), [str(tmp_path / 'out/null')]) is True
	assert hpcp_mod._can_make_node(str(tmp_path / 'gone'), [str(tmp_path / 'out/null')]) is True
	assert not made
	monkeypatch.setattr(hpcp_mod.os, 'mknod', lambda *args: (_ for _ in ()).throw(OSError(30, 'Read-only file system')))
	assert hpcp_mod._can_make_node('/dev/null', [str(tmp_path / 'out/null')]) is True
	# the old file of a second destination is as much at risk when the first one is not there yet
	monkeypatch.setattr(hpcp_mod.os, 'mknod', make)
	assert hpcp_mod._can_make_node('/dev/null', [str(tmp_path / 'new/null'), str(tmp_path / 'out/null')]) is True
	assert os.path.dirname(made[0][0]) == str(tmp_path / 'out')


@pytest.mark.skipif(not os.path.exists('/dev/null'), reason='needs /dev/null as a device source')
def test_every_existing_destination_is_asked_until_one_answers(tmp_path, hpcp_mod, monkeypatch):
	# A read-only mount answers EROFS, which is no answer: the next destination's directory may say EPERM (not root).
	write(tmp_path / 'ro/null', 'old')
	write(tmp_path / 'rw/null', 'old')
	asked = []
	def mknod(path, *args):
		asked.append(os.path.dirname(path))
		if os.path.dirname(path) == str(tmp_path / 'ro'):
			raise OSError(30, 'Read-only file system')
		raise PermissionError(1, 'Operation not permitted')
	monkeypatch.setattr(hpcp_mod.os, 'mknod', mknod)
	dests = [str(tmp_path / 'ro/null'), str(tmp_path / 'rw/null')]
	assert hpcp_mod._can_make_node('/dev/null', dests) is False
	assert asked == [str(tmp_path / 'ro'), str(tmp_path / 'rw')]
	# no directory answers: cp's to answer
	monkeypatch.setattr(hpcp_mod.os, 'mknod', lambda path, *args: (_ for _ in ()).throw(OSError(30, 'Read-only file system')))
	assert hpcp_mod._can_make_node('/dev/null', dests) is True


def _bare_and_source(tmp_path, source_minor=5):
	"""a/n a character device (1, source_minor); bare one at (1, 3), a name of its own; both with the same times."""
	write(tmp_path / 'a/keep', 'k')
	_device_node(str(tmp_path / 'a/n'), source_minor, str(tmp_path))
	_device_node(str(tmp_path / 'bare'), 3, str(tmp_path / 'a/n'))
	return os.lstat(tmp_path / 'bare')


def _same_node(path, before):
	after = os.lstat(path)
	return (after.st_ino, after.st_mode, after.st_rdev) == (before.st_ino, before.st_mode, before.st_rdev)


@needs_root
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'co'])
def test_a_link_to_a_device_is_the_device_and_is_not_replaced(tmp_path, flags):
	# /dev/disk/by-id/*, /dev/mapper/* and /dev/vg/lv are links: replacing one with the source's node sends a later write to the source.
	before = _bare_and_source(tmp_path)
	os.symlink('bare', tmp_path / 'lnk')
	rc, output = _run_bounded(['a/n', '-d', 'lnk'] + flags, tmp_path, seconds=30)
	assert rc == 213 and b'Destination clash: ' + str(tmp_path / 'lnk').encode() + b' is a device' in output, (rc, output[-2000:])
	assert os.path.islink(tmp_path / 'lnk') and os.readlink(tmp_path / 'lnk') == 'bare' and _same_node(tmp_path / 'bare', before)


@needs_root
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'co'])
def test_a_regular_file_onto_a_link_to_a_device_writes_through_as_before(tmp_path, flags):
	write(tmp_path / 'a/f', 'F')
	_device_node(str(tmp_path / 'bare'), 3, str(tmp_path / 'a/f'))
	os.symlink('bare', tmp_path / 'lnk')
	rc, output = _run_bounded(['a/f', '-d', 'lnk'] + flags, tmp_path, seconds=30)
	assert rc == 0 and os.path.islink(tmp_path / 'lnk') and stat.S_ISCHR(os.lstat(tmp_path / 'bare').st_mode), (rc, output[-2000:])


@needs_root
@pytest.mark.parametrize('order', ['dir-first', 'device-first'])
@pytest.mark.parametrize('flags', [[], ['-co'], ['-nb'], ['-co', '-s']], ids=' '.join)
def test_a_device_among_several_destinations_leaves_the_others_their_files(tmp_path, order, flags):
	# Several -d are spill-over: each file lands on one. The device is passed over with a note, the file goes where it can,
	# and the run ends as any other run of that source (0 for a named node since 9.85, as cp copies it), not in a clash.
	before = _bare_and_source(tmp_path)
	dests = ['-d', 'out/', '-d', 'bare'] if order == 'dir-first' else ['-d', 'bare', '-d', 'out/']
	rc, output = _run_bounded(['a/n'] + dests + flags, tmp_path, seconds=30)
	assert _same_node(tmp_path / 'bare', before), output[-2000:]
	assert stat.S_ISCHR(os.lstat(tmp_path / 'out/n').st_mode) and os.lstat(tmp_path / 'out/n').st_rdev == os.makedev(1, 5), (rc, output[-2000:])
	assert rc == 0 and b'Destination clash' not in output and b'leaving it out' in output, (rc, output[-2000:])


@needs_root
@pytest.mark.parametrize('order', ['dir-first', 'device-first'])
def test_a_regular_file_among_destinations_one_of_which_is_a_device_with_other_names(tmp_path, order):
	write(tmp_path / 'a/f', 'F')
	_device_node(str(tmp_path / 'bare'), 3, str(tmp_path / 'a/f'))
	os.link(tmp_path / 'bare', tmp_path / 'other')
	before = os.lstat(tmp_path / 'bare')
	dests = ['-d', 'out/', '-d', 'bare'] if order == 'dir-first' else ['-d', 'bare', '-d', 'out/']
	rc, output = _run_bounded(['a/f'] + dests, tmp_path, seconds=30)
	assert (tmp_path / 'out/f').read_text() == 'F' and _same_node(tmp_path / 'bare', before) and rc == 0, (rc, output[-2000:])
	assert b'Destination clash' not in output and b'leaving it out' in output, (rc, output[-2000:])


@needs_root
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'co'])
def test_a_move_with_no_destination_left_keeps_the_source(tmp_path, flags):
	before = _bare_and_source(tmp_path)
	rc, output = _run_bounded(['a/n', '-d', 'bare', '-rf'] + flags, tmp_path, seconds=30)
	assert rc == 213 and os.path.lexists(tmp_path / 'a/n') and _same_node(tmp_path / 'bare', before), (rc, output[-2000:])


@needs_root
def test_a_move_to_a_device_and_a_directory_completes_in_the_directory(tmp_path):
	# The file landed on the other destination, so the move is done: the source goes, the exit is 0.
	write(tmp_path / 'a/f', 'F')
	_device_node(str(tmp_path / 'bare'), 3, str(tmp_path / 'a/f'))
	os.link(tmp_path / 'bare', tmp_path / 'other')
	before = os.lstat(tmp_path / 'bare')
	rc, output = _run_bounded(['a/f', '-d', 'bare', '-d', 'out/', '-rf'], tmp_path, seconds=30)
	assert rc == 0 and (tmp_path / 'out/f').read_text() == 'F' and not os.path.lexists(tmp_path / 'a/f') and _same_node(tmp_path / 'bare', before), (rc, output[-2000:])


@needs_root
@pytest.mark.parametrize('order', ['dir-first', 'name-first'])
def test_a_landing_on_a_name_another_d_gives_is_named_too(tmp_path, order):
	# -d out/ -d out/n: the first lands on out/n, which the second names. One clash, printed once, and the node stays.
	write(tmp_path / 'a/keep', 'k')
	_device_node(str(tmp_path / 'a/n'), 5, str(tmp_path))
	os.makedirs(tmp_path / 'out')
	_device_node(str(tmp_path / 'out/n'), 3, str(tmp_path / 'a/n'))
	before = os.lstat(tmp_path / 'out/n')
	dests = ['-d', 'out/', '-d', 'out/n'] if order == 'dir-first' else ['-d', 'out/n', '-d', 'out/']
	rc, output = _run_bounded(['a/n'] + dests, tmp_path, seconds=30)
	assert rc == 213 and _same_node(tmp_path / 'out/n', before), (rc, output[-2000:])
	summary = [line for line in output.splitlines() if line.startswith(b'Error occurred: ')]
	assert len(summary) == 1 and summary[0].count(b'Destination clash: ') == 1, output[-2000:]


def test_an_excluded_source_gets_no_clash(tmp_path, hpcp_mod, monkeypatch, capsys):
	# Left out of the copy, so there is nothing to refuse or to note.
	write(tmp_path / 'a/f', 'F')
	write(tmp_path / 'out/f', 'old')
	monkeypatch.setattr(hpcp_mod, '_would_unlink_device', lambda src, dest: True)
	hpcp_mod._settle_destinations([str(tmp_path / 'a/f')], [str(tmp_path / 'out/f')], exclude=['*/a/f'])
	assert 'Destination clash' not in capsys.readouterr().err
	hpcp_mod._settle_destinations([str(tmp_path / 'a/f')], [str(tmp_path / 'out/f')])
	assert 'Destination clash' in capsys.readouterr().err


@needs_root
def test_the_refusal_says_what_fixes_it(tmp_path):
	_bare_and_source(tmp_path)
	rc, output = _run_bounded(['a/n', '-d', 'bare'], tmp_path, seconds=30)
	assert (b'Destination clash: ' + str(tmp_path / 'bare').encode() + b' is a device, and copying ' + str(tmp_path / 'a/n').encode()
		+ b' would replace it: not copying it. -dd clones a disk; remove the node to replace it') in output, output[-2000:]
	assert b'too long' not in output, output[-2000:]  # a job with no destination left is skipped, not run with none


@needs_root
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'co'])
def test_a_matching_node_pair_is_no_clash(tmp_path, flags):
	# 9.85: a device the operator names is a source, exit 0 (200 before: 'Source path type error').
	# The same device under another name, and the pair a first run left: replacing the node would only make it again.
	write(tmp_path / 'a/keep', 'k')
	_device_node(str(tmp_path / 'a/n'), 5, str(tmp_path))
	for attempt in range(2):
		rc, output = _run_bounded(['a/n', '-d', 'b/n'] + flags, tmp_path, seconds=30)
		assert rc == 0 and b'Destination clash' not in output, (attempt, rc, output[-2000:])
		assert os.lstat(tmp_path / 'b/n').st_rdev == os.makedev(1, 5)
	_device_node(str(tmp_path / 'again'), 5, str(tmp_path / 'a/n'))
	rc, output = _run_bounded(['a/n', '-d', 'again'] + flags, tmp_path, seconds=30)
	assert rc == 0 and b'Destination clash' not in output, (rc, output[-2000:])
	rc, output = _run_bounded(['again', '-d', 'again'] + flags, tmp_path, seconds=30)
	assert b'Destination clash' not in output and os.lstat(tmp_path / 'again').st_rdev == os.makedev(1, 5), (rc, output[-2000:])


@needs_root
def test_two_kinds_of_node_with_one_number_are_a_clash(tmp_path):
	# A block and a character device may share a number: only the pair of the same kind is the same node.
	write(tmp_path / 'a/keep', 'k')
	os.mknod(tmp_path / 'a/n', 0o600 | stat.S_IFBLK, os.makedev(1, 3))
	_device_node(str(tmp_path / 'bare'), 3, str(tmp_path / 'a/n'))
	before = os.lstat(tmp_path / 'bare')
	rc, output = _run_bounded(['a/n', '-d', 'bare'], tmp_path, seconds=30)
	assert rc == 213 and _same_node(tmp_path / 'bare', before), (rc, output[-2000:])


@needs_root
@pytest.mark.parametrize('target', ['keep', 'n'], ids=['to-a-file', 'to-a-device'])
@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'co'])
def test_a_symlink_source_onto_a_named_device_exits_as_it_did_and_never_touches_the_node(tmp_path, flags, target):
	# A link source runs no cp: create_sym_links finds the name taken. Not a replacement, so not claimed to be one, whatever it leads to.
	before = _bare_and_source(tmp_path)
	os.symlink(target, tmp_path / 'a/l')
	rc, output = _run_bounded(['a/l', '-d', 'bare'] + flags, tmp_path, seconds=30)
	assert rc == 162 and b'would replace' not in output and _same_node(tmp_path / 'bare', before), (rc, output[-2000:])


@needs_root
def test_a_directory_source_onto_a_named_device_keeps_its_own_refusal(tmp_path):
	before = _bare_and_source(tmp_path)
	rc, output = _run_bounded(['a/', '-d', 'bare'], tmp_path, seconds=30)
	# its own message: a directory replaces nothing, and "would replace it" would be false
	assert rc == 213 and _same_node(tmp_path / 'bare', before) and b'is not a directory' in output and b'would replace' not in output, (rc, output[-2000:])


@pytest.fixture
def two_loops(tmp_path):
	"""(the loop device of an image of A's, the one of an image of B's, the image of B's), read-write."""
	if not hasattr(os, 'geteuid') or os.geteuid() != 0 or not shutil.which('losetup'):
		pytest.skip('needs root and losetup')
	loops = []
	try:
		for name, byte in (('a.img', b'A'), ('b.img', b'B')):
			with open(tmp_path / name, 'wb') as image:
				image.write(byte * (1 << 20))
			task = subprocess.run(['losetup', '--find', '--show', str(tmp_path / name)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
			if task.returncode:
				pytest.skip('no loop devices here')
			loops.append(task.stdout.strip())
		yield loops[0], loops[1], tmp_path / 'b.img'
	finally:
		for loop in loops:
			subprocess.run(['losetup', '-d', loop], check=False)


def _node_of(device, path):
	st = os.stat(device)
	os.mknod(path, 0o600 | stat.S_IFBLK, st.st_rdev)


def _disk_of_b_is_whole(image):
	with open(image, 'rb') as f:
		return f.read() == b'B' * (1 << 20)


@pytest.mark.parametrize('matching_mtime', [True, False], ids=['same-mtime', 'other-mtime'])
def test_content_only_never_copies_one_disk_over_another(tmp_path, two_loops, matching_mtime):
	# 9.85: a device the operator names is a source, exit 0 (200 before: 'Source path type error').
	loop_a, loop_b, image_b = two_loops
	os.makedirs(tmp_path / 'a')
	os.makedirs(tmp_path / 'out')
	_node_of(loop_a, tmp_path / 'a/n')
	_node_of(loop_b, tmp_path / 'out/n')
	st = os.lstat(tmp_path / 'a/n')
	os.utime(tmp_path / 'out/n', ns=(st.st_atime_ns, st.st_mtime_ns) if matching_mtime else (1, 1))
	rc, output = _run_bounded(['a/n', '-d', 'out/', '-co'], tmp_path, seconds=30)
	subprocess.run(['blockdev', '--flushbufs', loop_b], check=False)
	assert _disk_of_b_is_whole(image_b), (rc, output[-2000:])
	assert rc == 0 and os.lstat(tmp_path / 'out/n').st_rdev == os.stat(loop_a).st_rdev, (rc, output[-2000:])


@pytest.mark.parametrize('flags', [[], ['-co']], ids=['plain', 'co'])
def test_a_disk_the_destination_names_is_left_when_another_disk_is_the_source(tmp_path, two_loops, flags):
	loop_a, loop_b, image_b = two_loops
	before = os.lstat(loop_b)
	rc, output = _run_bounded([loop_a, '-d', loop_b] + flags, tmp_path, seconds=30)
	after = os.lstat(loop_b)
	subprocess.run(['blockdev', '--flushbufs', loop_b], check=False)
	assert rc == 213 and (after.st_ino, after.st_rdev) == (before.st_ino, before.st_rdev), (rc, output[-2000:])
	assert _disk_of_b_is_whole(image_b)


@no_permissions_as_root
def test_a_source_behind_a_directory_without_search_permission_does_not_open(tmp_path, hpcp_mod):
	write(tmp_path / 'd/x', 'X')
	os.chmod(tmp_path / 'd', 0o600)
	try:
		assert hpcp_mod._can_open(str(tmp_path / 'd/x')) is False
	finally:
		os.chmod(tmp_path / 'd', 0o700)


def test_a_source_that_is_not_there_is_left_to_cp(tmp_path, hpcp_mod):
	assert hpcp_mod._can_open(str(tmp_path / 'nosuch')) is None  # gone, not refused: looked at again, and then cp's to answer


def _cp_through_a_link(hpcp_mod, monkeypatch, parts):
	"""A cp that dies part way through its first parts writes, and works after that."""
	real, failures = hpcp_mod.run_command_in_multicmd_with_path_check, [parts]
	def cp(command, *args, **kwargs):
		if failures[0]:
			failures[0] -= 1
			with open(command[-1], 'w') as target:
				target.write('par')
			raise RuntimeError('cp: write error: No space left on device')
		return real(command, *args, **kwargs)
	monkeypatch.setattr(hpcp_mod, 'run_command_in_multicmd_with_path_check', cp)


def _link_at_the_landing(tmp_path):
	write(tmp_path / 'a/x', 'the whole file')
	write(tmp_path / 't/f', 'old')
	os.makedirs(tmp_path / 'out')
	os.symlink('../t/f', tmp_path / 'out/x')
	return str(tmp_path / 'a/x'), str(tmp_path / 'out/x')


@pytest.mark.usefixtures('by_cp')
def test_a_part_through_a_link_keeps_the_link_for_the_retry(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# It used to take the link away, and the retry then left a whole file beside a target cut short, reported as success.
	source, landing = _link_at_the_landing(tmp_path)
	_cp_through_a_link(hpcp_mod, monkeypatch, 1)
	hpcp_mod.copy_file(source, [landing])
	assert os.path.islink(landing) and (tmp_path / 't/f').read_text() == 'the whole file'


@pytest.mark.usefixtures('by_cp')
def test_a_write_that_keeps_failing_through_a_link_keeps_the_link(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	source, landing = _link_at_the_landing(tmp_path)
	_cp_through_a_link(hpcp_mod, monkeypatch, 100)
	assert hpcp_mod.copy_file(source, [landing])[0] == 0
	assert os.path.islink(landing)


# ---- 9.83: a named source that matches nothing ----

@pytest.fixture
def good(tmp_path):
	write(tmp_path / 'ok/g', 'g')
	return tmp_path


@pytest.mark.parametrize('flags', [[], ['-s'], ['-nb']], ids=['batch', 'serial', 'no-batch'])
def test_a_named_source_that_matches_nothing_is_said_and_the_rest_copied(good, flags):
	# It was dropped silently, exit 0, where a list says the same thing and exits 207.
	rc, output = run(['nosuch', 'ok/g', '-d', 'out/'] + flags, good)
	assert rc == 207 and b'Source path not found: nosuch does not exist' in output and files(good / 'out') == {b'g': b'g'}


def test_a_pattern_that_matches_nothing_is_said_too(good):
	rc, output = run(['ok/g', 'no*such', '-d', 'out/'], good)
	assert rc == 207 and b'Source path not found: no*such does not exist' in output and files(good / 'out') == {b'g': b'g'}


def test_a_name_with_glob_characters_that_matches_nothing_as_a_pattern_is_that_file(good):
	write(good / 'a[1]', 'bracket')
	rc, output = run(['a[1]', '-d', 'out/'], good)
	assert rc == 0 and files(good / 'out') == {b'a[1]': b'bracket'}, output[-2000:]


def test_a_move_with_a_missing_named_source_removes_nothing(good):
	rc, output = run(['nosuch', 'ok/g', '-d', 'out/', '-rf'], good)
	assert rc == 212 and b'Source path not found: nosuch' in output and b'Remove skipped' in output, output[-2000:]
	assert (good / 'ok/g').read_text() == 'g'


def test_a_gone_list_entry_is_said_and_the_rest_moves(good):
	# A list can be older than the tree, and a gone entry has nothing to lose.
	rc, output = run(['-d', 'out/', '-rf'], good, b'nosuch\nok/g\n')
	assert rc == 207 and b'Source path not found: nosuch' in output and b'Remove skipped' not in output, output[-2000:]
	assert not (good / 'ok/g').exists() and (good / 'out/ok/g').read_text() == 'g'


def test_a_gone_list_entry_stops_rme(good):
	write(good / 'out/ok/stale', 's')
	rc, output = run(['-d', 'out/', '-rme'], good, b'nosuch\nok\n')
	assert rc == 212 and b'Remove skipped: not removing extra files' in output and (good / 'out/ok/stale').exists(), output[-2000:]


def test_rme_takes_nothing_for_extra_when_a_source_is_missing(good):
	# With the source's name mistyped, what it holds at the destination looks extra.
	write(good / 'd/x', 'x')
	write(good / 'out/typo/keep', 'k')
	rc, output = run(['typo', 'd/', '-d', 'out/', '-rme'], good)
	assert rc == 212 and b'Remove skipped: not removing extra files' in output and (good / 'out/typo/keep').exists(), output[-2000:]


def test_a_removal_goes_on_past_a_missing_name_as_rm_does(good):
	rc, output = run(['nosuch', 'ok/g', '-rf'], good)
	assert rc == 207 and b'Source path not found: nosuch' in output and not (good / 'ok/g').exists(), output[-2000:]


def test_a_missing_source_alone_is_still_240_and_says_which(good):
	rc, output = run(['nosuch', '-d', 'out/'], good)
	assert rc == 240 and b'Source path not found: nosuch does not exist' in output and not (good / 'out').exists()
	rc, output = run(['nosuch'], good)  # one word is no destination
	assert rc == 240 and b'Source path not found: nosuch does not exist' in output


def test_a_missing_last_word_of_a_removal_or_a_stored_list_is_a_source(good):
	# Neither has a destination, so the last word cannot be one.
	rc, output = run(['ok/g', 'nosuch', '-rf'], good)
	assert rc == 207 and b'Source path not found: nosuch' in output and not (good / 'ok/g').exists(), output[-2000:]
	write(good / 'ok/g', 'g')
	# (10.06: a list without it would pass for the whole, so none is written.)
	rc, output = run(['ok', 'nosuch', '-fl', 'stored'], good)
	assert rc == 209 and b'Source path not found: nosuch' in output and not (good / 'stored').exists(), output[-2000:]


def test_a_missing_last_word_beside_an_image_is_a_source(good, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	monkeypatch.setattr(hpcp_mod, 'get_dests', lambda *args, **kwargs: ([str(good / 'mount') + '/'], 'mount', str(good / 'mount')))
	monkeypatch.setattr(hpcp_mod, 'process_copy', lambda *args, **kwargs: (set(), {}))
	monkeypatch.chdir(good)
	hpcp_mod.hpcp(['ok/g', 'nosuch'], dest_image='x.img')
	assert 'Source path not found: nosuch does not exist' in capsys.readouterr().err


def test_a_name_under_a_file_does_not_exist_and_a_tilde_is_said_as_written(good):
	rc, output = run(['ok/g/x', 'ok/g', '-d', 'out/'], good)
	assert rc == 207 and b'Source path not found: ok/g/x does not exist' in output
	rc, output = run(['~/nosuch', 'ok/g', '-d', 'out/'], good, env={'HOME': str(good)})
	assert rc == 207 and b'Source path not found: ~/nosuch does not exist' in output, output[-2000:]


@pytest.mark.parametrize('answer', ['y', 'elsewhere/'], ids=['working-directory', 'own-path'])
def test_a_last_word_the_prompt_turned_down_is_a_missing_source(good, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, answer):
	# It was dropped as the destination-to-be, and the prompt then gave another.
	os.makedirs(good / 'w')
	os.rename(good / 'ok', good / 'w/ok')
	monkeypatch.chdir(good / 'w')
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	monkeypatch.setattr(hpcp_mod.multiCMD, 'input_with_timeout_and_countdown', lambda *args, **kwargs: answer)
	assert hpcp_mod.hpcp(['ok/g', 'nosuch'], single_thread=True, max_workers=1, batch=True) == 207
	assert 'Source path not found: nosuch does not exist' in capsys.readouterr().err


def test_the_prompt_taking_the_last_word_reports_nothing(good, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(good)
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	monkeypatch.setattr(hpcp_mod.multiCMD, 'input_with_timeout_and_countdown', lambda *args, **kwargs: 'l')
	assert hpcp_mod.hpcp(['ok/g', 'new/'], single_thread=True, max_workers=1, batch=True) == 0
	assert (good / 'new/g').exists()


def test_an_excluded_name_that_is_not_there_counts_for_nothing(good):
	# The refusal says "or exclude those paths with -e": that has to work.
	rc, output = run(['nosuch', 'ok/g', '-d', 'out/', '-rf', '-e', 'nosuch'], good)
	assert rc == 0 and b'nosuch does not exist' not in output and not (good / 'ok/g').exists() and (good / 'out/g').exists(), output[-2000:]


def test_the_last_word_as_the_destination_need_not_exist(good):
	rc, output = run(['ok/g', 'new/'], good)
	assert rc == 0 and b'not found' not in output and files(good / 'new') == {b'g': b'g'}, output[-2000:]


def test_only_the_destination_left_is_no_sources_not_a_traceback(good):
	# 'hpcp nosuch ok/g' with no -d: the last word is the destination, and nothing is left to copy (exit 70, an IndexError).
	rc, output = run(['nosuch', 'ok/g'], good)
	assert rc == 240 and b'Traceback' not in output and b'Source path not found: nosuch' in output, output[-2000:]


def test_a_stored_list_of_a_missing_source_says_so_and_is_not_written(good):
	# (Until 10.05 it was written without that source, exit 207.)
	rc, output = run(['nosuch', 'ok', '-fl', 'stored'], good)
	assert rc == 209 and b'Source path not found: nosuch' in output and not (good / 'stored').exists(), output[-2000:]


@no_permissions_as_root
def test_a_source_nobody_could_look_at_is_not_said_to_be_missing(good):
	write(good / 'locked/f', 'f')
	os.chmod(good / 'locked', 0o000)
	try:
		rc, output = run(['locked/f', 'ok/g', '-d', 'out/'], good)
	finally:
		os.chmod(good / 'locked', 0o755)
	assert rc == 207 and b'Source path not found: locked/f cannot be reached (Permission denied)' in output, output[-2000:]
	assert files(good / 'out') == {b'g': b'g'}


# ---- 9.83: cp's reason, -nds, an unreadable side of a rerun, the link that led there, a refused FIFO ----

def test_a_failed_copy_says_what_cp_said(tmp_path, exec_dir):
	write(tmp_path / 'a/x', 'x')
	fake = exec_dir / 'my-cp'
	fake.write_text('#!/bin/sh\necho "cp: error writing: No space left on device" >&2\nexit 1\n')
	os.chmod(str(fake), 0o755)
	rc, output = run(['a/x', '-d', 'out/'], tmp_path, env={'CP_PATH': str(fake)})
	assert rc == 190 and b'failed with return code 1: cp: error writing: No space left on device' in output, output[-2000:]


def test_the_runner_keeps_the_last_lines_of_what_a_tool_said(hpcp_mod, reset_hpcp_globals):
	hpcp_mod.run_commands_in_multicmd_with_path_check([['sh', '-c', 'for n in 1 2 3 4 5; do echo line$n >&2; done; exit 3']], quiet=True)
	assert hpcp_mod.ERRORS[-1].endswith('failed with return code 3: line3 line4 line5')


def test_a_tool_that_says_nothing_keeps_the_old_sentence(hpcp_mod, reset_hpcp_globals):
	hpcp_mod.run_commands_in_multicmd_with_path_check([['sh', '-c', 'exit 3']], quiet=True)
	assert hpcp_mod.ERRORS[-1].endswith('failed with return code 3.')


def test_blank_lines_a_tool_prints_are_left_out(hpcp_mod, reset_hpcp_globals):
	hpcp_mod.run_commands_in_multicmd_with_path_check([['sh', '-c', 'echo reason >&2; echo >&2; exit 3']], quiet=True)
	assert hpcp_mod.ERRORS[-1].endswith('failed with return code 3: reason')


def test_nds_with_a_directory_meeting_a_file_is_a_clash(tmp_path):
	write(tmp_path / 'a/x/f', 'f')
	write(tmp_path / 'out/x', 'file')
	rc, output = run(['a/x', '-d', 'out/', '-nds'], tmp_path)
	assert rc == 213 and b'Traceback' not in output and b'is not a directory, not syncing' in output, output[-2000:]
	assert (tmp_path / 'out/x').read_text() == 'file'


@no_permissions_as_root
def test_nds_with_a_directory_that_cannot_be_made_is_a_directory_sync_error(tmp_path):
	write(tmp_path / 'a/x/f', 'f')
	os.makedirs(tmp_path / 'out')
	os.chmod(tmp_path / 'out', 0o555)
	try:
		rc, output = run(['a/x', '-d', 'out/', '-nds'], tmp_path)
	finally:
		os.chmod(tmp_path / 'out', 0o755)
	assert rc == 193 and b'Traceback' not in output and b'Directory sync error' in output, output[-2000:]


def _copied_then_unreadable(tmp_path):
	write(tmp_path / 'a/x', 'the only other copy')
	assert run(['a/x', '-d', 'out/'], tmp_path)[0] == 0
	os.chmod(tmp_path / 'a/x', 0o000)


@no_permissions_as_root
def test_a_rerun_with_an_unreadable_source_is_a_clean_190_and_keeps_the_old_copy(tmp_path):
	_copied_then_unreadable(tmp_path)
	rc, output = run(['a/x', '-d', 'out/'], tmp_path)
	assert rc == 190 and b'Copy failed: cannot open' in output and b'crashed' not in output, output[-2000:]
	assert (tmp_path / 'out/x').read_text() == 'the only other copy'


@no_permissions_as_root
def test_a_move_of_an_unreadable_source_on_a_rerun_keeps_both(tmp_path):
	_copied_then_unreadable(tmp_path)
	rc, output = run(['a/x', '-d', 'out/', '-rf'], tmp_path)
	assert rc == 212 and b'crashed' not in output and os.path.lexists(tmp_path / 'a/x'), output[-2000:]
	assert (tmp_path / 'out/x').read_text() == 'the only other copy'


@no_permissions_as_root
def test_a_rerun_with_a_destination_it_cannot_read_copies_again(tmp_path):
	write(tmp_path / 'a/x', 'x')
	assert run(['a/x', '-d', 'out/'], tmp_path)[0] == 0
	os.chmod(tmp_path / 'out/x', 0o000)
	rc, output = run(['a/x', '-d', 'out/'], tmp_path)
	assert rc == 0 and b'crashed' not in output and (tmp_path / 'out/x').read_text() == 'x', output[-2000:]


def test_another_read_error_as_the_ends_are_compared_keeps_the_old_copy(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# cp truncates before its first read, so only a refused open may go on to it.
	write(tmp_path / 'a/x', 'old')
	write(tmp_path / 'out/x', 'old')
	os.utime(tmp_path / 'out/x', ns=(os.stat(tmp_path / 'a/x').st_atime_ns, os.stat(tmp_path / 'a/x').st_mtime_ns))
	def broken(*args):
		raise OSError(5, 'Input/output error')
	monkeypatch.setattr(hpcp_mod, '_same_from', broken)
	hpcp_mod.copy_file(str(tmp_path / 'a/x'), [str(tmp_path / 'out/x')])
	assert hpcp_mod.ERRORS[-1].startswith('Copy process crashed:') and (tmp_path / 'out/x').read_text() == 'old'


def _locked(tmp_path):
	write(tmp_path / 'src/l', 'x')
	write(tmp_path / 'locked/sub/f', 'kept')
	os.makedirs(tmp_path / 'out')


@no_permissions_as_root
@pytest.mark.parametrize('target,mode', [('../locked/sub/f', 0o000), ('../locked/sub/f', 0o755)], ids=['above-the-target', 'at-the-parent'])
def test_a_link_into_an_unreachable_place_is_replaced(tmp_path, target, mode):
	# 9.84 refused (213), naming the link: it could not see where a write through it would go. Nothing is written through it now.
	_locked(tmp_path)
	os.symlink(target, tmp_path / 'out/l')
	os.chmod(tmp_path / 'locked/sub', 0o000)
	os.chmod(tmp_path / 'locked', mode)
	try:
		rc, output = run(['src/', '-d', 'out/'], tmp_path)
	finally:
		os.chmod(tmp_path / 'locked', 0o755)
		os.chmod(tmp_path / 'locked/sub', 0o755)
	assert rc == 0 and (tmp_path / 'out/l').read_text() == 'x' and not os.path.islink(tmp_path / 'out/l'), output[-2000:]
	assert (tmp_path / 'locked/sub/f').read_text() == 'kept'


@no_permissions_as_root
def test_a_landing_through_a_named_link_into_a_place_that_cannot_be_searched_fails_and_keeps_it(tmp_path):
	# -d out/d/ names the link: it is followed, as cp follows it. 9.84 refused before the copy (213), as a link could hide in
	# the place it leads to; with nothing below a destination followed, nothing hides there, and each file fails on its own.
	write(tmp_path / 'src/d/x', 'x')
	write(tmp_path / 'src/e', 'e')
	write(tmp_path / 'locked/x', 'kept')
	os.makedirs(tmp_path / 'out')
	os.symlink('../locked', tmp_path / 'out/d')
	os.chmod(tmp_path / 'locked', 0o000)
	try:
		rc, output = run(['src/d/x', 'src/e', '-d', 'out/d/'], tmp_path)
	finally:
		os.chmod(tmp_path / 'locked', 0o755)
	assert rc == 190 and (tmp_path / 'locked/x').read_text() == 'kept' and os.path.islink(tmp_path / 'out/d'), output[-2000:]


@no_permissions_as_root
def test_a_destination_that_cannot_be_searched_through_a_link_takes_the_copy(tmp_path):
	# alias -> real, real/out mode 000: 9.84 refused (213), as it could not list real/out for links; the directory sync gives
	# it src/'s mode before the files land, as for any destination.
	write(tmp_path / 'src/x', 'x')
	os.makedirs(tmp_path / 'real/out')
	os.symlink('real', tmp_path / 'alias')
	os.chmod(tmp_path / 'real/out', 0o000)
	try:
		rc, output = run(['src/', '-d', 'alias/out/'], tmp_path)
	finally:
		os.chmod(tmp_path / 'real/out', 0o755)
	assert rc == 0 and (tmp_path / 'real/out/x').read_text() == 'x', output[-2000:]


@no_permissions_as_root
def test_a_destination_that_cannot_be_searched_takes_the_copy(tmp_path):
	write(tmp_path / 'src/x', 'x')
	os.makedirs(tmp_path / 'out')
	os.chmod(tmp_path / 'out', 0o000)
	try:
		rc, output = run(['src/', '-d', 'out/'], tmp_path)
	finally:
		os.chmod(tmp_path / 'out', 0o755)
	assert rc == 0 and (tmp_path / 'out/x').read_text() == 'x', output[-2000:]


def test_the_last_link_on_the_way_is_found_and_none_when_there_is_none(tmp_path, hpcp_mod):
	root = os.path.realpath(str(tmp_path))
	os.makedirs(root + '/d/e')
	os.symlink('d', root + '/one')
	os.symlink('e', root + '/d/two')
	assert hpcp_mod._last_link(root + '/d/e') is None
	assert hpcp_mod._last_link(root + '/one/e/f') == root + '/one'
	assert hpcp_mod._last_link(root + '/d/two/f') == root + '/d/two'
	assert hpcp_mod._last_link(root + '/one/two/f') == root + '/one/two'  # the last, not the first


def test_a_refused_named_fifo_is_reported_once(tmp_path):
	# Its listing added 'Source path type error', which reads as a second failure of a file that was not going to be copied.
	os.makedirs(tmp_path / 'a')
	os.makedirs(tmp_path / 'b')
	os.mkfifo(tmp_path / 'a/p')
	os.mkfifo(tmp_path / 'b/p')
	rc, output = run(['a/p', 'b/p', '-d', 'out/'], tmp_path)
	refused = str(tmp_path / 'b/p').encode()
	assert rc == 213 and b'not copying ' + refused + b' over it' in output and b'Source path type error: ' + refused not in output, output[-2000:]


# ---- 9.83: a destination that folds case ----

def _fd_path(fd):
	"""Where the directory fd holds leads: Linux's /proc/self/fd, macOS's F_GETPATH (Python 3.9; the probe holds its directories by
	descriptor there since 9.91). OSError where neither can say."""
	try:
		return os.readlink('/proc/self/fd/%d' % fd)
	except OSError:
		import fcntl
		if not hasattr(fcntl, 'F_GETPATH'):
			raise
		return fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b'\0')[0].decode('utf-8', 'surrogateescape')


def _spelled(path, kwargs):
	"""path as a full path: one relative to a dir_fd (the probe makes its names so since 9.85) joined to where it leads."""
	path = os.fspath(path)
	dir_fd = kwargs.get('dir_fd')
	if dir_fd is None or os.path.isabs(path):
		return path
	try:
		return os.path.join(_fd_path(dir_fd), path)
	except OSError:
		return path


def _stand_in(monkeypatch, name, call):
	"""os.NAME replaced by call, which Python's sets of the calls that take dir_fd, a descriptor or follow_symlinks then hold
	where they held the real one: hpcp asks them as it calls (os.stat in os.supports_dir_fd), and would go another way."""
	real = getattr(os, name)
	monkeypatch.setattr(os, name, call)
	for group in ('supports_dir_fd', 'supports_fd', 'supports_follow_symlinks'):
		if real in getattr(os, group):
			monkeypatch.setattr(os, group, getattr(os, group) | {call})


def _fold_probes(monkeypatch):
	"""The real question (_ask_names), on a filesystem that does not fold: names made, removed and looked up in its probe
	directory (mkdir, rmdir, stat: 9.93) fold (NFD, casefold and no trailing dots), as in a folding directory. So a file that
	lands at all was not refused. On a real one, test_rme_mounts.py."""
	import unicodedata
	def folded(path, dir_fd=None):
		# A name made relative to the probe's descriptor (9.85) or below its path.
		if not isinstance(path, str):
			return path
		directory, name = os.path.split(path)
		if dir_fd is not None and not directory:
			try:
				directory = _fd_path(dir_fd)
			except OSError:
				return path
			if os.path.basename(directory).startswith('.hpcp-case-probe-'):
				return unicodedata.normalize('NFD', name).casefold().rstrip('.')
			return path
		if os.path.basename(directory).startswith('.hpcp-case-probe-'):
			return os.path.join(directory, unicodedata.normalize('NFD', name).casefold().rstrip('.'))
		return path
	def folding(real):
		return lambda path, *args, **kwargs: real(folded(path, kwargs.get('dir_fd')), *args, **kwargs)
	for name in ('mkdir', 'rmdir', 'stat'):
		_stand_in(monkeypatch, name, folding(getattr(os, name)))


def _answering(hpcp_mod, monkeypatch, pair):
	"""_ask_names as pair(directory, first, second) says, each name against the first spelling of each one before it: True
	(one name), False, or None (it cannot be asked, 'the reason given'). Returns what was asked: (directory, names)."""
	asked = []
	def ask(directory, names):
		asked.append((directory, list(names)))
		answers, why = {}, {}
		for name in names:
			for first in dict.fromkeys(answers.values()):
				answer = pair(directory, first, name)
				if answer is None:
					why[name] = 'the reason given'
					break
				if answer:
					answers[name] = first
					break
			else:
				answers[name] = name
		return answers, why
	monkeypatch.setattr(hpcp_mod, '_ask_names', ask)
	return asked


def _one_name(hpcp_mod, directory, first, second):
	"""What the directory says of two names: True (one name), False, or None (it cannot be asked)."""
	answers = hpcp_mod._ask_names(directory, [first, second])[0]
	return answers[first] == answers[second] if first in answers and second in answers else None


@pytest.fixture
def folding(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	"""Probes fold (_fold_probes). Commands run in tmp_path."""
	_fold_probes(monkeypatch)
	monkeypatch.chdir(tmp_path)
	return tmp_path


def _copy(hpcp_mod, sources, **kwargs):
	return hpcp_mod.hpcp(sources, ['out/'], single_thread=True, max_workers=1, batch=True, **kwargs)


def test_two_directories_with_names_that_differ_in_case_clash_on_a_folding_destination(folding, hpcp_mod, capsys):
	write(folding / 'a/X', 'upper')
	write(folding / 'b/x', 'lower')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213
	assert files(folding / 'out') == {b'X': b'upper'}
	assert 'are one name where the destination folds case' in capsys.readouterr().err


def test_a_move_of_such_a_clash_keeps_every_source(folding, hpcp_mod):
	write(folding / 'a/X', 'upper')
	write(folding / 'b/x', 'lower')
	assert _copy(hpcp_mod, ['a/', 'b/'], remove_force=True) == 213
	assert (folding / 'a/X').exists() and (folding / 'b/x').exists()


def test_two_names_in_one_tree_clash_though_no_roots_meet(folding, hpcp_mod):
	# A lone source on a usual destination is not even listed.
	skip_unless_apart(folding, ('X', 'x'))
	write(folding / 'a/X', 'upper')
	write(folding / 'a/x', 'lower')
	assert _copy(hpcp_mod, ['a/']) == 213
	assert files(folding / 'out') == {b'X': b'upper'}  # by name, so a rerun keeps the same one


def test_named_files_that_differ_in_case_clash(folding, hpcp_mod):
	write(folding / 'a/X', 'upper')
	write(folding / 'b/x', 'lower')
	assert _copy(hpcp_mod, ['b/x', 'a/X']) == 213
	assert files(folding / 'out') == {b'x': b'lower'}  # the first stays


def test_a_file_against_a_directory_in_another_case_gives_way(folding, hpcp_mod):
	write(folding / 'a/X', 'file')
	write(folding / 'b/x/f', 'below')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213
	assert files(folding / 'out') == {b'x/f': b'below'}


def test_files_below_directories_that_differ_in_case_clash(folding, hpcp_mod):
	write(folding / 'a/D/f', 'one')
	write(folding / 'b/d/f', 'two')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213
	assert files(folding / 'out') == {b'D/f': b'one'}


def test_directories_that_differ_in_case_with_different_files_merge(folding, hpcp_mod):
	write(folding / 'a/D/f', 'one')
	write(folding / 'b/d/g', 'two')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 0


def test_an_overlay_in_one_case_is_still_an_overlay(folding, hpcp_mod):
	write(folding / 'a/x', 'old')
	write(folding / 'b/x', 'new')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 0
	assert files(folding / 'out') == {b'x': b'new'}


def test_a_file_replaced_by_an_overlay_clashes_with_nothing(folding, hpcp_mod):
	write(folding / 'a/X', 'lost')
	write(folding / 'b/X', 'kept')
	write(folding / 'c/y', 'y')
	assert _copy(hpcp_mod, ['a/', 'b/', 'c/']) == 0
	assert files(folding / 'out') == {b'X': b'kept', b'y': b'y'}


@utf8_names
def test_composed_and_decomposed_names_are_one_name(folding, hpcp_mod):
	# ext4 and f2fs compare names normalised.
	write(folding / 'a/café', 'composed')
	write(folding / 'b/café', 'decomposed')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213


def test_a_destination_that_does_not_fold_keeps_both(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	folds = folds_case(tmp_path)
	write(tmp_path / 'a/X', 'upper')
	write(tmp_path / 'b/x', 'lower')
	if folds:
		# A case-insensitive filesystem (macOS's APFS): the real question finds one name, and the first stays.
		assert _copy(hpcp_mod, ['a/', 'b/']) == 213 and files(tmp_path / 'out') == {b'X': b'upper'}
		return
	assert _copy(hpcp_mod, ['a/', 'b/']) == 0
	assert files(tmp_path / 'out') == {b'X': b'upper', b'x': b'lower'}


def test_a_link_and_a_directory_in_another_case_are_no_clash_as_in_one_case(folding, hpcp_mod, capsys):
	# As with one spelling: a link goes through create_sym_links, which leaves a name alone.
	os.makedirs(folding / 'a')
	os.symlink('nowhere', folding / 'a/X')
	write(folding / 'b/x/f', 'below')
	_copy(hpcp_mod, ['a/', 'b/'])
	assert 'is a directory of another source' not in capsys.readouterr().err


def test_a_pair_the_destination_cannot_be_asked_about_is_refused_and_says_so(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: None)
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/X', 'upper')
	write(tmp_path / 'b/x', 'lower')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213
	assert 'may be one name, and the destination cannot be asked' in capsys.readouterr().err
	assert files(tmp_path / 'out') == {b'X': b'upper'}


def _asked(hpcp_mod, monkeypatch, answer=False):
	return _answering(hpcp_mod, monkeypatch, lambda *pair: answer)


def test_nothing_is_asked_when_no_two_names_fold_alike(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	for name in 'abcdef':
		write(tmp_path / 'a' / name, name)
		write(tmp_path / 'b' / (name + '2'), name)
	asked = _asked(hpcp_mod, monkeypatch)
	assert _copy(hpcp_mod, ['a/', 'b/']) == 0 and asked == []


def test_a_pair_is_asked_about_where_it_lands_with_its_own_names(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/s/X', '1')
	write(tmp_path / 'b/s/x', '2')
	os.makedirs(tmp_path / 'out/s')
	asked = _asked(hpcp_mod, monkeypatch)
	# The stand-in's answer (two names) is wrong where the filesystem folds case (macOS's APFS): the check after the copy finds
	# out/s/X and out/s/x one file, and says so (213).
	assert _copy(hpcp_mod, ['a/', 'b/']) == (213 if folds_case(tmp_path) else 0)
	assert asked == [(os.path.realpath(str(tmp_path / 'out/s')), ['X', 'x'])]


def test_a_pair_in_a_directory_not_made_yet_is_asked_of_the_nearest_that_is(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/s/X', '1')
	write(tmp_path / 'b/s/x', '2')
	asked = _asked(hpcp_mod, monkeypatch)
	_copy(hpcp_mod, ['a/', 'b/'])
	assert [key[0] for key in asked] == [os.path.realpath(str(tmp_path / 'out'))]


def test_one_pair_of_directories_is_asked_about_once(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	for name in 'abc':
		write(tmp_path / 'a/D' / name, '1')
		write(tmp_path / 'b/d' / name, '2')
	asked = _asked(hpcp_mod, monkeypatch)
	# (213 where the filesystem folds case, as in test_a_pair_is_asked_about_where_it_lands_with_its_own_names)
	assert _copy(hpcp_mod, ['a/', 'b/']) == (213 if folds_case(tmp_path) else 0) and [names for _, names in asked] == [['D', 'd']]


def test_each_destination_is_asked_and_one_that_says_yes_is_enough(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/X', '1')
	write(tmp_path / 'b/x', '2')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: os.path.basename(directory) == 'two')
	assert hpcp_mod.hpcp(['a/', 'b/'], ['one/', 'two/'], single_thread=True, max_workers=1, batch=True) == 213
	assert files(tmp_path / 'one') == {b'X': b'1'}


@utf8_names
def test_three_names_are_judged_each_against_the_others(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# vfat: STRASSE and strasse are one, and Stra\u00dfe is another name.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/Stra\u00dfe', '1')
	write(tmp_path / 'b/STRASSE', '2')
	write(tmp_path / 'c/strasse', '3')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: 'S' in first.upper() and '\u00df' not in first + second)
	assert _copy(hpcp_mod, ['a/', 'b/', 'c/']) == 213
	if same_name(tmp_path, 'Stra\u00dfe', 'STRASSE'):
		# The stand-in's answer (two names) is wrong where the filesystem folds \u00df as ss (macOS's APFS): the check after the
		# copy finds out/Stra\u00dfe and out/STRASSE one file, and says so.
		assert set(files(tmp_path / 'out')) == {'Stra\u00dfe'.encode()}
	else:
		assert set(files(tmp_path / 'out')) == {'Stra\u00dfe'.encode(), b'STRASSE'}


def test_directories_only_asks_nothing_and_an_image_is_asked(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# hpcp a/ -di x.img on a vfat image lost one of a/X and a/x: an image is a destination like any other.
	skip_unless_apart(tmp_path, ('X', 'x'))
	write(tmp_path / 'a/X', '1')
	write(tmp_path / 'a/x', '2')
	asked = _asked(hpcp_mod, monkeypatch, True)
	source, out = str(tmp_path / 'a') + os.sep, str(tmp_path / 'mount') + os.sep
	hpcp_mod._settle_destinations([source], [out], directory_only=True)
	assert asked == []
	dropped = hpcp_mod._settle_destinations([source], [out], dest_image=str(tmp_path / 'image.img'))[0]
	assert len(asked) == 1 and len(list(dropped.values())[0]) == 1


def test_the_question_leaves_the_directory_as_it_was(tmp_path, hpcp_mod):
	other = 'X' if folds_case(tmp_path) else 'x'  # what a case-insensitive filesystem (macOS's APFS) answers: one name
	os.utime(tmp_path, (1000000000, 1000000000))
	assert hpcp_mod._ask_names(str(tmp_path), ['X', 'x']) == ({'X': 'X', 'x': other}, {})
	assert os.listdir(tmp_path) == [] and os.stat(tmp_path).st_mtime == 1000000000


def test_the_question_answers_yes_when_the_other_name_is_there(tmp_path, hpcp_mod, monkeypatch):
	_probes_folding_case(monkeypatch)
	assert hpcp_mod._ask_names(str(tmp_path), ['x', 'X']) == ({'x': 'x', 'X': 'x'}, {})
	assert os.listdir(tmp_path) == []


def test_a_name_the_directory_cannot_hold_cannot_be_asked_about(tmp_path, hpcp_mod):
	assert _one_name(hpcp_mod, str(tmp_path), 'x' * 300, 'X' * 300) is None
	assert os.listdir(tmp_path) == []


@no_permissions_as_root
def test_a_directory_that_takes_nothing_cannot_be_asked(tmp_path, hpcp_mod):
	os.chmod(tmp_path, 0o555)
	try:
		assert _one_name(hpcp_mod, str(tmp_path), 'X', 'x') is None
	finally:
		os.chmod(tmp_path, 0o755)


@utf8_names
def test_what_the_net_catches(hpcp_mod):
	folded = hpcp_mod._folded
	assert folded('Stra\u00dfe') == folded('STRASSE') and folded('caf\u00e9') == folded('cafe\u0301') and folded('a\u200db') == folded('ab')
	assert folded('a') != folded('b')


def test_a_link_at_the_destination_in_another_case_is_nothing_where_names_differ(tmp_path):
	# out/X -> ../src/y and src/x: two names here, so x lands beside the link. Where they are one: test_rme_mounts.py.
	write(tmp_path / 'src/x', 'x')
	write(tmp_path / 'src/y', 'y')
	os.makedirs(tmp_path / 'out')
	os.symlink('../src/y', tmp_path / 'out/X')
	rc, output = run(['src/', '-d', 'out/'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/x').read_text() == 'x' and (tmp_path / 'src/y').read_text() == 'y', output[-2000:]


def test_rme_leaves_what_the_copy_wrote_under_another_spelling(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# Only a real folding directory shows this whole (test_rme_mounts.py): here the two spellings are given one identity.
	write(tmp_path / 'a/x', 'new')
	write(tmp_path / 'out/X', 'written through')
	write(tmp_path / 'out/stale', 'old')
	# A folding directory finds out/x, which its listing spells X.
	real = os.path.lexists
	monkeypatch.setattr(os.path, 'lexists', lambda path: real(path) or real(os.path.join(os.path.dirname(path), os.path.basename(path).upper())))
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	monkeypatch.setattr('builtins.input', lambda: 'y')
	hpcp_mod.remove_extra_files([str(tmp_path / 'a/x')], [str(tmp_path / 'out') + '/'], 1, False, 1, single_thread=True, src_paths=[str(tmp_path / 'a') + '/'])
	assert (tmp_path / 'out/X').exists() and not (tmp_path / 'out/stale').exists()


# ---- 9.83, review round 2 ----

def _move(hpcp_mod, sources, dests, **kwargs):
	return hpcp_mod.hpcp(sources, dests, single_thread=True, max_workers=1, batch=True, remove_force=True, **kwargs)


@pytest.mark.parametrize('source,dest', [('X', 'x'), ('d/X', 'd/x'), ('d/X', 'D/x')], ids=['file', 'in-a-directory', 'directory-in-another-case'])
def test_a_move_that_renames_a_file_in_case_only_is_refused_where_the_directory_folds(folding, hpcp_mod, source, dest):
	# The landing was compared as a string: the copy skipped the file as identical, and the move removed the only copy.
	write(folding / source, 'data')
	assert _move(hpcp_mod, [source], [dest]) == 241
	assert (folding / source).read_text() == 'data'


def test_a_move_onto_itself_under_another_spelling_that_cannot_be_asked_about_is_refused_too(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# The directory cannot be asked (nothing can be made there): the move could be the destruction of its only copy.
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: None)
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'X', 'data')
	assert _move(hpcp_mod, ['X'], ['x']) == 241 and (tmp_path / 'X').read_text() == 'data'


def test_a_rename_in_case_on_a_directory_that_keeps_both_names_still_moves(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'X', 'data')
	if os.path.lexists(tmp_path / 'x'):
		# A case-insensitive filesystem (macOS's default APFS): X and x are one file, and the move is refused, 241, nothing
		# copied or removed, as it must be where each name is not its own (docs/limitations.md, "A case-only rename by a
		# move is refused where the directory folds case"; 9.97: this branch skipped, asserting nothing).
		assert _move(hpcp_mod, ['X'], ['x']) == 241
		assert os.listdir(tmp_path) == ['X'] and (tmp_path / 'X').read_text() == 'data'
		return
	assert _move(hpcp_mod, ['X'], ['x']) == 0
	assert os.listdir(tmp_path) == ['x'] and (tmp_path / 'x').read_text() == 'data'


def test_a_move_onto_a_hard_link_of_itself_in_another_case_still_works_where_the_names_differ(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	skip_unless_apart(tmp_path, ('X', 'x'))
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'X', 'data')
	os.link(tmp_path / 'X', tmp_path / 'x')
	assert _move(hpcp_mod, ['X'], ['x']) == 0
	assert os.listdir(tmp_path) == ['x'] and (tmp_path / 'x').read_text() == 'data'


@utf8_names
def test_the_net_folds_names_that_python_holds_as_escapes(hpcp_mod):
	# What Python 3.6 holds under the C locale for the UTF-8 bytes of 'É' and 'é': nothing folds a surrogate escape.
	# (Compared into booleans: a failure message holding a lone surrogate takes the xdist worker down.)
	def same(first, second):
		return hpcp_mod._folded(first) == hpcp_mod._folded(second)
	assert same('\udcc3\udc89', '\udcc3\udca9')
	assert not same('/o/\udcc3\udc89', '/o/\udcc3\udc8a')
	# Not UTF-8 at all: what a filesystem makes of those bytes (latin-1 on vfat, say) is its own, so they meet in the net and
	# the directory is asked.
	assert same('\udcff', '\udcfe') and same('/o/caf\udce9', '/o/CAF\udcc9')
	# A legacy name in which a few bytes happen to make a UTF-8 character ('\u041f\u0451' in cp1251 is the UTF-8 of '\u03f8'),
	# while its other case is not UTF-8: read byte by byte, both meet. 'replace' read the first as UTF-8 and lost the pair.
	for encoding, first, second in (('cp1251', '\u041f\u0451\u0442\u0440.txt', '\u043f\u0451\u0442\u0440.txt'),
			('cp1251', '\u0412\u0456\u043a\u0442\u043e\u0440', '\u0432\u0456\u043a\u0442\u043e\u0440'),
			('koi8-r', '\u0436\u0451\u043b\u0442\u044b\u0439', '\u0416\u0451\u043b\u0442\u044b\u0439')):
		one, other = (os.fsdecode(name.encode(encoding)) for name in (first, second))
		assert same(one, other) and same('/o/' + one, '/O/' + other) and same('/\u00e9/' + one, '/\u00c9/' + other), encoding
	# Only a name that is not UTF-8 is read byte by byte: below it, a name that is UTF-8 folds as UTF-8 (composed and decomposed
	# 'caf\u00e9' are 5 bytes and 6, one name to ext4 casefold).
	assert same('/o/\udcff/caf\u00e9', '/o/\udcff/cafe\u0301') and same('/o/\udcff/Stra\u00dfe', '/o/\udcff/STRASSE')
	# Serbian '\u0402' and '\u0452' are 80 and 90 in cp1251: the first byte past ASCII is a mark too.
	assert same(os.fsdecode('\u0402'.encode('cp1251')), os.fsdecode('\u0452'.encode('cp1251')))
	# The tables of iso8859-9 (also iso8859-3, cp857) make ASCII 'i' the other case of 'I' with a dot, DD: in a name that is
	# not UTF-8, an ASCII letter is a mark too. 'i\u015f.txt' and '\u0130\u015f.txt' were two names to the net, one to the mount.
	assert same(os.fsdecode('i\u015f.txt'.encode('iso8859-9')), os.fsdecode('\u0130\u015f.txt'.encode('iso8859-9')))
	assert not same(os.fsdecode('i\u015f1.txt'.encode('iso8859-9')), os.fsdecode('i\u015f2.txt'.encode('iso8859-9')))
	# Every ASCII letter beside a byte past ASCII meets its other case: vfat iso8859-1 takes 'Z\u00e9' and 'z\u00e9' for one name.
	assert [letter for letter in string.ascii_letters if not same(os.fsdecode(letter.encode() + b'\xe9'), os.fsdecode(letter.swapcase().encode() + b'\xe9'))] == []
	# A double-byte character can end in ASCII punctuation, which kernel exFAT with cp932 or cp950 takes for another's case:
	# cp932 '\u0430' is 84 70 and '\u0410' 84 40, Big5 '\u03c9' A3 73 and '\u03a9' A3 5B.
	for encoding, first, second in (('cp932', 'x\u0430.txt', 'x\u0410.txt'), ('cp932', '\uff41', '\uff21'), ('cp932', '\u044f\u043d\u0432.txt', '\u042f\u041d\u0412.TXT'),
			('cp950', '\u03b1\u03b2.txt', '\u0391\u0392.TXT'), ('cp950', '\u03c9', '\u03a9')):
		assert same(os.fsdecode(first.encode(encoding)), os.fsdecode(second.encode(encoding))), (encoding, first)
	# A vfat with codepage 850 or 857 gives 'k\u0131z.txt' the short name 'KIZ.TXT', and casefold keeps dotless '\u0131'.
	assert same('k\u0131z.txt', 'KIZ.TXT') and same('/o/K\u0131Z', '/o/kiz')


_C_LOCALE_PAIR = """
import os, sys
sys.path.insert(0, %r)
import hpcp
hpcp._ask_names = lambda directory, names: ({name: names[0] for name in names}, {})
os.chdir(sys.argv[1])
print('encoding', sys.getfilesystemencoding())
print('rc', hpcp.hpcp(['a/', 'b/'], ['out/'], single_thread=True, max_workers=1, batch=True, remove_force=True))
"""


@utf8_names
@pytest.mark.skipif(os.name != 'posix', reason='the locale decides how names are held on POSIX')
def test_two_names_the_locale_cannot_decode_clash_as_they_do_in_utf8(tmp_path):
	# Python 3.6 under the C locale (EL7 with no locale set, cron), and later ones with it forced: the file system encoding is
	# ascii, and the UTF-8 bytes of the two names are escapes that nothing folds. The move then removed both sources.
	env = dict(os.environ, LC_ALL='C', LANG='C', PYTHONUTF8='0', PYTHONCOERCECLOCALE='0')
	encoding = subprocess.run([sys.executable, '-c', 'import sys; print(sys.getfilesystemencoding())'], env=env, stdout=subprocess.PIPE,
		universal_newlines=True).stdout.strip()
	if encoding.lower().replace('-', '') == 'utf8':
		pytest.skip('Python here holds file names in UTF-8 under the C locale too (macOS): it makes no escapes')
	write(tmp_path / 'a' / '\u00c9', 'upper')
	write(tmp_path / 'b' / '\u00e9', 'lower')
	task = subprocess.run([sys.executable, '-c', _C_LOCALE_PAIR % os.path.dirname(HPCP), str(tmp_path)], env=env, stdin=subprocess.DEVNULL,
		stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
	assert b'encoding ascii' in task.stdout.lower() or b'encoding ansi_x3.4-1968' in task.stdout.lower(), task.stdout[-1000:]
	assert b'rc 213' in task.stdout, task.stdout[-2000:]
	assert (tmp_path / 'a' / '\u00c9').exists() and (tmp_path / 'b' / '\u00e9').exists()


def test_a_trailing_dot_is_not_part_of_a_name_to_the_net(hpcp_mod):
	# vfat and exFAT drop it: 'x.' is 'x'.
	folded = hpcp_mod._folded
	assert folded('/o/x.') == folded('/o/x') == folded('/o/x...')
	assert folded('/o/a.b.') == folded('/o/a.b') != folded('/o/ab')
	assert folded('/o/d./f') == folded('/o/d/f')
	# A dot that leads or sits inside a name is part of it, and so is a trailing space.
	assert folded('/o/.x') != folded('/o/x') and folded('/o/a.b') != folded('/o/ab') and folded('/o/x ') != folded('/o/x')


@pytest.mark.parametrize('one,two', [('a/x.', 'b/x'), ('a/d./f', 'b/d/f')], ids=['file', 'directory'])
def test_names_a_trailing_dot_apart_clash_where_the_destination_reads_them_as_one(folding, hpcp_mod, one, two):
	write(folding / one, 'one')
	write(folding / two, 'two')
	assert _copy(hpcp_mod, ['a/', 'b/'], remove_force=True) == 213
	assert (folding / one).exists() and (folding / two).exists()


def _beside(directory, name, target):
	"""name as a second spelling of the existing directory target: what a folding directory gives one name in two cases (a
	case-insensitive filesystem, macOS's APFS, gives it itself)."""
	if not same_name(directory, target, name):
		os.symlink(target, directory / name)


def test_an_overlay_through_an_existing_directory_in_another_case_clashes_and_keeps_the_first(folding, hpcp_mod, capsys):
	# a/D/f and b/d/f onto an existing out/D: the second run flipped the file to the later source, exit 0.
	write(folding / 'a/D/f', 'one')
	write(folding / 'b/d/f', 'two')
	os.makedirs(folding / 'out/D')
	_beside(folding / 'out', 'd', 'D')
	for run_count in range(3):
		assert _copy(hpcp_mod, ['a/', 'b/']) == 213, run_count
		assert files(folding / 'out/D') == {b'f': b'one'}
	assert 'are one name where the destination folds case' in capsys.readouterr().err


def test_one_tree_with_two_spellings_onto_an_existing_directory_loses_no_file_silently(folding, hpcp_mod):
	skip_unless_apart(folding, ('D', 'd'))
	write(folding / 'a/D/f', 'one')
	write(folding / 'a/d/f', 'two')
	os.makedirs(folding / 'out/D')
	_beside(folding / 'out', 'd', 'D')
	assert _copy(hpcp_mod, ['a/']) == 213
	assert files(folding / 'out/D') == {b'f': b'one'}


def test_an_overlay_in_one_spelling_through_an_existing_directory_is_still_an_overlay(folding, hpcp_mod):
	write(folding / 'a/D/f', 'one')
	write(folding / 'b/D/f', 'two')
	os.makedirs(folding / 'out/D')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 0
	assert files(folding / 'out/D') == {b'f': b'two'}


def test_a_pair_the_destination_cannot_be_asked_about_is_not_an_overlay_either(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: None)
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/D/f', 'one')
	write(tmp_path / 'b/d/f', 'two')
	os.makedirs(tmp_path / 'out/D')
	_beside(tmp_path / 'out', 'd', 'D')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213
	assert 'may be one name, and the destination cannot be asked' in capsys.readouterr().err
	assert files(tmp_path / 'out/D') == {b'f': b'one'}


@no_permissions_as_root
def test_a_link_in_another_case_where_the_destination_keeps_the_names_apart_is_not_followed(tmp_path):
	# out/X -> locked/sub/f and src/x: two names here, so x lands beside the link, as in 9.82. It was a refusal of the whole run.
	write(tmp_path / 'src/x', 'x')
	write(tmp_path / 'locked/sub/f', 'kept')
	os.makedirs(tmp_path / 'out')
	os.symlink('../locked/sub/f', tmp_path / 'out/X')
	os.chmod(tmp_path / 'locked', 0o000)
	try:
		rc, output = run(['src/', '-d', 'out/'], tmp_path)
	finally:
		os.chmod(tmp_path / 'locked', 0o755)
	assert rc == 0 and (tmp_path / 'out/x').read_text() == 'x' and (tmp_path / 'locked/sub/f').read_text() == 'kept', output[-2000:]


@no_permissions_as_root
def test_a_rerun_with_both_names_there_asks_nothing_of_a_directory_it_cannot_write(tmp_path, hpcp_mod):
	# The question needs a new directory, and the two names are there: they are two names.
	skip_unless_apart(tmp_path, ('X', 'x'))
	write(tmp_path / 'd/X', '1')
	write(tmp_path / 'd/x', '2')
	os.chmod(tmp_path / 'd', 0o555)
	try:
		assert _one_name(hpcp_mod, str(tmp_path / 'd'), 'X', 'x') is False
		# One of them only: it has to be asked by doing it, and that cannot be done here.
		assert _one_name(hpcp_mod, str(tmp_path / 'd'), 'X', 'y') is None
	finally:
		os.chmod(tmp_path / 'd', 0o755)


def test_two_names_there_are_no_answer_the_question_is_asked_by_doing_it(tmp_path, hpcp_mod, monkeypatch):
	# exFAT through FUSE lists one name and gives each spelling of it a number of its own, so two numbers prove nothing.
	skip_unless_apart(tmp_path, ('X', 'x'))
	write(tmp_path / 'X', '1')
	write(tmp_path / 'x', '2')
	assert _one_name(hpcp_mod, str(tmp_path), 'X', 'x') is False
	_fold_probes(monkeypatch)
	assert _one_name(hpcp_mod, str(tmp_path), 'X', 'x') is True
	assert sorted(os.listdir(tmp_path)) == ['X', 'x']


@pytest.mark.parametrize('source,dest', [('X', 'x'), ('D', 'd'), ('D/', 'd/'), ('D/f', 'd/f'), ('D/f', 'd/')])
def test_a_move_onto_itself_in_another_spelling_is_refused_where_each_spelling_has_its_own_number(folding, hpcp_mod, source, dest):
	# Both spellings stat as two files (FUSE exFAT): 9.83's first fix took that for two names, and the move lost the file.
	skip_unless_apart(folding, ('X', 'x'))
	for name in ('X', 'x', 'D/f', 'd/f'):
		write(folding / name, name)
	assert _move(hpcp_mod, [source], [dest]) == 241
	assert (folding / 'X').read_text() == 'X' and (folding / 'D/f').read_text() == 'D/f'


@pytest.mark.parametrize('run', [1, 2], ids=['first', 'rerun'])
def test_a_pair_is_refused_on_every_run_where_each_spelling_has_its_own_number(folding, hpcp_mod, run):
	write(folding / 'a/X', 'upper')
	write(folding / 'b/x', 'lower')
	for _ in range(run):
		# What a rerun finds on FUSE exFAT: both names there, each with a number of its own.
		write(folding / 'out/X', 'upper')
		write(folding / 'out/x', 'upper')
		assert _move(hpcp_mod, ['a/', 'b/'], ['out/']) == 213
	assert (folding / 'a/X').read_text() == 'upper' and (folding / 'b/x').read_text() == 'lower'


def test_files_below_directories_in_another_spelling_are_refused_on_every_run(folding, hpcp_mod):
	write(folding / 'a/D/f', 'one')
	write(folding / 'b/d/f', 'two')
	for _ in range(2):
		write(folding / 'out/D/f', 'one')
		write(folding / 'out/d/f', 'one')
		assert _move(hpcp_mod, ['a/', 'b/'], ['out/']) == 213
	assert (folding / 'a/D/f').read_text() == 'one' and (folding / 'b/d/f').read_text() == 'two'


def test_rme_keeps_a_file_written_through_another_spelling_whatever_its_number(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# FUSE exFAT: the listing shows X, x is found by name, and the two stat as two files.
	write(tmp_path / 'a/x', 'new')
	write(tmp_path / 'out/X', 'written through')
	real = os.path.lexists
	monkeypatch.setattr(os.path, 'lexists', lambda path: real(path) or real(os.path.join(os.path.dirname(path), os.path.basename(path).upper())))
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	monkeypatch.setattr('builtins.input', lambda: 'y')
	hpcp_mod.remove_extra_files([str(tmp_path / 'a/x')], [str(tmp_path / 'out') + '/'], 1, False, 1, single_thread=True, src_paths=[str(tmp_path / 'a') + '/'])
	assert (tmp_path / 'out/X').read_text() == 'written through'


def test_the_question_is_asked_by_doing_it_when_the_two_names_are_one_file(tmp_path, hpcp_mod):
	# Two names, one inode (a hard link): a directory that keeps names apart can hold that, and one that folds cannot be told.
	skip_unless_apart(tmp_path, ('X', 'x'))
	write(tmp_path / 'X', '1')
	os.link(tmp_path / 'X', tmp_path / 'x')
	assert _one_name(hpcp_mod, str(tmp_path), 'X', 'x') is False


@no_permissions_as_root
@pytest.mark.parametrize('flags', [[], ['-rf']], ids=['copy', 'move'])
def test_a_rerun_of_a_pair_into_a_directory_it_cannot_write_is_not_a_clash(tmp_path, flags):
	skip_unless_apart(tmp_path, ('X', 'x'))
	write(tmp_path / 'a/s/X', '1')
	write(tmp_path / 'a/s/x', '2')
	assert run(['a/', '-d', 'out/'], tmp_path)[0] == 0
	os.chmod(tmp_path / 'out/s', 0o555)
	try:
		rc, output = run(['a/', '-d', 'out/'] + flags, tmp_path)
	finally:
		os.chmod(tmp_path / 'out/s', 0o755)
	assert rc == 0 and b'clash' not in output, output[-2000:]
	assert files(tmp_path / 'out') == {b's/X': b'1', b's/x': b'2'}
	assert (flags == []) == (tmp_path / 'a/s/X').exists()


def test_one_pair_in_a_tree_costs_the_files_that_pair_not_all(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# Every file of the run was resolved to a landing for one pair: 26 to 37 s against 2 s for a million files.
	skip_unless_apart(tmp_path, ('P', 'p'))
	monkeypatch.chdir(tmp_path)
	for number in range(60):
		write(tmp_path / 'a/s' / ('f%d' % number), 'x')
	write(tmp_path / 'a/s/P', '1')
	write(tmp_path / 'a/s/p', '2')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: False)
	landings = []
	real = hpcp_mod._RealPlaces.landing
	monkeypatch.setattr(hpcp_mod._RealPlaces, 'landing', lambda self, root, path, whole=False: (whole or landings.append(path)) and None or real(self, root, path, whole))
	assert _copy(hpcp_mod, ['a/']) == 0
	assert 0 < len(landings) and all(os.path.basename(path) in ('P', 'p') for path in landings)


def test_the_files_of_a_pair_are_all_judged_when_the_roots_overlap(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/f', 'x')
	write(tmp_path / 'a/P', '1')
	write(tmp_path / 'a/p', '2')
	landings = []
	real = hpcp_mod._RealPlaces.landing
	monkeypatch.setattr(hpcp_mod._RealPlaces, 'landing', lambda self, root, path, whole=False: (whole or landings.append(os.path.basename(path))) and None or real(self, root, path, whole))
	# The destination inside the source: the roots meet, so every file is looked at.
	hpcp_mod._settle_destinations([str(tmp_path / 'a') + os.sep], [str(tmp_path / 'a/out') + os.sep])
	assert 'f' in landings


def test_the_landings_that_share_a_name_are_what_may_fold_returns(tmp_path, hpcp_mod):
	for name in ('a/P', 'b/p', 'a/solo', 'a/same', 'b/same'):
		write(tmp_path / name, 'x')
	jobs = [(str(tmp_path / which) + os.sep, [str(tmp_path / 'out') + os.sep], True, None, None) for which in 'ab']
	assert hpcp_mod._names_may_fold(jobs, lambda src: hpcp_mod.get_file_list(src)) == {str(tmp_path / 'out/P'), str(tmp_path / 'out/p')}
	assert not hpcp_mod._names_may_fold(jobs[:1], lambda src: hpcp_mod.get_file_list(src))


# ---- 9.83, review round 2: the last word and the other gaps the mutants found ----

def _prompted(hpcp_mod, monkeypatch, answer):
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	monkeypatch.setattr(hpcp_mod.multiCMD, 'input_with_timeout_and_countdown', lambda *args, **kwargs: answer)


def test_a_last_word_without_a_slash_is_the_destination_beside_a_directory_with_one(good):
	# The destination comes back as 'new/', and the word as typed is 'new': the same path.
	rc, output = run(['ok/', 'new'], good)
	assert rc == 0 and b'not found' not in output and files(good / 'new') == {b'g': b'g'}, output[-2000:]


def test_a_last_word_the_prompt_turned_down_that_is_excluded_counts_for_nothing(good, hpcp_mod, reset_hpcp_globals, monkeypatch):
	_prompted(hpcp_mod, monkeypatch, 'elsewhere/')
	monkeypatch.chdir(good)
	assert hpcp_mod.hpcp(['ok/g', 'nosuch'], exclude=['nosuch'], single_thread=True, max_workers=1, batch=True) == 0
	assert (good / 'elsewhere/g').exists()


def test_a_last_word_the_prompt_turned_down_that_is_there_is_copied_too(good, hpcp_mod, reset_hpcp_globals, monkeypatch):
	write(good / 'a[1]', 'bracket')
	_prompted(hpcp_mod, monkeypatch, 'elsewhere/')
	monkeypatch.chdir(good)
	assert hpcp_mod.hpcp(['ok/g', 'a[1]'], single_thread=True, max_workers=1, batch=True) == 0
	assert files(good / 'elsewhere') == {b'g': b'g', b'a[1]': b'bracket'}


def test_a_last_word_that_is_a_name_with_glob_characters_is_removed_with_the_rest(good):
	write(good / 'a[1]', 'bracket')
	rc, output = run(['ok/g', 'a[1]', '-rf'], good)
	assert rc == 0 and not (good / 'a[1]').exists() and not (good / 'ok/g').exists(), output[-2000:]


def test_a_last_word_the_prompt_turned_down_that_is_missing_stops_rme(good, hpcp_mod, reset_hpcp_globals, monkeypatch):
	write(good / 'elsewhere/stale', 's')
	_prompted(hpcp_mod, monkeypatch, 'elsewhere/')
	monkeypatch.chdir(good)
	assert hpcp_mod.hpcp(['ok/g', 'nosuch'], remove_extra=True, single_thread=True, max_workers=1, batch=True) == 212
	assert (good / 'elsewhere/stale').exists()


def test_a_last_word_with_a_tilde_is_said_as_written_when_the_prompt_turned_it_down(good, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	monkeypatch.setenv('HOME', str(good))
	_prompted(hpcp_mod, monkeypatch, 'elsewhere/')
	monkeypatch.chdir(good)
	assert hpcp_mod.hpcp(['ok/g', '~/nosuch'], single_thread=True, max_workers=1, batch=True) == 207
	assert 'Source path not found: ~/nosuch does not exist' in capsys.readouterr().err


def test_a_stored_list_with_a_typo_and_rme_names_it_and_deletes_nothing_without_a_terminal(good):
	write(good / 'ok/extra', 'e')
	assert run(['ok', '-fl', 'stored'], good)[0] == 0
	write(good / 'ok/later', 'x')
	rc, output = run(['typo', 'ok', '-fl', 'stored', '-rme'], good)
	assert rc == 207 and b'Source path not found: typo does not exist' in output, output[-2000:]
	assert b'Not deleting extra files as stdin is not a tty' in output and (good / 'ok/later').exists() and (good / 'ok/extra').exists()


def test_two_links_that_differ_in_case_clash_where_the_destination_folds(folding, hpcp_mod):
	os.makedirs(folding / 'a')
	os.makedirs(folding / 'b')
	os.symlink('t1', folding / 'a/L')
	os.symlink('t2', folding / 'b/l')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213
	assert files(folding / 'out') == {b'L': b'-> t1'}


def test_a_file_against_a_directory_in_another_case_that_cannot_be_asked_gives_way_and_says_so(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: None)
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/X', 'file')
	write(tmp_path / 'b/x/f', 'below')
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213
	error = capsys.readouterr().err
	assert 'may be one name, and the destination cannot be asked' in error and 'where the destination folds case' not in error
	assert files(tmp_path / 'out') == {b'x/f': b'below'}


def test_several_destinations_name_the_one_that_folds(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/X', '1')
	write(tmp_path / 'b/x', '2')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: os.path.basename(directory) == 'two')
	assert hpcp_mod.hpcp(['a/', 'b/'], ['one/', 'two/'], single_thread=True, max_workers=1, batch=True) == 213
	said = [line for line in capsys.readouterr().err.splitlines() if 'are one name' in line][0]
	assert str(tmp_path / 'two/x') + ' and ' + str(tmp_path / 'two/X') + ' are one name' in said and 'one/' not in said


@pytest.mark.parametrize('remove', [False, True], ids=['copy', 'move'])
def test_a_file_and_a_directory_that_only_a_later_destination_takes_for_one_name_are_a_clash(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, remove):
	# With -nds and -rds the file could be written into the directory on two/ as it was made there, onto its file: exit 0
	# and one content gone in 6 of 20 runs of 100 such pairs (vfat).
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/X', 'file')
	write(tmp_path / 'b/x/X', 'below')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: os.path.basename(directory) == 'two')
	assert hpcp_mod.hpcp(['a/', 'b/'], ['one/', 'two/'], single_thread=True, max_workers=1, batch=True, remove_force=remove) == 213
	said = [line for line in capsys.readouterr().err.splitlines() if 'is a directory of another source where the destination folds case' in line]
	assert said and str(tmp_path / 'two/X') in said[0] and 'a/X' in said[0]
	assert (tmp_path / 'a/X').read_text() == 'file'
	assert {**files(tmp_path / 'one'), **files(tmp_path / 'two')} == {b'x/X': b'below'}


def test_a_later_destination_is_asked_once_about_a_file_and_the_directories_it_meets(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# Every spelling it gets, its directories' too, in one question: 'x.' is 'x' on vfat.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/X', 'file')
	write(tmp_path / 'b/x/f', 'below')
	write(tmp_path / 'c/x./g', 'below too')
	asked = _answering(hpcp_mod, monkeypatch, lambda directory, first, second: os.path.basename(directory) == 'two' and first.lower().rstrip('.') == second.lower().rstrip('.'))
	assert hpcp_mod.hpcp(['a/', 'b/', 'c/'], ['one/', 'two/'], single_thread=True, max_workers=1, batch=True) == 213
	assert [sorted(names) for directory, names in asked if os.path.basename(directory) == 'two'] == [['X', 'x', 'x.']]


@pytest.mark.parametrize('listed', ['l/x/f', 'l/x/m/f'])
@pytest.mark.parametrize('dests, remove', [(['one/', 'two/'], False), (['two/'], True)], ids=['later-destination', 'one-destination-move'])
def test_a_file_and_the_directory_a_listed_path_implies_in_a_later_destination_are_a_clash(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys, listed,
		dests, remove):
	# A listed l/x/f, or l/x/m/f, implies the directory l/x, which a later destination takes for a/l/X. The net did not see the
	# directories a listed path implies, so the check never ran: with -nds -rds the file was written into l/x as it was made,
	# exit 0 and one content gone in 2 to 4 of 10 runs of 100 such pairs (vfat). The same in the only destination, moved:
	# both sources stay.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / listed, 'below')
	write(tmp_path / 'a/l/X', 'file')
	(tmp_path / 'the-list').write_text(listed + '\n')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: os.path.basename(os.path.dirname(directory)) == 'two' or os.path.basename(directory) == 'two')
	assert hpcp_mod.hpcp(['a/'], dests, source_file_list='the-list', single_thread=True, max_workers=1, batch=True, remove=remove, remove_force=remove) == 213
	said = [line for line in capsys.readouterr().err.splitlines() if 'is a directory of another source where the destination folds case' in line]
	assert said and str(tmp_path / 'two/l/X') in said[0]
	assert 'l/X' not in files(tmp_path / 'one') and 'l/X' not in files(tmp_path / 'two')
	assert (tmp_path / 'a/l/X').read_text() == 'file' and (tmp_path / listed).read_text() == 'below'


def test_a_question_that_is_asked_of_two_parts_ends_unknown_if_one_part_cannot_be_asked(tmp_path, hpcp_mod, monkeypatch):
	# Unknown, then one name: not one name. Where the first cannot be asked there is no directory to ask the second of.
	asked = _answering(hpcp_mod, monkeypatch, lambda directory, first, second: None if first.lower() == 'a' else True)
	os.makedirs(tmp_path / 'a')
	root = os.path.realpath(str(tmp_path))
	assert hpcp_mod._RealPlaces().same_place(root + '/a/X', root + '/A/x') is None and asked == [(root, ['a', 'A'])]


def test_a_question_that_is_asked_of_two_parts_stops_at_the_first_no(tmp_path, hpcp_mod, monkeypatch):
	asked = _answering(hpcp_mod, monkeypatch, lambda directory, first, second: False)
	os.makedirs(tmp_path / 'a')
	root = os.path.realpath(str(tmp_path))
	assert hpcp_mod._RealPlaces().same_place(root + '/a/X', root + '/A/x') is False and asked == [(root, ['a', 'A'])]


def test_two_questions_at_once_in_one_directory_do_not_meet(tmp_path, hpcp_mod, monkeypatch):
	# Two runs sharing a destination: a probe has a name of its own.
	real, inner = os.open, []
	def open_and_ask(path, *args, **kwargs):
		if not inner:
			inner.append(None)
			inner[0] = _one_name(hpcp_mod, str(tmp_path), 'P', 'p')
		return real(path, *args, **kwargs)
	folds = folds_case(tmp_path)  # a case-insensitive filesystem (macOS's APFS) answers one name, to each question
	monkeypatch.setattr(hpcp_mod.os, 'open', open_and_ask)
	assert _one_name(hpcp_mod, str(tmp_path), 'X', 'x') is folds and inner == [folds]
	assert os.listdir(tmp_path) == []


def test_rme_keeps_and_does_not_announce_a_directory_the_source_spells_in_another_case(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	# After a rename in case only (Empty to empty, P to p) the destination still has the old spelling, which is the new one.
	for name in ('a/empty', 'a/p/Q', 'a/k/f', 'out/Empty', 'out/P/Q', 'out/gone', 'out/k'):
		os.makedirs(tmp_path / name)
	_fold_probes(monkeypatch)
	hpcp_mod.remove_extra_dirs([str(tmp_path / 'a') + os.sep], [str(tmp_path / 'out') + os.sep])
	assert sorted(os.listdir(tmp_path / 'out')) == ['Empty', 'P', 'k'] and os.listdir(tmp_path / 'out/P') == ['Q']
	deleting = [line for line in capsys.readouterr().out.splitlines() if line.startswith('Deleting extra directory')]
	assert deleting == ['Deleting extra directory: ' + str(tmp_path / 'out/gone')]


def test_rme_still_removes_a_directory_that_is_another_directory_where_the_names_are_two(tmp_path, hpcp_mod, reset_hpcp_globals):
	folds = folds_case(tmp_path)  # a case-insensitive filesystem (macOS's APFS): out/One is the source's one, and stays
	os.makedirs(tmp_path / 'a/one')
	os.makedirs(tmp_path / 'out/One')
	os.makedirs(tmp_path / 'out/two/deep')
	hpcp_mod.remove_extra_dirs([str(tmp_path / 'a') + os.sep], [str(tmp_path / 'out') + os.sep])
	assert os.listdir(tmp_path / 'out') == (['One'] if folds else [])


needs_signal_mask = pytest.mark.skipif(not hasattr(signal, 'pthread_sigmask') or not hasattr(os, 'kill'), reason='no signal mask')


_SIGNALLED_QUESTION = """
import os, signal, sys
sys.path.insert(0, %r)
import hpcp
step, directory, name = sys.argv[1:4]
stop = getattr(signal, name)
# A runner started in the background may have them ignored.
signal.signal(stop, signal.default_int_handler if stop == signal.SIGINT else signal.SIG_DFL)
real, sent = getattr(os, step), []
def stopping(*args, **kwargs):
	if not sent:
		sent.append(True)
		os.kill(os.getpid(), stop)
	return real(*args, **kwargs)
setattr(hpcp.os, step, stopping)
try:
	hpcp._ask_names(directory, ['X', 'x'])
except KeyboardInterrupt:
	print('interrupted', sorted(os.listdir(directory)), stop in signal.pthread_sigmask(signal.SIG_BLOCK, []))
"""


def _signalled_question(tmp_path, step, name):
	return subprocess.run([sys.executable, '-c', _SIGNALLED_QUESTION % os.path.dirname(HPCP), step, str(tmp_path), name], stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


@needs_signal_mask
@pytest.mark.parametrize('step', ['open', 'mkdir', 'rmdir', 'utime'])
def test_an_interrupt_in_the_middle_of_the_question_leaves_no_probe(tmp_path, step):
	# Ctrl-C raised inside the cleanup ended it there: the probe, and the names in it, stayed. (A process of its own: a test
	# runner's threads would take the signal, which the process-wide mask does not hold back.)
	task = _signalled_question(tmp_path, step, 'SIGINT')
	assert task.stdout.decode().strip() == 'interrupted [] False', task.stdout


@needs_signal_mask
@pytest.mark.parametrize('name', ['SIGTERM', 'SIGHUP'])
@pytest.mark.parametrize('step', ['open', 'mkdir', 'rmdir'])
def test_a_stop_in_the_middle_of_the_question_ends_the_run_once_the_probe_is_gone(tmp_path, step, name):
	task = _signalled_question(tmp_path, step, name)
	assert task.returncode == -getattr(signal, name) and os.listdir(tmp_path) == [], (task.returncode, task.stdout)


@needs_signal_mask
def test_the_question_hands_the_signals_back_when_it_is_asked_nothing_is_made_either(tmp_path, hpcp_mod):
	for names in (('X', 'x'), ('x' * 300, 'X' * 300)):
		hpcp_mod._ask_names(str(tmp_path), names)
		blocked = signal.pthread_sigmask(signal.SIG_BLOCK, [])
		assert not {signal.SIGINT, signal.SIGTERM, signal.SIGHUP} & set(blocked)


def test_names_that_are_not_utf8_meet_their_other_case_and_stay_apart_from_other_bytes(folding, hpcp_mod):
	# A latin-1 'café' (the bytes of 'caf\xe9'): the net joins all three, and the directory says two cases of the ascii part are
	# one name and a different byte is another.
	skip_unless_takes(folding, b'caf\xe9')
	for directory, name in (('a', b'caf\xe9'), ('b', b'CAF\xe9'), ('c', b'caf\xe8')):
		write(folding / directory / os.fsdecode(name), directory)
	assert _copy(hpcp_mod, ['a/', 'c/']) == 0
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213


def test_rme_does_not_take_a_file_of_the_source_for_the_directory_in_another_case(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	write(tmp_path / 'a/empty', 'a file now')
	os.makedirs(tmp_path / 'out/Empty')
	_fold_probes(monkeypatch)
	hpcp_mod.remove_extra_dirs([str(tmp_path / 'a') + os.sep], [str(tmp_path / 'out') + os.sep])
	assert os.listdir(tmp_path / 'out') == []


# ---- 9.83, review round 3 ----

@pytest.mark.parametrize('source,dest', [('D', 'd/sub/'), ('D/', 'd/sub/')])
def test_a_move_into_its_own_inside_in_another_spelling_is_refused(folding, hpcp_mod, source, dest):
	# FUSE exFAT: the two spellings of D stat as two directories, so the inside of d did not look like the inside of D.
	write(folding / 'D/f', 'one')
	os.makedirs(folding / 'd', exist_ok=True)  # a case-insensitive filesystem (macOS's APFS) has it: D
	assert _move(hpcp_mod, [source], [dest]) == 241
	assert (folding / 'D/f').read_text() == 'one'


def test_a_landing_on_another_sources_file_in_another_spelling_is_refused(folding, hpcp_mod):
	# hpcp t/ s/sub/F -d s/ -rf with t/sub/f: t/sub/f lands on s/sub/F, which the move then removes. One spelling was 213.
	write(folding / 't/sub/f', 'T')
	write(folding / 's/sub/F', 'S')
	assert _move(hpcp_mod, ['t/', 's/sub/F'], ['s/']) == 213
	assert (folding / 't/sub/f').read_text() == 'T' and (folding / 's/sub/F').read_text() == 'S'


def test_a_landing_on_a_source_in_another_spelling_where_the_names_are_two_still_runs(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	folds = folds_case(tmp_path)
	write(tmp_path / 't/sub/f', 'T')
	write(tmp_path / 's/sub/F', 'S')
	if folds:
		# A case-insensitive filesystem (macOS's APFS): the names are one, and t/sub/f would land on the source s/sub/F.
		assert hpcp_mod.hpcp(['t/', 's/sub/F'], ['s/'], single_thread=True, max_workers=1, batch=True) == 213
		assert (tmp_path / 't/sub/f').read_text() == 'T' and (tmp_path / 's/sub/F').read_text() == 'S'
		return
	assert hpcp_mod.hpcp(['t/', 's/sub/F'], ['s/'], single_thread=True, max_workers=1, batch=True) == 0
	assert (tmp_path / 's/sub/f').read_text() == 'T' and (tmp_path / 's/sub/F').read_text() == 'S'


def test_an_overlay_of_names_that_do_not_fold_alike_asks_nothing(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# out/x -> y, dangling, with a/x and b/y: both land on out/y. Two binds of one directory do the same. Not a pair.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/x', 'A')
	write(tmp_path / 'b/y', 'B')
	os.makedirs(tmp_path / 'out')
	os.symlink('y', tmp_path / 'out/x')
	asked = _asked(hpcp_mod, monkeypatch)
	_copy(hpcp_mod, ['a/', 'b/'])
	assert asked == []


def test_a_landing_folds_no_name(tmp_path, hpcp_mod, monkeypatch):
	# Every file of an overlapping run asks for its landing: that costs no fold of its own.
	os.makedirs(tmp_path / 'out')
	places = hpcp_mod._RealPlaces()
	monkeypatch.setattr(hpcp_mod, '_folded', lambda path: pytest.fail('folded'))
	assert places.landing(str(tmp_path / 'out'), str(tmp_path / 'out/x')) == str(tmp_path / 'out/x')


@no_permissions_as_root
def test_a_directory_nothing_can_be_made_in_says_what_fixes_that(tmp_path, hpcp_mod):
	os.chmod(tmp_path, 0o555)
	try:
		answers, why = hpcp_mod._ask_names(str(tmp_path), ['X', 'x'])
	finally:
		os.chmod(tmp_path, 0o755)
	reason = f'nothing can be made in {tmp_path} to ask it (Permission denied): make it writable and run again'
	assert answers == {} and why == {'X': reason, 'x': reason}


def test_a_name_the_directory_refuses_says_so_and_not_to_make_it_writable(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	# A writable vfat that refuses a name (a byte its charset lacks): making it writable changes nothing.
	answers, why = hpcp_mod._ask_names(str(tmp_path), ['x' * 300, 'X' * 300])
	assert answers == {} and why['x' * 300] == f'{tmp_path} refuses the name {"x" * 300} (File name too long), so it cannot hold it'
	assert os.listdir(tmp_path) == []
	monkeypatch.chdir(tmp_path)
	real = os.mkdir
	def refusing(path, *args, **kwargs):
		# A name made in the probe, not the probe itself.
		if isinstance(path, str) and os.path.basename(os.path.dirname(_spelled(path, kwargs))).startswith('.hpcp-case-probe-'):
			raise OSError(errno.EINVAL, 'Invalid argument', path)
		return real(path, *args, **kwargs)
	write(tmp_path / 'a/X', '1')
	write(tmp_path / 'b/x', '2')
	_stand_in(monkeypatch, 'mkdir', refusing)
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213
	error = capsys.readouterr().err
	assert 'refuses the name X (Invalid argument), so it cannot hold it' in error and 'writable' not in error


def test_a_mount_that_refuses_writes_says_so(tmp_path, hpcp_mod, monkeypatch):
	monkeypatch.setattr(os, 'mkdir', lambda *args, **kwargs: (_ for _ in ()).throw(OSError(errno.EROFS, 'Read-only file system')))
	answers, why = hpcp_mod._ask_names(str(tmp_path), ['X', 'x'])
	assert answers == {} and why['X'].endswith('(Read-only file system): mount it read-write and run again')


_STOPPED_AFTER_MKDIR = """
import os, signal, sys
sys.path.insert(0, %r)
import hpcp
signal.signal(signal.SIGINT, signal.default_int_handler)
real = os.mkdir
def interrupted(path, *args, **kwargs):
	real(path, *args, **kwargs)
	os.kill(os.getpid(), signal.SIGINT)
hpcp.os.mkdir = interrupted
try:
	hpcp._ask_names(sys.argv[1], ['X', 'x'])
except KeyboardInterrupt:
	print('interrupted', sorted(os.listdir(sys.argv[1])))
"""


@needs_signal_mask
def test_a_stop_right_after_the_probe_is_made_waits_for_it_to_go(tmp_path):
	# The mask is set before mkdir: a Ctrl-C the moment it returns must not leave the probe. (A process of its own, as above.)
	task = subprocess.run([sys.executable, '-c', _STOPPED_AFTER_MKDIR % os.path.dirname(HPCP), str(tmp_path)], stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
	assert task.stdout.decode().strip() == 'interrupted []', task.stdout


@needs_signal_mask
def test_the_question_leaves_a_signal_blocked_that_was_blocked(tmp_path, hpcp_mod):
	before = signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGHUP])
	try:
		hpcp_mod._ask_names(str(tmp_path), ['X', 'x'])
		assert signal.SIGHUP in signal.pthread_sigmask(signal.SIG_BLOCK, [])
	finally:
		signal.pthread_sigmask(signal.SIG_SETMASK, before)


def test_one_name_in_one_destination_and_none_in_another_says_one_name(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/X', '1')
	write(tmp_path / 'b/x', '2')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: True if os.path.basename(directory) == 'two' else None)
	assert hpcp_mod.hpcp(['a/', 'b/'], ['one/', 'two/'], single_thread=True, max_workers=1, batch=True) == 213
	error = capsys.readouterr().err
	assert 'are one name where the destination folds case' in error and 'may be one name' not in error


def _clashes(capsys, path):
	return [line for line in capsys.readouterr().err.splitlines() if line.startswith('Destination clash') and line.endswith(f'not copying {path} over it')]


def test_a_third_spelling_is_refused_once(folding, hpcp_mod, capsys):
	for directory, name in (('a', 'Ab'), ('b', 'aB'), ('c', 'AB')):
		write(folding / directory / name, directory)
	assert _copy(hpcp_mod, ['a/', 'b/', 'c/']) == 213
	assert len(_clashes(capsys, str(folding / 'c/AB'))) == 1


def test_a_file_against_a_directory_and_a_kept_file_is_refused_once(folding, hpcp_mod, capsys):
	write(folding / 'a/Ab', 'file')
	write(folding / 'b/aB/f', 'below')
	write(folding / 'c/AB', 'file too')
	assert _copy(hpcp_mod, ['a/', 'b/', 'c/']) == 213
	assert len(_clashes(capsys, str(folding / 'c/AB'))) == 1


def test_an_overlay_through_another_spelling_is_asked_in_every_destination(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/D/f', 'one')
	write(tmp_path / 'b/d/f', 'two')
	for dest in ('one/D', 'two/D'):
		os.makedirs(tmp_path / dest)
	_beside(tmp_path / 'one', 'd', 'D')
	_beside(tmp_path / 'two', 'd', 'D')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: os.path.basename(directory) == 'two')
	assert hpcp_mod.hpcp(['a/', 'b/'], ['one/', 'two/'], single_thread=True, max_workers=1, batch=True) == 213


def test_rme_keeps_a_directory_a_bare_relative_source_spells_in_another_case(folding, hpcp_mod):
	os.makedirs(folding / 'a')
	os.makedirs(folding / 'out/A')
	hpcp_mod.remove_extra_dirs(['a'], ['out/'])
	assert os.listdir(folding / 'out') == ['A']


@no_permissions_as_root
def test_rme_with_a_source_directory_it_cannot_list_does_not_crash(folding, hpcp_mod):
	os.makedirs(folding / 'p/a')
	os.makedirs(folding / 'out/a/X')
	os.chmod(folding / 'p/a', 0o100)
	try:
		hpcp_mod.remove_extra_dirs(['p/a/'], ['out/a/'])
	finally:
		os.chmod(folding / 'p/a', 0o755)


def test_a_tree_copied_onto_itself_in_another_spelling_is_no_clash(folding, hpcp_mod):
	# Its own files are not other sources: each lands on itself, which the identical check skips.
	write(folding / 'D/f', 'one')
	write(folding / 'D/sub/g', 'two')
	# D/sub/ as well, so that the roots meet and every landing is compared with the files the run reads.
	assert hpcp_mod.hpcp(['D/', 'D/sub/'], ['d/'], single_thread=True, max_workers=1, batch=True) == 0


def test_rme_still_removes_a_file_in_another_spelling_where_the_expected_name_is_not_there(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# The name the copy would have written is not there: what is there in another case is another file. (A case-insensitive
	# filesystem, macOS's APFS, finds that name there: out/X is it, and stays.)
	folds = folds_case(tmp_path)
	write(tmp_path / 'a/x', 'new')
	write(tmp_path / 'out/X', 'other')
	monkeypatch.setattr(sys.stdin, 'isatty', lambda: True)
	monkeypatch.setattr('builtins.input', lambda: 'y')
	hpcp_mod.remove_extra_files([str(tmp_path / 'a/x')], [str(tmp_path / 'out') + '/'], 1, False, 1, single_thread=True, src_paths=[str(tmp_path / 'a') + '/'])
	assert os.listdir(tmp_path / 'out') == (['X'] if folds else [])


def test_rme_keeps_a_directory_in_another_spelling_that_cannot_be_asked_about(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	os.makedirs(tmp_path / 'a/empty')
	os.makedirs(tmp_path / 'out/Empty')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: None)
	hpcp_mod.remove_extra_dirs([str(tmp_path / 'a') + os.sep], [str(tmp_path / 'out') + os.sep])
	assert os.listdir(tmp_path / 'out') == ['Empty']


def test_a_file_against_a_directory_that_cannot_be_asked_says_why(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/X', 'file')
	write(tmp_path / 'b/x/f', 'below')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: None)
	assert _copy(hpcp_mod, ['a/', 'b/']) == 213
	assert 'may be one name, and the destination cannot be asked: the reason given' in capsys.readouterr().err


# ---- 9.83, review round 4 ----

@pytest.mark.parametrize('move', [False, True], ids=['copy', 'move'])
def test_a_link_in_the_destination_onto_a_source_file_in_another_spelling_is_replaced(folding, hpcp_mod, move):
	# out/d -> ../s/d, with t/d/f and s/d/F: 9.83 wrote t/d/f through the link onto s/d/F (exit 0, S gone), 9.84 refused (213).
	# The link is replaced now: t/d/f lands in a directory out/d, and s/d/F is never written.
	write(folding / 't/d/f', 'T')
	write(folding / 's/d/F', 'S')
	os.makedirs(folding / 'out')
	os.symlink('../s/d', folding / 'out/d')
	assert hpcp_mod.hpcp(['t/', 's/d/F'], ['out/'], single_thread=True, max_workers=1, batch=True, remove=move, remove_force=move) == 0
	assert (folding / 'out/d/f').read_text() == 'T' and not os.path.islink(folding / 'out/d') and (folding / 'out/F').read_text() == 'S'
	assert (folding / 's/d/F').exists() != move and (folding / 't/d/f').exists() != move


@utf8_names
@pytest.mark.parametrize('source,dest', [('s', 'S'), ('s', 's.'), ('\u03c3', '\u03c2'), ('e\u0301', '\u00e9')], ids=['case', 'dot', 'sigma', 'nfd'])
def test_a_landing_on_a_source_file_through_a_destination_in_another_spelling_with_a_number_of_its_own_is_refused(folding, hpcp_mod, source, dest):
	# The destination is the source directory in another spelling, as FUSE exFAT shows it: a directory with a number of its own.
	# lower() picked out only the case.
	write(folding / 't/sub/f', 'T')
	write(folding / source / 'sub/F', 'S')
	os.makedirs(folding / dest, exist_ok=True)  # a case- and form-insensitive filesystem (macOS's APFS) has it: the source
	assert _move(hpcp_mod, ['t/', source + '/sub/F'], [dest + '/']) == 213
	assert (folding / 't/sub/f').read_text() == 'T' and (folding / source / 'sub/F').read_text() == 'S'


def test_a_landing_on_a_source_file_in_another_spelling_stops_the_run_where_no_roots_meet(folding, hpcp_mod):
	# S another spelling of s with a number of its own: no root lies in another, and t/f lands on s/sub/F. As in one spelling,
	# nothing is copied.
	write(folding / 's/sub/F', 'S')
	write(folding / 't/f', 'T')
	write(folding / 'u/g', 'U')
	folds = same_name(folding, 'S', 's')
	os.makedirs(folding / 'S/sub', exist_ok=True)  # a case-insensitive filesystem (macOS's APFS) has it: s/sub
	assert hpcp_mod.hpcp(['s/sub/F', 't/f', 'u/g'], ['S/sub/'], single_thread=True, max_workers=1, batch=True) == 213
	assert os.listdir(folding / 'S/sub') == (['F'] if folds else []) and (folding / 's/sub/F').read_text() == 'S'


def test_a_landing_on_a_source_file_in_another_spelling_that_cannot_be_asked_about_is_refused(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 't/sub/f', 'T')
	write(tmp_path / 's/sub/F', 'S')
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: None)
	assert _move(hpcp_mod, ['t/', 's/sub/F'], ['s/']) == 213
	assert (tmp_path / 't/sub/f').read_text() == 'T' and (tmp_path / 's/sub/F').read_text() == 'S'


def _counting(hpcp_mod, monkeypatch):
	real, asked = hpcp_mod._ask_names, []
	monkeypatch.setattr(hpcp_mod, '_ask_names', lambda directory, names: asked.append(list(names)) or real(directory, names))
	return asked


def test_names_that_fold_alike_are_asked_about_in_one_probe_however_many(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# Names in a legacy encoding (cp1251 surnames) are not UTF-8, and the net folds every byte past ASCII alike, so names of one
	# length meet: a pair at a time, 3,000 of them made 902,303 probes.
	skip_unless_takes(tmp_path, b'\xc0\xe0.pdf')
	monkeypatch.chdir(tmp_path)
	os.makedirs(tmp_path / 'a')
	for number in range(200):
		with open(os.fsencode(str(tmp_path / 'a')) + b'/' + bytes([0xc0 + number % 32, 0xe0 + number // 32]) + b'.pdf', 'w'):
			pass
	asked = _counting(hpcp_mod, monkeypatch)
	assert _copy(hpcp_mod, ['a/']) == 0
	assert [len(names) for names in asked] == [200] and len(os.listdir(tmp_path / 'out')) == 200


def test_rme_asks_a_question_once_however_many_directories_lie_below(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# out/Data beside the source's data/ (and DATA/), with directories below: each asked the same question again (5,001 for 5,000).
	# A case-insensitive filesystem (macOS's APFS) holds DATA and data as one: the source has one spelling there.
	spellings = ['DATA', 'Data'] if folds_case(tmp_path) else ['DATA', 'Data', 'data']
	os.makedirs(tmp_path / 'src/DATA')
	for number in range(50):
		os.makedirs(tmp_path / 'src/data' / ('d%d' % number))
		os.makedirs(tmp_path / 'out/Data' / ('d%d' % number))
	_fold_probes(monkeypatch)
	asked = _counting(hpcp_mod, monkeypatch)
	hpcp_mod.remove_extra_dirs([str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep])
	assert len(asked) == 1 and sorted(asked[0]) == spellings and len(os.listdir(tmp_path / 'out/Data')) == 50


def test_a_spelling_the_run_meets_later_is_asked_about_with_the_others(tmp_path, hpcp_mod, monkeypatch):
	_fold_probes(monkeypatch)
	root = os.path.realpath(str(tmp_path))
	places = hpcp_mod._RealPlaces()
	assert places.same_place(root + '/X', root + '/x') is True
	assert places.same_place(root + '/x', root + '/x.') is True and places.same_place(root + '/X', root + '/y') is False


def test_rme_keeps_a_directory_that_one_of_two_merged_source_directories_has(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# a/Data/y and a/data/x merge on a folding destination: out/Data/x came from a/data, and a/Data, tried first, has no x.
	for name in ('a/Data/y', 'a/data/x', 'out/Data/x', 'out/Data/y'):
		os.makedirs(tmp_path / name)
	_fold_probes(monkeypatch)
	real = os.listdir
	monkeypatch.setattr(os, 'listdir', lambda path='.': sorted(real(path)))
	hpcp_mod.remove_extra_dirs([str(tmp_path / 'a') + os.sep], [str(tmp_path / 'out') + os.sep])
	assert sorted(os.listdir(tmp_path / 'out/Data')) == ['x', 'y']


def _probes_folding_case(monkeypatch, readable=True):
	"""Names made, removed and looked up in a probe directory are lowercased; one looked up (stat) is not found unless readable
	(vfat with iocharset=utf8 finds only the one spelling)."""
	def lowering(real, lookup=False):
		def call(path, *args, **kwargs):
			if isinstance(path, str):
				directory, name = os.path.split(_spelled(path, kwargs))
				if os.path.basename(directory).startswith('.hpcp-case-probe-'):
					if lookup and not readable:
						raise FileNotFoundError(errno.ENOENT, 'No such file or directory', path)
					path = os.path.join(os.path.dirname(path), name.lower())
			return real(path, *args, **kwargs)
		return call
	_stand_in(monkeypatch, 'mkdir', lowering(os.mkdir))
	_stand_in(monkeypatch, 'rmdir', lowering(os.rmdir))
	_stand_in(monkeypatch, 'stat', lowering(os.stat, lookup=True))


@pytest.mark.parametrize('readable', [True, False], ids=['by-number', 'each-asked-alone'])
def test_a_name_that_is_there_already_is_one_name_with_the_one_that_holds_it(tmp_path, hpcp_mod, monkeypatch, readable):
	_probes_folding_case(monkeypatch, readable)
	assert hpcp_mod._ask_names(str(tmp_path), ['X', 'Y', 'x', 'y', 'z']) == ({'X': 'X', 'Y': 'Y', 'x': 'X', 'y': 'Y', 'z': 'z'}, {})
	assert os.listdir(tmp_path) == []


@pytest.mark.parametrize('number,fix', [(errno.ENOSPC, 'free some space there'), (errno.EDQUOT, 'free some of the quota'), (errno.EIO, 'let directories be made there')],
	ids=['nospace', 'quota', 'io'])
def test_a_probe_name_that_cannot_be_made_says_what_fixes_that_and_not_that_the_name_is_refused(tmp_path, hpcp_mod, monkeypatch, number, fix):
	real = os.mkdir
	def failing(path, *args, **kwargs):
		if isinstance(path, str) and '.hpcp-case-probe-' in _spelled(path, kwargs) and os.path.basename(path) == 'x':
			raise OSError(number, os.strerror(number), path)
		return real(path, *args, **kwargs)
	_stand_in(monkeypatch, 'mkdir', failing)
	answers, why = hpcp_mod._ask_names(str(tmp_path), ['X', 'x'])
	assert answers == {} and why['x'] == f'nothing can be made in {tmp_path} to ask it ({os.strerror(number)}): {fix} and run again', why
	assert os.listdir(tmp_path) == []
	# Where nothing can be made, the listing answers: names in it are names of their own. A case-insensitive filesystem
	# (macOS's APFS) holds X alone there, and x is asked, which cannot be done: run again.
	write(tmp_path / 'X')
	write(tmp_path / 'x')
	if os.listdir(tmp_path) == ['X']:
		assert hpcp_mod._ask_names(str(tmp_path), ['X', 'x']) == ({'X': 'X'}, {'x': why['x']})
	else:
		assert hpcp_mod._ask_names(str(tmp_path), ['X', 'x']) == ({'X': 'X', 'x': 'x'}, {})


def test_a_probe_that_fails_on_the_way_leaves_nothing(tmp_path, hpcp_mod, monkeypatch):
	# The second name's mkdir raises what is no OSError: the first name and the probe still go.
	real, made = os.mkdir, []
	def failing(path, *args, **kwargs):
		if len(made) == 2:
			raise MemoryError
		made.append(real(path, *args, **kwargs))
	_stand_in(monkeypatch, 'mkdir', failing)
	with pytest.raises(MemoryError):
		hpcp_mod._ask_names(str(tmp_path), ['X', 'x'])
	assert len(made) == 2 and os.listdir(tmp_path) == []


@utf8_names
def test_paths_in_different_buckets_are_never_one_place(tmp_path, hpcp_mod, monkeypatch):
	# The buckets only find the candidates: a pair same_place may take for one (or cannot tell) shares one.
	root = os.path.realpath(str(tmp_path))
	for name in ('d', 'D', 'e', 'E'):
		os.makedirs(os.path.join(root, name), exist_ok=True)  # a case-insensitive filesystem (macOS's APFS) has D: d
	paths = [os.path.join(root, d, f) for d in ('d', 'D', 'e', 'E') for f in ('x', 'X', '\u00e9', 'e\u0301', 'q', 'Q')]
	def pair(directory, first, second):
		if 'q' in (first.lower(), second.lower()) or {first, second} == {'e', 'E'}:
			return None
		return first.lower() == second.lower() or unicodedata.normalize('NFC', first) == unicodedata.normalize('NFC', second)
	_answering(hpcp_mod, monkeypatch, pair)
	places = hpcp_mod._RealPlaces()
	places.expect(paths)
	for first in paths:
		for second in paths:
			if hpcp_mod._folded(first) == hpcp_mod._folded(second) and places.bucket(first) != places.bucket(second):
				assert places.same_place(first, second) is False, (first, second)


def test_a_filesystem_that_gives_no_numbers_does_not_make_every_name_one(tmp_path, hpcp_mod, monkeypatch):
	# A folding directory whose entries all stat with the number 0 (a filesystem that gives none): 0 is no number, so equal
	# zeros prove nothing and each made name is asked alone. Taken for a number, y would be answered as X, the first made.
	_probes_folding_case(monkeypatch)
	real = os.stat
	def numberless(path, *args, **kwargs):
		st = real(path, *args, **kwargs)
		if isinstance(path, str) and os.path.basename(os.path.dirname(_spelled(path, kwargs))).startswith('.hpcp-case-probe-'):
			return os.stat_result((st.st_mode, 0) + tuple(st[2:10]))
		return st
	_stand_in(monkeypatch, 'stat', numberless)
	assert hpcp_mod._ask_names(str(tmp_path), ['X', 'Y', 'x', 'y']) == ({'X': 'X', 'Y': 'Y', 'x': 'X', 'y': 'Y'}, {})
	assert os.listdir(tmp_path) == []


def test_a_name_that_is_there_already_but_alone_with_none_is_one_that_cannot_be_asked(tmp_path, hpcp_mod, monkeypatch):
	# The directory takes z for a name it holds once a and b are made, and for neither of them alone: no answer is a guess.
	real = os.mkdir
	def making(path, *args, **kwargs):
		directory, name = os.path.split(_spelled(path, kwargs))
		if name == 'z' and len(os.listdir(directory)) > 1:
			raise FileExistsError(errno.EEXIST, 'File exists', path)
		return real(path, *args, **kwargs)
	_stand_in(monkeypatch, 'mkdir', making)
	answers, why = hpcp_mod._ask_names(str(tmp_path), ['a', 'b', 'z'])
	assert answers == {'a': 'a', 'b': 'b'} and why == {'z': f'{tmp_path} takes z for a name it holds, and cannot say which'}
	assert os.listdir(tmp_path) == []


def test_an_overlay_through_a_link_of_names_that_do_not_fold_alike_asks_nothing_of_a_directory_on_the_way(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# a/D/x and b/d/y land on one file through out/d/y -> ../D/x: D and d fold alike, x and y do not, so it is no pair.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'a/D/x', 'A')
	write(tmp_path / 'b/d/y', 'B')
	os.makedirs(tmp_path / 'out/D')
	os.makedirs(tmp_path / 'out/d', exist_ok=True)  # a case-insensitive filesystem (macOS's APFS) has it: out/D
	os.symlink('../D/x', tmp_path / 'out/d/y')
	asked = _asked(hpcp_mod, monkeypatch)
	_copy(hpcp_mod, ['a/', 'b/'])
	assert asked == []


def test_both_paths_of_a_question_are_asked_about_together(tmp_path, hpcp_mod):
	root = os.path.realpath(str(tmp_path))
	places = hpcp_mod._RealPlaces()
	places.expect([root + '/X', root + '/x'])
	real, asked = hpcp_mod._ask_names, []
	hpcp_mod._ask_names = lambda directory, names: asked.append(list(names)) or real(directory, names)
	try:
		assert places.same_place(root + '/x', root + '/x.') is False
	finally:
		hpcp_mod._ask_names = real
	assert asked == [['X', 'x', 'x.']]


def test_a_tree_onto_another_spelling_of_itself_that_is_another_directory_compares_no_pair_of_names(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch):
	# Each landing in A folds like every file read in a, as legacy names do: only those that may be one place are compared.
	skip_unless_takes(tmp_path, b'\xc0\xe0.pdf')
	skip_unless_apart(tmp_path, ('A', 'a'))
	monkeypatch.chdir(tmp_path)
	os.makedirs(tmp_path / 'a')
	os.makedirs(tmp_path / 'A')
	for number in range(200):
		with open(os.fsencode(str(tmp_path / 'a')) + b'/' + bytes([0xc0 + number % 32, 0xe0 + number // 32]) + b'.pdf', 'w'):
			pass
	real, compared = hpcp_mod._RealPlaces.same_place, []
	monkeypatch.setattr(hpcp_mod._RealPlaces, 'same_place', lambda self, first, second: compared.append(first) or real(self, first, second))
	assert hpcp_mod.hpcp(['a/'], ['A/'], single_thread=True, max_workers=1, batch=True) == 0
	assert len(os.listdir(tmp_path / 'A')) == 200 and len(compared) < 10, len(compared)


def test_names_that_cannot_be_asked_about_meet_only_the_names_that_fold_like_them(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	monkeypatch.chdir(tmp_path)
	for directory, name in (('a', 'X'), ('b', 'x'), ('c', 'Y'), ('d', 'y')):
		write(tmp_path / directory / name, directory)
	_answering(hpcp_mod, monkeypatch, lambda directory, first, second: None)
	assert _copy(hpcp_mod, ['a/', 'b/', 'c/', 'd/']) == 213
	said = [line for line in capsys.readouterr().err.splitlines() if line.endswith('not copying %s over it' % (tmp_path / 'd/y'))]
	assert len(said) == 1 and '%s and %s may be one name' % (tmp_path / 'out/y', tmp_path / 'out/Y') in said[0], said
	assert files(tmp_path / 'out') == {b'X': b'a', b'Y': b'c'}


def test_a_name_found_among_several_made_costs_no_probe_of_its_own(tmp_path, hpcp_mod, monkeypatch):
	# The numbers say which name holds it: asking each made name alone is only for when they cannot.
	_probes_folding_case(monkeypatch)
	asked = _counting(hpcp_mod, monkeypatch)
	assert hpcp_mod._ask_names(str(tmp_path), ['X', 'Y', 'Z', 'y'])[0]['y'] == 'Y'
	assert asked == [['X', 'Y', 'Z', 'y']]


def test_a_name_that_is_there_already_says_why_each_made_name_alone_could_not_say(tmp_path, hpcp_mod, monkeypatch):
	# Asked alone, a then b: the first question finds no space, the second no permission. Both reasons are the fix.
	real_mkdir, probes = os.mkdir, []
	def making(path, *args, **kwargs):
		directory, name = os.path.split(_spelled(path, kwargs))
		if name.startswith('.hpcp-case-probe-'):
			probes.append(path)
			if len(probes) == 2:
				raise OSError(errno.ENOSPC, 'No space left on device', path)
			if len(probes) == 3:
				raise PermissionError(errno.EACCES, 'Permission denied', path)
		elif name == 'z' and len(os.listdir(directory)) > 1:
			raise FileExistsError(errno.EEXIST, 'File exists', path)
		return real_mkdir(path, *args, **kwargs)
	_stand_in(monkeypatch, 'mkdir', making)
	answers, why = hpcp_mod._ask_names(str(tmp_path), ['a', 'b', 'z'])
	assert answers == {'a': 'a', 'b': 'b'} and why['z'].startswith(f'{tmp_path} takes z for a name it holds, and cannot say which; ')
	assert 'free some space there' in why['z'] and 'make it writable' in why['z'], why
	assert os.listdir(tmp_path) == []


@no_permissions_as_root
def test_a_landing_on_a_source_file_that_cannot_be_asked_about_says_why_and_not_that_it_is_the_source(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 't/sub/f', 'T')
	write(tmp_path / 's/sub/F', 'S')
	os.chmod(tmp_path / 's/sub', 0o555)
	try:
		assert _move(hpcp_mod, ['t/', 's/sub/F'], ['s/']) == 213
	finally:
		os.chmod(tmp_path / 's/sub', 0o755)
	error = capsys.readouterr().err
	assert 'which is the source file' not in error and f'may land on the source file {tmp_path}/s/sub/F' in error, error[-2000:]
	assert f'nothing can be made in {tmp_path}/s/sub to ask it (Permission denied): make it writable and run again' in error
	assert (tmp_path / 't/sub/f').read_text() == 'T' and (tmp_path / 's/sub/F').read_text() == 'S'



def test_a_question_that_cannot_be_asked_gives_the_reasons_of_its_own_two_names(tmp_path, hpcp_mod, monkeypatch):
	# One group, two names unknown for different reasons: the pair X and x is told about x, not about x. too.
	monkeypatch.setattr(hpcp_mod, '_ask_names', lambda directory, names: ({'X': 'X'}, {'x.': 'the reason for x.', 'x': 'the reason for x'}))
	root = os.path.realpath(str(tmp_path))
	places = hpcp_mod._RealPlaces()
	places.expect([root + '/X', root + '/x.', root + '/x'])
	assert places.same_place(root + '/X', root + '/x') is None
	assert places.cannot_ask(root + '/X', root + '/x') == 'the reason for x'


def test_a_destination_the_filesystem_will_not_make_is_an_error_not_a_crash(tmp_path, hpcp_mod, reset_hpcp_globals, monkeypatch, capsys):
	# exFAT mounted iocharset=cp1251 refuses 'x.' with ENAMETOOLONG: hpcp t/ -d out/x./ ended in a traceback, exit 70.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 't/f', 'T')
	real = hpcp_mod._makedirs
	def refusing(name, *args, **kwargs):
		if os.path.basename(name.rstrip(os.sep)) == 'x.':
			raise OSError(errno.ENAMETOOLONG, 'File name too long', name)
		return real(name, *args, **kwargs)
	monkeypatch.setattr(hpcp_mod, '_makedirs', refusing)
	assert hpcp_mod.hpcp(['t/'], ['out/x./'], single_thread=True, max_workers=1, batch=True, remove_force=True) == 202
	assert 'Directory sync error: cannot make out/x./ (File name too long), ignoring it' in capsys.readouterr().err
	assert (tmp_path / 't/f').read_text() == 'T'
