'''hpcp 10.08: a mirror (-rme) never cleans '/', and asks before it removes a folder as before a file.'''
import os
import sys

import pytest

import hpcp
from test_1006_images import _Tools, _file
from test_1006_names import names
from test_landings import run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')


# ---- '/' is not cleaned

def _nothing_runs(monkeypatch):
	# (Whatever would copy, list or remove fails the test: a run that is not refused must not get to '/'.)
	for step in ('_settle_destinations', 'process_copy', '_makedirs', 'get_file_list', '_walk', '_remove_listed_files', '_remove_items'):
		monkeypatch.setattr(hpcp, step, lambda *args, **kwargs: 1 / 0)


@pytest.mark.parametrize('sources, destinations', [
	(['src/'], ['/']), (['src/'], ['//']), (['src/'], ['/.']), (['src/'], ['to-root']), (['src/'], ['to-root/']), (['src/'], ['{up}']), (['src/'], ['{up}/']),
	(['src'], ['/']), (['src'], ['to-root']), (['src/', 'f'], ['to-root']), (['f'], ['/']), (['f'], ['to-root']),
	(['src/'], ['new/', '/']), (['src/'], ['/', 'new/']), (['src', '/'], [])], ids=str)
@pytest.mark.parametrize('how', [{}, {'remove_force': True}, {'directory_only': True}], ids=['', '-rf', '-do'])
def test_a_mirror_onto_the_root_directory_is_refused(tmp_path, monkeypatch, reset_hpcp_globals, sources, destinations, how):
	# ('-d "$DEST/"' with DEST not set. 10.07 removed every empty folder of the system, and by a link to '/' every file too.)
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'f')
	os.symlink(os.sep, str(tmp_path / 'to-root'))
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))
	_nothing_runs(monkeypatch)
	up = os.path.relpath(os.sep, os.path.realpath(str(tmp_path)))
	assert hpcp.hpcp(sources, [path.format(up=up) for path in destinations], remove_extra=True, **how) == 241
	assert not (tmp_path / 'new').exists()


def test_a_mirror_onto_a_bind_mount_of_the_root_directory_is_refused(tmp_path, monkeypatch, reset_hpcp_globals, capsys):
	write(tmp_path / 'src' / 'a')
	(tmp_path / 'bound').mkdir()
	look = os.lstat
	monkeypatch.setattr(hpcp.os, 'lstat', lambda path, *args, **kwargs: look(os.sep if str(path).rstrip(os.sep) == str(tmp_path / 'bound') else path, *args, **kwargs))
	_nothing_runs(monkeypatch)
	assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], [str(tmp_path / 'bound')], remove_extra=True, remove_force=True) == 241
	said = capsys.readouterr().err
	assert 'will not clean the filesystem root (' + str(tmp_path / 'bound') in said and 'hpcp opt/ -d /opt/ -rme' in said


def test_a_copy_onto_the_root_directory_and_a_mirror_into_it_are_not_refused(tmp_path, monkeypatch, reset_hpcp_globals):
	reached = []
	def settle(sources, dests, *args, **kwargs):
		reached.append(dests)
		raise RuntimeError('User requested stop: far enough')
	_nothing_runs(monkeypatch)
	monkeypatch.setattr(hpcp, '_settle_destinations', settle)
	write(tmp_path / 'src' / 'a')
	source = str(tmp_path / 'src') + os.sep
	assert hpcp.hpcp([source], ['/']) == 147
	assert hpcp.hpcp([source], ['/usr/'], remove_extra=True) == 147
	assert reached == [['/'], ['/usr/']]


@pytest.mark.parametrize('tree', ['/', '//', 'to-root/', '..'])
def test_a_stored_list_does_not_clean_the_root_directory(tmp_path, monkeypatch, reset_hpcp_globals, tree):
	# ('hpcp "$NODE/" -fl LIST -rme -rf' with NODE not set: 10.07 left what the list names, 'etc/hosts' say, and removed the rest.)
	write(tmp_path / 'list', './\netc/\netc/hosts\n')
	os.symlink(os.sep, str(tmp_path / 'to-root'))
	monkeypatch.chdir('/usr' if tree == '..' else str(tmp_path))
	_nothing_runs(monkeypatch)
	assert hpcp.hpcp([tree], target_file_list=str(tmp_path / 'list'), remove_extra=True, remove_force=True) == 241


# ---- A folder is asked about as a file is

def _mirrored(tmp_path):
	'''A mirror of src/ in out/, where three folders are extra, one in another.'''
	write(tmp_path / 'src' / 'd' / 'a')
	write(tmp_path / 'out' / 'd' / 'a')
	os.utime(str(tmp_path / 'src' / 'd' / 'a'), (1_600_000_000, 1_600_000_000))
	os.utime(str(tmp_path / 'out' / 'd' / 'a'), (1_600_000_000, 1_600_000_000))
	(tmp_path / 'out' / 'gone' / 'deep').mkdir(parents=True)
	(tmp_path / 'out' / 'd' / 'also').mkdir()


@pytest.mark.parametrize('flags', [[], ['-do'], ['-s']], ids=['', '-do', '-s'])
def test_a_mirror_with_no_terminal_removes_no_folder(tmp_path, flags):
	# (10.07 removed them all, with exit code 0, where only folders were extra.)
	_mirrored(tmp_path)
	rc, output = run(['src/', '-d', 'out/', '-rme'] + flags, tmp_path)
	assert rc == 147 and b'Not deleting extra directories as stdin is not a tty' in output and b'Deleting extra directory' not in output, output
	assert names(tmp_path / 'out') == ['d/a', 'd/also/', 'gone/deep/']
	assert sorted(line for line in output.decode().splitlines() if line in ('out/gone', 'out/gone/deep', 'out/d/also')) == ['out/d/also', 'out/gone', 'out/gone/deep']
	rc, output = run(['src/', '-d', 'out/', '-rme', '-rf'] + flags, tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['d/a'] and b'(y/n)' not in output and output.count(b'Deleting extra directory: ') == 3, output


def _asked(monkeypatch, capsys, answer='y'):
	'''What was printed before each question.'''
	shown = []
	def say(*args):
		shown.append(capsys.readouterr().out)
		return answer
	monkeypatch.setattr(hpcp.sys.stdin, 'isatty', lambda: True, raising=False)
	monkeypatch.setattr('builtins.input', say)
	return shown


@pytest.mark.parametrize('answer', ['y', 'n'])
@pytest.mark.parametrize('how', ['folders', 'both', '-do'])
def test_a_mirror_asks_once_and_names_all_that_goes(tmp_path, monkeypatch, reset_hpcp_globals, capsys, how, answer):
	# (Where files were extra too, 10.07 asked about these alone and removed the folders with them.)
	_mirrored(tmp_path)
	if how == 'both':
		write(tmp_path / 'out' / 'gone' / 'f')
	before = names(tmp_path / 'out')
	monkeypatch.chdir(tmp_path)
	shown = _asked(monkeypatch, capsys, answer)
	assert hpcp.hpcp(['src/'], ['out/'], remove_extra=True, directory_only=how == '-do', single_thread=True) == (0 if answer == 'y' else 147)
	assert names(tmp_path / 'out') == (['d/a'] if answer == 'y' else before)
	assert len(shown) == 1
	extra = {'out/gone', 'out/gone/deep', 'out/d/also'} | ({str(tmp_path / 'out' / 'gone' / 'f')} if how == 'both' else set())
	assert extra <= set(shown[0].splitlines()), shown[0]


@pytest.mark.parametrize('what', ['nothing', 'excluded-file', 'excluded-folder', 'fifo', 'source', 'file-of-do'])
@pytest.mark.parametrize('deep', [False, True], ids=['', 'deep'])
def test_a_mirror_does_not_ask_about_a_folder_that_stays(tmp_path, what, deep):
	# (A nightly mirror would else end with 147 each time, for a folder that no answer removes. 10.07 said 'Deleting extra directory'.)
	write(tmp_path / 'src' / 'a')
	old = tmp_path / 'out' / 'old' / 'deep' if deep else tmp_path / 'out' / 'old'
	sources, flags = ['src/'], []
	if what != 'nothing':
		old.mkdir(parents=True)
	if what == 'excluded-file':
		write(old / 'x.log')
		flags = ['-e', '*.log']
	elif what == 'excluded-folder':
		(old / 'cache').mkdir()
		flags = ['-e', 'cache/']
	elif what == 'fifo':
		os.mkfifo(str(old / 'pipe'))
	elif what == 'source':
		(old / 's').mkdir()
		sources.append(os.path.relpath(str(old / 's'), str(tmp_path)) + '/')
	elif what == 'file-of-do':
		write(old / 'f')
		flags = ['-do']
	before = names(tmp_path / 'out') if what != 'nothing' else []
	rc, output = run(sources + ['-d', 'out/', '-rme'] + flags, tmp_path)
	assert rc == 0 and b'Deleting' not in output and b'in dest but not in src:\nout' not in output, output
	assert names(tmp_path / 'out') == sorted(before + ([] if what == 'file-of-do' else ['a']))


def test_a_folder_goes_where_only_one_beside_it_stays(tmp_path):
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / 'old' / 'kept' / 'x.log')
	(tmp_path / 'out' / 'old' / 'empty').mkdir()
	write(tmp_path / 'out' / 'old' / 'filled' / 'f')
	rc, output = run(['src/', '-d', 'out/', '-rme', '-rf', '-e', '*.log'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['a', 'old/kept/x.log'], output
	assert sorted(line for line in output.decode().splitlines() if line.startswith('Deleting')) == ['Deleting extra directory: out/old/empty',
		'Deleting extra directory: out/old/filled'] and b'Keeping' not in output


def test_a_mirror_does_not_ask_about_the_folder_of_a_tracked_link_target(tmp_path):
	# (-lt puts a target that is a folder in one that no source has: out/shared.)
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'shared' / 't' / 'f')
	(tmp_path / 'b').mkdir()
	os.symlink('../shared/t', str(tmp_path / 'b' / 'l'))
	for _ in range(2):
		rc, output = run(['src/', 'b', '-d', 'out/', '-rme', '-lt'], tmp_path)
		assert rc == 0 and b'Deleting' not in output and names(tmp_path / 'out') == ['a', 'b/l', 'shared/t/f'], output


def test_a_folder_made_while_the_question_waits_stays(tmp_path, monkeypatch, reset_hpcp_globals, capsys):
	# (It was not named. 10.07 looked for the folders after the answer, and took it.)
	_mirrored(tmp_path)
	monkeypatch.chdir(tmp_path)
	_asked(monkeypatch, capsys)
	monkeypatch.setattr('builtins.input', lambda *args: (tmp_path / 'out' / 'late').mkdir() or 'y')
	assert hpcp.hpcp(['src/'], ['out/'], remove_extra=True, single_thread=True) == 0
	assert names(tmp_path / 'out') == ['d/a', 'late/']


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='images are Linux')
def test_a_mirror_of_a_list_into_an_image_cleans_only_what_the_list_names(tmp_path, monkeypatch, reset_hpcp_globals):
	# (The run says that it cleans only the directories of the list; the empty folders of the whole image went.)
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'list', str(tmp_path / 'src'))
	top = str(tmp_path / 'src').lstrip(os.sep)
	tools = _Tools(monkeypatch)
	def mount(command):
		if command[-2] == '/dev/fakeloop0':
			for folder in (top + '/old', 'other/empty'):
				os.makedirs(os.path.join(command[-1], folder), exist_ok=True)
		return []
	tools.answers['mount'] = mount
	image = _file(tmp_path / 'x.img', b'i')
	assert hpcp.hpcp([], source_file_list=str(tmp_path / 'list'), dest_image=image, remove_extra=True, remove_force=True, single_thread=True) == 0
	held = tools.held['/dev/fakeloop0']
	assert 'other/empty' in held and top + '/a' in held and top + '/old' not in held, held
