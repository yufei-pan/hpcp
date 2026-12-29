'''hpcp 10.06: the names it is given. A run copies to, and removes, what its words name: a name that is there is that path, a run
that removes (-rm, -rf, -rme) and a destination take every word as it is written, and what follows '--' is a path. Each test
fails on 10.05 unless it says it guards what 10.05 already does.'''
import os
import re
import subprocess
import sys

import pytest

import hpcp
from test_landings import HPCP, _start_methods, run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='names with *, ? and ~, and symlinks')
utf8_names = pytest.mark.skipif(sys.getfilesystemencoding().lower().replace('-', '') != 'utf8',
	reason='needs a UTF-8 filesystem encoding for its own non-ASCII names')


def first_lines(path):
	'''The lines of a stored list that every hpcp writes, without those that give size and time (since 10.12).'''
	with open(str(path), encoding='utf-8', errors='surrogateescape', newline='\n') as f:
		return [line for line in f.read().split('\n')[:-1] if not re.match(r'[^/]*/:[^\t]+\t[0-9-]+\t[0-9-]+(\t|$)', line)]


def names(root):
	'''Every file and link below root, and each directory that holds nothing (with a slash after it), sorted.'''
	found = []
	for path, directories, files in os.walk(str(root)):
		links = [name for name in directories if os.path.islink(os.path.join(path, name))]
		found += [os.path.relpath(os.path.join(path, name), str(root)) for name in files + links]
		if not directories and not files and path != str(root):
			found.append(os.path.relpath(path, str(root)) + '/')
	return sorted(found)


# ---- a name is a name

@pytest.mark.parametrize('word, beside', [('run[1]', 'run1'), ('*', 'bob'), ('**', 'bob'), ('ru?', 'run')])
def test_a_removal_takes_the_name_it_is_given(tmp_path, word, beside):
	write(tmp_path / word / 'f')
	write(tmp_path / beside / 'thesis')
	rc, output = run(['-rf', word], tmp_path)
	assert rc == 0 and names(tmp_path) == [beside + '/thesis'], output


def test_a_removal_takes_no_word_for_a_pattern_when_nothing_has_that_name(tmp_path):
	# The name a shell or find gave can be gone by the time hpcp looks: it is then not found, never a pattern.
	write(tmp_path / 'shared' / 'bob' / 'thesis')
	rc, output = run(['-rf', 'shared/*'], tmp_path)
	assert rc == 240 and b'Source path not found: shared/* does not exist' in output, output
	assert names(tmp_path) == ['shared/bob/thesis']


@pytest.mark.parametrize('there', [True, False], ids=['there', 'gone'])
def test_a_removal_takes_no_tilde_for_a_home(tmp_path, there):
	write(tmp_path / 'home' / 'notes')
	write(tmp_path / 'project' / ('~' if there else 'other') / 'result')
	rc, output = run(['-rf', '~'], tmp_path / 'project', env={'HOME': str(tmp_path / 'home')})
	assert (rc, names(tmp_path)) == ((0, ['home/notes', 'project/']) if there else (240, ['home/notes', 'project/other/result'])), output


def test_a_copy_takes_the_name_that_is_there(tmp_path):
	write(tmp_path / 'home' / 'secret')
	write(tmp_path / 'in' / 'run[1]' / 'right')
	write(tmp_path / 'in' / 'run1' / 'wrong')
	write(tmp_path / 'in' / '~' / 'mine')
	rc, output = run(['run[1]', '~', '-d', '../out/'], tmp_path / 'in', env={'HOME': str(tmp_path / 'home')})
	assert rc == 0 and names(tmp_path / 'out') == ['run[1]/right', '~/mine'], output


@pytest.mark.parametrize('word', ['in/x*', '~/in/x1', 'in/x[12]', 'in/x?'])
def test_a_quoted_pattern_is_a_name_and_the_shell_s_part_is_said(tmp_path, word):
	for name in ('x1', 'x2', 'y'):
		write(tmp_path / 'in' / name)
	rc, output = run([word, 'in/y', '-d', 'out/'], tmp_path, env={'HOME': str(tmp_path)})
	assert rc == 207 and names(tmp_path / 'out') == ['y'], output
	assert b'Source path not found: ' + word.encode() + b' does not exist (hpcp expands no pattern' in output, output


@pytest.mark.parametrize('there', [True, False], ids=['there', 'new'])
@pytest.mark.parametrize('word, beside', [('[b]ob', 'bob'), ('*', 'bob'), ('b?b', 'bob')])
def test_a_destination_is_the_path_it_names(tmp_path, word, beside, there):
	write(tmp_path / 'src' / 'thesis', 'hers')
	write(tmp_path / 'archive' / beside / 'thesis', 'his')
	if there:
		os.makedirs(str(tmp_path / 'archive' / word))
	rc, output = run(['src', '-d', 'archive/%s/' % word], tmp_path)
	assert rc == 0 and (tmp_path / 'archive' / word / 'src' / 'thesis').read_text() == 'hers', output
	assert names(tmp_path / 'archive' / beside) == ['thesis'] and (tmp_path / 'archive' / beside / 'thesis').read_text() == 'his'


def test_a_mirror_cleans_the_destination_it_names(tmp_path):
	write(tmp_path / 'src' / 'a')
	for name in ('out[1]', 'out1'):
		write(tmp_path / name / 'extra')
	rc, output = run(['src/', '-d', 'out[1]/', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out1') == ['extra'] and names(tmp_path / 'out[1]') == ['a'], output


def test_a_destination_with_a_tilde_is_a_name_and_a_new_one_is_said(tmp_path):
	write(tmp_path / 'home' / 'notes')
	write(tmp_path / 'src' / 'a')
	for note in (True, False):
		rc, output = run(['src/', '--dest_path=~/backup/'], tmp_path, env={'HOME': str(tmp_path / 'home')})
		assert rc == 0 and names(tmp_path) == ['home/notes', 'src/a', '~/backup/a'], output
		assert (b'Note: the destination ~/backup/ is taken as it is written' in output) == note, output


@pytest.mark.parametrize('word', ['~/backup', 'back*'])
def test_a_new_destination_that_is_the_last_word_is_said_too(tmp_path, word):
	write(tmp_path / 'src' / 'a')
	for note in (True, False):
		rc, output = run(['src/', word], tmp_path, env={'HOME': str(tmp_path / 'home')})
		assert rc == 0 and names(tmp_path) == sorted(['src/a', word + '/a']), output
		assert output.count(b'Note: the destination ' + word.encode() + b' is taken as it is written') == note, output
	# (the last word of a removal is a source)
	rc, output = run(['-rf', 'src', 'none*'], tmp_path)
	assert rc == 207 and b'Note: the destination' not in output, output


def test_the_words_of_a_program_are_paths(tmp_path, reset_hpcp_globals, monkeypatch):
	# One str is one path, not one path a character; a pathlib.Path is a path.
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'src' / 'a')
	assert hpcp.hpcp(str(tmp_path / 'src') + os.sep, str(tmp_path / 'one'), single_thread=True) == 0
	assert hpcp.hpcp(tmp_path / 'src', [tmp_path / 'two'], single_thread=True) == 0
	assert hpcp.hpcp([tmp_path / 'src'], tmp_path / 'three', single_thread=True) == 0
	assert names(tmp_path) == ['one/a', 'src/a', 'three/a', 'two/a']


# ---- what follows '--' is a path

@pytest.mark.parametrize('name', ['-sfl=list', '--source_file_list=list', '-dout', '-z', '-h', '--'])
def test_what_follows_the_double_dash_is_a_path(tmp_path, name):
	# (10.05: not with Python 3.7 to 3.11.)
	write(tmp_path / 'folder' / name)
	write(tmp_path / 'folder' / 'old')
	rc, output = run(['-rf', '--', name, 'old'], tmp_path / 'folder')
	assert rc == 0 and names(tmp_path) == ['folder/'], output


def test_options_before_the_double_dash_are_options(tmp_path):
	# (10.05 too, on Python 3.7 and later: a source stands before the options.)
	write(tmp_path / '-a', '1')
	write(tmp_path / 'b', '2')
	rc, output = run(['b', '-d', 'out/', '-s', '--', '-a'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['-a', 'b'], output


def test_a_mistyped_option_is_an_error_on_every_python(tmp_path):
	# (10.05: on Python 3.6 it was a source, and what followed it another.)
	for name in ('run/tmp', 'keep/mine'):
		write(tmp_path / name)
	rc, output = run(['-rf', 'run', '--excldue', 'keep'], tmp_path)
	assert rc == 2 and b'unrecognized arguments' in output and names(tmp_path) == ['keep/mine', 'run/tmp'], output


def test_sources_and_options_mix_on_every_python(restore_argv, reset_hpcp_globals):
	# (10.05 too.)
	args = hpcp.get_args(['a', '-s', 'b', '-d', 'out', 'c', '--', 'd', '--', '-e'])
	assert args.src_path == ['a', 'b', 'c', 'd', '--', '-e'] and args.single_thread and args.dest_path == ['out'] and not args.exclude


# ---- '.' and '..' in a removal

@pytest.mark.parametrize('flags', [['-rf'], ['-rf', '-pfl'], ['-rf', '-s']], ids=['walk', 'pfl', 'serial'])
def test_a_removal_takes_no_dot_and_no_dot_dot(tmp_path, flags):
	for name in ('job/.cache/c', 'job/visible', 'thesis'):
		write(tmp_path / name)
	rc, output = run(flags + ['.', '..', '../job/..', './.', '.cache'], tmp_path / 'job')
	assert rc == 212 and output.count(b'\nRemove skipped: not removing ') == 4, output
	assert names(tmp_path) == ['job/visible', 'thesis']
	rc, output = run(flags + ['..'], tmp_path / 'job')
	assert rc == 240 and names(tmp_path) == ['job/visible', 'thesis'], output


def test_a_list_s_dot_does_not_stand_for_the_rest(tmp_path):
	# find . -mtime +60 lists '.' itself where nothing at the top has changed.
	write(tmp_path / 'purge' / 'new')
	write(tmp_path / 'purge' / 'old')
	rc, output = run(['-rf'], tmp_path / 'purge', stdin=b'.\n./old\n')
	assert rc == 212 and names(tmp_path) == ['purge/new'], output


def test_a_move_takes_a_dot(tmp_path):
	# (10.05 too: find . | hpcp -rf -d ../out moves what is in the folder.)
	write(tmp_path / 'a' / 'x')
	rc, output = run(['-rf', '-d', '../out/'], tmp_path / 'a', stdin=b'.\n./x\n')
	assert rc == 0 and names(tmp_path / 'out') == ['x'] and not (tmp_path / 'a' / 'x').exists(), output


@pytest.mark.parametrize('source', ['..', '../', 'a/..'])
@pytest.mark.parametrize('how', ['named', 'listed'])
def test_a_move_takes_no_dot_dot(tmp_path, source, how):
	# A shell's .* holds '..' (bash before 5.2: EL7 to EL9), and a move of it took the folder above; mv refuses it.
	for name in ('job/a/f', 'job/x', 'thesis'):
		write(tmp_path / 'p' / name)
	flags, cwd = ['-rf', '-d', str(tmp_path / 'out') + '/'], tmp_path / 'p' / 'job'
	rc, output = run([source, 'x'] + flags, cwd) if how == 'named' else run(flags, cwd, stdin=source.encode() + b'\nx\n')
	assert rc == 212 and b"Remove skipped: not moving %s: a move takes no '..'" % source.encode() in output, output
	assert names(tmp_path) == ['out/x', 'p/job/a/f', 'p/thesis'], output


def test_a_move_of_dot_dot_alone_moves_nothing(tmp_path):
	write(tmp_path / 'p' / 'job' / 'x')
	rc, output = run(['..', '-rf', '-d', str(tmp_path / 'out') + '/'], tmp_path / 'p' / 'job')
	assert rc == 240 and b'No source paths: nothing is moved' in output and names(tmp_path) == ['p/job/x'], output


def test_a_move_takes_a_path_that_only_holds_a_dot_dot(tmp_path):
	# (10.05 too.)
	write(tmp_path / 'job' / 'x', 'mine')
	write(tmp_path / 'other' / 'x', 'moved')
	rc, output = run(['../other/x', '-rf', '-d', '../out/'], tmp_path / 'job')
	assert rc == 0 and names(tmp_path) == ['job/x', 'other/', 'out/x'] and (tmp_path / 'out' / 'x').read_text() == 'moved', output


def test_a_shell_s_dot_star_moves_what_is_in_the_folder_and_not_the_one_above(tmp_path):
	for name in ('job/.a', 'job/.b', 'job/visible', 'thesis'):
		write(tmp_path / 'p' / name)
	rc, output = run(['.', '..', '.a', '.b', '-rf', '-d', str(tmp_path / 'out') + '/'], tmp_path / 'p' / 'job')
	assert rc == 212 and output.count(b'\nRemove skipped: ') == 1, output
	assert names(tmp_path / 'out') == ['.a', '.b', 'visible'] and names(tmp_path / 'p') == ['thesis'], output  # ('.' as before)


def test_a_mirroring_move_that_leaves_a_dot_dot_out_removes_no_extra(tmp_path):
	# What '..' holds would look extra beside the other sources: what an earlier run moved there stays.
	write(tmp_path / 'p' / 'job' / 'src' / 'a')
	write(tmp_path / 'p' / 'thesis')
	write(tmp_path / 'out' / 'thesis')
	rc, output = run(['src/', '..', '-d', str(tmp_path / 'out') + '/', '-rm', '-rme', '-rf'], tmp_path / 'p' / 'job')
	assert rc == 212 and b'not removing extra files' in output, output
	assert names(tmp_path / 'out') == ['a', 'thesis'] and (tmp_path / 'p' / 'thesis').exists(), output


@pytest.mark.parametrize('lexical', [True, False], ids=['another-there', 'none-there'])
def test_a_removal_reads_a_dot_dot_after_a_link_as_rm_does(tmp_path, lexical):
	write(tmp_path / 'releases' / '42' / 'bin')
	write(tmp_path / 'releases' / 'cache' / 'old')
	if lexical:
		write(tmp_path / 'cache' / 'live')
	os.symlink('releases/42', str(tmp_path / 'current'))
	rc, output = run(['-rf', 'current/../cache'], tmp_path)
	assert rc == 0 and names(tmp_path) == (['cache/live'] if lexical else []) + ['current', 'releases/42/bin'], output


@pytest.mark.parametrize('source, landed', [('current/../cache', 'cache/old'), ('current/../cache/', 'old'), ('current/..', 'cache/old')])
@pytest.mark.parametrize('how', ['named', 'listed', 'moved'])
def test_a_copy_reads_a_dot_dot_after_a_link_as_cp_does(tmp_path, source, landed, how):
	write(tmp_path / 'releases' / '42' / 'bin')
	write(tmp_path / 'releases' / 'cache' / 'old')
	write(tmp_path / 'cache' / 'live')
	os.symlink('releases/42', str(tmp_path / 'current'))
	flags = ['-d', 'out/', '-e', '42'] + (['-rf'] if how == 'moved' else [])
	rc, output = run(flags, tmp_path, stdin=source.encode() + b'\n') if how == 'listed' else run([source] + flags, tmp_path)
	if how == 'moved' and source.endswith('/..'):  # (a move takes no '..')
		assert rc == 240 and not (tmp_path / 'out').exists() and (tmp_path / 'releases' / 'cache' / 'old').exists(), output
		return
	wanted = landed if how != 'listed' else 'cache/old'  # (a list's entry keeps its folder's name)
	assert rc == 0 and [name for name in names(tmp_path / 'out') if not name.startswith('.')] == [wanted], output
	assert (tmp_path / 'cache' / 'live').exists() and (tmp_path / 'releases' / 'cache' / 'old').exists() == (how != 'moved')


# ---- what an exclude keeps

REMOVALS = [['-rf'], ['-rf', '-j', '2', '-pfl'], ['-rf', '-j', '2', '-rwloff'], ['-rf', '-s']]
REMOVAL_IDS = ['walk', 'pfl', 'rwloff', 'serial']


@pytest.mark.parametrize('flags', REMOVALS, ids=REMOVAL_IDS)
@pytest.mark.parametrize('pattern', ['keep/', '%s/run/keep/', '%s/run//keep', '%s/bin/../run/keep', './run/keep', '../w/run/keep', 'run/./keep'])
def test_a_removal_keeps_what_an_exclude_names(tmp_path, pattern, flags):
	work = tmp_path / 'w'
	write(work / 'run' / 'keep' / 'sub' / 'precious')
	write(work / 'run' / 'tmp' / 't')
	os.makedirs(str(work / 'bin'))
	rc, output = run(flags + ['run', '-e', pattern.replace('%s', str(work))], work)
	assert rc == 0 and names(work) == ['bin/', 'run/keep/sub/precious'], output


@pytest.mark.parametrize('beside, pattern', [('same', 'keep'), ('same', 'ke*'), ('folded', 'keep/'), ('folded', 'k*p')])
@pytest.mark.parametrize('base', ['/%s', '%s/', '%s/.', '%s/bin/..'])
@pytest.mark.parametrize('step', ['stored-list', 'mirror', 'removal', 'removal-of-a-list', 'copy', 'copy-of-a-list', 'list'])
def test_a_path_from_the_root_has_one_spelling_on_both_sides(tmp_path, step, base, beside, pattern):
	# "$BASE/out" with BASE=/data/, "$ROOT/data" with ROOT=/, "$(dirname "$0")/../out": the exclude has the same words (as they stood they met
	# in 10.05), or the plain ones. (A build of 10.06 folded the exclude alone, and a mirror and a removal took what it was to keep.)
	base = base % tmp_path
	for name in ('out/keep/precious', 'out/a', 'out/extra', 'src/a'):
		write(tmp_path / name)
	os.makedirs(str(tmp_path / 'bin'))
	write(tmp_path / 'LIST', 'a:\n')
	out, exclude = base + '/out/', ['-hs', '0', '-e', '%s/out/%s' % (base if beside == 'same' else tmp_path, pattern)]
	listed = ''.join(out + name + '\n' for name in ('a', 'extra', 'keep/precious')).encode()
	words, stdin = {'stored-list': ([out, '-fl', 'LIST', '-rme', '-rf'], None), 'mirror': (['src/', '-d', out, '-rme', '-rf'], None), 'removal': (['-rf', out[:-1]], None),
		'removal-of-a-list': (['-rf'], listed), 'copy': ([out, '-d', 'copy/'], None), 'copy-of-a-list': (['-d', 'copy/'], out.encode() + b'\n'), 'list': ([out, '-fl', 'NEW'], None)}[step]
	rc, output = run(words + exclude, tmp_path, stdin=stdin)
	assert rc == 0, output
	if step == 'list':
		assert [line for line in first_lines(tmp_path / 'NEW') if not line.endswith('/')] == ['a:', 'extra:'], output
	elif step.startswith('copy'):
		assert [os.path.basename(name) for name in names(tmp_path / 'copy')] == ['a', 'extra'], output
	else:
		assert names(tmp_path / 'out') == ['a'] * (step in ('stored-list', 'mirror')) + ['keep/precious'], output


def test_a_destination_is_folded_whichever_word_gives_it(tmp_path, monkeypatch):
	# (By -d, as the last word, and the working directory where there is none.)
	(tmp_path / 'bin').mkdir()
	monkeypatch.setattr(sys, 'stdin', open(os.devnull))
	for word in ('/%s/out/', '%s//out/', '%s/bin/../out/', '%s/./out//'):
		word = word % tmp_path
		for dest_paths, words in (([word], ['src/']), ([], ['src/', word])):
			assert hpcp.get_dests(dest_paths, None, [], [], list(words), list(words))[0] == [str(tmp_path / 'out') + '/']
	monkeypatch.chdir('/')
	assert hpcp.get_dests([], None, [], [], ['src/'], ['src/'])[0] == ['/']


def test_a_working_directory_has_the_shell_s_name_too(tmp_path):
	# $PWD, where the shell came to the directory through a link: a relative source is spelled by os.getcwd(). (A pattern with a '*' is held
	# against names as they are written: 'run/ke*' fits at any depth, so by either name, in 10.05 too.)
	write(tmp_path / 'real' / 'run' / 'keep' / 'precious')
	os.symlink('real', str(tmp_path / 'scratch'))
	shown = str(tmp_path / 'scratch')
	for source, pattern in (('run', shown + '/run/keep'), (shown + '/run', './run/keep'), ('run', 'run/ke*'), (shown + '/run', 'run/ke*')):
		write(tmp_path / 'real' / 'run' / 'tmp' / 't')
		rc, output = run(['-rf', source, '-e', pattern], shown, env={'PWD': shown})
		assert rc == 0 and names(tmp_path / 'real') == ['run/keep/precious'], output


def _through_links(tmp_path):
	# One tree with three names: real, l (a link to it) and k (a link to that link).
	write(tmp_path / 'real' / 'run' / 'keep' / 'sub' / 'precious')
	write(tmp_path / 'real' / 'run' / 'tmp' / 't')
	os.symlink('real', str(tmp_path / 'l'))
	os.symlink(str(tmp_path / 'l'), str(tmp_path / 'k'))


# How the source is written, and the exclude: a path from '/', one from the working directory.
BY_ANOTHER_NAME = [('l/run', '%s/real/run/keep'), ('%s/real/run', '%s/l/run/keep'), ('l/run', './k/run/keep/'), ('k/run', 'real/run/keep'), ('real/run', 'k/run/keep'),
	('l/../l/run', '%s/real/run/../run/keep')]


@pytest.mark.parametrize('flags', REMOVALS, ids=REMOVAL_IDS)
@pytest.mark.parametrize('source, pattern', BY_ANOTHER_NAME)
def test_a_removal_keeps_a_place_whatever_links_lead_to_it(tmp_path, source, pattern, flags):
	_through_links(tmp_path)
	fill = lambda text: text.replace('%s', str(tmp_path))
	rc, output = run(flags + [fill(source), '-e', fill(pattern)], tmp_path)
	assert rc == 0 and names(tmp_path / 'real') == ['run/keep/sub/precious'], output


@pytest.mark.parametrize('how', ['lines', 'listed', 'below', 'below-listed', 'moved'])
def test_a_place_has_every_name_in_each_form_of_removal(tmp_path, how):
	# An -x file of real paths, as realpath and find print them; a list of sources; names given one by one below the place; a move.
	_through_links(tmp_path)
	keep = str(tmp_path / 'real' / 'run' / 'keep')
	write(tmp_path / 'x', keep + {'lines': '\r\n'}.get(how, '\n') + 'none')
	args, stdin = {'listed': (['-rf'], b'l/run/keep/sub/precious\nl/run/tmp/t\n'), 'below': (['-rf', 'l/run/keep/sub', 'k/run/tmp/t'], None),
		'below-listed': (['-rf'], b'k/run/keep/sub\nl/run/tmp/t\n'), 'moved': (['-rf', 'l/run/', '-d', 'out/'], None)}.get(how, (['-rf', 'l/run'], None))
	rc, output = run(args + ['-x', 'x'], tmp_path, stdin=stdin)
	assert rc == 0 and [name for name in names(tmp_path / 'real') if name != 'run/tmp/'] == ['run/keep/sub/precious'], output
	assert how != 'moved' or names(tmp_path / 'out') == ['tmp/t']


@pytest.mark.parametrize('held, left_out', [(b'%s/run/keep\0%s/run/tmp\0', []), (b'tmp\n%s/run/keep\0', ['tmp/t']), (b'keep\ntmp\n' + b'\0' * 64, ['keep/precious', 'tmp/t']), (b'\0' * 64, []),
	('keep\r\ntmp\r\n'.encode('utf-16'), []), ('keep\r\ntmp\r\n'.encode('utf-16-le'), [])], ids=['print0', 'a-line-and-print0', 'a-zeroed-end', 'zeroed', 'utf-16', 'utf-16-no-mark'])
def test_nothing_is_removed_with_an_exclude_file_that_holds_a_nul(tmp_path, held, left_out):
	# What it names is not known. A copy goes on, without what its whole lines name (10.05 too), and does not end 0.
	everything = ['a/f', 'keep/precious', 'tmp/t']
	for name in everything:
		write(tmp_path / 'run' / name)
	write(tmp_path / 'x', held.replace(b'%s', os.fsencode(str(tmp_path))))
	rc, output = run(['run/', '-d', 'out/', '-x', 'x'], tmp_path)
	assert rc == 170 and b'x holds a NUL' in output and names(tmp_path / 'out') == [name for name in everything if name not in left_out], output
	for flags in (['-rf', 'run'], ['-rf', 'run/', '-d', 'out/'], ['-rme', '-rf', 'run/', '-d', 'out/']):
		write(tmp_path / 'out' / 'extra')
		rc, output = run(flags + ['-x', 'x'], tmp_path)
		assert rc == 212 and b'nothing is copied or removed without the exclude file x' in output, output
		assert names(tmp_path / 'run') == everything and (tmp_path / 'out' / 'extra').exists()


@utf8_names
def test_an_exclude_file_of_a_windows_editor_is_read_from_its_first_line(tmp_path):
	# (Its first line begins with a mark, U+FEFF in UTF-8.)
	for name in ('a/f', 'keep/precious', 'tmp/t'):
		write(tmp_path / 'run' / name)
	write(tmp_path / 'x', b'\xef\xbb\xbfkeep\r\ntmp\r\n')
	rc, output = run(['-rf', 'run', '-x', 'x'], tmp_path)
	assert rc == 0 and names(tmp_path / 'run') == ['keep/precious', 'tmp/t'], output


@pytest.mark.parametrize('how', ['named', 'listed'])
def test_what_lies_in_an_excluded_place_stays_where_a_link_leads_into_it(tmp_path, how):
	# into leads below what the exclude names. (By its real path: test_a_removal_keeps_what_is_given_below_a_path_an_exclude_names.)
	write(tmp_path / 'real' / 'run' / 'sub' / 'd' / 'precious')
	os.symlink('real/run/sub', str(tmp_path / 'into'))
	args, stdin = {'named': (['-rf', 'into/d'], None), 'listed': (['-rf'], b'into/d\n')}[how]
	rc, output = run(args + ['-e', 'real/run'], tmp_path, stdin=stdin)
	assert rc == 0 and names(tmp_path / 'real') == ['run/sub/d/precious'], output


@pytest.mark.parametrize('flags', [['-s'], ['-j', '2', '-pfl']], ids=['serial', 'pfl'])
@pytest.mark.parametrize('source, dest, pattern', [('src/', 'l/run/', '%s/real/run/keep'), ('src/', '%s/k/run', 'real/run/keep/'), ('src/', 'real/run/', './l/run/keep'),
	('l/src/', 'real/run/', '%s/real/src/keep'), ('real/src/', 'l/run/', 'k/src/keep')])
def test_a_mirror_keeps_a_place_whatever_links_lead_to_it(tmp_path, source, dest, pattern, flags):
	# The place is the destination's, or the source's, whose copy stays.
	_through_links(tmp_path)
	for tree in ('src', 'real/src'):
		write(tmp_path / tree / 'a')
	fill = lambda text: text.replace('%s', str(tmp_path))
	rc, output = run([fill(source), '-d', fill(dest), '-rme', '-rf', '-e', fill(pattern)] + flags, tmp_path)
	assert rc == 0 and names(tmp_path / 'real' / 'run') == ['a', 'keep/sub/precious'], output


def test_a_copy_and_a_comparison_leave_a_place_out_whatever_links_lead_to_it(tmp_path):
	_through_links(tmp_path)
	real = str(tmp_path / 'real' / 'run' / 'keep')
	rc, output = run(['l/run/', '-d', 'out/', '-e', real], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['tmp/t'], output
	for source in ('l/run/', 'k/run'):
		rc, output = run([source, '-d', 'out' if source == 'k/run' else 'out/', '-cfl', '-e', real], tmp_path)
		assert rc == 0 and b'precious' not in output, output


@pytest.mark.parametrize('flags', [['-rme', '-rf'], ['-rm', '-rme', '-rf'], ['-do', '-rme', '-rf']], ids=['mirror', 'move', 'directories'])
@pytest.mark.parametrize('pattern', ['l/gone', './l/gone', '%s/l/gone', 'real/gone'])
def test_a_mirror_keeps_the_copy_of_an_excluded_source_that_is_not_there(tmp_path, pattern, flags):
	# What an earlier run copied of it can be the last there is. (By a name that is not the source's own, it is reported and nothing is removed.)
	_through_links(tmp_path)
	write(tmp_path / 'src' / 'a')
	for name in ('gone/d/precious', 'old/x'):
		write(tmp_path / 'out' / name)
	os.makedirs(str(tmp_path / 'out' / 'gone' / 'empty'))
	rc, output = run(['src/', 'l/gone', '-d', 'out/'] + flags + ['-e', pattern.replace('%s', str(tmp_path))], tmp_path)
	known, copied, old = pattern != 'real/gone', ['a'] * ('-do' not in flags), ['old/x'] * (pattern == 'real/gone' or '-do' in flags)
	assert rc == (0 if known else 212) and names(tmp_path / 'out') == copied + ['gone/d/precious', 'gone/empty/'] + old, output


def test_an_exclude_that_goes_through_a_link_names_what_the_link_leads_to(tmp_path):
	for name in ('v3/keep/precious', 'v3/tmp', 'v2/old'):
		write(tmp_path / 'run' / name)
	os.symlink('v3', str(tmp_path / 'run' / 'now'))
	rc, output = run(['-rf', 'run', '-e', 'run/now/keep'], tmp_path)
	assert rc == 0 and names(tmp_path / 'run') == ['v3/keep/precious'], output


@pytest.mark.parametrize('pattern', ['/*', '/*/', '/*/*', '*', '/home/*', '/home/u/*', '/ho*/', '/home/u/[a-z]*'])
@pytest.mark.parametrize('by_link', [True, False], ids=['sources-by-the-link', 'excludes-by-the-link'])
@pytest.mark.parametrize('step', ['copy', 'mirror', 'mirror-elsewhere', 'move', 'list', 'removal'])
def test_a_pattern_of_a_general_list_is_held_against_names_as_they_are_written(tmp_path, step, by_link, pattern):
	# (10.05 too, whose -rme -rf took the sources as well.) /data is a link to /mnt, and '/mnt/*' stands among the excludes, or the other way
	# round: a backup of /data/home/u/proj is made, and an old one beside it is brought up to date, not removed as if no source had it.
	for name in ('proj/a', 'proj/sub/b', 'mirror/a', 'mirror/extra', 'mirror/old/x', 'far/old/x'):
		write(tmp_path / 'mnt' / 'home' / 'u' / name, 'new' if name.startswith('proj') else 'old')
	os.symlink('mnt', str(tmp_path / 'data'))
	named, excluded = [str(tmp_path / name) for name in (('data', 'mnt') if by_link else ('mnt', 'data'))]
	source, dest = named + '/home/u/proj/', {'mirror': named + '/home/u/mirror', 'mirror-elsewhere': named + '/home/u/far'}.get(step, str(tmp_path / 'out'))
	flags = {'copy': ['-d', dest + '/'], 'move': ['-d', dest + '/', '-rf'], 'list': ['-fl', str(tmp_path / 'list'), '-hs', '0'], 'removal': ['-rf']}.get(step, ['-d', dest + '/', '-rme', '-rf'])
	rc, output = run([source] + flags + ['-e', excluded + pattern], tmp_path)
	assert rc == 0, output
	assert names(tmp_path / 'mnt' / 'home' / 'u' / 'proj') == ([] if step in ('move', 'removal') else ['a', 'sub/b'])
	if step == 'list':
		assert [line for line in first_lines(tmp_path / 'list') if not line.endswith('/')] == ['a:', 'sub/b:']
	elif step != 'removal':
		assert {name: (tmp_path / dest / name).read_text() for name in names(dest)} == {'a': 'new', 'sub/b': 'new'}, output


@pytest.mark.parametrize('pattern', ['%s/mnt/*', '%s/mnt/*/', '%s/mnt/pool/*', '%s/mnt/pool/backup/*', '%s/mn*'])
def test_a_pattern_from_the_root_says_nothing_of_a_relative_name_as_a_whole(tmp_path, pattern):
	# (10.05 too.) cd /mnt, then -d pool/backup/: the extras go, and a list of it holds what is there.
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'mnt' / 'pool' / 'backup' / 'old' / 'x')
	pattern = pattern.replace('%s', str(tmp_path))
	rc, output = run(['pool/backup/', '-fl', '../list', '-hs', '0', '-e', pattern], tmp_path / 'mnt')
	assert rc == 0 and first_lines(tmp_path / 'list') == ['./', 'old/', 'old/x:'], output
	rc, output = run([str(tmp_path / 'src') + '/', '-d', 'pool/backup/', '-rme', '-rf', '-e', pattern], tmp_path / 'mnt')
	assert rc == 0 and names(tmp_path / 'mnt') == ['pool/backup/a'] and b'Destination path excluded' not in output, output


@pytest.mark.parametrize('pattern', ['app/now', 'app/now/', './app/now/', '%s/app/now/', 'app/../app/now/', 'l/now/'])
@pytest.mark.parametrize('step', ['list', 'copy', 'mirror', 'move'] + REMOVAL_IDS)
def test_a_path_to_a_link_is_the_link_in_every_step(tmp_path, step, pattern):
	# With the slash that a shell's Tab puts after it, too, and never what the link leads to. (As a source is: hpcp -rf app/now/ removes the link.)
	for name in ('app/v3/new', 'app/v2/old', 'out/extra'):
		write(tmp_path / name)
	os.symlink('v3', str(tmp_path / 'app' / 'now'))
	os.symlink('v2', str(tmp_path / 'out' / 'now'))  # (of an earlier run: it stays as it is)
	os.symlink('app', str(tmp_path / 'l'))
	args = {'list': ['app/', '-fl', 'list', '-hs', '0'], 'copy': ['app/', '-d', 'out/'], 'mirror': ['app/', '-d', 'out/', '-rme', '-rf'], 'move': ['app/', '-d', 'out/', '-rf']}
	rc, output = run((args[step] if step in args else REMOVALS[REMOVAL_IDS.index(step)] + ['app']) + ['-e', pattern.replace('%s', str(tmp_path))], tmp_path)
	assert rc == 0, output
	if step == 'list':
		assert [line for line in first_lines(tmp_path / 'list') if not line.endswith('/')] == ['v2/old:', 'v3/new:']
	assert names(tmp_path / 'app') == (['now', 'v2/old', 'v3/new'] if step in ('list', 'copy', 'mirror') else ['now'])
	assert names(tmp_path / 'out') == ['extra'] * (step != 'mirror') + ['now'] + ['v2/old', 'v3/new'] * (step in args and step != 'list')
	assert os.readlink(str(tmp_path / 'out' / 'now')) == 'v2'


@pytest.mark.parametrize('step', ['copy', 'mirror', 'move'] + REMOVAL_IDS)
def test_a_path_with_a_slash_at_its_end_is_itself_at_any_depth(tmp_path, step):
	# From another working directory, as a job of cron runs: the link stays, as without the slash. (A name, 'now/', is for directories.)
	for name in ('srv/app/v3/new', 'srv/app/notes', 'out/srv/app/extra', 'bin/x'):
		write(tmp_path / name)
	os.symlink('v3', str(tmp_path / 'srv' / 'app' / 'now'))
	os.symlink('v2', str(tmp_path / 'out' / 'srv' / 'app' / 'now'))
	args = {'copy': [], 'mirror': ['-rme', '-rf'], 'move': ['-rf']}
	source = str(tmp_path / 'srv')
	words = [source, '-d', str(tmp_path / 'out') + '/'] + args[step] if step in args else REMOVALS[REMOVAL_IDS.index(step)] + [source]
	rc, output = run(words + ['-e', 'app/now/', '-e', 'app/notes/'], tmp_path / 'bin')
	assert rc == 0 and names(source) == ['app/notes', 'app/now'] + ['app/v3/new'] * (step in ('copy', 'mirror')), output
	assert names(tmp_path / 'out' / 'srv') == ['app/extra'] * (step != 'mirror') + ['app/now'] + ['app/v3/new'] * (step in args)
	assert os.readlink(str(tmp_path / 'out' / 'srv' / 'app' / 'now')) == 'v2'


@pytest.mark.parametrize('pattern', ['out/local', 'out/local/', './out/local/', '%s/out/local/', 'l/local/'])
@pytest.mark.parametrize('dest', ['out/', '%s/out', 'l/'])
def test_a_mirror_keeps_a_link_of_the_destination_s_own(tmp_path, dest, pattern):
	# (10.05 too without the slash, where the exclude and -d both have the full path.)
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'disk' / 'b')
	write(tmp_path / 'out' / 'extra')
	os.symlink('../disk', str(tmp_path / 'out' / 'local'))
	os.symlink('out', str(tmp_path / 'l'))
	fill = lambda text: text.replace('%s', str(tmp_path))
	rc, output = run(['src/', '-d', fill(dest), '-rme', '-rf', '-e', fill(pattern)], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['a', 'local'] and names(tmp_path / 'disk') == ['b'], output


def test_a_link_to_an_excluded_directory_is_an_entry_like_any_other(tmp_path):
	# l is the way to a source here, and what it leads to is excluded, not the link.
	_through_links(tmp_path)
	rc, output = run(['l/run/tmp', 'l', 'k', '-d', 'out/', '-e', './real'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['k', 'l', 'tmp/t'], output


def test_a_destination_s_dot_dot_is_read_as_the_text_says_in_an_exclude_too(tmp_path):
	# -d link/../out is out, wherever the link leads.
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / 'keep' / 'precious')
	write(tmp_path / 'out' / 'extra')
	write(tmp_path / 'far' / 'away' / 'x')
	os.symlink('far/away', str(tmp_path / 'link'))
	rc, output = run(['src/', '-d', 'link/../out/', '-rme', '-rf', '-e', 'link/../out/keep'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['a', 'keep/precious'], output


@pytest.mark.parametrize('pattern', ['./out/snap', '%s/out/snap', 'out/snap', 'snap', './out', '%s/out', '%s/far/snap', '%s/far/snap/', '%s/far/*', '%s/far/*/', '%s/far/*/*', '%s/fa*'])
@pytest.mark.parametrize('dest', ['out/snap/', 'out/snap', '%s/out/snap/', '%s/link/'])
def test_a_mirror_cleans_its_destination_where_an_exclude_only_names_it_or_a_folder_above(tmp_path, pattern, dest):
	# As before 10.06: /backup stands among the excludes so that a backup is not copied into itself, and says nothing of what is extra there.
	# (far/snap/ and far/* fit a destination that is written so; here it is written by its other names. '/mnt/*' stands in many a list.)
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'far' / 'snap' / 'extra' / 'x')
	os.symlink('far', str(tmp_path / 'out'))
	os.symlink('far/snap', str(tmp_path / 'link'))
	rc, output = run(['src/', '-d', dest.replace('%s', str(tmp_path)), '-rme', '-rf', '-e', pattern.replace('%s', str(tmp_path))], tmp_path)
	assert rc == 0 and names(tmp_path / 'far') == ['snap/a'] and b'Destination path excluded' not in output, output


@pytest.mark.parametrize('pattern', ['./out/snap/', '%s/out/snap/', '%s/ou*', '*/snap/'])
def test_a_mirror_removes_nothing_in_a_destination_that_an_exclude_itself_fits(tmp_path, pattern):
	# (With a slash at its end, or a '*': as before 10.06 too.)
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / 'snap' / 'extra' / 'x')
	for flags in ([], ['-do']):
		rc, output = run(['src/', '-d', str(tmp_path / 'out' / 'snap') + '/', '-rme', '-rf', '-e', pattern.replace('%s', str(tmp_path))] + flags, tmp_path)
		assert rc == 0 and names(tmp_path / 'out') == ['snap/a', 'snap/extra/x'] and output.count(b'Destination path excluded: ') == 1, output


@pytest.mark.parametrize('root', ['out/', './', '../w/out/', 'out//', 'a[1]/', 'out', './out', '%s/out/'])
def test_a_listing_s_own_words_say_what_the_full_paths_say(tmp_path, monkeypatch, root):
	for name in ('out', 'a[1]'):
		os.makedirs(str(tmp_path / 'w' / name))
	os.symlink('out', str(tmp_path / 'w' / 'l'))
	monkeypatch.chdir(tmp_path / 'w')
	here = os.getcwd()
	root = root.replace('%s', here)
	names_there = ('keep', 'keep/x', 'd', 'd/keep', 'other', 'out', 'out/keep', 'out/d/keep', 'dd')
	for pattern in ('keep', 'keep/', './keep', 'out/keep', 'a[1]/keep/', '../w/out/d/keep', '%s/out/keep', 'out/ke*', '%s/out/d*', '%s/out/d/*', '%s/out/*/keep', '%s/out/*/', '%s/other', './out', './out/', 'a[1]',
			'*/out/keep', '*/out/ke*', '*/out/*/keep', '*/w/out/keep/', 'w/out/keep', 'w/keep', '*/w/out/d/*'):
		exclude = hpcp.format_exclude([pattern.replace('%s', here)])
		words = hpcp._in_words_of(root, exclude)
		# A path that names the folder itself keeps it out of others, not out of itself; one from '/' that fits it as it is written does.
		assert hpcp.is_excluded(root, words) == (os.path.isabs(root) and hpcp.is_excluded(root, exclude)), (pattern, words)
		for name in names_there:
			for directory in (False, True):
				path = os.path.join(root, name)
				assert hpcp.is_excluded(path, words, directory) == hpcp.is_excluded(os.path.abspath(path), exclude, directory), (pattern, path, directory, words)
	# (One that is about all of it, or about folders above it, is not about what is in it.)
	for pattern in ('/*', '%s/*', '%s/ou*', '%s/out/*', 'out/*', '*/w/*', 'w/out'):
		words = hpcp._in_words_of('out/', hpcp.format_exclude([pattern.replace('%s', here)]))
		assert not any(hpcp.is_excluded('out/' + name, words, directory) for name in names_there if not name.startswith('out') for directory in (False, True)), (pattern, words)
	# (A link, as a file, is what the path names.)
	for pattern in ('./l', './l/', '%s/l'):
		exclude = hpcp.format_exclude([pattern.replace('%s', here)])
		assert hpcp.is_excluded('l', hpcp._in_words_of('l', exclude)) and hpcp.is_excluded('./l', hpcp._in_words_of('./l', exclude)), pattern


@pytest.mark.parametrize('pattern', ['*/out/keep/*', '*/out/keep', 'out/ke*', 'w/out/keep/'])
@pytest.mark.parametrize('out, where', [('out', ''), ('./out/', ''), ('out//', ''), ('.', 'out'), ('../out', 'src')])
@pytest.mark.parametrize('step', ['mirror', 'stored-list'])
def test_a_pattern_for_any_depth_holds_in_a_relative_folder(tmp_path, step, out, where, pattern):
	# (As by the full path. 10.05 took './out' at its prompt as it was typed, so there '*/out/keep/*' held for the last word.)
	for name in ('out/keep/precious', 'out/a', 'out/extra', 'src/a'):
		write(tmp_path / 'w' / name)
	write(tmp_path / 'LIST', 'out/a:\n' if out.endswith('out') else 'a:\n')
	words = [str(tmp_path / 'w' / 'src') + '/', '-d', out] if step == 'mirror' else [out, '-fl', str(tmp_path / 'LIST')]
	rc, output = run(words + ['-rme', '-rf', '-hs', '0', '-e', pattern], tmp_path / 'w' / where)
	assert rc == 0 and names(tmp_path / 'w' / 'out') == ['a', 'keep/precious'], output


@pytest.mark.parametrize('listed', [False, True], ids=['named', 'listed'])
@pytest.mark.parametrize('pattern', ['./src/s', '%s/src/s/', 'src/s', '%s/l/s'])
def test_a_stored_list_leaves_out_what_an_exclude_names(tmp_path, pattern, listed):
	os.symlink('src', str(tmp_path / 'l'))
	write(tmp_path / 'src' / 's' / 'x')
	write(tmp_path / 'src' / 't' / 'y')
	source, stdin = ([], b'./src\n') if listed else (['src'], None)
	rc, output = run(source + ['-fl', 'list', '-hs', '0', '-e', pattern.replace('%s', str(tmp_path))], tmp_path, stdin=stdin)
	assert rc == 0, output
	assert [line.rstrip(':') for line in first_lines(tmp_path / 'list') if not line.rstrip(':').endswith('/')] == ['src/t/y']


@pytest.mark.parametrize('pattern', ['./src', '%s/src', '%s/l/../src'])
def test_a_stored_list_of_a_folder_that_an_exclude_only_names_is_whole(tmp_path, pattern):
	# (10.05 too.) As the copy: a folder among the excludes is kept out of others, not out of itself. A file that one names is left out.
	os.symlink('src', str(tmp_path / 'l'))
	write(tmp_path / 'src' / 'x')
	for source, end, wanted in (('src', '', ['src/', 'src/x:']), ('src/x', '/x', [])):
		rc, output = run([source, '-fl', 'list', '-hs', '0', '-e', pattern.replace('%s', str(tmp_path)) + end], tmp_path)
		assert rc == 0 and first_lines(tmp_path / 'list') == wanted, output


@pytest.mark.parametrize('flags', REMOVALS, ids=REMOVAL_IDS)
@pytest.mark.parametrize('pattern', ['%s/run/keep', '%s/run/keep/', 'keep', 'keep/'])
@pytest.mark.parametrize('full', [True, False], ids=['full-paths', 'relative'])
def test_a_removal_keeps_a_list_s_entries_below_an_excluded_directory(tmp_path, pattern, flags, full):
	for name in ('run/keep/sub/precious', 'run/tmp/t', 'run/top'):
		write(tmp_path / name)
	base = str(tmp_path) + '/' if full else ''
	entries = ''.join('%srun/%s\n' % (base, name) for name in ('keep/sub/precious', 'tmp/t', 'top'))
	rc, output = run(flags + ['-e', pattern.replace('%s', str(tmp_path))], tmp_path, stdin=entries.encode())
	assert rc == 0 and names(tmp_path) == ['run/keep/sub/precious', 'run/tmp/'], output


@pytest.mark.parametrize('pattern', ['%s/run/keep', './run/keep/', 'run/keep', 'run/ke*/'])
def test_a_removal_keeps_what_is_given_below_a_path_an_exclude_names(tmp_path, pattern):
	# What the shell makes of run/*/*, or xargs of a find. (10.05 too for a pattern with a '*' at its end.)
	for name in ('run/keep/precious', 'run/keep/sub/precious', 'run/tmp/t'):
		write(tmp_path / name)
	rc, output = run(['-rf', 'run/keep/precious', 'run/keep/sub', 'run/tmp/t', '-e', pattern.replace('%s', str(tmp_path))], tmp_path)
	assert rc == 0 and names(tmp_path) == ['run/keep/precious', 'run/keep/sub/precious', 'run/tmp/'], output


def test_a_list_may_spell_one_directory_both_ways(tmp_path):
	# A relative entry is about what is below the working directory, a full path about every directory on it, in either order.
	for order in (1, -1):
		for name in ('keep/a', 'keep/b'):
			write(tmp_path / name)
		entries = ['a', str(tmp_path / 'keep' / 'b')][::order]
		rc, output = run(['-rf', '-e', 'keep'], tmp_path / 'keep', stdin='\n'.join(entries).encode())
		assert rc == 0 and names(tmp_path) == ['keep/b'], output


@pytest.mark.parametrize('pattern', ['current/../run/keep', '%s/current/../run/keep/', 'current/../run/ke*'])
@pytest.mark.parametrize('there', [True, False], ids=['another-there', 'none-there'])
def test_an_exclude_reads_a_dot_dot_after_a_link_as_its_source_does(tmp_path, pattern, there):
	for name in ('releases/42/bin', 'releases/run/keep/precious', 'releases/run/tmp') + (('run/keep/live', 'run/tmp') if there else ()):
		write(tmp_path / name)
	os.symlink('releases/42', str(tmp_path / 'current'))
	rc, output = run(['-rf', 'current/../run', '-e', pattern.replace('%s', str(tmp_path))], tmp_path)
	assert rc == 0 and names(tmp_path / 'releases') == ['42/bin', 'run/keep/precious'], output
	assert not there or names(tmp_path / 'run') == ['keep/live', 'tmp']


def test_an_exclude_through_a_directory_that_is_not_there_goes_by_its_text(tmp_path):
	write(tmp_path / 'real' / 'run' / 'keep' / 'precious')
	write(tmp_path / 'real' / 'run' / 'tmp')
	os.symlink('real', str(tmp_path / 'link'))
	base = str(tmp_path / 'link')
	rc, output = run(['-rf', base + '/run', '-e', base + '/none/../run/keep'], tmp_path)
	assert rc == 0 and names(tmp_path / 'real') == ['run/keep/precious'], output


@pytest.mark.parametrize('how', ['path', 'dot', 'name', 'file'])
def test_an_exclude_keeps_a_name_with_brackets(tmp_path, how):
	# A scheduler names an array job's directory job[3]: as a pattern alone it would mean job3.
	for name in ('job[3]/keep/precious', 'job[3]/tmp', 'job4/tmp'):
		write(tmp_path / 'jobs' / name)
	write(tmp_path / 'names', 'job[3]\n')
	args = {'path': [str(tmp_path / 'jobs' / 'job[3]' / 'keep')], 'dot': ['./jobs/job[3]/keep/'], 'name': ['job[3]'], 'file': None}[how]
	rc, output = run(['-rf', 'jobs'] + (['-e'] + args if args else ['-x', 'names']), tmp_path)
	kept = ['jobs/job[3]/keep/precious'] + (['jobs/job[3]/tmp'] if how in ('name', 'file') else [])
	assert rc == 0 and names(tmp_path) == kept + ['names'], output


def test_a_set_in_an_exclude_is_one(tmp_path):
	# (10.05 too.)
	for name in ('a1', 'a2', 'a3', 'b'):
		write(tmp_path / 'data' / name)
	rc, output = run(['-rf', 'data', '-e', 'a[12]', '-e', '[!a]'], tmp_path)
	assert rc == 0 and names(tmp_path) == ['data/a1', 'data/a2', 'data/b'], output


def test_a_relative_exclude_is_not_about_the_way_to_the_source(tmp_path):
	# (10.05 too.) A source named by the operator, or an entry that a list spells from the working directory.
	for how in ('named', 'listed'):
		write(tmp_path / 'tmp' / 'proj' / 'a')
		write(tmp_path / 'tmp' / 'proj' / 'tmp' / 'b')
		if how == 'named':
			rc, output = run(['-rf', str(tmp_path / 'tmp' / 'proj'), '-e', 'tmp'], tmp_path)
		else:
			rc, output = run(['-rf', '-e', 'tmp'], tmp_path / 'tmp', stdin=b'proj\n')
		assert rc == 0 and names(tmp_path) == ['tmp/proj/tmp/b'], output


@pytest.mark.parametrize('flags', [['-s'], ['-j', '2'], ['-j', '2', '-pfl'], ['-nb']], ids=['serial', 'pool', 'pfl', 'no-batch'])
def test_an_exclude_with_a_slash_leaves_directories_out_of_a_copy(tmp_path, flags):
	# As rsync reads it: a file and a link of that name are copied.
	for name in ('src/config/local', 'src/d/config/x', 'src/f/config', 'src/plain'):
		write(tmp_path / name)
	os.symlink('../plain', str(tmp_path / 'src' / 'f' / 'link'))
	rc, output = run(['src/', '-d', 'out/', '-e', 'config/', '-e', 'link/'] + flags, tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['d/', 'f/config', 'f/link', 'plain'], output


@pytest.mark.parametrize('pattern', ['config', 'config/'])
@pytest.mark.parametrize('target', ['config', 'config/sub'])
def test_link_tracking_leaves_an_excluded_directory_out(tmp_path, pattern, target):
	# (10.05 too without the slash.)
	write(tmp_path / 'src' / 'config' / 'sub' / 'secret')
	os.symlink(target, str(tmp_path / 'src' / 'latest'))
	rc, output = run(['src/', '-d', 'out/', '-lt', '-e', pattern], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['latest'] and b'is excluded: not copying it' in output, output


@pytest.mark.parametrize('pattern', ['local/', 'local', '%s/src/local', '%s/src/local/', '%s/out/local', '%s/out/local/', './out/local', 'out/local', 'out/local/', 'out/loc*'])
@pytest.mark.parametrize('dest', ['out/', '%s/out/'], ids=['relative', 'absolute'])
def test_a_mirror_keeps_what_an_exclude_names_on_either_side(tmp_path, pattern, dest):
	# (10.05 too for 'local' and the source's path with no slash after it, and for the destination's where -d is absolute.)
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / 'local' / 'sub' / 'conf')
	write(tmp_path / 'out' / 'extra' / 'x')
	fill = lambda text: text.replace('%s', str(tmp_path))
	rc, output = run(['src/', '-d', fill(dest), '-rme', '-rf', '-e', fill(pattern)], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['a', 'local/sub/conf'], output


@pytest.mark.parametrize('pattern', ['%s/src/local', './src/local/', 'src/local', 'local'])
def test_a_stored_list_s_cleaning_keeps_what_an_exclude_names(tmp_path, pattern):
	# (10.05 too for the name.)
	write(tmp_path / 'src' / 'a')
	assert run(['src', '-fl', 'list'], tmp_path)[0] == 0
	write(tmp_path / 'src' / 'local' / 'conf')
	write(tmp_path / 'src' / 'extra')
	rc, output = run(['src', '-fl', 'list', '-rme', '-rf', '-e', pattern.replace('%s', str(tmp_path))], tmp_path)
	assert rc == 0 and names(tmp_path / 'src') == ['a', 'local/conf'], output


@pytest.mark.parametrize('flags', [['-rf', 'src/'], ['-rf', 'src/', '-d', 'out/'], ['-rme', 'src/', '-d', 'out/']], ids=['removal', 'move', 'mirror'])
@pytest.mark.parametrize('there', [True, False], ids=['a-directory', 'missing'])
def test_nothing_is_removed_without_the_exclude_file(tmp_path, flags, there):
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / 'extra')
	if there:
		os.makedirs(str(tmp_path / 'keep.lst'))
	rc, output = run(flags + ['-x', 'keep.lst'], tmp_path)
	assert rc == 212 and b'nothing is copied or removed without the exclude file keep.lst' in output, output
	assert [name for name in names(tmp_path) if name != 'keep.lst/'] == ['out/extra', 'src/a']


def test_a_copy_goes_on_without_its_exclude_file(tmp_path):
	# (10.05 too.)
	write(tmp_path / 'src' / 'a')
	rc, output = run(['src/', '-d', 'out/', '-x', 'keep.lst'], tmp_path)
	assert rc == 171 and names(tmp_path / 'out') == ['a'], output


def test_an_exclude_file_holds_names_of_any_encoding(tmp_path):
	from conftest import skip_unless_takes
	skip_unless_takes(tmp_path, b'r\xe9sum\xe9')
	write(tmp_path / 'run' / 'keep' / 'precious')
	write(os.fsdecode(os.fsencode(str(tmp_path / 'run')) + b'/r\xe9sum\xe9'))
	write(tmp_path / 'run' / 'tmp')
	write(tmp_path / 'x.txt', os.fsencode(str(tmp_path)) + b'/run/keep\nr\xe9sum\xe9\n')
	rc, output = run(['-rf', 'run', '-x', 'x.txt'], tmp_path)
	assert rc == 0 and names(tmp_path / 'run') == sorted(['keep/precious', os.fsdecode(b'r\xe9sum\xe9')]), output


def test_patterns_are_spelled_as_a_listing_spells_paths(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	monkeypatch.delenv('PWD', raising=False)
	here = os.getcwd()
	spelled = {'/a//b': '/a/b', '/a/./b*/': '/a/b*/', '/a/../b': '/b', './k': here + '/k', '/': '/', 'k': '*/k', 'k/': '*/k/', '*/k': '*/k', '..k': '*/..k', 'k.': '*/k.'}
	for given, wanted in spelled.items():
		assert hpcp.format_exclude([given]) == frozenset([wanted]), given
	# (a path is what stands there, with a slash at its end or without; with one it is also a root that is spelled so)
	assert hpcp.format_exclude(['/a/./b/', '../k/']) == frozenset(['/a/b', '/a/b/', os.path.dirname(here) + '/k', os.path.dirname(here) + '/k/'])
	# (with a slash in it, that place from here too; with a bracket, the name written so too)
	assert hpcp.format_exclude(['a//b']) == frozenset(['*/a/b', here + '/a/b'])
	assert hpcp.format_exclude(['a/b/']) == frozenset(['*/a/b', '*/a/b/', here + '/a/b', here + '/a/b/'])
	assert hpcp.format_exclude(['*/a/b/', '*/k/', '/a/*/b/']) == frozenset(['*/a/b', '*/a/b/', '*/k/', '/a/*/b/'])
	assert hpcp.format_exclude(['k[1]']) == frozenset(['*/k[1]', '*/k[[]1]'])
	assert hpcp.format_exclude('*.tmp') == frozenset(['*/*.tmp'])  # one str is one pattern


def test_a_pattern_with_a_slash_names_a_directory_only():
	assert hpcp.is_excluded('/w/keep', ['*/keep/'], directory=True) and not hpcp.is_excluded('/w/keep', ['*/keep/'])
	assert not hpcp.is_excluded('/w/keeps', ['*/keep/'], directory=True)
	# (a pattern without one reads the name alone: no '?' or set stands for the slash)
	assert not hpcp.is_excluded('/w/ab', ['*/ab?', '*/ab[!x]'], directory=True)


# ---- an empty word

@pytest.mark.parametrize('words, option', [(['a', '-d', ''], '-d'), (['a', 'b', '-d', ''], '-d'), (['a', '-d', 'out', '-d', ''], '-d'), (['-rf', 'a', '-di', ''], '-di'),
	(['a', '-di', '', '-d', 'out'], '-di'), (['a', '-d', 'b', '-diff', ''], '-diff'), (['-rf', 'a', '-x', ''], '-x'), (['a', '-d', 'b/', '-rme', '-sfl', ''], '-sfl')])
def test_an_empty_word_is_a_wrong_use(tmp_path, words, option):
	write(tmp_path / 'a' / 'x')
	write(tmp_path / 'b' / 'y')
	rc, output = run(words, tmp_path)
	assert rc == 241 and b'Invalid arguments: %s is empty' % option.encode() in output, output
	assert names(tmp_path) == ['a/x', 'b/y']


def test_a_copy_takes_an_empty_exclude_and_list_as_none(tmp_path):
	# (10.05 too.)
	write(tmp_path / 'a' / 'x')
	rc, output = run(['a/', '-d', 'out/', '-x', '', '-sfl', '', '-e', ''], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['x'], output


@pytest.mark.parametrize('excludes, left', [(['-e', ''], []), (['-e', '', '-e', 'k'], ['a/k'])], ids=['alone', 'beside-another'])
def test_a_removal_takes_an_empty_exclude_as_none(tmp_path, excludes, left):
	# (10.05 too: a script's optional -e "$EXTRA".)
	write(tmp_path / 'a' / 'x')
	write(tmp_path / 'a' / 'k')
	rc, output = run(['-rf', 'a'] + excludes, tmp_path)
	assert rc == 0 and names(tmp_path) == left, output


# ---- -rme removes only what it knows to be extra

@pytest.mark.parametrize('args', [['src/', 'out/', '-rme', '-rf'], ['src/', '-rme', '-rf'], ['src/', 'out/', '-rme', '-rm', '-rf']], ids=['two-words', 'one-word', 'with-rm'])
def test_a_mirror_without_a_question_names_its_destination_with_d(tmp_path, args):
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / 'extra')
	rc, output = run(args, tmp_path)
	assert rc == 241 and b'-rme with -r' in output and names(tmp_path) == ['out/extra', 'src/a'], output


def test_a_mirror_without_its_list_removes_nothing(tmp_path):
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / 'from-list' / 'x')
	rc, output = run(['src/', '-sfl', 'lits', '-d', 'out/', '-rme', '-rf'], tmp_path)
	assert rc == 212 and b'File list not found: lits does not exist' in output, output
	assert names(tmp_path / 'out') == ['a', 'from-list/x']


def test_a_mirror_without_its_image_removes_nothing(tmp_path, reset_hpcp_globals, monkeypatch):
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / 'from-image' / 'x')
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr(hpcp.time, 'sleep', lambda seconds: None)  # (its pause for a runner who is not root)
	monkeypatch.setattr(hpcp.sys.stdin, 'isatty', lambda: False, raising=False)
	assert hpcp.hpcp(['src/'], ['out/'], src_image=[str(tmp_path / 'typo.img')], remove_extra=True, remove_force=True, single_thread=True) == 212
	assert names(tmp_path / 'out') == ['a', 'from-image/x']


def test_a_mirror_of_directories_only_removes_no_file(tmp_path):
	for name in ('src/a', 'src/d/b', 'out/a', 'out/d/b', 'out/d/extra', 'src/new/c'):
		write(tmp_path / name)
	os.makedirs(str(tmp_path / 'out' / 'gone'))
	rc, output = run(['src/', '-d', 'out/', '-do', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == ['a', 'd/b', 'd/extra', 'new/'], output


def test_a_stored_list_s_cleaning_takes_no_destination(tmp_path):
	write(tmp_path / 'src' / 'a')
	assert run(['src', '-fl', 'list'], tmp_path)[0] == 0
	write(tmp_path / 'src' / 'later')
	write(tmp_path / 'out' / 'a')
	rc, output = run(['src', '-d', 'out/', '-rme', '-rf', '-fl', 'list'], tmp_path)
	assert rc == 241 and b'-fl with -rme' in output and names(tmp_path) == ['list', 'out/a', 'src/a', 'src/later'], output


# ---- a list's lines

@pytest.mark.parametrize('there', [True, False], ids=['there', 'gone'])
@pytest.mark.parametrize('line', ['shared/bob\r', 'shared/\r', 'shared/bob ', ' shared/bob'])
def test_a_removal_takes_a_list_s_line_as_it_is(tmp_path, line, there):
	# (10.05 too where a name with a blank at its end or start is there.)
	write(tmp_path / 'shared' / 'bob' / 'thesis')
	write(tmp_path / 'x' / 'f')
	if there:
		os.rename(str(tmp_path / 'x'), str(tmp_path / line)) if not line.startswith(' ') else write(tmp_path / line / 'f')
	rc, output = run(['-rf'], tmp_path, stdin=line.encode() + b'\n')
	assert rc == (0 if there else 240) and 'shared/bob/thesis' in names(tmp_path), output
	assert not (tmp_path / line).exists()


def test_a_copy_reads_a_hand_written_list_as_before(tmp_path, monkeypatch):
	# (10.05 too, but for the name that ends in a carriage return, which is there.)
	monkeypatch.chdir(tmp_path)
	for name in ('a', 'b c', 'cr\r', 'cr'):
		write(tmp_path / name)
	write(tmp_path / 'list', b'a\r\n b c \r\ncr\r\n\r\n')
	assert hpcp.load_source_list('list') == ['a', 'b c', 'cr\r']
	write(tmp_path / 'list', b'a \r\ngone\r\n')
	assert hpcp.load_source_list('list') == ['a', 'gone']


# ---- a run that failed says so

@pytest.mark.parametrize('error', [RecursionError('maximum recursion depth exceeded'), RuntimeError("can't start new thread"), RuntimeError()], ids=['recursion', 'thread', 'no-text'])
def test_an_error_of_python_s_own_is_no_clean_end(tmp_path, reset_hpcp_globals, monkeypatch, capsys, error):
	# (10.05 too for one without a text.)
	write(tmp_path / 'src' / 'a')
	def fail(*args, **kwargs):
		raise error
	monkeypatch.setattr(hpcp, 'process_copy', fail)
	assert hpcp.hpcp([str(tmp_path / 'src')], [str(tmp_path / 'out') + '/'], single_thread=True) == 1
	out, err = capsys.readouterr()
	assert 'Done.' not in out and 'Runtime Error: ' + (str(error) or 'Exception raised') in err


def test_a_run_that_did_what_it_was_asked_ends_0(tmp_path):
	# (10.05 too.)
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'other' / 'b')
	for args in (['src', '-fl', 'list'], ['src', '-fl', 'list', '-cfl'], ['src', '-fl', 'list', '-rme'], ['src', '-d', 'other', '-cfl']):
		rc, output = run(args, tmp_path)
		assert rc == 0 and b'Done.' in output, output


@pytest.mark.parametrize('pfl', [False, True], ids=['walk', 'pfl'])
def test_a_tree_that_is_still_there_is_no_success(tmp_path, reset_hpcp_globals, monkeypatch, capsys, pfl):
	# A file written into the tree once its directory has been emptied, as rm meets it; and one that an exclude keeps is none.
	write(tmp_path / 'run' / 'd' / 'a')
	real = os.rmdir
	def late(path, *args, **kwargs):
		if path == 'd' and not (tmp_path / 'run' / 'late').exists():
			write(tmp_path / 'run' / 'late')
		return real(path, *args, **kwargs)
	monkeypatch.setattr(hpcp.os, 'rmdir', late)
	assert hpcp.hpcp([str(tmp_path / 'run')], remove_force=True, parallel_file_listing=pfl, max_workers=2) == 192
	assert 'Directory not empty' in capsys.readouterr().err and names(tmp_path) == ['run/late']
	write(tmp_path / 'run' / 'd' / 'a')
	assert hpcp.hpcp([str(tmp_path / 'run')], remove_force=True, parallel_file_listing=pfl, max_workers=2, exclude=['late']) == 0
	assert names(tmp_path) == ['run/late']


# ---- a name with control characters in a message

@pytest.mark.parametrize('args, wanted', [(['-h'], 0), (['--nosuch'], 2)], ids=['help', 'usage'])
def test_the_help_is_plain_text_at_a_terminal_too(tmp_path, args, wanted):
	# (10.05 too before Python 3.14, whose argparse colours the help: here as it does for a terminal.)
	rc, output = run(args, tmp_path, env={'FORCE_COLOR': '1', 'TERM': 'xterm'}, unset=('NO_COLOR', 'PYTHON_COLORS'))
	assert rc == wanted and b'usage: hpcp.py [-h] [-s]' in output and b'\x1b' not in output and b'\\x1b' not in output, output


@utf8_names
def test_a_name_s_control_characters_are_shown_escaped(tmp_path):
	name = 'pipe\x1b]0;title\x07\x9b2J'
	write(tmp_path / 'src' / 'a')
	os.mkfifo(str(tmp_path / 'src' / name))
	rc, output = run(['src/', 'no\rsuch\x1b[2J', '-d', 'out/', '-v', '-e', 'x\x1bc'], tmp_path)
	assert rc == 207 and b'pipe\\x1b]0;title\\x07\\x9b2J is a FIFO' in output, output
	assert b'Source path not found: no\\x0dsuch\\x1b[2J does not exist' in output, output
	assert b'\x1b' not in output and b'\x07' not in output and '\x9b'.encode() not in output, output


@pytest.mark.parametrize('kind', ['file', 'directory'])
def test_a_name_in_the_list_before_the_question_is_one_line(tmp_path, kind):
	name = 'x\r\n\x1b[2Kharmless\ty'
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / name / 'f') if kind == 'directory' else write(tmp_path / 'out' / name)
	rc, output = run(['src/', '-d', 'out/', '-rme', '-rf'], tmp_path)
	shown = b'x\\x0d\\n\\x1b[2Kharmless\\ty'
	assert rc == 0 and names(tmp_path / 'out') == ['a'], output
	assert (b'out/' + shown + (b'/f\n' if kind == 'directory' else b'\n')) in output and b'\x1b' not in output, output
	assert kind == 'file' or b'Deleting extra directory: out/' + shown + b'\n' in output, output


def test_the_streams_keep_what_draws_a_line(monkeypatch):
	# hpcp's and multiCMD's own: a frame's carriage return, the clears of a line, a tool's backspaces.
	import io
	stream = hpcp._Stdout(io.BytesIO(), encoding='utf-8', errors='backslashreplace')
	stream.write('\033[2K\rError: x\n\rframe 1\rframe 2\x1b[K\n0/3\b\b\b1/3\ttab')
	assert stream.buffer.getvalue() == b'\033[2K\rError: x\n\rframe 1\rframe 2\x1b[K\n0/3\b\b\b1/3\ttab'
	stream.write('\x1b[2J\x1b]0;t\x07\x85\u20ac')
	assert stream.buffer.getvalue().endswith(b'\\x1b[2J\\x1b]0;t\\x07\\x85\xe2\x82\xac')


# ---- hpcp's own code, and nothing beside it or in the working directory

@pytest.mark.parametrize('args', [['src/', '-d', 'out/', '-j', '2'], ['src/', '-d', 'out/', '-s'], ['-rf', 'src']], ids=['copy', 'serial', 'removal'])
def test_a_module_of_the_working_directory_is_not_run(tmp_path, args):
	# (10.05 too where workers start by fork: Python 3.13 and earlier on Linux.)
	write(tmp_path / 'src' / 'a')
	for name in ('multiprocessing', 'json', 'random', 'signal', 'argparse', 'encodings'):
		write(tmp_path / (name + '.py'), 'open("ran-%s", "w").close()\nraise ImportError("planted")\n' % name)
	rc, output = run(args, tmp_path)
	assert rc == 0 and not [name for name in names(tmp_path) if name.startswith('ran-')], output
	assert names(tmp_path / 'out') == ([] if args[0] == '-rf' else ['a']), output


@pytest.mark.parametrize('method', _start_methods())
def test_each_way_to_start_a_worker_leaves_the_working_directory_out(tmp_path, method):
	# (10.05: not by fork, which starts no new Python.)
	write(tmp_path / 'src' / 'a')
	for name in ('multiprocessing', 'random'):
		write(tmp_path / (name + '.py'), 'open("ran-%s", "w").close()\nraise ImportError("planted")\n' % name)
	write(tmp_path / 'elsewhere' / 'start.py', '''import multiprocessing, sys
sys.path[0] = %r
import hpcp
if __name__ == '__main__':
	multiprocessing.set_start_method(%r)
	sys.argv = ['hpcp', 'src/', '-d', 'out/', '-j', '2']
	hpcp.main()
''' % (os.path.dirname(HPCP), method))
	done = subprocess.run([sys.executable, str(tmp_path / 'elsewhere' / 'start.py')], cwd=str(tmp_path), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT, timeout=120)
	assert done.returncode == 0 and names(tmp_path / 'out') == ['a'], done.stdout
	assert not [name for name in names(tmp_path) if name.startswith('ran-')], done.stdout


def test_a_module_beside_the_script_is_not_run(tmp_path):
	import shutil
	shutil.copy(HPCP, str(tmp_path / 'hpcp.py'))
	for name in ('argparse', 'multiCMD', 'xxhash', 'os'):
		write(tmp_path / (name + '.py'), 'open("ran-%s", "w").close()\nraise ImportError("planted")\n' % name)
	write(tmp_path / 'src' / 'a')
	os.symlink('hpcp.py', str(tmp_path / 'link.py'))
	for script in ('hpcp.py', str(tmp_path / 'hpcp.py'), 'link.py'):
		done = subprocess.run([sys.executable, script, 'src/', '-d', 'out/', '-j', '2'], cwd=str(tmp_path), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
			stderr=subprocess.STDOUT, timeout=120)
		assert done.returncode == 0 and names(tmp_path / 'out') == ['a'], done.stdout
		assert not [name for name in names(tmp_path) if name.startswith('ran-')], done.stdout


# ---- the lists it writes

def test_a_list_with_hpcp_s_own_name_is_a_new_file(tmp_path, reset_hpcp_globals, monkeypatch):
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'base' / 'b')
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr(hpcp.time, 'time', lambda: 1798000000.5)
	os.symlink('elsewhere', 'DIFF_src_TO_base_1798000000_file_list.txt')
	for name in ('DIFF_src_TO_base_1798000000_1_file_list.txt', 'DIFF_src_TO_base_1798000000_2_file_list.txt'):
		assert hpcp.hpcp(['src'], ['base'], diff_file_list='auto', single_thread=True) == 0
		assert (tmp_path / name).is_file() and not (tmp_path / 'elsewhere').exists()


def test_a_name_taken_before_the_list_is_written_is_left_alone(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	name = hpcp._own_list_name('a', 'b', True)
	assert name.startswith('DIFF_a_TO_b_') and name.endswith('_tar_file_list.txt')
	os.symlink('elsewhere', name)
	with pytest.raises(FileExistsError):
		hpcp.report_changes([], name, tar_diff_file_list=True)
	assert not (tmp_path / 'elsewhere').exists()


def test_a_list_name_the_operator_gives_is_written_as_before(tmp_path):
	# (10.05 too.)
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'base' / 'b')
	write(tmp_path / 'there', 'old')
	os.symlink('there', str(tmp_path / 'link'))
	rc, output = run(['src', '-d', 'base', '-dfl', 'link'], tmp_path)
	assert rc == 0 and (tmp_path / 'there').read_text().startswith('#hpcp-changes'), output


@pytest.mark.skipif(sys.platform == 'darwin', reason='GNU tar reads the list; macOS has bsdtar')
def test_a_tar_list_names_the_files_whatever_they_are_called(tmp_path):
	odd = ['-x', '--add-file=other', ' -b', 'two\nlines', 'back\\slash', '\\057etc', 'tab\there', 'plain', 'd/-in']
	for name in odd:
		write(tmp_path / 'src' / name)
	write(tmp_path / 'src' / 'other', 'same')
	write(tmp_path / 'base' / 'other', 'same')
	os.utime(str(tmp_path / 'src' / 'other'), (1, 1))
	os.utime(str(tmp_path / 'base' / 'other'), (1, 1))
	os.makedirs(str(tmp_path / 'base' / 'd'))
	rc, output = run(['src/', '-d', 'base', '-dfl', 'list', '-tdfl'], tmp_path)
	assert rc == 0, output
	subprocess.run(['tar', '-cf', '../out.tar', '-T', '../list'], cwd=str(tmp_path / 'src'), check=True)
	import tarfile
	with tarfile.open(str(tmp_path / 'out.tar')) as archive:
		assert sorted(os.path.normpath(name) for name in archive.getnames()) == sorted(odd)


# ---- -lt as root

@pytest.mark.parametrize('tracking', [True, False], ids=['lt', 'no-lt'])
@pytest.mark.parametrize('root', [True, False], ids=['root', 'user'])
def test_link_tracking_as_root_says_so_once_and_copies_as_ever(tmp_path, reset_hpcp_globals, monkeypatch, capsys, root, tracking):
	# (10.05 the same but for the note.)
	for name in ('one', 'two'):
		write(tmp_path / 'from' / 'shared' / name, name)
		write(tmp_path / 'from' / 'data' / 'sub' / 'plain')
		os.symlink('../shared/' + name, str(tmp_path / 'from' / 'data' / name))
	monkeypatch.setattr(hpcp.os, 'geteuid', lambda: 0 if root else 1000)
	assert hpcp.hpcp([str(tmp_path / 'from' / 'data') + '/'], [str(tmp_path / 'to' / 'data') + '/'], link_tracking=tracking, single_thread=True) == 0
	assert names(tmp_path / 'to') == ['data/one', 'data/sub/plain', 'data/two'] + (['shared/one', 'shared/two'] if tracking else [])
	assert capsys.readouterr().err.count('Note: -lt as root') == (1 if root and tracking else 0)


# ---- a stored list is whole, or it is not written

LISTINGS = [['-s'], ['-j', '2'], ['-j', '2', '-pfl']]
LISTING_IDS = ['serial', 'pool', 'pfl']
not_root = pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='root reads every file')


@not_root
@pytest.mark.parametrize('flags', LISTINGS, ids=LISTING_IDS)
def test_a_stored_list_names_a_file_that_cannot_be_read(tmp_path, flags):
	for name in ('proj/a', 'proj/d/closed', 'proj/d/b'):
		write(tmp_path / name)
	os.chmod(str(tmp_path / 'proj' / 'd' / 'closed'), 0)
	rc, output = run(['proj', '-fl', 'S'] + flags, tmp_path)
	assert rc == 209 and b'proj/d/closed:\n' in (tmp_path / 'S').read_bytes(), output
	write(tmp_path / 'proj' / 'later')
	rc, output = run(['proj', '-fl', 'S', '-rme', '-rf'] + flags, tmp_path)
	assert rc == 0 and names(tmp_path / 'proj') == ['a', 'd/b', 'd/closed'], output


@not_root
@pytest.mark.parametrize('flags', LISTINGS, ids=LISTING_IDS)
@pytest.mark.parametrize('there', [True, False], ids=['an-old-list', 'no-list'])
def test_a_list_that_would_lack_a_directory_is_not_written(tmp_path, flags, there):
	for name in ('proj/a', 'proj/closed/b'):
		write(tmp_path / name)
	if there:
		write(tmp_path / 'S', 'the old list\n')
	os.chmod(str(tmp_path / 'proj' / 'closed'), 0)
	try:
		rc, output = run(['proj', '-fl', 'S'] + flags, tmp_path)
		assert rc == 209 and b'S is not written' in output, output
		assert ((tmp_path / 'S').read_bytes() == b'the old list\n') if there else not (tmp_path / 'S').exists()
		rc, output = run(['proj', '-fl', 'S', '-e', 'closed/'] + flags, tmp_path)
		assert rc == 0 and b'proj/a:' in (tmp_path / 'S').read_bytes(), output
	finally:
		os.chmod(str(tmp_path / 'proj' / 'closed'), 0o755)


@pytest.mark.parametrize('args', [['gone', 'proj'], ['proj', '-sfl', 'nolist']], ids=['source', 'list'])
def test_a_list_that_would_lack_a_source_is_not_written(tmp_path, args):
	write(tmp_path / 'proj' / 'a')
	write(tmp_path / 'S', 'the old list\n')
	rc, output = run(args + ['-fl', 'S'], tmp_path)
	assert rc == 209 and b'S is not written' in output and (tmp_path / 'S').read_bytes() == b'the old list\n', output
	# (10.05 too.) What is left out by the command, and an entry of a list that is gone, hide nothing.
	rc, output = run(['gone', 'proj', '-e', 'gone', '-fl', 'S'], tmp_path)
	assert rc == 0 and b'proj/a:' in (tmp_path / 'S').read_bytes(), output
	write(tmp_path / 'S', 'the old list\n')
	rc, output = run(['-fl', 'S'], tmp_path, stdin=b'proj/a\nproj/gone\n')
	assert rc == 207 and b'proj/a:' in (tmp_path / 'S').read_bytes(), output


@pytest.mark.parametrize('step', ['create', 'write'])
def test_a_list_that_cannot_be_written_whole_leaves_the_old_one(tmp_path, reset_hpcp_globals, monkeypatch, step):
	import io
	write(tmp_path / 'proj' / 'a')
	write(tmp_path / 'S', 'the old list\n')
	monkeypatch.chdir(tmp_path)
	def full(*args):
		raise OSError(28, 'No space left on device')
	if step == 'write':
		monkeypatch.setattr(hpcp.os, 'fdopen', type('Full', (io.FileIO,), {'write': full}))
	else:
		real = os.open
		monkeypatch.setattr(hpcp.os, 'open', lambda path, *args, **how:
			full() if os.path.basename(str(path)).startswith(hpcp._TEMP_PREFIX) else real(path, *args, **how))
	assert hpcp.hpcp(['proj'], target_file_list='S', single_thread=True) != 0
	assert (tmp_path / 'S').read_bytes() == b'the old list\n' and names(tmp_path) == ['S', 'proj/a']


@not_root
def test_a_list_the_runner_may_not_write_stays(tmp_path):
	# (10.05 too.) A reference list its owner has made read-only, in a folder where a new file could take its place.
	write(tmp_path / 'proj' / 'a')
	write(tmp_path / 'S', 'the reference\n')
	os.chmod(str(tmp_path / 'S'), 0o444)
	rc, output = run(['proj', '-fl', 'S'], tmp_path)
	assert rc not in (0, 'timeout') and b'Permission denied' in output, output
	assert (tmp_path / 'S').read_bytes() == b'the reference\n' and names(tmp_path) == ['S', 'proj/a']


def test_a_list_whose_owner_cannot_be_kept_is_written_in_place(tmp_path, reset_hpcp_globals, monkeypatch):
	# (10.05 too.) A list of a colleague's that the runner may write stays the colleague's.
	write(tmp_path / 'proj' / 'a')
	write(tmp_path / 'S', 'old\n' * 1000)
	before = os.stat(str(tmp_path / 'S')).st_ino
	monkeypatch.chdir(tmp_path)
	def refused(*args):
		raise PermissionError(1, 'Operation not permitted')
	monkeypatch.setattr(hpcp.os, 'fchown', refused)
	assert hpcp.hpcp(['proj'], target_file_list='S', single_thread=True, append_hash_to_file_list=False) == 0
	assert (tmp_path / 'S').read_bytes() == b'proj/\nproj/a\n' and os.stat(str(tmp_path / 'S')).st_ino == before
	assert names(tmp_path) == ['S', 'proj/a']


@pytest.mark.parametrize('stream', ['/dev/stdout', '/dev/fd/1'])
def test_a_list_written_to_a_script_s_log_leaves_the_log_in_place(tmp_path, stream):
	# (10.05 too.) exec >> log; hpcp ... -fl /dev/stdout: what the script writes after it goes to the same file.
	write(tmp_path / 'proj' / 'a')
	with open(str(tmp_path / 'log'), 'ab', buffering=0) as log:
		rc = subprocess.call([sys.executable, HPCP, 'proj', '-nhfl', '-fl', stream], cwd=str(tmp_path), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
		log.write(b'after\n')
	text = (tmp_path / 'log').read_bytes()
	assert rc == 0 and b'proj/a\n' in text and text.endswith(b'after\n'), text


@pytest.mark.parametrize('source', ['current/../cache/', '%s/current/../cache/', 'current/../cache'])
def test_a_stored_list_is_about_the_directory_its_source_is_read_from(tmp_path, source):
	# '..' after a link: what the list is made of, compared with and cleaned is the directory that cp and rm find there.
	for name in ('releases/42/bin', 'releases/cache/a', 'cache/a', 'cache/later'):
		write(tmp_path / name)
	os.symlink('releases/42', str(tmp_path / 'current'))
	source = source.replace('%s', str(tmp_path))
	rc, output = run([source, '-fl', 'S', '-nhfl'], tmp_path)
	assert rc == 0 and (tmp_path / 'S').read_text().split('\n')[-2] == ('a' if source.endswith('/') else 'cache/a'), output
	write(tmp_path / 'releases' / 'cache' / 'later')
	rc, output = run([source, '-fl', 'S', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'releases') == ['42/bin', 'cache/a'] and names(tmp_path / 'cache') == ['a', 'later'], output


def test_a_stored_list_keeps_the_place_it_is_written_to(tmp_path):
	# (10.05 too.) A link stays a link, the file its mode; a pipe is written to.
	write(tmp_path / 'proj' / 'a')
	write(tmp_path / 'lists' / 'S', 'old\n')
	os.chmod(str(tmp_path / 'lists' / 'S'), 0o640)
	os.symlink('lists/S', str(tmp_path / 'S'))
	rc, output = run(['proj', '-fl', 'S', '-nhfl'], tmp_path)
	assert rc == 0 and os.path.islink(str(tmp_path / 'S')) and (tmp_path / 'lists' / 'S').read_bytes() == b'proj/\nproj/a\n', output
	assert os.stat(str(tmp_path / 'S')).st_mode & 0o777 == 0o640 and names(tmp_path / 'lists') == ['S']
	rc, output = run(['proj', '-fl', '/dev/stdout', '-nhfl'], tmp_path)
	assert rc == 0 and b'proj/\nproj/a\n' in output, output


def test_a_tar_list_alone_compares_and_copies_nothing(tmp_path):
	write(tmp_path / 'new' / 'a')
	write(tmp_path / 'new' / 'b')
	assert run(['new/', '-fl', 'old.list'], tmp_path)[0] == 0
	old = (tmp_path / 'old.list').read_bytes()
	write(tmp_path / 'new' / 'later')
	write(tmp_path / 'base' / 'a')
	rc, output = run(['new/', '-d', 'base/', '-tdfl'], tmp_path)
	assert rc == 0 and names(tmp_path / 'base') == ['a'], output
	first = [name for name in names(tmp_path) if name.startswith('DIFF_')]
	assert len(first) == 1 and first[0].endswith('_tar_file_list.txt')
	assert {'b', 'later'} <= set((tmp_path / first[0]).read_text().split('\n')), output
	rc, output = run(['new/', '-fl', 'old.list', '-tdfl'], tmp_path)
	assert rc == 0 and (tmp_path / 'old.list').read_bytes() == old, output
	second = [name for name in names(tmp_path) if name.startswith('DIFF_') and name not in first]
	assert len(second) == 1 and (tmp_path / second[0]).read_text() == 'later\n', output


# ---- where a source lands

@pytest.mark.parametrize('args', [['data/projA', 'data/gone', '-d', 'backup'], ['data/gone', 'data/projA', '-d', 'backup'], ['data/projA', 'data/gone', 'backup']],
	ids=['missing-last', 'missing-first', 'last-word'])
@pytest.mark.parametrize('there', [True, False], ids=['there', 'new'])
def test_a_source_lands_where_it_would_with_the_other_there(tmp_path, args, there):
	write(tmp_path / 'data' / 'projA' / 'a')
	if there:
		write(tmp_path / 'backup' / 'projB' / 'b')
	rc, output = run(args, tmp_path)
	assert rc == 207 and names(tmp_path / 'backup') == ['projA/a'] + (['projB/b'] if there else []), output


def test_one_directory_given_lands_as_before(tmp_path):
	# (10.05 too.) README: "hpcp src -d out copies the contents of src to out"; with a slash after out it lands below it.
	write(tmp_path / 'src' / 'a')
	for args, landed in ((['src', '-d', 'one'], ['a']), (['src', 'two'], ['a']), (['src', '-d', 'three/'], ['src/a']), (['src/a', '-d', 'four'], None)):
		rc, output = run(args, tmp_path)
		name = args[-1].rstrip('/')
		assert rc == 0 and ((tmp_path / name).is_file() if landed is None else names(tmp_path / name) == landed), output


@pytest.mark.parametrize('flags', [['-s'], ['-j', '2'], ['-nb']], ids=['serial', 'pool', 'no-batch'])
@pytest.mark.parametrize('dests', [['named/', 'filled'], ['filled', 'named/'], ['filled', 'filled2', 'named/']], ids=['slash-first', 'slash-last', 'three'])
def test_each_destination_takes_a_lone_directory_as_it_would_alone(tmp_path, dests, flags):
	# 'filled' takes what src holds and 'named/' takes src, whatever the other -d looks like. (Each file goes to one of them.)
	def files():
		return [name for name in names(tmp_path) if not name.endswith('/') and not name.startswith('src/') and name != 'changes']
	write(tmp_path / 'src' / 'sub' / 'f', 'new')
	write(tmp_path / 'named' / 'sub' / 'f', 'mine')
	for name in ('named/other', 'named/src/extra', 'filled/extra'):
		write(tmp_path / name)
	landing = 'named/src/sub/f' if dests[0] == 'named/' else 'filled/sub/f'
	args = ['src'] + [word for dest in dests for word in ('-d', dest)] + flags
	rc, output = run(args, tmp_path)
	assert rc == 0 and files() == sorted([landing, 'named/other', 'named/src/extra', 'named/sub/f', 'filled/extra']), output
	assert (tmp_path / 'named' / 'sub' / 'f').read_text() == 'mine' and (tmp_path / landing).read_text() == 'new'
	# a comparison finds it there, a mirror cleans each as it would alone, and a move takes the source
	rc, output = run(args + ['-dfl', 'changes'], tmp_path)
	assert rc == 0 and 'src/sub/f' not in (tmp_path / 'changes').read_text() and 'src/extra' in (tmp_path / 'changes').read_text(), output
	rc, output = run(args + ['-rme', '-rf'], tmp_path)
	assert rc == 0 and files() == sorted([landing, 'named/other', 'named/sub/f']), output
	rc, output = run(args + ['-rf'], tmp_path)
	assert rc == 0 and files() == sorted([landing, 'named/other', 'named/sub/f']) and not (tmp_path / 'src').exists(), output


@pytest.mark.parametrize('flags', [[], ['-rf'], ['-rme', '-rf']], ids=['copy', 'move', 'mirror'])
@pytest.mark.parametrize('dests, landed', [(['out', 'out/'], ['g', 'sub/f']), (['out/', '%s/out'], ['src/g', 'src/sub/f'])], ids=['filled', 'named'])
def test_a_directory_that_two_words_name_is_one_destination(tmp_path, dests, landed, flags):
	# The first of them says what lands in it.
	for name in ('g', 'sub/f'):
		write(tmp_path / 'src' / name, name)
	rc, output = run(['src'] + [word.replace('%s', str(tmp_path)) for dest in dests for word in ('-d', dest)] + flags, tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == landed and (tmp_path / 'src').exists() is (flags != ['-rf']), output
	assert [(tmp_path / 'out' / name).read_text() for name in landed] == ['g', 'sub/f']


@pytest.mark.parametrize('flags', [['-rme', '-rf'], ['-rm', '-rme', '-rf']], ids=['mirror', 'move'])
@pytest.mark.parametrize('dests', [['l', 'out/'], ['out', 'l/'], ['l/', 'out'], ['out/', 'l']], ids=' '.join)
def test_a_directory_and_a_link_to_it_are_one_destination(tmp_path, dests, flags):
	# By two names, the copy that an earlier run made was at its place by the one, and extra by the other: a mirror removed it.
	for name in ('g', 'sub/f'):
		write(tmp_path / 'src' / name, name)
	os.symlink('out', str(tmp_path / 'l'))
	assert run(['src', '-d', 'out/'], tmp_path)[0] == 0
	rc, output = run(['src', '-d', dests[0], '-d', dests[1]] + flags, tmp_path)
	assert rc == 0 and names(tmp_path / 'out') == (['src/g', 'src/sub/f'] if dests[0].endswith('/') else ['g', 'sub/f']), output


# ---- -rf with -rme answers its question; -rm removes the sources

def _dated(tmp_path):
	# Directories with a time and a mode of their own, and an extra file at the destination.
	write(tmp_path / 'src' / 'd' / 'e' / 'f')
	write(tmp_path / 'out' / 'extra')
	os.chmod(str(tmp_path / 'src' / 'd' / 'e'), 0o555)
	for name in ('d/e', 'd'):
		os.utime(str(tmp_path / 'src' / name), (1_577_934_245, 1_577_934_245))


def _is_finished(tmp_path):
	for name in ('d/e', 'd'):
		wanted, found = (os.stat(str(tmp_path / tree / name)) for tree in ('src', 'out'))
		assert (found.st_mtime, found.st_mode) == (wanted.st_mtime, wanted.st_mode), name


@pytest.mark.parametrize('flags', [['-s'], ['-j', '2']], ids=['serial', 'pool'])
def test_a_mirror_with_no_terminal_to_ask_at_is_a_whole_copy(tmp_path, flags):
	_dated(tmp_path)
	rc, output = run(['src/', '-d', 'out/', '-rme'] + flags, tmp_path)
	assert rc == 147 and b'Not deleting extra files as stdin is not a tty' in output and names(tmp_path / 'out') == ['d/e/f', 'extra'], output
	_is_finished(tmp_path)


@pytest.mark.parametrize('move', [False, True], ids=['mirror', 'move'])
@pytest.mark.parametrize('answer', ['n', None], ids=['no', 'end-of-input'])
def test_a_mirror_that_is_answered_no_is_a_whole_copy(tmp_path, reset_hpcp_globals, monkeypatch, answer, move):
	_dated(tmp_path)
	asked = []
	def say(*args):
		asked.append(args)
		if answer is None:
			raise EOFError
		return answer
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr(hpcp.sys.stdin, 'isatty', lambda: True, raising=False)
	monkeypatch.setattr('builtins.input', say)
	assert hpcp.hpcp(['src/'], ['out/'], remove_extra=True, remove=move, single_thread=True) == 147
	assert len(asked) == 1 and names(tmp_path) == ['out/d/e/f', 'out/extra', 'src/d/e/f']
	_is_finished(tmp_path)

@pytest.mark.parametrize('flags, removed', [(['-rme', '-rf'], False), (['-rm', '-rme', '-rf'], True)], ids=['mirror', 'move'])
def test_a_mirror_without_a_question_keeps_its_source(tmp_path, flags, removed):
	# (The move is as in 10.05.)
	write(tmp_path / 'src' / 'a')
	write(tmp_path / 'out' / 'extra')
	rc, output = run(['src/', '-d', 'out/'] + flags, tmp_path)
	assert rc == 0 and names(tmp_path) == ['out/a'] + ([] if removed else ['src/a']), output
	assert b'(y/n)' not in output


def test_the_second_mirror_of_a_filled_source_loses_nothing(tmp_path):
	write(tmp_path / 'src' / 'day1')
	assert run(['src/', '-d', 'out/', '-rme', '-rf'], tmp_path)[0] == 0
	write(tmp_path / 'src' / 'day2')
	rc, output = run(['src/', '-d', 'out/', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path) == ['out/day1', 'out/day2', 'src/day1', 'src/day2'], output
