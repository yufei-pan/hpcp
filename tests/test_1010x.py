'''hpcp 10.10, the copy: what a rerun leaves as it is, what -nds, excludes and a closed stdin did without a word, and what -lt copies.'''
import errno
import functools
import os
import random
import stat
import subprocess
import sys
import tracemalloc
import unicodedata

import pytest

import hpcp
from test_1006_names import names, utf8_names
from test_1006_trees import _links
from test_landings import HPCP, run, write

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX')
linux_only = pytest.mark.skipif(not (sys.platform.startswith('linux') and hpcp._PATH_FDS), reason='Linux with /proc')


# ---- links on a rerun

def _marks(root):
	'''{each entry of root: what would tell that a run has touched it}.'''
	marks = {}
	for path, directories, files in os.walk(str(root)):
		for name in [''] + directories + files:
			st = os.lstat(os.path.join(path, name))
			marks[os.path.relpath(os.path.join(path, name), str(root))] = st.st_ino, st.st_ctime_ns, st.st_mtime_ns
	return marks


@pytest.mark.parametrize('how', [[], ['-s'], ['-nds'], ['-lt'], ['-co']], ids=lambda how: ''.join(how) or 'plain')
def test_a_rerun_touches_no_link_that_is_there(tmp_path, how):
	# (10.09 removed each and made it anew, so its folder had another time too, and for a moment there was no link.)
	write(tmp_path / 'src' / 'd' / 'f')
	for link, target in (('current', 'd'), ('d/dead', '/nowhere'), ('d/up', '../d/f')):
		os.symlink(target, str(tmp_path / 'src' / link))
		os.utime(str(tmp_path / 'src' / link), (1000000000, 1000000001), follow_symlinks=False)
	assert run(['src/', '-d', 'out/'] + how, tmp_path)[0] == 0
	before = _marks(tmp_path / 'out')
	rc, output = run(['src/', '-d', 'out/'] + how, tmp_path)
	after = _marks(tmp_path / 'out')
	if how == ['-co']:  # (its first copy leaves each folder's time as it comes, and so does the second)
		before, after = ({name: mark for name, mark in marks.items() if name not in ('.', 'd', 'd/.')} for marks in (before, after))
	assert rc == 0 and after == before, output[-2000:]


@linux_only
def test_a_link_that_is_there_gets_the_times_of_its_source(tmp_path, reset_hpcp_globals):
	source, landing = str(tmp_path / 'l'), str(tmp_path / 'out' / 'l')
	os.symlink('there', source)
	os.utime(source, (1000000000, 1000000001), follow_symlinks=False)
	(tmp_path / 'out').mkdir()
	os.symlink('there', landing)
	before = os.lstat(landing)
	_links({source: [landing]})
	after = os.lstat(landing)
	assert (after.st_ino, after.st_mtime) == (before.st_ino, 1000000001) and not hpcp.ERRORS, hpcp.ERRORS


@linux_only
def test_a_link_that_has_the_place_of_an_equal_one_by_then_gets_nothing_and_is_an_error(tmp_path, reset_hpcp_globals, monkeypatch):
	source, landing, readlink = str(tmp_path / 'l'), str(tmp_path / 'out' / 'l'), os.readlink
	os.symlink('there', source)
	os.utime(source, (1000000000, 1000000001), follow_symlinks=False)
	(tmp_path / 'out').mkdir()
	os.symlink('there', landing)
	def another_comes(path, *args, **kwargs):
		text = readlink(path, *args, **kwargs)
		if path != source:
			monkeypatch.setattr(os, 'readlink', readlink)
			os.symlink('elsewhere', str(tmp_path / 'other'))
			os.replace(str(tmp_path / 'other'), landing)
		return text
	monkeypatch.setattr(os, 'readlink', another_comes)
	_links({source: [landing]})
	assert readlink(landing) == 'elsewhere' and os.lstat(landing).st_mtime != 1000000001
	assert [error.partition(':')[0] for error in hpcp.ERRORS] == ['Failed to create symbolic link']


def test_a_link_that_leads_elsewhere_is_replaced(tmp_path, reset_hpcp_globals):
	source, landing = str(tmp_path / 'l'), str(tmp_path / 'out' / 'l')
	os.symlink('new', source)
	(tmp_path / 'out').mkdir()
	os.symlink('old', landing)
	_links({source: [landing]})
	assert os.readlink(landing) == 'new' and not hpcp.ERRORS, hpcp.ERRORS


def test_with_two_destinations_a_link_still_goes_where_its_target_is(tmp_path, reset_hpcp_globals):
	write(tmp_path / 'b' / 'f')
	(tmp_path / 'a').mkdir()
	(tmp_path / 'src').mkdir()
	for place in ('src', 'a'):
		os.symlink('f', str(tmp_path / place / 'l'))
	_links({str(tmp_path / 'src' / 'l'): [str(tmp_path / 'a' / 'l'), str(tmp_path / 'b' / 'l')]})
	assert names(tmp_path / 'a') == [] and names(tmp_path / 'b') == ['f', 'l'] and not hpcp.ERRORS, hpcp.ERRORS


def test_with_two_destinations_a_library_s_links_all_go_where_its_file_is(tmp_path):
	# (Each leads to the next: in the order of a listing 'libx.so' came before 'libx.so.1' in half of the runs, found no target yet, and led nowhere in the first one.)
	write(tmp_path / 'src' / 'libx.so.1.2')
	for link, target in (('libx.so.1', 'libx.so.1.2'), ('libx.so', 'libx.so.1')):
		os.symlink(target, str(tmp_path / 'src' / link))
	(tmp_path / 'one').mkdir()
	assert run(['src/libx.so.1.2', '-d', 'two/'], tmp_path)[0] == 0
	rc, output = run(['src/', '-d', 'one/', '-d', 'two/'], tmp_path)
	assert rc == 0 and names(tmp_path / 'one') == [] and names(tmp_path / 'two') == ['libx.so', 'libx.so.1', 'libx.so.1.2'], output[-2000:]


@linux_only
@pytest.mark.parametrize('there', [False, True], ids=['new', 'there'])
@pytest.mark.parametrize('refused', [False, True], ids=['taken', 'refused'])
def test_a_link_gets_the_label_of_its_source(tmp_path, reset_hpcp_globals, monkeypatch, there, refused):
	# (security.selinux stands in: a label that somebody set by hand; cp -a gives it too.)
	source, landing = str(tmp_path / 'l'), str(tmp_path / 'out' / 'l')
	os.symlink('there', source)
	(tmp_path / 'out').mkdir()
	if there:
		os.symlink('there', landing)
	labels = {source: b'by hand', landing: b'by the policy'}
	def place(path):
		return os.readlink(path) if str(path).startswith('/proc/self/fd/') else str(path)
	def getxattr(path, name, follow_symlinks=True):
		assert name == 'security.selinux' and (not follow_symlinks or path != source)
		return labels[place(path)]
	def setxattr(path, name, value, *flags):
		if refused:
			raise PermissionError(1, 'Operation not permitted')
		labels[place(path)] = value
	monkeypatch.setattr(os, 'getxattr', getxattr)
	monkeypatch.setattr(os, 'setxattr', setxattr)
	_links({source: [landing]})
	assert os.readlink(landing) == 'there' and not hpcp.ERRORS, hpcp.ERRORS
	assert labels[landing] == (b'by the policy' if refused else b'by hand')


# ---- -nds: the folders without their metadata

@pytest.mark.parametrize('how', [[], ['-s'], ['-b'], ['-nb'], ['-co'], ['-pfl'], ['-do'], ['-rf'], ['-rf', '-s']], ids=lambda how: ''.join(how) or 'plain')
def test_a_run_without_directory_metadata_makes_the_empty_folders_too(tmp_path, how):
	# (10.09 left them out, and a move removed them at the source: gone, exit code 0.)
	write(tmp_path / 'src' / 'full' / 'f')
	write(tmp_path / 'src' / 'only' / 'f')
	for folder in ('empty/inner', 'full/none', 'left out/inner'):
		os.makedirs(str(tmp_path / 'src' / folder))
	os.symlink('f', str(tmp_path / 'src' / 'full' / 'l'))
	os.chmod(str(tmp_path / 'src' / 'empty' / 'inner'), 0o700)
	rc, output = run(['src/', '-d', 'out/', '-nds', '-e', 'left out'] + how, tmp_path)
	files = ['only/'] if how == ['-do'] else ['full/f', 'full/l', 'only/f']
	assert rc == 0 and names(tmp_path / 'out') == sorted(['empty/inner/', 'full/none/'] + files), output[-2000:]
	assert stat.S_IMODE(os.stat(str(tmp_path / 'out' / 'empty' / 'inner')).st_mode) == 0o777 & ~_umask()  # (none of its source's metadata)
	assert names(tmp_path / 'src') == (['left out/inner/'] if '-rf' in how else sorted(['empty/inner/', 'full/none/', 'left out/inner/', 'full/f', 'full/l', 'only/f']))


def _umask():
	mask = os.umask(0)
	os.umask(mask)
	return mask


def test_every_destination_gets_the_empty_folders_and_no_create_dir_makes_none(tmp_path):
	write(tmp_path / 'src' / 'f')
	os.makedirs(str(tmp_path / 'src' / 'a' / 'b'))
	rc, output = run(['src/', '-d', 'one/', '-d', 'two/', '-nds'], tmp_path)
	assert rc == 0 and names(tmp_path / 'two') == ['a/b/'] and names(tmp_path / 'one') == ['a/b/', 'f'], output[-2000:]
	(tmp_path / 'there').mkdir()
	rc, output = run(['src/', '-d', 'there/', '-nds', '-ncd'], tmp_path)
	assert rc == 0 and names(tmp_path / 'there') == ['f'], output[-2000:]


@pytest.mark.parametrize('how', [[], ['-nds'], ['-nds', '-ncd']], ids=' '.join)
def test_the_empty_folders_of_what_a_link_leads_to_are_made_too(tmp_path, how):
	write(tmp_path / 'data' / 'shared' / 'f')
	os.makedirs(str(tmp_path / 'data' / 'shared' / 'a' / 'b'))
	os.makedirs(str(tmp_path / 'data' / 'none'))
	(tmp_path / 'data' / 'src').mkdir()
	os.symlink('../shared', str(tmp_path / 'data' / 'src' / 'l'))
	os.symlink('../none', str(tmp_path / 'data' / 'src' / 'm'))
	(tmp_path / 'out' / 'src').mkdir(parents=True)
	rc, output = run(['data/src', '-d', 'out/', '-lt'] + how, tmp_path)
	if '-ncd' in how:
		assert not (tmp_path / 'out' / 'shared' / 'a').exists() and not (tmp_path / 'out' / 'none').exists(), output[-2000:]
	else:
		assert rc == 0 and names(tmp_path / 'out') == ['none/', 'shared/a/b/', 'shared/f', 'src/l', 'src/m'], output[-2000:]


def test_an_empty_folder_whose_place_a_file_has_is_an_error_and_its_move_removes_nothing(tmp_path):
	write(tmp_path / 'src' / 'f')
	(tmp_path / 'src' / 'd').mkdir()
	write(tmp_path / 'out' / 'd', 'in the way')
	rc, output = run(['src/', '-d', 'out/', '-nds', '-rf'], tmp_path)
	assert rc == 213 and b'd is not a directory' in output and names(tmp_path / 'src') == ['d/', 'f'], output[-2000:]
	assert (tmp_path / 'out' / 'd').read_text() == 'in the way'


def test_a_move_writes_the_empty_folders_to_disk_before_it_removes_theirs(tmp_path, reset_hpcp_globals, monkeypatch):
	os.makedirs(str(tmp_path / 'src' / 'a' / 'b'))
	(tmp_path / 'out').mkdir()
	written = []
	monkeypatch.setattr(hpcp, '_fsync_file', lambda path, *args: written.append(os.path.relpath(path, str(tmp_path))))
	assert hpcp.hpcp([str(tmp_path / 'src') + os.sep], [str(tmp_path / 'out') + os.sep], no_directory_sync=True, remove=True, remove_force=True, single_thread=True) == 0
	assert {'out', 'out/a', 'out/a/b'} <= set(written) and not (tmp_path / 'src' / 'a').exists()


# ---- a root that its server takes for another user

@pytest.fixture
def mapped_root(monkeypatch, reset_hpcp_globals):
	# (NFS with root_squash: root is the user that owns the folders at both ends, and may do what that user may.)
	for known in ('_OWNERS_GIVEN', '_OWNERS_KEPT'):  # (what another test's run has learnt of this filesystem)
		monkeypatch.setattr(hpcp, known, {})
	monkeypatch.setattr(os, 'geteuid', lambda: 0)


@linux_only
@pytest.mark.skipif(os.name == 'posix' and os.geteuid() == 0, reason='root may write everywhere here')
@pytest.mark.parametrize('how', [{}, {'remove_extra': True, 'remove_force': True}], ids=['copy', 'mirror'])
def test_a_mapped_root_copies_what_a_mapped_root_put_there(tmp_path, mapped_root, how):
	# (10.09 ended with 193, and with 190 for each file, as the read-only folders took nothing. A mirror has an extra to remove too.)
	source, landing = tmp_path / 'src', tmp_path / 'out'
	write(source / 'd' / 'e' / 'f')
	for folder in ('d/e', 'd', ''):
		os.chmod(str(source / folder), 0o555)
	try:
		for turn in range(2):
			assert hpcp.hpcp([str(source) + os.sep], [str(landing) + os.sep], single_thread=True, **how) == 0, hpcp.ERRORS
			assert names(landing) == ['d/e/f', 'd/e/g'][:turn + 1]
			assert [stat.S_IMODE(os.stat(str(landing / folder)).st_mode) for folder in ('d/e', 'd', '')] == [0o555] * 3
			for folder, name in ((source, 'g'), (landing, 'extra')) if how else ((source, 'g'),):
				os.chmod(str(folder / 'd' / 'e'), 0o755)
				write(folder / 'd' / 'e' / name)
				os.chmod(str(folder / 'd' / 'e'), 0o555)
	finally:
		for root in (source, landing):
			for folder in ('', 'd', 'd/e'):
				os.chmod(str(root / folder), 0o755)


@linux_only
@pytest.mark.parametrize('granted, error', [(True, None), (False, errno.EPERM), (False, errno.EROFS)], ids=['root', 'the-folder-of-another', 'a-disk-that-is-read-only'])
def test_a_read_only_folder_is_opened_only_where_root_is_refused_and_may(tmp_path, mapped_root, monkeypatch, granted, error):
	# (access() says no on a disk that is mounted read-only too: a rerun with nothing to do ended with 193 there.)
	(tmp_path / 'src').mkdir()
	os.chmod(str(tmp_path / 'src'), 0o555)
	(tmp_path / 'out').mkdir()
	set_to, chmod = [], hpcp._chmod
	def seen(path, mode, *args):
		set_to.append(mode)
		if mode == 0o755:
			raise OSError(error, os.strerror(error))
		chmod(path, mode, *args)
	monkeypatch.setattr(hpcp, '_chmod', seen)
	monkeypatch.setattr(os, 'access', lambda *args: granted)
	record = hpcp._sync_directory(str(tmp_path / 'src'), [str(tmp_path / 'out')])[3][0]
	assert set_to == ([0o555] if granted else [0o555, 0o755]) and record[2] == 0o555 and not hpcp.ERRORS, (set_to, hpcp.ERRORS)


# ---- XFS's own names for an ACL

@pytest.mark.skipif(hpcp._XATTRS is None, reason='no xattr calls')
@pytest.mark.parametrize('give', [
	lambda source, landing: hpcp._sync_xattrs(source, landing),
	lambda source, landing: hpcp._settle_identical(source, os.lstat(source), landing, os.lstat(landing), written=True)], ids=['folder', 'file'])
def test_an_acl_is_not_given_a_second_time_by_the_name_that_xfs_has_for_it(tmp_path, reset_hpcp_globals, monkeypatch, give):
	# (Root sees both there: on ext4 the second one was a stray xattr of its own, and took the room of others.)
	acls, own = ['system.posix_acl_access', 'system.posix_acl_default'], ['trusted.SGI_ACL_FILE', 'trusted.SGI_ACL_DEFAULT']
	source, landing, given = str(tmp_path / 'a'), str(tmp_path / 'b'), []
	write(source)
	write(landing)
	def listed(path, **how):
		return list(held) if path == source else []
	monkeypatch.setattr(hpcp, '_XATTRS', (listed, lambda path, name, **how: b'v', lambda path, name, value, **how: given.append(name), lambda *args, **how: None))
	for held, wanted in ((['user.a'] + own + acls, ['user.a'] + acls), (['user.a'] + own, ['user.a'] + own)):  # (one that stands alone is an xattr as any other)
		del given[:]
		give(source, landing)
		assert given == wanted


# ---- a run that copies nothing says so

LEFT_OUT = b'Note: no file and no link is copied: the exclude '

@pytest.mark.parametrize('words, said', [
	(['src/', '-d', 'out/', '-e', '*'], b"'*' leaves out all of '{top}/src/'"), (['logs/job/', '-d', 'out/', '-e', 'log*'], b"'log*' leaves out all of '{top}/logs/job/'"), (['logs/job/', '-di', 'x.img', '-e', 'log*', '-cfl'], None),
	(['src/f', '-d', 'out/', '-e', 'f'], b"'f' leaves out all of '{top}/src/f'"), (['src/', '-d', 'out/', '-e', '*', '-rf'], b''), (['src/', '-d', 'out/', '-e', '*', '-s'], b''),
	(['logs/job', '-d', 'out/', '-e', 'no', '-e', '{top}/logs/job/'], b''), (['logs/job', '-d', 'out/', '-e', 'job/*'], b"'job/*' leaves out all of '{top}/logs/job'"), (['empty/', 'logs/job/', '-d', 'out/', '-e', 'zz', '-e', 'logs/*'], b"'logs/*' leaves out all of '{top}/logs/job/'"),
	(['src/', 'logs/job/', '-d', 'out/', '-e', 'log*'], None), (['src/', '-d', 'out/', '-e', 'f'], None), (['src/', '-d', 'out/', '-e', '*', '-do'], None),
	(['empty/', '-d', 'out/'], None), (['src/', '-d', 'there/', '-e', 'zz'], None),
	# (Nothing to do is no news: a folder that is empty most nights, or holds only what is not to be copied.)
	(['empty/', '-d', 'out/', '-e', '*.part'], None), (['src/', '-d', 'out/', '-e', '[a-z]', '-e', 'zz*'], None), (['src/', '-d', 'out/', '-e', 'f', '-e', 'l', '-rf'], None)], ids=lambda words: ' '.join(words) if isinstance(words, list) else '')
def test_an_exclude_that_leaves_out_a_whole_source_is_named_where_nothing_is_copied(tmp_path, words, said):
	# (Exit code 0 and an empty backup, without a word, up to 10.09. A rerun with nothing new has files, and says nothing.)
	write(tmp_path / 'src' / 'f')
	os.symlink('f', str(tmp_path / 'src' / 'l'))
	write(tmp_path / 'logs' / 'job' / 'd' / 'f')
	(tmp_path / 'empty').mkdir()
	if 'there/' in words:
		assert run(['src/', '-d', 'there/'], tmp_path)[0] == 0
	top = os.path.realpath(str(tmp_path))
	rc, output = run([word.format(top=top) for word in words], top)
	assert output.count(LEFT_OUT) == (said is not None) and (rc == 0 or '-di' in words), output[-2000:]
	assert said is None or LEFT_OUT + said.replace(b'{top}', os.fsencode(top)) in output, output[-2000:]
	assert names(tmp_path / 'src') == ['f', 'l']


@pytest.mark.parametrize('words, listed', [(['{src}', '-e', '{src}/'], b''), (['src/', '-e', '*'], b''), (['src/', '-e', 'f', '-e', 'l'], None), (['src/', '-e', 'f'], None), (['src/'], None)], ids=str)
def test_a_list_that_an_exclude_leaves_empty_says_so(tmp_path, words, listed):
	write(tmp_path / 'src' / 'f')
	os.symlink('f', str(tmp_path / 'src' / 'l'))
	rc, output = run([word.format(src=tmp_path / 'src') for word in words] + ['-fl', 'list'], tmp_path)
	assert rc == 0 and output.count(b'Note: the list names no file and no link: the exclude ') == (listed is not None), output
	if listed is not None:
		assert (tmp_path / 'list').read_bytes() == listed


@pytest.mark.parametrize('words, where', [(['-d', 'out/'], b'out/'), (['-d', 'a', '-d', 'b/'], b'a, b/'), (['-di', 'x.img'], b'x.img'), (['-d', 'out/', '-rf'], b'out/'), ([], None)], ids=str)
def test_a_list_beside_a_destination_says_that_nothing_is_copied(tmp_path, words, where):
	write(tmp_path / 'src' / 'f')
	rc, output = run(['src/', '-fl', 'list'] + words, tmp_path)
	assert rc == 0 and names(tmp_path) == ['list', 'src/f'], output
	assert (b'nothing is copied to ' + where + b'\n' in output) if where else b'nothing is copied to' not in output, output


# ---- a closed stdin

@pytest.mark.parametrize('words', [['-rm', 'd'], ['d'], [], ['-sfl', '-', '-d', 'out/'], ['-rf'], ['src/', '-d', 'there/', '-rme'], ['src/', '-d', 'out/'], ['src/', '-d', 'there/', '-rme', '-rf']], ids=' '.join)
def test_a_closed_stdin_is_one_with_nothing_in_it(tmp_path, words):
	# ('<&-', as under some schedulers: 10.09 ended with 70 and a traceback wherever it looked at stdin.)
	ended = []
	for how in ('<&-', '</dev/null'):
		root = tmp_path / str(len(ended))
		for name in ('d/f', 'src/a', 'there/a', 'there/extra'):
			write(root / name)
		done = subprocess.run(['sh', '-c', 'exec "$@" ' + how, 'sh', sys.executable, HPCP] + words, cwd=str(root), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
		assert b'Traceback' not in done.stdout, done.stdout
		ended.append((done.returncode, names(root)))
	assert ended[0] == ended[1] and ended[0][0] != 70, ended


# ---- a source that ends in a dot name

@pytest.mark.parametrize('source', ['x/src/.', 'x/src/s/..', 'x/src/./', '{top}/x/src/.', '{top}/x/src/s/..', 'x/src/'])
@pytest.mark.parametrize('how', ['destination', 'list'])
def test_a_source_that_ends_in_a_dot_is_compared_as_what_it_holds(tmp_path, source, how):
	# (As a copy lands it. 10.09 showed all of it as added, below 'src/', and as deleted. A list of '..' keeps the names that such a list had.)
	write(tmp_path / 'x' / 'src' / 's' / 'f')
	write(tmp_path / 'x' / 'src' / 'g')
	if (how, source) == ('list', 'x/src/s/..'):
		pytest.skip('a stored list of such a source')
	source = source.format(top=os.path.realpath(str(tmp_path)))
	against = ['-d', 'out/'] if how == 'destination' else ['-fl', 'LIST']
	assert run([source] + against, tmp_path)[0] == 0
	assert run([source] + against + ['-dfl', 'same'], tmp_path)[0] == 0
	write(tmp_path / 'x' / 'src' / 's' / 'new')
	assert run([source] + against + ['-dfl', 'new'], tmp_path)[0] == 0
	rows = [[line.split('\t')[:2] for line in (tmp_path / name).read_text().splitlines() if line[0] in 'ADM'] for name in ('same', 'new')]
	assert rows[0] == [] and ['A', 's/new'] in rows[1] and all(op == 'M' and path.endswith('/') for op, path in rows[1] if path != 's/new'), rows


# ---- -lt: what the links lead to is copied, whatever their order

# (A listing is a set, so its order hangs on the seed of the hashes: another one in each run.)
SEEDS = [{'PYTHONHASHSEED': str(seed)} for seed in range(6)]

def _linked(root, links, files):
	for name in files:
		write(root / name, name)
	for name, target in links:
		(root / name).parent.mkdir(parents=True, exist_ok=True)
		os.symlink(target, str(root / name))


@pytest.mark.parametrize('seed', SEEDS, ids=lambda seed: seed['PYTHONHASHSEED'])
def test_a_destination_that_the_source_holds_is_not_copied_into_itself_by_a_link(tmp_path, seed):
	# (10.09 copied what 'out' held by then, the links made so far among it: 5 trees in 8 equal runs, exit code 0.)
	_linked(tmp_path, [('into', 'out/f'), ('all', 'out'), ('d/back', '../out/d/g'), ('d/up', '../f'), ('to', 'd/g')], ['f', 'd/g'])
	(tmp_path / 'out').mkdir()
	rc, output = run(['.', '-d', 'out/', '-lt'], tmp_path, env=seed)
	assert rc == 0 and names(tmp_path / 'out') == ['all', 'd/back', 'd/g', 'd/up', 'f', 'into', 'to'], output[-2000:]


@pytest.mark.parametrize('seed', SEEDS, ids=lambda seed: seed['PYTHONHASHSEED'])
@pytest.mark.parametrize('links', [[('data/src/a', '../../shared/x'), ('data/src/b', '../../shared')], [('data/src/b', '../../shared/x'), ('data/src/a', '../../shared')],
	[('data/src/a', '../../shared/x'), ('data/src/m', '../../other'), ('other/up', '../shared')], [('data/src/a', '../../shared/deep/x'), ('data/src/b', '../../shared/deep')]],
	ids=['file-first', 'folder-first', 'a-link-in-a-target', 'a-folder-below'])
def test_a_folder_that_a_link_leads_to_is_copied_whole(tmp_path, links, seed):
	# (Where another link leads to a file in it. 10.09 found the folder there by then, and left out the rest, by the order.)
	place = 'shared/deep' if 'deep' in links[0][1] else 'shared'
	_linked(tmp_path, links, [place + '/' + name for name in 'xyz'] + ['data/src/f'])
	rc, output = run(['data/src', '-d', 'out/data/', '-lt'], tmp_path, env=seed)
	assert rc == 0 and names(tmp_path / 'out' / place) == ['x', 'y', 'z'], output[-2000:]
	assert run(['data/src', '-d', 'out/data/', '-lt'], tmp_path, env=seed)[0] == 0 and not [name for name in names(tmp_path / 'out') if name.startswith('out')]


@pytest.mark.parametrize('seed', SEEDS[:3], ids=lambda seed: seed['PYTHONHASHSEED'])
def test_a_link_on_the_way_to_the_target_of_another_is_there_first(tmp_path, seed):
	# (Else tracking makes a folder at its place, for the target, and the link itself cannot be made: 162, in half of the runs of 10.09.)
	_linked(tmp_path, [('src/lib64', 'lib'), ('src/share/x', '../lib64/f'), ('src/share/a', '../lib64/deep')], ['src/lib/f', 'src/lib/deep/g'])
	rc, output = run(['src/', '-d', 'out/', '-lt'], tmp_path, env=seed)
	assert rc == 0 and os.readlink(str(tmp_path / 'out' / 'lib64')) == 'lib' and names(tmp_path / 'out') == ['lib/deep/g', 'lib/f', 'lib64', 'share/a', 'share/x'], output[-2000:]


@pytest.mark.parametrize('links', [
	[('sw/lib64', 'lib'), ('sw/plugin.so', 'lib64/f')], [('usr/lib64', 'lib'), ('var/x', '../usr/lib64/f')], [('sub/lib64', 'lib'), ('x', 'sub/lib64/f')],
	[('releases/stable', 'v3'), ('current', 'releases/stable')], [('releases/stable', 'v3'), ('current', 'releases/stable/bin/tool')],
	[('sw/current', 'v3'), ('sw/v3/lib64', 'lib'), ('x', 'sw/current/lib64/f'), ('a', 'x')], [('a', 'b/f'), ('b', 'c'), ('c', 'd/e'), ('d', 'z')], [('a', 'b'), ('b', 'a'), ('c', 'a/f')]],
	ids=lambda links: links[-1][0] + '-' + links[-1][1].replace('/', '.'))
def test_a_link_is_made_behind_those_on_the_way_to_its_target(tmp_path, links):
	# (By depth and name, or folders first, one of these came too early: a folder was made in the place of a link, 162 at every run.)
	_linked(tmp_path, [('src/' + name, target) for name, target in links], ['src/sw/lib/f', 'src/usr/lib/f', 'src/sub/lib/f', 'src/releases/v3/bin/tool', 'src/sw/v3/lib/f', 'src/z/e/f'])
	rc, output = run(['src/', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0, output[-2000:]
	assert {name: os.readlink(str(tmp_path / 'out' / name)) for name, _ in links} == dict(links) and names(tmp_path / 'out') == names(tmp_path / 'src')


def test_the_order_keeps_each_link_also_in_two_spellings(tmp_path, monkeypatch, hpcp_mod):
	_linked(tmp_path, [('src/x', 'lib64/f'), ('src/lib64', 'lib')], ['src/lib/f'])
	monkeypatch.chdir(str(tmp_path))
	assert hpcp_mod._targets_first(['src/x', './src/x', 'src/gone', 'src/lib64']) == ['src/lib64', 'src/x', './src/x', 'src/gone']


def test_a_link_that_leads_through_itself_costs_no_memory(tmp_path, hpcp_mod):
	# (Each step put its whole target in front of what was left: 40 of them, each with the names of all folders above, took hundreds of MB.)
	for name in 'ab':
		os.symlink(name + '/x' * 500, str(tmp_path / name))  # (XFS holds 1,023 bytes)
	links = [str(tmp_path / name) for name in 'ab']
	tracemalloc.start()
	try:
		assert sorted(hpcp_mod._targets_first(links)) == links and tracemalloc.get_traced_memory()[1] < 20 << 20
	finally:
		tracemalloc.stop()


def test_tracking_copies_a_tree_that_holds_all_its_targets_as_it_is(tmp_path, hpcp_mod):
	# (Random links through each other: made in the order that _targets_first gives, no target is missing when its link's turn comes.)
	for seed in range(300):
		draw, root = random.Random(seed), tmp_path / str(seed)
		folders = [''] + ['{}/'.format(name) for name in 'abc'] + ['{}/{}/'.format(*draw.choice([('a', 'd'), ('b', 'd'), ('c', 'e')]))]
		_linked(root, [], [folder + 'f' for folder in folders])
		links = []
		for number in range(draw.randint(3, 9)):
			name = draw.choice(folders) + 'l{}'.format(number)
			way = draw.choice(folders + [link + '/' for link in links if os.path.isdir(str(root / link))]) + draw.choice(['f', ''] + ['l{}'.format(i) for i in range(number)])
			os.symlink(os.path.relpath(way or '.', os.path.dirname(name) or '.'), str(root / name))
			links.append(name)
		order = [os.path.relpath(link, str(root)) for link in hpcp_mod._targets_first([str(root / link) for link in sorted(links)])]
		assert sorted(order) == sorted(links), seed
		texts = {link: os.readlink(str(root / link)) for link in links}
		leads = {link: os.path.exists(str(root / link)) for link in links}
		for link in links:
			os.unlink(str(root / link))
		for link in order:
			os.symlink(texts[link], str(root / link))
			assert os.path.exists(str(root / link)) == leads[link], (seed, link, order, texts)


@pytest.mark.parametrize('state', ['the folder is there', 'the link too', 'the link leads to the folder of the source'])
@pytest.mark.parametrize('name', ['conf', 'zconf'])
@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
def test_what_is_missing_behind_a_copied_link_is_said_and_the_link_stays(tmp_path, state, name, move):
	# (The file was put at the path as the link spells it, so a folder with this one file took the place of `current`: exit code 0, and all else behind it was gone.)
	up = state.endswith('source')
	target = '..' if up else '../shared'
	_linked(tmp_path, [('src/app/current', target), ('src/app/' + name, 'current/new')], ['src/new' if up else 'src/shared/new', 'src/app/a', 'out/old' if up else 'out/shared/old'])
	if state == 'the link too':
		_linked(tmp_path, [('out/app/current', target)], [])
	rc, output = run(['src/app', '-d', 'out/', '-lt'] + move, tmp_path)
	assert rc == (212 if move else 162) and b'Failed to bring what a link leads to' in output, output[-2000:]
	assert os.readlink(str(tmp_path / 'out/app/current')) == target and os.readlink(str(tmp_path / 'out/app' / name)) == 'current/new'
	assert (tmp_path / 'out/app/current/old').exists() and names(tmp_path / 'src/app') == sorted(['a', 'current', name])
	assert run(['src/new' if up else 'src/shared', '-d', 'out/'], tmp_path)[0] == 0
	rc, output = run(['src/app', '-d', 'out/', '-lt'] + move, tmp_path)
	assert rc == 0 and (tmp_path / 'out/app' / name).read_text() == ('src/new' if up else 'src/shared/new'), output[-2000:]
	assert (tmp_path / 'src/app').exists() is not bool(move)


@pytest.mark.parametrize('sources, code', [(['src/app'], 212), (['src/app', 'src/b'], 212), (['src/'], 0)], ids=['app', 'app-b', 'src'])
def test_a_mirror_keeps_a_link_behind_which_something_is_missing(tmp_path, sources, code):
	# (The link was gone and the run ended with 193, or a folder stood in its place.)
	_linked(tmp_path, [('src/app/current', '../shared'), ('src/app/conf', 'current/new')], ['src/shared/new', 'src/app/a', 'src/b/b', 'out/app/extra', 'out/shared/old'])
	for _ in range(2):
		rc, output = run(sources + ['-d', 'out/', '-lt', '-rme', '-rf'], tmp_path)
		assert rc == code and os.readlink(str(tmp_path / 'out/app/current')) == '../shared', output[-2000:]
		assert (tmp_path / 'out/app/extra').exists() is (tmp_path / 'out/shared/old').exists() is bool(code)


def test_a_link_of_the_destination_alone_is_not_followed(tmp_path):
	_linked(tmp_path, [('src/a/l', '../b/z/f'), ('src/b/z', 'd'), ('out/b/z', '../elsewhere')], ['src/b/d/f', 'out/elsewhere/g'])
	rc, output = run(['src/a', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and (tmp_path / 'out/a/l').read_text() == 'src/b/d/f' and names(tmp_path / 'out/elsewhere') == ['g'], output[-2000:]


@pytest.mark.parametrize('links', [[('src/app/conf', '../shared/new')], [('src/app/d/conf', '../up'), ('src/app/up', '../shared/new')]], ids=['a-link', 'a-link-to-a-link'])
def test_a_link_leads_out_of_a_destination_that_is_a_link_from_where_that_one_is(tmp_path, links):
	# (From the place of the link `out`: the copy went over ./shared/new, outside of the destination, and `conf` led nowhere, with exit code 0.)
	_linked(tmp_path, links + [('out', 'data/app')], ['src/shared/new', 'src/app/a', 'data/app/old', 'data/shared/old', 'shared/new'])
	rc, output = run(['src/app/', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 0 and names(tmp_path / 'data/shared') == ['new', 'old'], output[-2000:]
	assert all((tmp_path / 'out' / name[8:]).exists() for name, _ in links) and (tmp_path / 'data/shared/new').read_text() == 'src/shared/new'
	assert (tmp_path / 'shared/new').read_text() == 'shared/new' and os.readlink(str(tmp_path / 'out')) == 'data/app'


def test_a_mirror_into_a_destination_that_is_a_link_keeps_and_removes_as_ever(tmp_path):
	_linked(tmp_path, [('src/app/in', '../app/d/x'), ('src/app/current', 'd'), ('src/app/conf', 'current/x'), ('out', 'data/app')], ['src/app/d/x', 'data/app/d/extra', 'data/app/extra'])
	rc, output = run(['src/app/', '-d', 'out/', '-lt', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'data') == ['app/conf', 'app/current', 'app/d/x', 'app/in'], output[-2000:]


def test_a_link_of_a_linked_tree_puts_no_folder_in_the_place_of_one_of_the_source(tmp_path):
	# (Its target took the place of `current`: that link was made by the run, but not among those of the linked tree.)
	_linked(tmp_path, [('src/app/current', '../shared'), ('src/app/data', '../ext'), ('src/ext/conf', '../app/current/new')], ['src/shared/new', 'src/app/a', 'out/shared/old'])
	rc, output = run(['src/app', '-d', 'out/', '-lt'], tmp_path)
	assert rc == 162 and names(tmp_path / 'out') == ['app/a', 'app/current', 'app/data', 'ext/conf', 'shared/old'], output[-2000:]


def test_a_source_behind_a_link_leaves_its_links_and_says_what_is_missing(tmp_path):
	# (10.09 put db.yml into a folder in the place of `config`, with exit code 0 or 162; a form of 10.10 said nothing and ended with 0.)
	_linked(tmp_path, [('app/current', 'releases/1'), ('app/releases/1/etc/config', '../../../shared/config'), ('app/releases/1/etc/db.yml', 'config/db.yml')], ['app/shared/config/db.yml'])
	rc, output = run(['app/current/etc', '-d', 'd/x/y/', '-lt'], tmp_path)
	assert rc == 162 and b'Failed to bring what a link leads to' in output and names(tmp_path / 'd') == ['x/y/etc/config', 'x/y/etc/db.yml'], output[-2000:]


@pytest.mark.parametrize('move', [[], ['-rm', '-rf']], ids=['copy', 'move'])
@pytest.mark.parametrize('links, files', [
	([('src/vendor/lib/libfoo.so', 'libfoo.so.1')], ['src/vendor/lib/libfoo.so.1']),
	([('src/app/other', '../vendor/lib/libfoo.so')], ['src/vendor/lib/libfoo.so', 'out/vendor/lib/old']),
], ids=['a-link-of-the-linked-folder', 'a-later-link'])
def test_what_a_later_link_brings_is_not_missing(tmp_path, links, files, move):
	# (Asked when `app/libfoo.so` was made, it was not there yet: 162, and a move removed nothing, though all of it came.)
	_linked(tmp_path, [('src/app/lib', '../vendor/lib'), ('src/app/libfoo.so', 'lib/libfoo.so')] + links, files + ['src/app/a'])
	rc, output = run(['src/app', '-d', 'out/', '-lt'] + move, tmp_path)
	assert rc == 0 and b'Failed' not in output and os.readlink(str(tmp_path / 'out/app/lib')) == '../vendor/lib', output[-2000:]
	assert (tmp_path / 'out/app/libfoo.so').read_text() == files[0] and (tmp_path / 'src/app').exists() is not bool(move)


def test_what_is_left_out_behind_a_link_is_no_error_where_the_link_to_it_is_left_out_too(tmp_path):
	_linked(tmp_path, [('src/app/current', 'releases/2'), ('src/app/conf', 'current/conf.yml')], ['src/app/releases/2/conf.yml', 'src/app/a'])
	rc, output = run(['src/app', '-d', 'out/', '-lt', '-e', 'releases'], tmp_path)
	assert rc == 162 and b'(-e)' in output and names(tmp_path / 'out/app') == ['a', 'conf', 'current'], output[-2000:]
	rc, output = run(['src/app', '-d', 'new/', '-lt', '-e', 'releases', '-e', 'conf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'new/app') == ['a', 'current'], output[-2000:]


@pytest.mark.parametrize('dests', [['way/a/', 'way/b/'], ['way/a/', 'way/']], ids=['beside', 'inside'])
def test_a_mirror_keeps_what_a_link_leads_to_in_another_destination(tmp_path, dests):
	# (Below a link its path was spelled in two ways: what the run had just brought was removed as extra, with exit code 0 or 193.)
	_linked(tmp_path, [('src/app/l', '../b/f'), ('way', 'data')], ['src/app/top', 'src/b/f', 'data/a/extra', 'data/b/extra'])
	rc, output = run(['src/app/', '-d', dests[0], '-d', dests[1], '-lt', '-rme', '-rf'], tmp_path)
	assert rc == 0 and names(tmp_path / 'data') == ['a/l', 'a/top', 'b/f'] and (tmp_path / 'data/a/l').read_text() == 'src/b/f', output[-2000:]


def test_equal_runs_copy_the_same_where_a_link_leads_to_the_destination(tmp_path):
	trees = set()
	for number, seed in enumerate(SEEDS):
		root = tmp_path / str(number)
		_linked(root, [('proj/all', '../out'), ('proj/one', '../out/old'), ('proj/z', 'd/g'), ('proj/d/up', '../f')], ['proj/f', 'proj/d/g', 'out/old'])
		rc, output = run(['proj', '-d', 'out/', '-lt'], root, env=seed)
		assert rc == 0 and (root / 'out' / 'out' / 'old').read_text() == 'out/old', output[-2000:]
		trees.add(tuple(names(root / 'out')))
	assert len(trees) == 1, trees


# ---- macOS: two forms of a name are one

COMPOSED, APART = 'caf\u00e9', 'cafe\u0301'  # (as a keyboard gives it, and as an HFS+ disk or a file from one may hold it)

@utf8_names
@pytest.mark.parametrize('typed, held', [(COMPOSED, APART), (APART, COMPOSED), (COMPOSED, COMPOSED)], ids=['typed-composed', 'typed-apart', 'the-same'])
@pytest.mark.parametrize('pattern', ['{}', '{}/', 'src/{}', '{top}/src/{}', '*/{}/*', 'caf?', '{top}/link/{}'])
@pytest.mark.parametrize('step', ['copy', 'removal', 'mirror', 'list'])
def test_an_exclude_holds_in_both_forms_of_a_name(tmp_path, reset_hpcp_globals, monkeypatch, step, pattern, typed, held):
	# (Linux takes them for two names, and so does hpcp there; on macOS 10.09 removed what the exclude was to keep.)
	monkeypatch.setattr(hpcp, '_one_form', functools.partial(unicodedata.normalize, 'NFC'))
	hpcp._exclude_tests.cache_clear()
	monkeypatch.chdir(tmp_path)
	write(tmp_path / 'src' / held / 'f')
	write(tmp_path / 'src' / 'other')
	write(tmp_path / 'out' / held / 'kept')
	write(tmp_path / 'out' / 'extra')
	os.symlink('src', str(tmp_path / 'link'))
	pattern = pattern.format(typed, top=str(tmp_path))
	try:
		if step == 'removal':
			assert hpcp.hpcp(['src'], remove=True, remove_force=True, exclude=[pattern], single_thread=True) == 0 and names(tmp_path / 'src') == [held + '/f']
		elif step == 'list':
			assert hpcp.hpcp(['src/'], target_file_list='LIST', exclude=[pattern], single_thread=True, append_hash_to_file_list=False) == 0
			assert held + '/f' not in (tmp_path / 'LIST').read_text(encoding='utf-8').splitlines() and 'other' in (tmp_path / 'LIST').read_text(encoding='utf-8')
		else:
			assert hpcp.hpcp(['src/'], ['out/'], exclude=[pattern], single_thread=True, remove_extra=step == 'mirror', remove_force=step == 'mirror') == 0
			assert names(tmp_path / 'out') == sorted([held + '/kept', 'other'] + ['extra'] * (step == 'copy'))
	finally:
		hpcp._exclude_tests.cache_clear()


@utf8_names
@pytest.mark.parametrize('typed, held', [(COMPOSED, APART), (APART, COMPOSED)], ids=['typed-composed', 'typed-apart'])
def test_an_exclude_holds_in_both_forms_on_the_way_to_a_source_that_a_link_leads_to(tmp_path, reset_hpcp_globals, monkeypatch, typed, held):
	# (The link says where it leads in the one form, the exclude names the place in the other.)
	monkeypatch.setattr(hpcp, '_one_form', functools.partial(unicodedata.normalize, 'NFC'))
	hpcp._exclude_tests.cache_clear()
	top = tmp_path.resolve()
	for name in ('keep', 'goes'):
		write(top / held / 'run' / name)
	os.symlink(str(top / held), str(top / 'link'))
	try:
		assert hpcp.hpcp([str(top / 'link' / 'run')], remove=True, remove_force=True, exclude=[str(top / typed / 'run' / 'keep')], single_thread=True) == 0
	finally:
		hpcp._exclude_tests.cache_clear()
	assert names(top / held) == ['run/keep']


@pytest.mark.parametrize('root', [True, False], ids=['root', 'user'])
def test_a_copy_is_not_given_the_flag_of_a_file_that_macos_has_compressed(monkeypatch, root):
	# (The kernel leaves it off, so 10.09 set the flags of such a copy anew in each rerun.)
	monkeypatch.setattr(os, 'geteuid', lambda: 0 if root else 501, raising=False)
	compressed, hidden = stat.UF_COMPRESSED, stat.UF_HIDDEN
	assert hpcp._flags_to_set(compressed | hidden, hidden) == hidden and hpcp._flags_to_set(hidden, compressed) == compressed | hidden
