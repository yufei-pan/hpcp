'''9.87 group 3: small fixes (A1 is in test_tool_path_overrides.py). Subprocess runs use the CLI as a person does.'''
import os
import subprocess
import sys

import pytest

from conftest import takes_name

HPCP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'hpcp.py')
posix_only = pytest.mark.skipif(os.name != 'posix', reason='POSIX paths and links')


def run(args, cwd, env=None, timeout=120, stdin=subprocess.DEVNULL):
	'''The CLI in a session of its own: (return code, output as text)'''
	task = subprocess.run([sys.executable, HPCP] + args, cwd=str(cwd), stdin=stdin, stdout=subprocess.PIPE,
		stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {})), timeout=timeout, start_new_session=True)
	return task.returncode, task.stdout.decode(errors='replace')


# ---- A2: -d folded once (entry 19)

@posix_only
@pytest.mark.parametrize('dest', ['l/../out/', 'l/../out'], ids=['into', 'as'])
def test_a_destination_through_a_link_and_dotdot_lands_where_it_says(tmp_path, dest):
	# 9.86 made deep/out (the mkdir followed l before '..') while the files went to out/
	(tmp_path / 'a').mkdir()
	(tmp_path / 'a' / 'f').write_text('f')
	(tmp_path / 'deep' / 'inner').mkdir(parents=True)
	os.symlink('deep/inner', str(tmp_path / 'l'))
	rc, output = run(['a/', '-d', dest], tmp_path)
	assert rc == 0, output[-2000:]
	assert (tmp_path / 'out' / 'f').read_text() == 'f'
	assert sorted(os.listdir(str(tmp_path / 'deep'))) == ['inner'] and os.listdir(str(tmp_path / 'deep' / 'inner')) == []


# ---- A3: -siff reads its lists as bytes (entry 9)

_PATCH = '''
import os, sys
sys.path.insert(0, %(root)r)
import hpcp
if __name__ == '__main__':  # a pool's forkserver or spawn worker imports this file
	# as main() does: under the C locale Python 3.6's stdout is ASCII, and a progress frame (an infinity sign for an ETA
	# not known yet) raised UnicodeEncodeError out of the step whenever the progress thread drew one (7%% of runs on 3.6)
	hpcp._escape_unencodable_stdout()
	hpcp.HASH_SIZE = 65536
	step, new, base, vol, target = sys.argv[1:6]
	if step == 'make':
		rows = hpcp.compute_changes(*hpcp.build_root_maps(new, base, max_workers=1), max_workers=1)
		hpcp.build_patch_tree(rows, new, [vol], hpcp.make_patch_meta(rows, 'n', 'b', 'root'), max_workers=1)
	else:
		print('failed', hpcp.apply_patch_tree([vol], target, max_workers=1)['failed'])
'''

# Python's C locale with neither its UTF-8 mode nor locale coercion (3.7+): names are ASCII, as under Python 3.6 with LANG unset
_C = {'LC_ALL': 'C', 'LANG': 'C', 'PYTHONUTF8': '0', 'PYTHONCOERCECLOCALE': '0'}


@posix_only
@pytest.mark.parametrize('made', ['C', 'C.UTF-8'])
def test_a_patch_with_a_non_ascii_name_applies_under_the_c_locale(tmp_path, made):
	# 9.86 decoded the lists as UTF-8, and under the C locale the name could not be encoded back: UnicodeEncodeError
	name = b'new\xc3\xa9'
	new, base, vol, target = (tmp_path / part for part in ('new', 'base', 'vol', 'target'))
	for directory in (new, base, vol, target):
		directory.mkdir()
	with open(os.path.join(os.fsencode(str(new)), name), 'wb') as f:
		f.write(b'content')
	script = tmp_path / 'patch.py'
	script.write_text(_PATCH % {'root': os.path.dirname(HPCP)})
	def step(what, env):
		done = subprocess.run([sys.executable, str(script), what, str(new), str(base), str(vol), str(target)],
			stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, **env), timeout=120)
		assert done.returncode == 0, done.stdout.decode(errors='replace')[-3000:]
		return done.stdout.decode(errors='replace')
	step('make', _C if made == 'C' else dict(_C, LC_ALL='C.UTF-8', LANG='C.UTF-8'))
	assert 'failed 0' in step('apply', _C)
	with open(os.path.join(os.fsencode(str(target)), name), 'rb') as f:
		assert f.read() == b'content'


# ---- A4: hints shell-quoted (entry 8)

_NAMES = [b'plain', b'a b', b"it's", b'$HOME', b'x\xff', b'tab\there', 'café'.encode(), b'back\\slash']


@posix_only
@pytest.mark.parametrize('encoding', ['ascii', 'utf-8'])
@pytest.mark.parametrize('name', _NAMES, ids=lambda name: name.decode('ascii', 'backslashreplace'))
def test_a_shell_word_reads_back_as_the_name(monkeypatch, name, encoding):
	# 9.86 printed hints' paths as Python holds them: a space split the command, and a non-UTF-8 byte showed as \udcff
	import hpcp
	class Out:
		pass
	out = Out()
	out.encoding = encoding
	monkeypatch.setattr(sys, 'stdout', out)
	word = hpcp._shell_word(os.fsdecode(name))
	monkeypatch.undo()
	word.encode(encoding)  # the output can show it
	done = subprocess.run([b'bash', b'-c', b'printf %s ' + os.fsencode(word)], stdout=subprocess.PIPE, check=True)
	assert done.stdout == name


@posix_only
@pytest.mark.parametrize('locale', ['C', 'C.UTF-8'])
def test_the_replaced_link_note_s_command_writes_through_the_link(tmp_path, locale):
	# the Note's command, pasted into bash, copies through the link it names
	weird = b"s p'$\xff"
	if not takes_name(tmp_path, weird):  # APFS takes only UTF-8 names: there the bytes past ASCII are an \u00e9's
		weird = b"s p'$\xc3\xa9"
	root = os.fsencode(str(tmp_path))
	src = os.path.join(root, weird)
	os.makedirs(os.path.join(src, b'd'))
	with open(os.path.join(src, b'd', b'f'), 'wb') as f:
		f.write(b'f')
	os.makedirs(os.path.join(root, b'elsewhere'))
	os.makedirs(os.path.join(root, b'out'))
	os.symlink(b'../elsewhere', os.path.join(root, b'out', b'd'))
	env = {'LC_ALL': locale, 'LANG': locale}
	if sys.platform != 'darwin' or sys.version_info >= (3, 11):  # a spawned worker of an older Python reads no PYTHON* variable (-I)
		env.update(PYTHONUTF8='0', PYTHONCOERCECLOCALE='0')
	task = subprocess.run([sys.executable, HPCP, os.fsdecode(src + b'/'), '-d', 'out/'], cwd=str(tmp_path), stdin=subprocess.DEVNULL,
		stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, **env), timeout=120)
	assert task.returncode == 0, task.stdout[-2000:]
	assert not os.path.exists(os.path.join(root, b'elsewhere', b'f'))
	marker = b'name it as the destination: hpcp '
	line = next(line for line in task.stdout.splitlines() if marker in line)
	command = line.split(marker, 1)[1]
	# the operator puts the link back, and runs the command the Note gave
	import shutil
	shutil.rmtree(os.path.join(root, b'out', b'd'))
	os.symlink(b'../elsewhere', os.path.join(root, b'out', b'd'))
	done = subprocess.run([b'bash', b'-c', b'"$0" "$1" ' + command, os.fsencode(sys.executable), os.fsencode(HPCP)],
		cwd=str(tmp_path), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, **env),
		timeout=120)
	assert done.returncode == 0, (command, done.stdout[-2000:])
	with open(os.path.join(root, b'elsewhere', b'f'), 'rb') as f:
		assert f.read() == b'f'


# ---- A5: worker error lines start their own line (entry 15)

not_root = pytest.mark.skipif(not hasattr(os, 'geteuid') or os.geteuid() == 0, reason='root reads every file')


def _unreadable(tmp_path, count=12):
	src = tmp_path / 'src'
	src.mkdir()
	for i in range(count):
		(src / ('f%02d' % i)).write_text('x' * 100)
		os.chmod(str(src / ('f%02d' % i)), 0)
	# readable ones too, so the bar draws frames between the failures
	for i in range(40):
		(src / ('ok%02d' % i)).write_text('x' * 100)
	return src


@posix_only
@not_root
@pytest.mark.parametrize('workers', [['-j', '4'], ['-s']], ids=['pool', 'serial'])
def test_error_lines_start_their_own_line_in_a_log(tmp_path, workers):
	# 9.86: with stdout and stderr in one file, 9 to 11 of 12 'Copy failed' lines started a line, the rest glued to the bar's
	# line. Under -s on Python 3.6 to 3.8 the first build of the fix still lost one in about one run of four: an error printed
	# before the bar's first frame (files come in set order) stayed in stderr's buffer and landed later, on a frame's line.
	_unreadable(tmp_path)
	for run in range(6):
		log = tmp_path / 'log'
		with open(str(log), 'wb') as out:
			subprocess.run([sys.executable, HPCP, 'src/', '-d', 'out%d/' % run] + workers, cwd=str(tmp_path),
				stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, timeout=120)
		lines = log.read_bytes().split(b'\n')
		assert sum(line.startswith(b'Copy failed') for line in lines) == 12, (run, log.read_bytes()[-3000:])


@posix_only
@not_root
def test_a_separate_error_log_has_no_empty_lines(tmp_path):
	_unreadable(tmp_path)
	with open(str(tmp_path / 'out.log'), 'wb') as out, open(str(tmp_path / 'err.log'), 'wb') as err:
		subprocess.run([sys.executable, HPCP, 'src/', '-d', 'out/', '-j', '4'], cwd=str(tmp_path), stdin=subprocess.DEVNULL,
			stdout=out, stderr=err, timeout=120)
	errors = (tmp_path / 'err.log').read_bytes().split(b'\n')[:-1]
	assert errors and b'' not in errors and sum(line.startswith(b'Copy failed') for line in errors) == 12


@posix_only
@not_root
@pytest.mark.parametrize('workers', [['-j', '4'], ['-s']], ids=['pool', 'serial'])
def test_on_a_terminal_an_error_line_clears_the_bar_first(tmp_path, workers):
	import pty
	_unreadable(tmp_path)
	pid, fd = pty.fork()
	if pid == 0:
		# a terminal of 120 columns: a new pty has none, and the bar then prints whole lines
		import fcntl, struct, termios
		fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack('HHHH', 24, 120, 0, 0))
		os.chdir(str(tmp_path))
		os.execv(sys.executable, [sys.executable, HPCP, 'src/', '-d', 'out/'] + workers)
	chunks = []
	try:
		while True:
			try:
				chunk = os.read(fd, 65536)
			except OSError:
				break
			if not chunk:
				break
			chunks.append(chunk)
	finally:
		os.close(fd)
	os.waitpid(pid, 0)
	output = b''.join(chunks).replace(b'\r\n', b'\n')
	# (the run's last line, 'Error occurred: [...]', quotes them)
	failed = [line for line in output.split(b'\n') if b'Copy failed' in line and not line.startswith(b'Error occurred')]
	assert len(failed) == 12, output[-3000:]
	# what the terminal shows of each: from its last carriage return, after the line clear
	assert all(line.rsplit(b'\r', 1)[-1].startswith(b'Copy failed') for line in failed), failed


# ---- A6: -enes counts what the copy will write (entry 20)

SMALL_FS = os.environ.get('HPCP_TEST_SMALL_FS')


@pytest.fixture
def small_dir():
	'''A directory of its own on the 5 MiB filesystem HPCP_TEST_SMALL_FS, emptied after; one test at a time there, across
	pytest-xdist's workers (test_landings.py takes the same lock).'''
	if not SMALL_FS:
		pytest.skip('HPCP_TEST_SMALL_FS: a 5 MiB filesystem of its own')
	import fcntl
	import shutil
	with open(os.path.join(SMALL_FS, '.lock'), 'a') as lock:
		fcntl.flock(lock, fcntl.LOCK_EX)
		out = os.path.join(SMALL_FS, 'enes-%d' % os.getpid())
		shutil.rmtree(out, ignore_errors=True)
		os.makedirs(out)
		try:
			yield out
		finally:
			shutil.rmtree(out, ignore_errors=True)


@posix_only
def test_enes_counts_only_what_the_copy_will_write(tmp_path, small_dir):
	# 3 MB copied onto 5 MiB leaves about 2.2 MB free. 9.86 summed the source's 3 MB against that and skipped the rerun (228).
	(tmp_path / 'a').mkdir()
	(tmp_path / 'a' / 'x').write_bytes(os.urandom(3000000))
	out = small_dir + '/'
	rc, output = run(['a/', '-d', out], tmp_path)
	assert rc == 0, output[-2000:]
	rc, output = run(['a/', '-d', out, '-enes'], tmp_path)
	assert rc == 0 and 'Not enough space' not in output, output[-2000:]
	# A rewrite in place of a file of the same size takes nothing more; beside it (-wb) it takes the whole file.
	(tmp_path / 'a' / 'x').write_bytes(os.urandom(3000000))
	rc, output = run(['a/', '-d', out, '-enes', '-wb'], tmp_path)
	assert rc == 228 and 'Not enough space' in output, output[-2000:]
	rc, output = run(['a/', '-d', out, '-enes'], tmp_path)
	assert rc == 0 and 'Not enough space' not in output, output[-2000:]
	with open(os.path.join(small_dir, 'x'), 'rb') as landed:
		assert landed.read() == (tmp_path / 'a' / 'x').read_bytes()
	# A new source that does not fit is still skipped.
	(tmp_path / 'b').mkdir()
	(tmp_path / 'b' / 'y').write_bytes(os.urandom(3000000))
	rc, output = run(['b/', '-d', out, '-enes'], tmp_path)
	assert rc == 228 and 'Not enough space' in output and not os.path.exists(os.path.join(small_dir, 'y')), output[-2000:]


# ---- A7: -co reruns compare contents (entry 6)

def _mtimes(root):
	return {name: os.stat(os.path.join(str(root), name)).st_mtime_ns for name in sorted(os.listdir(str(root)))}


@posix_only
def test_a_content_only_rerun_copies_only_what_changed(tmp_path):
	# -co carries no times: 9.86's skip check (size and time) never matched, so every rerun rewrote every file.
	import re
	import time
	src = tmp_path / 'a'
	src.mkdir()
	for i in range(5):
		(src / ('f%d' % i)).write_bytes(os.urandom(1 << 20))
	rc, output = run(['-co', 'a/', '-d', 'out/'], tmp_path)
	assert rc == 0, output[-2000:]
	first = _mtimes(tmp_path / 'out')
	time.sleep(0.05)
	rc, output = run(['-co', 'a/', '-d', 'out/'], tmp_path)
	assert rc == 0 and re.search(r'Total size copied:\s+0(\.0+)?\s*B', output), output[-2000:]
	assert _mtimes(tmp_path / 'out') == first
	# A change in the first byte, the size kept: copied (the default hash reads only the tail).
	data = bytearray((src / 'f2').read_bytes())
	data[0] ^= 0xff
	(src / 'f2').write_bytes(bytes(data))
	rc, output = run(['-co', 'a/', '-d', 'out/'], tmp_path)
	assert rc == 0, output[-2000:]
	assert (tmp_path / 'out' / 'f2').read_bytes() == bytes(data)
	again = _mtimes(tmp_path / 'out')
	assert again['f2'] != first['f2'] and {k: v for k, v in again.items() if k != 'f2'} == {k: v for k, v in first.items() if k != 'f2'}


# ---- A8: -rme judges directories by the copy's folders (entry 10)

@posix_only
@pytest.mark.parametrize('flags', [[], ['-nds']], ids=['synced', 'no-directory-sync'])
def test_rme_removes_an_extra_directory_named_like_one_beside_a_source(tmp_path, flags):
	# 9.86 judged a directory by its path below each source's parent: zzz beside b (in the working directory) kept out/zzz.
	for path in ('a/sub', 'b/inner', 'zzz', 'out/zzz', 'out/b/gone'):
		(tmp_path / path).mkdir(parents=True)
	(tmp_path / 'a' / 'sub' / 'f').write_text('f')
	(tmp_path / 'b' / 'inner' / 'g').write_text('g')
	rc, output = run(['a/', 'b', '-d', 'out/', '-rme', '-rf'] + flags, tmp_path)  # (from 10.08 -rme alone asks, for folders too)
	assert rc == 0, output[-3000:]
	assert not (tmp_path / 'out' / 'zzz').exists() and not (tmp_path / 'out' / 'b' / 'gone').exists(), output[-3000:]
	assert (tmp_path / 'out' / 'sub' / 'f').read_text() == 'f' and (tmp_path / 'out' / 'b' / 'inner' / 'g').read_text() == 'g'


# ---- review C: F1 (lists hold each name's own bytes), F2 and F2b (a crash is the source's failure), F3 (-rme's listing), F4
# (-d ''), F5 (a landing that keeps changing)

@posix_only
def test_a_patch_list_holds_each_name_s_own_bytes_under_any_filesystem_encoding(tmp_path, monkeypatch):
	# Under a Latin-1 locale 'caf\xe9' (what listdir gives for the name caf<e9>) went into changes.tsv and the manifest as
	# UTF-8, c3 a9: an apply decoded that as the filesystem does ('cafÃ©'), and found no payload under that name. The file
	# holds the name's own bytes (os.fsencode's), so what is read back is the name written.
	import hpcp
	monkeypatch.setattr(sys, 'getfilesystemencoding', lambda: 'latin-1')
	monkeypatch.setattr(sys, 'getfilesystemencodeerrors', lambda: 'surrogateescape')
	changes = str(tmp_path / 'changes.tsv')
	hpcp.write_changes(changes, [hpcp.ChangeRow('A', 'caf\xe9', '-', 'l:target')])
	with open(changes, 'rb') as f:
		assert b'A\tcaf\xe9\t' in f.read()
	assert [row.path for row in hpcp.read_changes(changes)] == ['caf\xe9']
	manifest = str(tmp_path / 'manifest.tsv')
	hpcp.write_manifest(manifest, {'format': 'hpcp-diff', 'format_version': '1', 'sections': [('root', 'p\xe9', 'changes.tsv')], 'raws': []})
	with open(manifest, 'rb') as f:
		assert b'\tp\xe9\t' in f.read()
	assert hpcp.read_manifest(manifest)['sections'] == [('root', 'p\xe9', 'changes.tsv')]


@posix_only
def test_disk_tsv_stays_utf_8_under_the_c_locale(tmp_path):
	# disk.tsv holds tool output (labels, GPT names), which multiCMD decodes as UTF-8; read as file names, a label 'röot'
	# came back as 'r\udcc3\udcb6ot' under the C locale, and the apply planned a relabel to the same bytes.
	script = tmp_path / 'disk.py'
	script.write_text('import sys\nsys.path.insert(0, %r)\nimport hpcp\nrows = [hpcp.DiskRow("part", "1", "fs_label", "", "r\\xf6ot")]\n'
		'hpcp.write_disk_tsv(sys.argv[1], rows)\nprint(ascii(hpcp.read_disk_tsv(sys.argv[1])[0].new))\n' % os.path.dirname(HPCP))
	done = subprocess.run([sys.executable, str(script), str(tmp_path / 'disk.tsv')], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
		env=dict(os.environ, **_C), timeout=120)
	assert done.returncode == 0 and done.stdout.strip() == b"'r\\xf6ot'", done.stdout


def _latin_1_locale():
	'''The name of an installed locale whose filesystem encoding is Latin-1 (EL7 and EL8 have en_US.iso88591), or None.'''
	for name in ('en_US.iso88591', 'en_US.ISO-8859-1', 'en_GB.iso88591', 'de_DE.iso88591', 'C.iso88591'):
		done = subprocess.run([sys.executable, '-c', 'import sys; print(sys.getfilesystemencoding())'], stdout=subprocess.PIPE,
			stderr=subprocess.DEVNULL, env=dict(os.environ, LC_ALL=name, LANG=name, PYTHONUTF8='0', PYTHONCOERCECLOCALE='0'), timeout=60)
		if done.stdout.strip().lower().replace(b'-', b'') in (b'iso88591', b'latin1'):
			return name
	return None


@posix_only
def test_a_patch_applies_under_a_latin_1_locale(tmp_path):
	name = b'caf\xe9'
	locale_name = _latin_1_locale()
	if locale_name is None:
		pytest.skip('no Latin-1 locale installed (the unit test above holds the encoding choice)')
	env = dict(os.environ, LC_ALL=locale_name, LANG=locale_name, PYTHONUTF8='0', PYTHONCOERCECLOCALE='0')
	new, base, vol, target = (tmp_path / part for part in ('new', 'base', 'vol', 'target'))
	for directory in (new, base, vol, target):
		directory.mkdir()
	with open(os.path.join(os.fsencode(str(new)), name), 'wb') as f:
		f.write(b'content')
	script = tmp_path / 'patch.py'
	script.write_text(_PATCH % {'root': os.path.dirname(HPCP)})
	def step(what):
		done = subprocess.run([sys.executable, str(script), what, str(new), str(base), str(vol), str(target)],
			stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=120)
		assert done.returncode == 0, done.stdout.decode(errors='replace')[-3000:]
		return done.stdout.decode(errors='replace')
	step('make')
	assert 'failed 0' in step('apply')
	with open(os.path.join(os.fsencode(str(target)), name), 'rb') as f:
		assert f.read() == b'content'


def _as_9_86_wrote_it(vol, encoding):
	"""Turn the patch in vol, made by this hpcp under a locale of that filesystem encoding, into the one 9.86 made there: its
	change list as UTF-8 whatever the locale, and 9.86 as the maker."""
	diff = os.path.join(str(vol), '.hpcp_diff')
	with open(os.path.join(diff, 'changes.tsv'), 'rb') as f:
		data = f.read()
	with open(os.path.join(diff, 'changes.tsv'), 'wb') as f:
		f.write(data.decode(encoding, 'surrogateescape').encode('utf-8', 'surrogateescape'))
	with open(os.path.join(diff, 'manifest'), 'rb') as f:
		lines = f.read().split(b'\n')
	assert any(line.startswith(b'hpcp_version\t') for line in lines)
	with open(os.path.join(diff, 'manifest'), 'wb') as f:
		f.write(b'\n'.join(b'hpcp_version\t9.86' if line.startswith(b'hpcp_version\t') else line for line in lines))


@posix_only
@pytest.mark.parametrize('payload', [True, False], ids=['with-payload', 'delete-only'])
def test_a_patch_9_86_made_under_a_latin_1_locale_still_applies_there(tmp_path, payload):
	# 9.86 wrote its change list as UTF-8 under every locale and read it back the same way; 9.87's reader took a 9.86 list's
	# c3 a9 for the Latin-1 name 'cafÃ©': a payload was 'missing' (refused), and a deletion with no payload row was skipped as
	# already done, the file left there with exit 0 (delete-only: `skipped 1`, `failed 0`).
	locale_name = _latin_1_locale()
	if locale_name is None:
		pytest.skip('no Latin-1 locale installed')
	env = dict(os.environ, LC_ALL=locale_name, LANG=locale_name, PYTHONUTF8='0', PYTHONCOERCECLOCALE='0')
	new, base, vol, target = (tmp_path / part for part in ('new', 'base', 'vol', 'target'))
	for directory in (new, base, vol, target):
		directory.mkdir()
	def put(root, name, data):
		with open(os.path.join(os.fsencode(str(root)), name), 'wb') as f:
			f.write(data)
		os.utime(os.path.join(os.fsencode(str(root)), name), ns=(1700000000 * 10 ** 9, 1700000000 * 10 ** 9))
	if payload:
		put(new, b'caf\xe9', b'content')
	for root in (new, base, target):
		put(root, b'keep', b'kept')
	for root in (base, target):
		put(root, b'del\xe9', b'to delete')
	script = tmp_path / 'patch.py'
	script.write_text(_PATCH % {'root': os.path.dirname(HPCP)})
	def step(what):
		done = subprocess.run([sys.executable, str(script), what, str(new), str(base), str(vol), str(target)],
			stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=120)
		assert done.returncode == 0, done.stdout.decode(errors='replace')[-3000:]
		return done.stdout.decode(errors='replace')
	step('make')
	_as_9_86_wrote_it(vol, 'latin-1')
	assert 'failed 0' in step('apply')
	assert sorted(os.listdir(os.fsencode(str(target)))) == ([b'caf\xe9'] if payload else []) + [b'keep']
	if payload:
		with open(os.path.join(os.fsencode(str(target)), b'caf\xe9'), 'rb') as f:
			assert f.read() == b'content'


@posix_only
def test_an_old_change_list_is_read_as_9_86_read_it_and_by_its_bytes_where_the_locale_cannot_spell_it(tmp_path, monkeypatch):
	import hpcp
	changes = str(tmp_path / 'changes.tsv')
	with open(changes, 'wb') as f:
		f.write(b'#hpcp-changes\t1\n#op\tpath\told\tnew\nD\tdel\xc3\xa9\tl:t\t-\n')
	assert hpcp._wrote_utf8_names({'hpcp_version': '9.86'}) and hpcp._wrote_utf8_names({'hpcp_version': '9.9'})
	assert not hpcp._wrote_utf8_names({'hpcp_version': '9.87'}) and not hpcp._wrote_utf8_names({'hpcp_version': '10.01'})
	assert not hpcp._wrote_utf8_names({})
	# Latin-1: the name 9.86 wrote and applied there, del<e9>, as a listing spells it
	monkeypatch.setattr(sys, 'getfilesystemencoding', lambda: 'latin-1')
	monkeypatch.setattr(sys, 'getfilesystemencodeerrors', lambda: 'surrogateescape')
	monkeypatch.setattr(os, 'fsencode', lambda name: name.encode('latin-1', 'surrogateescape'))
	monkeypatch.setattr(os, 'fsdecode', lambda name: name.decode('latin-1', 'surrogateescape'))
	assert [row.path for row in hpcp.read_changes(changes, True)] == ['del\xe9']
	assert [row.path for row in hpcp.read_changes(changes)] == ['del\xc3\xa9']
	# ASCII (LANG unset on Python 3.6), where 9.86 stopped with a UnicodeEncodeError: the line's own bytes (entry 9)
	monkeypatch.setattr(sys, 'getfilesystemencoding', lambda: 'ascii')
	monkeypatch.setattr(os, 'fsencode', lambda name: name.encode('ascii', 'surrogateescape'))
	monkeypatch.setattr(os, 'fsdecode', lambda name: name.decode('ascii', 'surrogateescape'))
	assert [row.path for row in hpcp.read_changes(changes, True)] == ['del\udcc3\udca9']


@posix_only
@not_root
def test_a_free_space_question_below_a_directory_the_runner_cannot_search_is_answered(tmp_path):
	# 9.86 asked the nearest parent that answers; EACCES escaped, and the copy of a landing there crashed
	import hpcp
	shut = tmp_path / 'shut'
	(shut / 'x').mkdir(parents=True)
	os.chmod(str(shut), 0)
	try:
		assert hpcp.get_free_space_bytes(str(shut / 'x' / 'y')) > 0
	finally:
		os.chmod(str(shut), 0o755)


def _crashing_copy(tmp_path, monkeypatch):
	import hpcp
	(tmp_path / 'a').mkdir()
	(tmp_path / 'a' / 'f').write_text('f')
	def boom(*args, **kwargs):
		raise OSError(13, 'Permission denied')
	monkeypatch.setattr(hpcp, '_allocated_size', boom)
	return hpcp


@posix_only
def test_a_copy_that_crashes_is_that_source_s_failure_not_a_clash(tmp_path, monkeypatch, reset_hpcp_globals, capsys):
	# the crash was printed but not recorded as the source's failure, so the copy check then said the source was copied but
	# at none of its landings: a false Destination clash (213) beside the crash (191)
	hpcp = _crashing_copy(tmp_path, monkeypatch)
	rc = hpcp.hpcp([str(tmp_path / 'a') + os.sep], dest_paths=[str(tmp_path / 'out') + os.sep], single_thread=True, max_workers=1)
	output = capsys.readouterr().out + capsys.readouterr().err
	assert 'Copy process crashed' in output and 'Destination clash' not in output, output[-2000:]
	assert rc == 191, rc


@posix_only
def test_a_landing_that_keeps_changing_is_a_failed_copy(tmp_path, reset_hpcp_globals, monkeypatch, capsys):
	# README: 'a failed copy (... it kept changing while it was looked at)'; it was a crash (191) and a false clash (213)
	import hpcp
	(tmp_path / 'a').mkdir()
	(tmp_path / 'a' / 'f').write_text('same')
	args = ([str(tmp_path / 'a') + os.sep],)
	kwargs = dict(dest_paths=[str(tmp_path / 'out') + os.sep], single_thread=True, max_workers=1)
	assert hpcp.hpcp(*args, **kwargs) == 0
	capsys.readouterr()
	monkeypatch.setattr(hpcp, '_settle_identical', lambda *a, **k: False)
	rc = hpcp.hpcp(*args, **kwargs)
	output = capsys.readouterr().out
	assert 'Copy failed' in output and 'it kept changing while it was looked at' in output, output[-2000:]
	assert 'crashed' not in output and 'Destination clash' not in output, output[-2000:]
	assert rc == 190, rc


@posix_only
def test_rme_lists_each_source_once(tmp_path):
	# the listing the copy took answers -rme: it was asked again under another spelling (the operator's), a second walk of
	# every source, a getattr a file on a network filesystem
	for path in ('a/s1/s2/f', 'b/i/g'):
		(tmp_path / path).parent.mkdir(parents=True)
		(tmp_path / path).write_text('x')
	(tmp_path / 'out' / 's1' / 'extra').mkdir(parents=True)
	rc, output = run(['a/', 'b', '-d', 'out/', '-rme', '-rf'], tmp_path)  # (from 10.08 -rme alone asks, for folders too)
	assert rc == 0, output[-2000:]
	assert output.count('Getting file list for') == 3, output[-3000:]
	assert not (tmp_path / 'out' / 's1' / 'extra').exists()


@posix_only
@pytest.mark.parametrize('sources', [['a'], ['a', 'b']], ids=['one', 'two'])
def test_an_empty_destination_is_refused(tmp_path, sources):
	# 9.86: -d '' was no destination given; folded as a path it became '.', and a script's unset variable spilled the source into
	# the working directory. 10.06: a wrong use, where the run took the working directory or the last source for it.
	for name in sources:
		(tmp_path / name).mkdir()
		(tmp_path / name / ('f' + name)).write_text(name)
	rc, output = run(sources + ['-d', ''], tmp_path)
	assert rc == 241 and 'Invalid arguments: -d is empty' in output, output[-2000:]
	assert sorted(os.listdir(str(tmp_path))) == sources and not (tmp_path / sources[-1] / 'a').exists()


# ---- 9.88 N1: an identical FIFO or device node's owner and mode, set by name, never through a link put at it

@pytest.mark.skipif(os.name != 'posix' or not hasattr(os, 'mkfifo'), reason='FIFOs')
def test_an_identical_node_s_owner_and_mode_are_set_without_following_a_link(tmp_path, monkeypatch, reset_hpcp_globals):
	# Off Linux (macOS) and on Linux without /proc, _settle_identical has no descriptor for a FIFO or device node: it sets its
	# metadata by name. 9.87 gave the owner (_chown_like_cp) and the mode by a call that follows a link put at the name since
	# the look, so a root run could give the link's target the source's owner and mode. chown is told not to follow
	# always; chmod where the platform can (macOS's lchmod; Linux has none: the approved known limitation).
	import types
	import hpcp
	monkeypatch.setattr(hpcp, '_PATH_FDS', False)
	source, landing = str(tmp_path / 'p'), str(tmp_path / 'q')
	os.mkfifo(source, 0o644)
	os.mkfifo(landing, 0o600)
	look = os.lstat(landing)
	real = os.lstat(source)
	# another owner and group than the landing's, and another mode: both are set
	wanted = types.SimpleNamespace(**{name: getattr(real, name) for name in dir(real) if name.startswith('st_')})
	wanted.st_uid, wanted.st_gid = real.st_uid + 1, real.st_gid + 1
	calls = []
	for name in ('chown', 'chmod'):
		original = getattr(os, name)
		def spy(path, *args, _original=original, _name=name, **kwargs):
			calls.append((_name, kwargs.get('follow_symlinks', True)))
			return _original(path, *args, **kwargs)
		monkeypatch.setattr(os, name, spy)
	try:
		hpcp._settle_identical(source, wanted, landing, look)
	except PermissionError:
		pass  # root's chown to an owner that may not exist here is no part of this
	follows = {name: [follow for kind, follow in calls if kind == name] for name in ('chown', 'chmod')}
	assert follows['chown'] and not any(follows['chown']), calls
	if os.chmod in os.supports_follow_symlinks:
		assert follows['chmod'] and not any(follows['chmod']), calls


# ---- 10.06: started by a program that ignores SIGCHLD

@posix_only
@pytest.mark.parametrize('flags', [[], ['-s'], ['-co']], ids=['pool', 'serial', 'content'])
def test_a_failed_cp_is_a_failed_copy_where_the_parent_ignores_sigchld(tmp_path, exec_dir, flags):
	# An ignored signal stays so through exec, and the kernel then drops the exit status of each child: 10.05 copied onto a full disk,
	# left cut files and ended 0.
	fake = exec_dir / 'fakecp'
	fake.write_text('#!/bin/sh\nif [ "$1" = --version ]; then echo "cp (GNU coreutils) 9.1"; exit 0; fi\nexit 1\n')
	fake.chmod(0o755)
	(tmp_path / 'src').mkdir()
	(tmp_path / 'src/f').write_text('content')
	ignore = 'import os, signal, sys; signal.signal(signal.SIGCHLD, signal.SIG_IGN); os.execv(sys.argv[1], sys.argv[1:])'
	task = subprocess.run([sys.executable, '-c', ignore, sys.executable, HPCP, 'src/', '-d', 'out/'] + flags, cwd=str(tmp_path), stdin=subprocess.DEVNULL,
		stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ, CP_PATH=str(fake)), timeout=120, start_new_session=True)
	assert task.returncode == 190, task.stdout.decode(errors='replace')[-2000:]
