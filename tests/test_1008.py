'''hpcp 10.08: a mirror (-rme) never cleans '/'.'''
import os
import sys

import pytest

import hpcp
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
	assert 'will not clean the filesystem root (' + str(tmp_path / 'bound') in capsys.readouterr().err


def test_a_copy_onto_the_root_directory_and_a_mirror_into_it_are_not_refused(tmp_path, monkeypatch, reset_hpcp_globals):
	reached = []
	def settle(sources, dests, *args, **kwargs):
		reached.append(dests)
		raise RuntimeError('User requested stop: far enough')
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
