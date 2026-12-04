'''hpcp 10.04: a stop that reaches a pool worker as it starts ends it quietly. 10.03's handler raised wherever the pool's
worker loop was on the stack, also in the loop's own lines and on its initializer's first line (_pool_worker_start, before
its try), where the loop takes the raise for the initializer's failure and prints "Exception in initializer" with a traceback
(2 stopped runs in 2,400 with 16 at once on 10.03 and Python 3.11, where workers start by fork). There the stop now ends the
worker at once, as elsewhere outside the loop's calls. Each test fails on 10.03 unless it says it guards what 10.03 already
does.'''
import concurrent.futures.process
import os
import signal
import subprocess
import sys

import pytest

import hpcp
from test_landings import HPCP, _start_methods

pytestmark = [pytest.mark.skipif(os.name != 'posix', reason='POSIX: signals'),
	pytest.mark.skipif(sys.version_info < (3, 7), reason='Python 3.7+: the pool takes an initializer')]

# A pool worker's start with its real start method. The process that runs main() (this script) blocks the stops while it
# starts the worker, as _pool.submit does, and the worker runs the pool's worker loop with hpcp's initializer, as a pool
# starts it. The initializer's arguments come from C iterators that send the worker a stop as the loop calls the
# initializer; Python handles it at its next check, on the initializer's first line (3.11 to 3.14; 3.9 and 3.10 check first
# inside its try). killpg, not os.kill, which runs the handler at once, in the loop; the worker is alone in its group.
_START = '''
import concurrent.futures.process, itertools, multiprocessing, os, signal, sys
sys.path.insert(0, %(root)r)
import hpcp
def start():
	os.setpgid(0, 0)
	args = itertools.chain(map(os.killpg, [os.getpgid(0)], [signal.SIGINT]), (None, None))
	concurrent.futures.process._process_worker(None, None, hpcp._pool_worker_start, args)
	print('the loop went on', flush=True)
if __name__ == '__main__':
	# A test run in the background of a shell that is not interactive inherits SIGINT ignored, and _install_stops leaves an
	# ignored stop alone: give it its default and let it in, as test_1001's stoppable runs do.
	signal.signal(signal.SIGINT, signal.SIG_DFL)
	signal.pthread_sigmask(signal.SIG_UNBLOCK, [signal.SIGINT])
	hpcp._MAIN_PID = os.getpid()
	hpcp._install_stops()
	hpcp._register_worker_start()
	context = multiprocessing.get_context(sys.argv[1])
	# A run makes its shared counters before any worker starts (hpcp(), _pool): under forkserver and spawn the first one
	# starts Python's resource tracker, which lets SIGINT and SIGTERM in again once it has started it.
	counters = context.Lock()
	worker = context.Process(target=start)
	mask = hpcp._block_stops()
	worker.start()
	hpcp._restore_stops(mask)
	worker.join(60)  # it ends within a second; 60 s as test_landings' _ended allows a run on a loaded host
	print('worker exit', worker.exitcode, flush=True)
'''


@pytest.mark.parametrize('method', _start_methods())
def test_1004_a_stop_on_the_initializer_s_first_line_ends_the_worker_quietly(tmp_path, method):
	# Fails on 10.03 with fork on Python 3.11 and 3.14, as measured (the traceback, and the loop went on to exit 0); forkserver and spawn start a
	# worker with the stops blocked until its setup, so they guard what 10.03 already does.
	script = tmp_path / 'start.py'
	script.write_text(_START % {'root': os.path.dirname(HPCP)})
	# Twice the script's own wait for its worker: a hang fails, never holds.
	done = subprocess.run([sys.executable, str(script), method], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
	output = done.stdout.decode(errors='replace')
	assert output.strip() == 'worker exit %d' % -signal.SIGINT, output


def test_1004_a_stop_in_the_pool_loop_as_its_initializer_returns_ends_the_worker(monkeypatch):
	# Python 3.7 to 3.11 check for a stop again as the initializer returns, in the loop's own frame, inside the try that takes
	# a raise for the initializer's failure (on 3.11, a stop sent from C as the initializer's argument was freed printed the
	# traceback there); 3.12+ return past that check. The handler gets the loop's frame there, as here.
	ended = []

	class Ended(Exception):
		pass

	def end_by(signum):
		ended.append(signum)
		raise Ended  # in place of the process's end: the loop takes it for the initializer's failure, and returns
	for name, value in (('_STOPPED', None), ('_STOPPED_PID', None), ('_MAIN_PID', os.getpid() + 1), ('_IN_TASK', False),
			('_RESULT_OUT', False), ('_ENDING', False), ('_end_by', end_by)):
		monkeypatch.setattr(hpcp, name, value)

	def initializer():
		hpcp._stop(signal.SIGINT, sys._getframe(1))
	concurrent.futures.process._process_worker(None, None, initializer, ())
	assert ended == [signal.SIGINT]
