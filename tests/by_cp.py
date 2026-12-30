'''hpcp's command line with every file copied by cp, a small one too (hpcp copies those itself: _copied_here): for a test that puts a cp of its own in CP_PATH.'''
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hpcp

hpcp._PLAIN_BYTES = -1  # (at the top level: a worker that does not fork imports this file)
if __name__ == '__main__':
	sys.argv[0] = hpcp.__file__
	hpcp.main()
