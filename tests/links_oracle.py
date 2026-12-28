'''What -lt promises, judged by the trees alone (never by hpcp's own functions), and random trees to hold against it.

After `hpcp ... -lt` with exit code 0, every relative link of the copy that leads to something at the source leads at the destination to a copy of the same thing, whole;
every link that the source or the destination had is still a link; and nothing else at the destination, beside it or at the source has changed. With another exit code the
run has said which link is not so. What was at the destination in the place of a target before the run is taken as it is (README).'''
import os
import random
import shutil

# ---- a tree as a dict {path: ('d',) | ('l', text) | ('f', content)}, and the kernel's walk in it

def snap(root):
	out = {'': ('d',)}
	for path, dirs, files in os.walk(root):
		for n in dirs + files:
			p = os.path.join(path, n)
			r = os.path.relpath(p, root)
			if os.path.islink(p):
				out[r] = 'l', os.readlink(p)
			elif os.path.isdir(p):
				out[r] = ('d',)
			else:
				with open(p) as h:
					out[r] = 'f', h.read()
	return out

def walk(fs, path, root):
	"""(the real path that path leads to or None, '..' where that is out of the tree, every place met on the way)."""
	left, here, met, hops = path.split('/')[::-1], '', [], 0
	while left:
		part = left.pop()
		if part in ('', '.'):
			continue
		if part == '..':
			if here == '':
				return '..', met  # (out of the world: what is there nobody looks at)
			if fs.get(here, ('x',))[0] != 'd':
				return None, met  # (x/.. of a file is nowhere)
			here = os.path.dirname(here)
			continue
		if fs.get(here, ('x',))[0] != 'd':
			return None, met
		here = os.path.join(here, part)
		met.append(here)
		entry = fs.get(here)
		if entry is None:
			return None, met
		if entry[0] == 'l':
			hops += 1
			if hops > 40:
				return None, met
			text = entry[1]
			if text.startswith('/'):
				if not text.startswith(root + '/'):
					return None, met
				here, text = '', text[len(root) + 1:]
			else:
				here = os.path.dirname(here)
			left += text.split('/')[::-1]
	return here, met

def below(fs, top):
	return [p[len(top) + 1:] for p in fs if p.startswith(top + '/')]

# ---- the judge

def named(fs, path, root):
	"""The real path of a destination by its name: only this name is followed, nothing below it is. What is not there yet is made there."""
	rest = []
	while walk(fs, path, root)[0] is None:
		path, _, name = path.rpartition('/')
		rest.insert(0, name)
	return '/'.join([walk(fs, path, root)[0]] + rest)

def landings(fs, sources, dests, root):
	"""[(source, its places)], by cp's rule, as real paths."""
	return [(s.rstrip('/'), [named(fs, d.rstrip('/'), root) + ('' if s.endswith('/') else '/' + os.path.basename(s)) for d in dests]) for s in sources]

def judge(before, after, sources, dests, flags, root, rc, says):
	exclude = flags[flags.index('-e') + 1] if '-e' in flags else None
	def left_out(path):
		return exclude is not None and exclude in path.split('/')
	jobs = []  # (link at the source, its places, own)
	mine, own = set(), {}
	lands = landings(before, sources, dests, root)
	for source, places in lands:
		entry = before[source]
		inside = [''] + (below(before, source) if entry[0] == 'd' else [])
		for rel in inside:
			full = source + '/' + rel if rel else source
			if left_out(os.path.relpath(full, source)):
				continue
			at = [p + '/' + rel if rel else p for p in places]
			for p in at:
				mine.add(p)
				own[p] = full
			if before[full][0] == 'l':
				jobs.append((full, at, True))
	flaws, allowed, done = [], set(mine), set()
	# notes: what is right by the words above, and an operator may still want to know of. rooms: the destinations. needy: the places on the way of each link that led nowhere, had the copy's own links alone been made
	notes, needy, rooms = [], set(), [named(before, d.rstrip('/'), root) for d in dests]
	brought, back = set(), []  # (what comes in a folder that a link leads to: its links are links as those of a source)
	virtual = dict(before)
	virtual.update((p, after[p]) for p in mine if p in after)
	def flaw(kind, link, *more):
		flaws.append((kind, link) + more)
	while jobs:
		link, places, first = jobs.pop()
		if (link, tuple(places)) in done:
			continue
		done.add((link, tuple(places)))
		text = before[link][1]
		there = [p for p in places if after.get(p) == ('l', text)]
		if not there:
			flaw('LINK', link, places)
			continue
		want, way = walk(before, link, root)
		if text.startswith('/') or want in (None, '..'):
			continue
		# (Not by the name of a folder that the link lies in: that one was named as a source, or it is left out itself.)
		if exclude and any(left_out(os.path.relpath(p, os.path.commonpath([p, os.path.dirname(link)]))) for p in way + [want]):
			for p in there:
				got, met = walk(after, p, root)
				allowed.update(met + ['%s/%s' % (got, rel) for rel in below(before, want)])
			continue
		good, why = False, []
		for p in there:
			if walk(virtual, p, root)[0] is None:
				needy.update(walk(after, p, root)[1])
		for p in there:
			got, met = walk(after, p, root)
			allowed.update(met)
			if got is None and '-rm' in flags and walk(dict(before, **after), p, root)[0] == want:
				good = True  # (it names its own source from above, which this move took away)
				continue
			if got is None:
				why.append('DEAD')
				continue
			if got in (want, '..'):
				# (The source's own. Right where the link itself leads there, or what was there before; not where an absolute link does that this run put on the way by itself.)
				new = [m for m in met if m not in before and m not in mine and after.get(m, ('x',))[0] == 'l']
				good = True
				if got == want and new:
					notes.append(('BACK', p))
					back += [(link, p, m) for m in new if after[m][1].startswith('/') and walk(after, m, root)[0] != got]
				continue
			if own.get(got, want) != want or before.get(got, ('l',))[0] != 'l' and got not in own:  # (a link that was there is gone: what is there now has come)
				# It is another source's place, or it was there (taken as it is).
				if got in own or before[got][0] == before[want][0]:
					good = True
					if got not in own and any(a in before and before[a][0] == 'f' and before[a][1].startswith('s/') and before[a] != before[b] for a, b in ((got, want), *((got + '/' + r, want + '/' + r) for r in below(before, want))) if before[b][0] == 'f'):
						notes.append(('STALE', p, got))
				else:
					why.append('KIND')
				continue
			if after[got][0] != before[want][0]:
				why.append('KIND')
				continue
			if before[want][0] == 'f':
				if after[got] == before[want]:
					good = True
				else:
					why.append('OTHER')
				continue
			lacks = [rel for rel in below(before, want) if not left_out(rel) and after.get(got + '/' + rel if got else rel, ('x',)) != before[want + '/' + rel]
				and not (got + '/' + rel in before or any(got + '/' + part in before and before[got + '/' + part][0] != 'd' for part in parents(rel)))]
			allowed.update(got + '/' + rel for rel in below(before, want))
			brought.update(got + '/' + rel for rel in below(before, want))
			if lacks and not (len(dests) > 1 and (want in own.values() or any(o == want or want.startswith(o + '/') or o.startswith(want + '/') for o in own.values()))):
				why.append('PART ' + ' '.join(sorted(lacks)[:3]))
				continue
			good = True
			for rel in below(before, want) if got not in mine else ():  # (those of a source have their own places)
				if before[want + '/' + rel][0] == 'l' and not left_out(rel) and got + '/' + rel not in before:
					jobs.append((want + '/' + rel, [got + '/' + rel], False))
		if not good:
			flaw(why[0].split()[0], link, there, ' | '.join(why))
	for link, p, m in back:
		if m not in brought:
			flaw('BACK', link, p, m)
	# Links that were at the destination, and what else has changed
	rme = '-rme' in flags
	tops = [p for s, ps in lands if before[s][0] == 'd' for p in ps]
	for p, entry in before.items():
		if p == 's' or p.startswith('s/') or p.startswith('o/'):
			if after.get(p) != entry and not ('-rm' in flags and any(p == s.rstrip('/') or p.startswith(s.rstrip('/') + '/') for s in sources)):
				flaw('SOURCE', p)
			continue
		if after.get(p) == entry or p in mine:
			# (With several destinations a link is in one of them, by now maybe in another.)
			if p in mine and entry[0] == 'l' and len(dests) == 1 and after.get(p, ('x',))[0] != 'l' and before[own[p]][0] == 'l':
				flaw('LINKGONE', p)
			continue
		if rme and p not in after and any(p.startswith(t + '/') for t in tops):
			continue
		# (Below a named destination what stands in the way of a part of the copy is replaced by it; where nothing was missing nothing is.)
		if entry[0] == 'l' and p in needy and any(p.startswith(r + '/') for r in rooms):
			notes.append(('RELINKED' if after.get(p, ('x',))[0] == 'l' else 'REPLACED', p))
			continue
		flaw(('RELINKED' if after.get(p, ('x',))[0] == 'l' else 'LINKGONE') if entry[0] == 'l' else 'CHANGED', p)
	for p, entry in after.items():
		if p in before or p == 's' or p.startswith('s/') or p.startswith('o/'):
			continue
		if entry[0] == 'l' and p not in mine and walk(after, p, root)[0] is None:
			source = [l for l, ps, _ in [(l, ps, 0) for l, ps in done] if p in ps]
			if not source:
				flaw('WAYDEAD', p)
		if p not in allowed and not any(a.startswith(p + '/') for a in allowed):
			flaw('STRAY', p)
	# A folder that the run made where the source has a link on the way (from the place of a source's parent)
	for source, places in lands:
		if source.count('/') < 1 or sources[0].endswith('/'):
			continue
		up = os.path.dirname(source)
		for p in places:
			base = os.path.dirname(p)
			for rel in below(before, up):
				q = base + '/' + rel
				if before[up + '/' + rel][0] == 'l' and after.get(q) == ('d',) and q not in before and not before[up + '/' + rel][1].startswith('/') and not any(
						before.get(os.path.dirname(other) + '/' + rel, ('x',))[0] == 'd' for other, _ in lands if '/' in other):
					flaw('FOLDER', up + '/' + rel, q)
	unsaid = [f for f in flaws if f[0] in ('SOURCE', 'CHANGED', 'LINKGONE', 'RELINKED', 'STRAY', 'WAYDEAD', 'FOLDER') or rc and f[1] not in says]
	return flaws, unsaid, notes

def parents(rel):
	while '/' in rel:
		rel = rel.rsplit('/', 1)[0]
		yield rel

# ---- the trees

FOLDERS = ['s/app', 's/app/etc', 's/app/bin', 's/shared', 's/shared/etc', 's/rel/v1', 's/rel/v1/etc', 's/rel/v2', 's/lib', 's/usr/lib', 's/usr/bin', 'o/far', 'o/far/x/y']  # (each with files)

class World:
	def __init__(self, seed, root):
		self.draw, self.root, self.links, self.count = random.Random(seed), root, [], 0
	def real(self, p):
		return os.path.join(self.root, p)
	def write(self, p, text=None):
		p = self.real(p)
		os.makedirs(os.path.dirname(p), exist_ok=True)
		with open(p, 'w') as h:
			h.write(text or os.path.relpath(p, self.root))
	def link(self, p, text):
		os.makedirs(os.path.dirname(self.real(p)), exist_ok=True)
		if os.path.lexists(self.real(p)):
			return
		os.symlink(text, self.real(p))
		self.links.append(p)
	def grow(self, number, tag=''):
		draw = self.draw
		for _ in range(number):
			self.count += 1
			folder = draw.choice(FOLDERS[:3] * 4 + FOLDERS + ['s/app/on'] * 2 + ['s/shared/on'])  # (the last hold links alone)
			name = '%s/%s%s%d' % (folder, draw.choice(['a', 'cur', 'l', 'z']), tag, self.count)
			roll = draw.random()
			if roll < .05:
				self.link(name, draw.choice(['gone', '../gone/x', os.path.basename(name), os.path.basename(name) + '/x']))
				continue
			way = draw.choice(FOLDERS + 3 * [l for l in self.links if os.path.isdir(self.real(l))])
			for _ in range(draw.choice([0, 0, 1, 1, 1, 2])):
				here = self.real(way)
				if not os.path.isdir(here):
					break
				if draw.random() < .2 and os.path.realpath(here) != os.path.realpath(self.root) and os.path.dirname(os.path.realpath(here)) != os.path.realpath(self.root):
					way += '/..'
					here = self.real(way)
				found = sorted(os.listdir(here))
				if found:
					way += '/' + draw.choice(found)
			if roll < .1:
				self.link(name, self.root + '/' + os.path.normpath(way) if '..' not in way else self.root + '/' + way)
				continue
			up = '/'.join(['..'] * (folder.count('/') + 1))
			text = up + '/' + way
			if '..' not in way:
				text = os.path.relpath(way, folder) if draw.random() < .85 else text
			self.link(name, text)
	def build(self):
		draw = self.draw
		for f in FOLDERS:
			for n in ['f', 'g', 'h'][:draw.randint(1, 3)]:
				self.write(f + '/' + n)
		for name, text in (('s/lib64', 'usr/lib'), ('s/usr/lib64', 'lib'), ('s/app/current', '../rel/v1'), ('s/rel/v1/conf', '../../shared/etc'), ('s/app/data', '../shared'), ('s/app/conf', 'current/etc'),
				('s/rel/stable', 'v1'), ('s/now', 'app'), ('s/shared/far', '../../o/far'), ('s/abs', self.root + '/s/shared')):
			if draw.random() < .35:
				self.link(name, text)
		self.grow(draw.randint(1, 6))
		self.owners()
	def owners(self):
		"""A run by root: what the sources hold is a user's, and a link at the destination is root's, that user's or another's."""
		if os.geteuid():
			return
		for top in ('s', 'o', 't'):
			for path, dirs, files in os.walk(self.real(top)):
				for p in [path] + [os.path.join(path, n) for n in dirs + files]:
					uid = 1000 if top != 't' else self.draw.choice([0, 1000, 1001]) if os.path.islink(p) else 0
					if top != 't' or os.path.islink(p) and os.lstat(p).st_uid == 0:
						os.lchown(p, uid, uid)
	def option(self):
		draw = self.draw
		sources = draw.choice([['s/app'], ['s/app'], ['s/app'], ['s/app/'], ['s/app/'], ['s/'], ['s/app', 's/shared'], ['s/app', 's/rel'], ['s/app/etc', 's/app/bin'], ['s/rel/v1', 's/usr'], ['s'], ['s/shared/', 's/app/etc'], ['s/app/etc/'],
			['s/shared/', 's/app'], ['s/usr/', 's/app/on'] if os.path.isdir(self.real('s/app/on')) else ['s/usr/', 's/app/bin'], ['s/app/etc', 's/rel/v1/etc'], ['s/app/bin', 's/usr/bin', 's/shared/etc']])
		if draw.random() < .05 and self.links:
			sources = [draw.choice(self.links)]
		flags = draw.choice([[], [], [], [], [], ['-rme', '-rf'], ['-rme', '-rf'], ['-rme', '-rf'], ['-nds'], ['-nds'], ['-co'], ['-rm', '-rf'], ['-rm', '-rf'], ['-e', 'shared'], ['-e', 'g'], ['-e', 'rel'], ['-j', '2']])
		if '-j' not in flags:
			flags = flags + ['-s']
		kind = draw.choice(['fresh', 'fresh', 'plain', 'plain', 'plain', 'link', 'link', 'link2', 'deep', 'two', 'two-rds', 'two-link', 'inside'])
		dests = {'fresh': ['t/new/out/'], 'plain': ['t/out/'], 'link': ['t/way/'], 'link2': ['t/hop/sub/'], 'deep': ['t/a/b/c/out/'], 'two': ['t/out/', 't/out2/'], 'two-rds': ['t/out/', 't/out2/'],
			'two-link': ['t/way/', 't/out/'], 'inside': ['t/out/', 't/out/sub/']}[kind]
		return sources, flags, kind, dests
	def old(self, dests, kind):
		"""What the destination has already."""
		draw = self.draw
		for n in ('shared/f', 'shared/etc/f', 'rel/v1/f', 'mine/x'):
			self.write('t/' + n, 'mine')
		if kind in ('link', 'two-link'):
			os.makedirs(self.real('t/real/deep'))
			os.symlink('real/deep', self.real('t/way'))
		if kind == 'link2':
			os.makedirs(self.real('t/real/deep'))
			os.symlink('real', self.real('t/hop'))
		if kind == 'fresh':
			return 'nothing'
		for d in dests:
			os.makedirs(self.real(d), exist_ok=True)
		what = draw.choice(['nothing', 'nothing', 'parts', 'parts', 'links', 'both'])
		tops = [d.rstrip('/') for d in dests] + [os.path.dirname(os.path.realpath(self.real(dests[0].rstrip('/'))))[len(os.path.realpath(self.root)) + 1:]]
		for _ in range(draw.randint(1, 4)):
			top = draw.choice(tops)
			if what in ('parts', 'both'):
				f = draw.choice(FOLDERS)
				rel = f.split('/', 1)[1]
				p = top + '/' + rel + '/' + draw.choice(['f', 'g', 'old'])
				if not any(os.path.islink(self.real(q)) for q in [top + '/' + r for r in list(parents(rel + '/x'))]) and not os.path.isdir(self.real(p)):
					try:
						self.write(p, 'old')
					except OSError:
						pass
			if what in ('links', 'both'):
				l = draw.choice(['lib64', 'usr/lib64', 'rel/stable', 'shared', 'shared', 'usr', 'app/current', 'rel', 'app/on', 'on', 'app/etc', 'etc', 'rel/v1', 'lib', 'abs'])
				p = self.real(top + '/' + l)
				if not os.path.lexists(p):
					try:
						os.makedirs(os.path.dirname(p), exist_ok=True)
						aim = draw.choice(['mine', 'rel/v1', 'rel/v2', 'usr/lib', 'big', 'gone', '../else/deep'])
						if aim != 'gone':
							os.makedirs(self.real(top + '/' + aim), exist_ok=True)
						os.symlink(os.path.relpath(self.real(top + '/' + aim), os.path.dirname(p)), p)
					except OSError:
						pass
		return what
	def change(self):
		draw = self.draw
		what = draw.choice(['same', 'files', 'links', 'both', 'retarget', 'retarget', 'swap'])
		if what in ('files', 'both'):
			for f in draw.sample(FOLDERS, 4):
				if os.path.isdir(self.real(f)):
					self.write(f + '/new')
		if what in ('links', 'both'):
			self.grow(draw.randint(1, 3), 'n')
		if what == 'retarget':
			found = [l for l in self.links if os.path.islink(self.real(l))]
			for l in draw.sample(found, min(1, len(found))):
				os.remove(self.real(l))
				self.links.remove(l)
				self.link(l, os.path.relpath(draw.choice(['s/rel/v2', 's/shared/f', 's/usr/lib']), os.path.dirname(l)))
		if what == 'swap':  # (a link becomes a folder, or a folder a link)
			found = [l for l in self.links if os.path.islink(self.real(l)) and os.path.isdir(self.real(l))]
			if found and draw.random() < .6:
				l = draw.choice(found)
				os.remove(self.real(l))
				self.links.remove(l)
				self.write(l + '/f')
				self.write(l + '/new')
			else:
				f = draw.choice(['s/shared/etc', 's/rel/v1/etc', 's/app/etc', 's/lib', 's/usr/bin'])
				if os.path.isdir(self.real(f)) and not os.path.islink(self.real(f)):
					os.rename(self.real(f), self.real(f) + '.d')
					self.links = [f + '.d' + l[len(f):] if l.startswith(f + '/') else l for l in self.links]
					self.link(f, os.path.basename(f) + '.d')
		return what

def one(root, seed, run, olds=(), stop=False):
	"""[(stage, kind, what the destination had or what changed, exit code, flaws, those that nothing said, lines of the output, the words of the command, the links, what is new)]
	of the tree of this seed in the new folder root, copied twice by run(argv, root): (exit code, output). olds: other forms of run, one of which can make the first copy.
	stop: each copy is stopped at one of its first files (run's third argument) and then made again."""
	top, root = root, os.path.join(root, '1/2/3')  # (some links lead out of it)
	os.makedirs(root)
	told = []
	try:
		world = World(seed, root)
		world.build()
		sources, flags, kind, dests = world.option()
		if not all(os.path.lexists(world.real(s.rstrip('/'))) for s in sources):
			return told
		old = world.old(dests, kind)
		world.owners()
		by = world.draw.choice([None] * 3 + [0, 1])  # (who makes the first copy)
		first = olds[by] if olds and by is not None else None
		argv = sources + [a for d in dests for a in ('-d', d)] + ['-lt'] + flags + (['-rds'] if kind == 'two-rds' else [])
		for stage in (1, 2):
			what = old if stage == 1 else world.change()
			world.owners()
			after_files = world.draw.randint(1, 12)
			if any(not os.path.lexists(world.real(s.rstrip('/'))) or s.endswith('/') and os.path.islink(world.real(s[:-1])) for s in sources):
				break
			before = snap(root)
			if any(s.rstrip('/') not in before for s in sources):
				break  # (it lies behind a link by now)
			if stop and '-s' in flags:
				(first if first and stage == 1 else run)(argv, root, after_files)
			rc, says = (first if first and stage == 1 else run)(argv, root)
			after = snap(root)
			says = says.decode(errors='replace').replace('\r', '\n')
			if first and stage == 1:
				continue
			flaws, unsaid, notes = judge(before, after, sources, dests, flags, root, rc, says)
			told.append((stage, kind + (' first' if stage == 1 else ' upgrade' if first else ' rerun'), what, rc, flaws, unsaid,
				[l[:300] for l in says.split('\n') if any(w in l for w in ('Failed', 'was a link', 'Traceback', 'rror', 'Note', 'clash', 'replaced', 'excluded'))][:8], argv,
				{k: v[1] for k, v in before.items() if v[0] == 'l'}, sorted(k + ('->' + v[1] if v[0] == 'l' else '/' if v[0] == 'd' else '') for k, v in after.items() if not k.startswith(('s/', 'o/')) and k not in before), notes))
	finally:
		shutil.rmtree(top, ignore_errors=True)
	return told

def verdict(entry):
	'''right; folder (exit code 0, and all that is not so is a folder where the source has a link that is no part of the copy); silent (exit code 0, and it is not so); said; unsaid (another exit code, but not
	which link, or something else has changed); false (another exit code, and all is right).'''
	rc, flaws, unsaid = entry[3:6]
	if not rc and flaws and all(f[0] == 'FOLDER' for f in flaws):
		return 'folder'
	if unsaid:
		return 'unsaid' if rc else 'silent'
	if flaws:
		return 'said' if rc else 'silent'
	# (A move that merges two sources where one file replaces another keeps them, and says so.)
	return 'false' if rc and not any('were replaced by a later source' in line for line in entry[6]) else 'right'
