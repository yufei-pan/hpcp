# Limitations

Approved known limitations and deferrals. Reviewers: read this first, and don't raise these again.

### `process_remove(count_bytes=True)` with `-pfl` or `-rwloff`: hard-linked files
- **Kind:** known limitation.
- **What the operator sees:** only a program that asks `process_remove()` for the bytes freed with `-pfl` or `-rwloff` meets either. Files of one name, the serial removal and a removal without the count have neither.
  - Until the call returns, the program holds about 100 to 160 bytes for each file with several names that a parallel job unlinks a name of, whether all its names go or one stays: 28 MB for 200,000 such files, about 1 GB for 10 million (measured).
  - If another process links such a file to a place outside the tree after its first name went, the figure includes its bytes, though they stay on disk (forced: 28,672 bytes returned for 8,192 freed). Files that had a name outside before are counted right, and nothing on disk is affected.
- **Why:** each job sees only the names it unlinks, so one process has to add them up, as `du` does, and once all the names it knew are gone nothing is left to look at. The exact way (10.02's: such files are left to one serial walk) was 20 to 30 times slower on hard-linked trees over a network filesystem.
- **Revisit when:** a counted purge is large enough for the memory to matter, or someone's audit figure is over because files are linked out of a tree during its purge.
- **Approved:** chief's decisions 2026-12-04: C427, option (a), build the tally, for the parallel speed on hard-linked trees; C426, option (a), with the README's precondition sentence. Joined from two entries on 2026-12-25.

### Removal of trees deeper than the open-files limit
- **Kind:** known limitation.
- **What the operator sees:**
  - A removal (plain `-rm`, a move, `-rme`, a forced patch apply: `-siff` with `-fa`) of a tree deeper than the hard open-files limit (`ulimit -Hn`: 524288 on systemd hosts, 4096 on EL7) stops with "Too many open files" errors and leaves its deep part. Nothing outside the tree is touched.
  - On macOS the soft limit is raised as well: to unlimited on macOS 26 with Python 3.9.6 (its hard limit; checked 2026-11-12, in 9.89 too), and where macOS refuses that, to OPEN_MAX (10,240) since 9.90. (Until 2026-11-12 this entry said the soft limit (256) stayed on macOS, so trees deeper than about 250 levels stopped there.)
  - The copy, a move and `-rme` list nothing past 4096 characters, about 2,048 levels, so only plain `-rm` and a forced apply can reach a deeper tree on Linux.
  - 9.79's forced apply already held one descriptor per level, with no budget, and stopped at the soft limit (often 1024), so 9.80 removes deeper trees there than 9.79 did.
- **Why:** holding one descriptor per level and raising the soft limit replaced about 90 lines of descriptor budgeting and reopen checks.
- **Revisit when:** someone hits it, or macOS needs deep removals.
- **Approved:** 2026-10-27, the user chose "One per level (Recommended)".

### A Ctrl-C while Python itself is starting is dropped
- **Kind:** known limitation.
- **What the operator sees:** a Ctrl-C that lands in the first milliseconds after hpcp is started, while Python is still starting (inside pip's launcher script, before hpcp's first line runs), is dropped: the copy starts, and a second Ctrl-C stops it as usual. In the 9.88 build's probes it happened 2 times in 12,000 early stops. 9.87 does the same.
- **Why:** no code of hpcp's runs yet at that point, so hpcp has nothing to hold the signal with.
- **Revisit when:** Python changes how it starts, or an operator reports it.
- **Approved:** 2026-11-11, the user chose "Approve as KL (Recommended)". The user did not ask for it explicitly; the 9.88 build's import probe found it.

### Rerunning an overlapping form is refused
- **Kind:** known limitation.
- **What the operator sees:** `hpcp p/q/ -d p/` where `p/q` itself holds a `q`, and `hpcp a out/a/s -d out/` where `a` holds an `s`, copy on the first run and exit 213 on every run after it, because the first run's output has become a source file. Nothing is lost. Without a directory of the same name inside, reruns work.
- **Why:** narrowing it needs a content check at refusal time.
- **Revisit when:** someone hits it.
- **Approved:** 2026-11-06, the user chose "Known limitation (Recommended)".

### A source directory bind-mounted below the destination is not caught before the copy
- **Kind:** known limitation.
- **What the operator sees:** with a directory of one source bind-mounted below the destination (`out/x` shows `a/deep`), a file from elsewhere that lands there on one of its files (`b/x/f`) replaces it, a source of the same run, where the same landing without the bind is refused (213). A file that lands on itself that way stays as it is: a copy finds it the same, and a move keeps it (213, `is the source itself`). Binds of the destination itself and other spellings of its name are caught.
- **Why:** catching it needs an lstat per directory on every run, for a layout that takes root to make.
- **Revisit when:** someone hits it.
- **Approved:** 2026-11-06, the user chose "Known limitation (Recommended)". Narrowed 2026-12-25 (10.07; chief's decision C1302, the user is told): a move also keeps a file that lands on itself where it has other names (hard links), which it removed with all of them.

### Several destinations and a pair one of them takes for one name
- **Kind:** known limitation.
- **What the operator sees:** with several `-d`, two names that one destination takes for one name (`a/X` and `b/x`, the second `-d` folding case) are a clash, exit 213, though both would have fitted on another destination that keeps them apart. The same holds for a file and a directory of another source (`a/X` and `b/x/`). It is a false 213 for that pair, never a lost file.
- **Why:** files spill from one destination to the next as space runs out, and `-rds` picks at random, so which destination gets each file is not known before the copy.
- **Revisit when:** someone hits it.
- **Approved:** 2026-11-06, the user chose "Known limitation (Recommended)". Widened to a file and a directory of another source: 2026-11-07, the user chose "Keep it (Recommended)".

### Sources and `-d`s that lie in one another can miss a link
- **Kind:** known limitation.
- **What the operator sees:** with sources that lie in one another and `-d`s that lie in one another, a link can still be missing at one of its places, or one be left that leads nowhere (`app/f`, `app/m -> f`, `hpcp app app/ -d out/ -d out/app/ -s`: `out/m` without `out/f`), with exit code 0. With `-lt` such a run can also end with 213 `at none of its landings`; it says so, and a move then removes nothing. Way out: one `-d` a run.
- **Why:** 10.14 stops the second source from taking away a link that the first had made; in 1,200 random trees of this kind something was at none of its places 37 times with 10.13 and 5 times with 10.14, and 23 trees had a dead link that 10.13 did not leave. A cure for the rest ends one whole tree with 213 and a false message. The 213 under `-lt` is an old race that small files, copied faster, meet more often: 46 of 60 runs of one tree, 10.13 8 of 60.
- **Revisit when:** somebody runs such a command.
- **Approved:** chief's decision C1875, 2026-12-30 (not the user's words; the user may reverse it with "hpcp: the larger cure for links with -d in -d").

### What SIGKILL, Ctrl-\ (SIGQUIT) or a power cut leaves behind
- **Kind:** known limitation.
- **What the operator sees:** hidden names of hpcp's own, which can be deleted; no data is affected, but for what `-lt` brings (the first bullet):
  - `-lt`: a file that a link brings is written as `.hpcp_tmp_` and 16 hex digits beside its place and takes its name once it is whole, so after a kill none is left cut, and a later run brings a missing file that a link names itself (a linked folder that is there is taken for whole: see "`-lt` brings what is missing once"). It is not written to disk before it takes its name (a move writes it to disk right after, before it removes anything): after a power cut it can be there empty or cut short, and a later `-lt` run takes it as it is (delete it and run again). Where hpcp cannot do so (a Mac, Linux without `/proc`, a `cp` other than GNU's, a umask that takes the owner's own write right (not as root), no temporary folder to write in), it writes the file at its name, as up to 10.12: a killed run can leave one cut file, which a later `-lt` run takes as it is. Into a folder that takes no renames (`chattr +a`) the file is written at its name, and the copy made beside it stays.
  - `.hpcp_tmp_` and 16 hex digits, beside the file it was to replace, which keeps its old copy whole: a rewrite on the beside route (every one with `-wb`; by default a file with other names, one that cannot be opened for writing, or a FIFO, socket, device node or link at the landing; in a root run the copy of a set-ID or capability source, and on an NFS export with `root_squash` a changed file of another user's) and a `-siff` apply's files and new folders: a killed apply can leave a hidden new version of every file that it was replacing (that of a set-ID program, or of a file with a capability, at mode 0600 and without its rights, but for one at most that the kill catches in the instant of its rename), up to a copy of each (890 copies, 220 MB, on one machine; delete them: `find DIR -name '.hpcp_tmp_*' -delete`), and an empty hidden folder where it was making one, which take room until they are deleted, from the next run too: on a full disk they can keep the next runs from fitting until then. `find DIR -name '.hpcp_tmp_*'` finds them (DIR: where the patch was applied). `-fl LIST` leaves its unfinished list beside `LIST`, as `.hpcp_tmp_` and 32 hexadecimal digits. A default rewrite in place leaves no such file (see "What a rewrite in place costs, as with plain `cp`").
  - `.hpcp-case-probe-PID-uuid`, a directory that is empty or holds empty directories (sometimes two such), in a destination directory that it was asking about two names, or, for a move that renames a file within one directory (`hpcp out/ONE -d out/OTHER -rf`), in that source directory.
  - `.hpcp-owner-probe-`, an empty file of a root run, in a destination directory.

  A rerun leaves them there; `-rme` with a directory source removes one in the destination as an extra. SIGINT, SIGTERM and SIGHUP leave none of them, but on Windows, which cannot hold a signal back, a Ctrl-C at that moment can leave the probe.
- **Why:** SIGKILL cannot be handled. A rewrite that keeps the old copy whole needs the new one under another name until it is, and the only way to ask a directory about two names is to make them. Ctrl-\ is left without a handler on purpose: it is the way out of a run that is stuck (see "A stopped run waits for a worker whose file operation never returns"), so it must not wait for a cleanup.
- **Revisit when:** an operator reports finding one.
- **Approved:** the probe 2026-11-06, the user chose "Known limitation (Recommended)", widened 2026-11-13: the user chose "Add the Windows clause (Recommended)", and 2026-12-25 by chief's decision C1357 (not the user's words; the user may reverse it with "a killed run must leave no owner probe behind"); the temporary file 2026-11-08, the user chose "Approve (Recommended)", widened to Ctrl-\ (SIGQUIT) 2026-11-09, the user chose "Approve (Recommended)" ("Ctrl-\ stays an instant exit"), narrowed that day (9.86) to the beside route, which is no longer every rewrite, and widened 2026-12-25 by chief's decision C1357 (not the user's words; the user may reverse it with "a killed run must leave no temporary file"). Joined from two entries on 2026-12-25. Widened 2026-12-26 to a patch's new folders and to a new version of every file that it was replacing, by chief's decisions C1556 and C1564 (not the user's words; the user may reverse them with "Q23 again"); that set-ID programs are among them with their bits, for 10.09 alone, by C1621, 2026-12-27 (not the user's words; ended in 10.10), and that one at most can still be, by C1632, the same day (not the user's words; to undo: "give the rights after the rename"). The copy that stays in a folder that takes no renames: 2026-12-30, chief's decision C1839 (not the user's words). What is said of `-lt` after a power cut or a kill: 2026-12-30, chief's decision C1856 (not the user's words; to undo: "hpcp: plan the two limits of Q45 for 10.14").

### Windows: nothing is fsynced
- **Kind:** known limitation.
- **What the operator sees:** on Windows hpcp fsyncs no copy, so a move there can lose both the copy (still in memory) and the source (its removal already on disk) to a power cut, as with 9.84.
- **Why:** Windows' fsync wants a descriptor open for writing, and there is no Windows machine here to build and test it on.
- **Revisit when:** a Windows machine is available, or an operator runs hpcp moves on Windows.
- **Approved:** 2026-11-09, the user chose "Approve (Recommended)".

### A move's files and links in another user's unreadable directory are not fsynced
- **Kind:** known limitation.
- **What the operator sees:** a non-root move that writes files or links into a directory another user owns and the runner may not read (a write-only drop box) does not fsync that directory. A power cut soon after the move can lose those names while their sources are already gone. Every other directory a move writes into is fsynced once, before any source is removed.
- **Why:** a directory is fsynced through a descriptor, and one the runner may not read cannot be opened (an `O_PATH` descriptor refuses `fsync` and `syncfs`). The alternative, `syncfs` of the whole filesystem, can take seconds on a busy host, for a rare case.
- **Revisit when:** an operator reports moving into such a directory.
- **Approved:** 2026-11-09, the user chose "Approve (Recommended)" (links). Widened to files 2026-11-10: the user chose "Widen the KL to files". The user did not ask for it explicitly; the files part remains of entry 12, which the 9.85 review found.

### A directory that cannot be asked about a new pair
- **Kind:** known limitation.
- **What the operator sees:** two names that fold alike (`X` and `x`), at least one of them new, landing in a directory where nothing can be made (the runner's own with mode 0555, a read-only mount, a full disk) are refused with 213: `may be one name, and the destination cannot be asked: nothing can be made in DIR to ask it (Permission denied): make it writable and run again` (for a read-only mount it says `mount it read-write`, for a full disk `free some space there`). On a case-sensitive filesystem the refusal is false. No file is lost, and two names that are both there already pass. A directory of the runner's own that only lacks owner search is opened for the question (see "A directory hpcp opened to its owner keeps owner read, write and search where the run sets no mode on it").
- **Why:** it takes that exact mix, and opening a directory the operator set read-only (0555) for the question means another chmod and restore in the path that writes to destinations, for a mode someone chose.
- **Revisit when:** someone hits it.
- **Approved:** 2026-11-06, the user chose "Known limitation (Recommended)". Narrowed 2026-11-12: the user chose "Probe adds owner search (Recommended)" (a directory of the runner's own without owner search is given it; a 0555 directory stays refused).

### Who may write the directory asked may decide the name probe's answer
- **Kind:** known limitation.
- **What the operator sees:** in a directory another user may write, that is not sticky (or that the other user owns, or whose inheritable ACL lets that user write what is made in it: macOS), that user can put a directory of their own at the probe's name, or a name into the probe, while hpcp asks about two names that fold alike, and so decide the answer. So can a user who may write the asked directory's parent, or a directory further up its path, by a link at a name on that path: the question is then asked where the link leads. A wrong "one name" is a false 213 for that pair, or in `hpcp D -d d/out/` (where `D` and `d` are two names) leaves `D/out/` out of the copy with exit 0; a wrong "two names" where the directory folds lands both sources on one file, which the check after the copy reports (213; a move keeps both sources), and with `-rme` removes the directory just written under the other spelling. The probe itself removes no file and nothing that holds anything: it makes only directories and removes only with `rmdir`. An empty directory that user puts at the probe's name, or at an asked name in it, can go with the probe (they could remove it themselves); and the probe can be left behind, hidden: where that user moved it, or at its name while it holds something of theirs. By path (Windows; macOS under a Python without `os.O_SEARCH`, or where that open fails, in a directory the runner may not read), a link at the probe's name leads its `mkdir` and `rmdir` to another directory, where at worst an empty directory of an asked name goes; on Windows `rmdir` also takes a link to a directory put at a name the probe made, never what it leads to; and a link at the asked directory's name gets its times. 9.83 to 9.90 the same; 9.91 and 9.92 refused most of these (not the link on the path, which every version follows).
- **Why:** `mkdir` gives nothing to hold, so "what stands at the name is what I made" can only be guessed from properties (empty, its owner, its ACL), and each review found one more. Whoever can do this can already change what lands there: rename it, remove it or write into it.
- **Revisit when:** an operator runs hpcp as root into directories other users write and needs the answer guarded; or the platform gains a `mkdir` that returns a descriptor.
- **Approved:** 2026-11-13, the user chose "Known limitation (Recommended)". It replaces the deferred entries "The name probe by path" and "macOS: an inheritable ACL entry on the directory asked lets its owner write the name probe". Widened 2026-11-13: the user chose "Approve the new text (Recommended)".
- **Noted:** run with two real users on Linux only (a forced sweep and races in a container, 2026-11-13); on macOS with one user standing in for two; Windows not run.

### A directory hpcp opened to its owner keeps owner read, write and search where the run sets no mode on it
- **Kind:** known limitation.
- **What the operator sees:** a directory of the runner's own whose mode has no owner search (any such mode: 0607, 0644, 0407, 0600; 0207, 0007 and 0047 too, on macOS and on Linux with /proc, where Linux without /proc before kernel 6.6 still refuses them) is left with owner rwx after hpcp opened it to walk below it or to ask a pair of names about it: 0607 becomes 0707, 0644 becomes 0744, 0407 becomes 0707, 0600 becomes 0700, 0047 becomes 0747. That happens under `-co` or `-nds`, which set no directory's mode, and in a destination named with `-d` that no source directory lands on (`hpcp a A -d out/`, `out` 0607 and the runner's own). Group and other bits are never changed (but on macOS see the next entry). Checked in Docker as nobody on `src/d/sub/f` into a runner-owned `out/d` of mode 0607: plain run `out/d` 0755, `-nds` and `-co` `out/d` 0707, exit 0; 9.89 failed both with Permission denied (190 and 193); under `-nds` an `out/d` of 0644, 0407 and 0600 ended 0744, 0707 and 0700, exit 0, where 9.89 exited 190 and kept the mode (ran 2026-11-13); 9.89 refused the `a`/`A` pair into a 0607 `out` with 213. A file written directly into such a directory still gets Permission denied, as in 9.89.
- **Why:** putting the mode back needs a record of each widened directory and a pass at the run's end in every process: new state, and a stop between the widen and the restore leaves it as it is anyway. Failing as 9.89 did loses the copy, which is worse for an operator who chose a mode of his own.
- **Revisit when:** an operator relies on such a mode surviving a `-co` or `-nds` run.
- **Approved:** 2026-11-12, the user chose "Known limitation (Recommended)". The user did not ask for it explicitly; the 9.90 reviews found it (the first fix round and its re-review). Widened 2026-11-13 from the listed modes to any mode without owner search (the final review found 0644, 0407 and 0600): the user chose "Same KL, wider text (Recommended)".

### macOS: a directory of the runner's own with no owner read can be left 0700
- **Kind:** known limitation.
- **What the operator sees:** on macOS, a directory of the runner's own in the destination whose mode gives its owner neither read nor search (0207, 0007, 0047: what a non-root copy of such a source directory gives) is opened to its owner to walk below it, or to ask a pair of names about it (`_owner_read`): its name is chmodded to 0700, and the group and other bits it had are put back through a descriptor opened without following a link and checked to be that directory. If that open fails (the process is out of descriptors), or another file or directory is at the name by then (another user swapped it in), the directory stays 0700: its group and other bits are gone until the run's finish sets its mode again, and for good where no finish sets one (`-nds`, `-co`, a `-d` directory no source directory lands on; see "A directory hpcp opened to its owner keeps owner read, write and search"). Nobody else gains access: 0700 is the owner's alone, and what was swapped in after the chmod is left as it was (a file put at the name before the chmod gets 0700, the owner's, and no more). 9.89 failed there with Permission denied and changed nothing.
- **Why:** macOS gives no descriptor of such a directory before the chmod by name: `O_RDONLY`, `O_SEARCH`, `O_EXEC|O_DIRECTORY` and `O_EVTONLY` all refuse a directory whose owner has neither read nor search (ran on macOS 26.6.2, 2026-11-13; `O_SEARCH` opens only a mode with owner search, 0300), and putting the mode back by name after an lstat would give a hard link put at the name the directory's group and other bits.
- **Revisit when:** macOS gains an open that gives the owner a descriptor of such a directory, or an operator hits it.
- **Approved:** 2026-11-13, the user chose "Known limitation (Recommended)". The user did not ask for it; the 9.90 reviews found it (the final review and its design check).

### A legacy name read as UTF-8 or ASCII, against its other case
- **Kind:** known limitation.
- **What the operator sees:** on a vfat or exFAT mounted with a codepage `iocharset` (`iso8859-1`, `iso8859-9`, `cp1251`, `koi8-r`, `euc-jp`; not `utf8`), two names that the mount takes for one are not asked about before the copy when the net reads one of them as UTF-8 or ASCII, which happens in four ways:
  - one name's bytes happen to be valid UTF-8 and the other's are not: `C3 A9 74` (Latin-1 `Ã©t`, UTF-8 `ét`) against `E3 A9 74`, which a cp1251 mount reads as `Г©t` and `г©t`;
  - both names' bytes are valid UTF-8, but not as each other's case: KOI8-R `бё` and `бЁ` (`C2 A3` and `C2 B3`), CP1251 `EF B8 B8` and `EF A8 B8`; CP1251 alone has 880 such two-byte pairs;
  - an ASCII name against a legacy one: `istanbul` against ISO 8859-9 `İstanbul` (`DD` for `İ`, which that table makes the other case of `i`);
  - two cases of different lengths: EUC-JP `ς` is three bytes (`8F A6 F8`) and `Σ` two (`A6 B2`), and no rule over single bytes can join names of different lengths.
  So the pair is found only after the copy, by the backstop: `hpcp a/ b/ -d out/` with one in `a/` and the other in `b/` ends in exit 213, `Destination clash: copied SRC, but LANDING is one file with OTHER (from OTHER_SRC)`, and the landing holds whichever source was written last, which in a parallel copy can differ from run to run; every rerun copies both again, and with `-rf` both sources stay. A pair caught before the copy is refused there instead: the first source lands and the second is not written, the same on every run. Checked on vfat mounted `iocharset=cp1251`, `koi8-r` and `iso8859-9` (`utf8=0`) on EL8; the EUC-JP pair on kernel exFAT is not checked yet (it needs a kernel with exFAT, which EL8's 4.18 lacks, such as a Debian 12 VM's 6.1). Only for such pairs, and only on such a mount: names that are not UTF-8 as a whole fold byte by byte and meet.
- **Why:** a name that is valid UTF-8 is read as UTF-8, which it is on every other mount, and the mount's own table, not UTF-8, says what its other case is. Joining every valid name with every name of the same length would ask about most trees pair by pair again.
- **Revisit when:** an operator hits it.
- **Approved:** 2026-11-10, the user chose "Approve both as KLs (Recommended)". The user did not ask for it explicitly; the 9.83 review found it.

### Directories that differ only in case on vfat mounted `iocharset=utf8`
- **Kind:** known limitation.
- **What the operator sees:** on a vfat mounted with `iocharset=utf8` given explicitly, `hpcp a/ b/ -d out/` with `a/D/f` and `b/d/g` exits 193 (`Directory sync error: .../b/d to .../out/d: [Errno 2] No such file or directory`, then `Copy failed ... No more destination paths to try`), and `g` is not copied; with `-rf` it exits 212 and keeps both sources. A single source does it too: `out/D` from an earlier run, and a source that now spells it `d`, exit 193 and nothing below it copied (checked on EL7 by the 9.85 designer). Nothing is lost, and 9.82 does the same. Checked on a Debian 12 VM (kernel 6.1); vfat with its default charset, `utf8=1` or `iocharset=iso8859-1`, kernel exFAT, NTFS (`ignore_case`) and ext4 casefold merge the two, exit 0. Since 9.85 the directory door says so: `mkdir` meets `EEXIST` twice where `lstat` finds nothing, and the 193 names the mount option to use instead. A clean by a stored list there removes a file that lies in another case than in the list, with exit code 0.
- **Why:** vfat mounted that way looks a name up in its own case only (`out/d` is not found) but will not make it either, as `out/D` holds the name; the copy names the directory as the source spells it. A loud failure with nothing lost, on a mount option the kernel's vfat documentation advises against.
- **Revisit when:** an operator needs that mount option.
- **Approved:** 2026-11-10, the user chose "Approve both as KLs (Recommended)". The user did not ask for it explicitly; the 9.84 review found it. A clean by a stored list there: 2026-12-30, chief's decision C1839 (not the user's words).

### An early stop can print a traceback that means nothing
- **Kind:** known limitation.
- **What the operator sees:** a Ctrl-C, SIGTERM or SIGHUP soon after the start now and then prints a traceback, while the run stops as it should: 130 for Ctrl-C, its cleanup done, nothing lost. Three blocks:
  - `Exception ignored in: <...>`, ending in hpcp's `_stop` at `raise KeyboardInterrupt`: Python 3.6 and 3.7 only (EL7's and EL8's own is 3.6), about 1 early stop in 2,000 (9.86: 1 in 100);
  - a worker's `Process Process-2:`, ending in `EOFError: Ran out of input`, on any Python: on 3.6 under the forkserver or spawn start method (hpcp's default there is fork, so only where a program sets another), 4 times in 10,800 early stops of 9.87 and 9.88, and rarer since 9.90, by an amount not measured; and once in 40 early stops on 3.14 under fork (2026-12-26), twice in some 2,000 on 3.6 under fork (2026-12-31). The pool reads its jobs the same way in every Python. The early-stop test accepts the first block on 3.6 and 3.7, this one and the third on every Python, and no other.
  - `Exception ignored in: <Finalize object, dead>` (3.14: `Exception ignored while calling weakref callback ...`), ending in `AttributeError: 'Finalize' object has no attribute '_key'`, with a warning on a leaked semaphore: on any Python where workers are not forked (spawn or forkserver: macOS, and Linux from 3.14 on), seen once in 40 early stops on macOS with 3.9.6.
- **Why:** the first: Python before 3.8 has no `sys.unraisablehook`, and prints a raise in code it runs as an object goes (a weakref callback, a `__del__`, a generator the collector closes) itself. hpcp only records a stop that lands in the ones it can tell, but a generator the collector closes looks like one being iterated, and filtering stderr would be a part that can fail in new ways. The second: a stop handled in the instant after a read returns, before Python stores its bytes, cannot be told from one that consumed nothing (an aimed probe of 9.90 still lost a job's length there in 184 of 200 trials on 3.14 and 145 of 200 on 3.6), and the next worker reads the job's first bytes as its length. A full close would wrap the pool's queue read: more monkeypatching of multiprocessing. The third: the stop lands between two lines of Python's own `multiprocessing`, after `Finalize.__init__` has made its weak reference and before it has its key, as the run makes a lock; to end it hpcp would hold stops back around every start that module makes.
- **Revisit when:** an operator reports one, the first is seen on Python 3.8 or later, or hpcp drops Python 3.6 and 3.7. For the third: an operator reports one.
- **Approved:** the first 2026-11-10, the user chose "KL below Python 3.8 (Recommended)"; the second 2026-11-12, the user chose "Known limitation below 3.8 (Recommended)". The user did not ask for them explicitly; reviews of 9.87 and 9.88 found them. The second on every Python: chief's decision C1564, 2026-12-26 (not the user's words; the user may reverse it with "wrap the pool's read"). The third: chief's decision C1583, 2026-12-27 (not the user's words; the user may reverse it with "hold stops back while the pool starts").

### A stopped run waits for a worker whose file operation never returns
- **Kind:** known limitation.
- **What the operator sees:** after Ctrl-C, SIGTERM or SIGHUP, a worker inside a read, a write or an fsync that never returns (from 10.14 on also those of a small file, which hpcp copies itself) holds the run (for example a dead hard-mounted NFS server, or a disk in an uninterruptible wait). hpcp prints `Waiting for N worker(s) still finishing a file (pids ...): Ctrl-\ ends hpcp now, which may leave a temporary file or a torn file there`. Ctrl-\ ends it at once, and can leave that worker's temporary file or a torn file. Nothing is removed from the sources.
- **Why:** killing a worker in a task would leave what its cleanup removes, which the approved limitations promise a stop removes. An uninterruptible wait cannot be killed at all.
- **Revisit when:** an operator reports one.
- **Approved:** 2026-11-10, the user chose "Approve as KL (Recommended)". The user did not ask for it explicitly; it is what remains of the hang the 9.85 review found. Widened to a read, and to small files, with 10.14: chief's decision C1876, 2026-12-30 (not the user's words; the user may reverse it with "hpcp: cp for small files from a network mount").

### What a rewrite in place costs, as with plain `cp`
- **Kind:** known limitation.
- **What the operator sees:** by default a rewrite writes into the file that is there: `cp` truncates it, then writes, as plain `cp` and 9.84 (9.85 wrote beside and renamed). So:
  - **The old copy is gone once `cp` starts.** Where the source then fails on read part way (a bad sector, an NFS soft timeout), the copy exits 190, the source is kept, and the torn file is removed (or left where its directory keeps it): the destination has no copy of that file until a rerun.
  - **On a nearly full disk** the same happens when another writer (often another hpcp worker) takes the room `cp` freed, or the new file outgrows it. On ext2/3/4, XFS and tmpfs a `Space warning` comes first where the disk is short as the file starts, once a run for each filesystem, except on an XFS with the source on the same filesystem (`cp` may clone it; the `cp` 8.x of EL7 and EL8 never does).
  - **A stop:** Ctrl-C, SIGTERM or SIGHUP stops `cp` and removes the torn file; SIGKILL or Ctrl-\ (SIGQUIT) can leave it torn at its name, and a rerun rewrites it (its time differs from the source's). The source is kept, and a stopped move removes nothing.
  - **A power cut** during or soon after a copy can leave the file partial, or empty on XFS. A move is not affected: each landing is fsynced before any source goes.
  - **Another program reading the file** meanwhile sees it empty or partly written.
  - **On a Mac a program or library that is written over can crash at its next start** (`Code Signature Invalid`, `Killed: 9`) until the Mac restarts, with exit code 0 from hpcp, as with plain `cp` and in every version: macOS keeps what it knew of the old file's signature. `-wb` gives it a new file.
  - **Anyone who could read the old file can read the new content** until `cp` ends, as its mode, owner and SELinux label stay until then (a 0644 file overwritten from a 0600 source); a program that already had it open, for good. One that had it open for writing can go on writing it after the copy, as with `cp -a`, also where a root run then gives the file to its source's owner.
- **Way out:** `-wb` writes a new file beside, fsyncs it and renames it once whole: none of these. `-rbw` reads the source to its end first, for a source that may fail.
- **Why:** writing in place keeps the inode, as the user chose (a layout, `chattr` flags, a project id, NFS readers), and costs no second copy. An fsync per rewrite costs about 1 to 1.5 ms a file on EL7, for a copy whose source is still there. On the nearly full disk only writing over the old copy without truncating it would help (XFS without reflink, a 48 MiB rewrite with 4 to 5 MiB free and a second writer: truncating lost the old copy 10 of 10 times, writing over it finished 10 of 10); the user did not pick that option ("I like refuse doomed, warn"), then chose warn and try ("we also try and fail?").
- **Revisit when:** an operator loses a last good copy this way, or needs stops, readers, a private source or a power cut covered without `-wb`.
- **Approved:** 2026-11-09, each on its own: the user chose "Approve (Recommended)" for the failing source (their words: "even if we overwritten a good file with a bad one, that is exactly what the user requested so it should be fine?"), the nearly full disk, the stop, the power cut and the reading program, and "KL, as 9.84" for who can read the new content, over narrowing it before release (giving the held file the tighter mode, the source's owner and label before `cp` writes) or in 9.87. The user did not ask for the last two explicitly; the 9.86 reviews found them. Widened to the program that had the file open for writing: chief's decision C1357, 2026-12-25 (not the user's words; the user may reverse it with "a program that had the old file open must not be able to write the copy"). The program on a Mac: chief's decision C1942, 2026-12-31 (not the user's words; to undo: "on a Mac hpcp writes programs beside and renames them").

### The beside route never falls back to writing in place
- **Kind:** known limitation.
- **What the operator sees:** a rewrite that goes beside (always with `-wb`; by default a file with other names, one that cannot be opened for writing, one replaced by a FIFO, socket or device node source, or a FIFO, socket, device node or link at the landing; in a root run the copy of a set-ID or capability source, and on an NFS export with `root_squash` a changed file of another user's) and whose new copy cannot be made, filled, written to disk or renamed over the old one keeps what is there: exit 190 for a file, with the cause named (`... leaving DEST as it is: it has other names, which a write in place would change; the new copy beside it failed: ...`), and 213 for a FIFO, socket, device or link. That covers a 0555 directory, a sticky directory holding another user's file, a bind-mounted file, a disk without room for a second copy, and `-co` on a file whose owner, group or an xattr cannot be given to a new file (one with other names that hpcp can tell before the copy it cannot carry, such as another user's file, a group the runner cannot give or an xattr hpcp cannot carry, gets a new file of the runner's instead, and its other names keep the old content). 9.85 wrote such files in place.

  Under `-co`, a run that is not root also keeps the old copy where a mode gives a file's owner no read:
  - **the source's** (0044, another user's file read through its group or others), where `cp` makes the new file by name (the BSDs, Linux without /proc; macOS only where `cp` fails hpcp's held-file question): `its owner, group or an xattr cannot be given to the new copy (Permission denied)`. Give the source owner read; under `-wb`, a rerun without it also completes a file the default writes in place. 9.93 completed it.
  - **the old file's, on macOS** (the runner's own, 0200 or 0000, and a regular source): `its xattrs cannot be read without read permission`. `chmod u+r` it first. 9.97 completed it and dropped its xattrs and ACL without a word. One with other names completes: its name gets a new file of the runner's with the source's mode, and its other names keep the old content.
- **Why:** the fallback is what made 9.85 fragile; going beside means a write in place could corrupt, or the operator asked for the old copy to stay whole. The two modes: what `cp` made by name must be opened before anything is set on it, or a link another user put there gets the old file's owner and mode (9.93); and macOS reads a file's xattr names only with read permission, through any descriptor (run on macOS 26.6.2), so hpcp cannot tell a file with nothing to carry from one with tags. Opening such a file to its owner first would take a `chmod` by name, the kind of step 9.94 took out (0200 alone could go through a descriptor open for writing: not tried).
- **Revisit when:** an operator needs such rewrites in directories that take no new name, or meets one of the two modes.
- **Approved:** 2026-11-09, the user chose "Approve (Recommended)"; the source's mode 2026-11-14, the user chose "Known limitation (Recommended)"; the old file's on macOS by chief's decision, 2026-11-30 (C310) (the user made the chief session their desk on 2026-11-14 and let it decide where it judges they would pick the option nine times in ten; not the user's words, and the user may reverse it; the question as asked is in docs/progress.md's history): "(a) keep the old copy and exit 190". Widened to the root run's cases: chief's decision C1357, 2026-12-25 (not the user's words; the user may reverse it with "a root run's rewrite must not fail where writing in place would work").

### A pool job's error lines, notes and warnings show when its job returns
- **Kind:** known limitation.
- **What the operator sees:** in a pooled run (a copy's, a listing's or a removal's jobs), a job hands its error lines back with its result and hpcp prints them then: seconds after the failure among small files, later where a large file follows the failed one in the same job. A job that never returns (a worker killed or out of memory, one hung on a dead mount) shows none of the lines it held; one stopped with Ctrl-C or SIGTERM writes them as its worker ends (since 9.97). 9.95 printed each line as it happened. The progress line itself stays live, the error list and the exit status are as in 9.95, and a rerun meets the same files again; with `-s` every line prints at once. Since 9.97 the same holds for a job's other lines: its `Note:` lines (a link below a destination that became a directory; a refusal's note, once a run), a crash's traceback, and its warnings (`Warning: cannot remove temporary file ...`, `Warning: cannot keep the FAT attributes ...`); 9.96 wrote those from the worker at once, onto a frame's line in a combined log. The space warning is written at once. At a stop, and after a loop's failure, the parent prints the lines of every result it holds or still gets (since 9.98; a pooled read of entries' states that raises on a crashed job, those of the jobs it got with it, since 9.99).
- **Why:** only the process that draws the progress line knows whether it is open, so a worker printing its own lines is how 9.94 and 9.95 put them on the frame or after an empty line (the blank lines 9.96 removed). Sending each line at once needs a second channel from every worker beside the results, which a killed worker can leave half written.
- **Revisit when:** an operator misses a line that a stopped or killed run held, or the jobs get such a channel for another reason.
- **Approved:** 2026-11-17, the user's pick "Known limitation (Recommended)" (relayed by chief). The user asked, 2026-11-16, "It NEEDS to print interm outputs when it is removing in command line": the progress line does; only the error lines wait for their job. Widened on 2026-11-24 to a job's notes and warnings, chief's decision C230 (the user made the chief session their desk on 2026-11-14 and let it decide where it judges they would pick the option nine times in ten; not the user's words, and the user may reverse it; the question as asked is in docs/progress.md's history): "(a) widen the approved limitation to these lines"; the user's 2026-11-17 pick covered error lines only.

### A library caller's stand-in stdout gets one note when stderr cannot be written
- **Kind:** known limitation.
- **What the operator sees:** only a program that calls `hpcp.main()` with `sys.stdout` replaced by an object with no descriptor (`redirect_stdout(io.StringIO())`) and a stderr that cannot be written: the stand-in gets one note (its lines are dropped from there on), and the error lines go to `os.devnull`; the run's exit status is its own (190), and its final error list still names every error. 9.99 exited 120 there, and a warning raised out of `main()`. The command line is not affected, nor a program that calls `hpcp.hpcp()`, whose error lines go to the stand-in.
- **Why:** the text that failed sits in the stream's buffer, which cannot be read back, and reaches the redirect on one of two paths; putting it on the stand-in needs new state. Making the stand-in the program's `sys.stderr` would give it the later lines, but `main()` does not put `sys.stderr` back, so it would stay there after the run, closed or not.
- **Revisit when:** a library caller needs those lines.
- **Approved:** chief's decision, 2026-11-30 (C306) (the user made the chief session their desk on 2026-11-14 and let it decide where it judges they would pick the option nine times in ten; not the user's words, and the user may reverse it; the question as asked is in docs/progress.md's history): "known limitation".

### With -wb, a rewrite does not keep a per-file layout, chattr flags or the project id
- **Kind:** known limitation.
- **What the operator sees:** with `-wb` (and on the default's beside cases), the new file takes its directory's default Lustre or GPFS layout, not the one set on the old file (`lfs setstripe`), and no `chattr` flags or project id of the old file. A default in-place rewrite keeps all of them.
- **Why:** the new inode is what `-wb` asks for; carrying a layout needs `lfs getstripe`/`setstripe` per file, on a filesystem not testable here.
- **Revisit when:** a Lustre or GPFS operator needs `-wb` with per-file layouts.
- **Approved:** 2026-11-09, the user chose "Known limitation (Recommended)", replacing "Plan it for 9.86 (Recommended)" of 2026-11-08, since the default now keeps the inode.

### Where cp cannot write a file hpcp holds, a landing can be swapped for a link mid-run
- **Kind:** known limitation.
- **What the operator sees:** on the BSDs and other systems that are neither Linux nor macOS, a rewrite in place, a first copy and the beside route's new file give `cp` the landing's name, as 9.84 did. A user who can write the destination directory can then swap the landing for a link between hpcp's look and `cp`'s open, and a root run writes where the link leads. The same holds on Linux where `cp` cannot write the held file through its own `/proc/self/fd/N` (hpcp asks once a run, by doing it, in the parent, which hands the workers the answer):
  - a `cp` other than GNU `cp`, such as BusyBox's or uutils' (uutils' `cp` 0.10 writes the held file but sets no mode or times through it, so it is not asked);
  - no `/proc`, or one of a PID namespace that cannot see `cp`;
  - no writable temporary directory for that question.

  BusyBox's `cp` writes data only into a file it creates itself, never through a link. But it sets owner, mode and times by name after closing the file, so a link put at the name in that moment gets them. Otherwise, on Linux with GNU `cp` and on macOS, the held file is written, and a link put at the name is never written through. Use `-wb` for a root run into a tree others can write: it renames a new file over the name, and never writes data through it. Directories on the way: since 9.88 hpcp holds them by descriptor. Where `cp` makes a landing itself on Linux with a `cp` that writes a held file (a FIFO, socket or device node source), it gets the landing's name below the held directory (`/proc/self/fd/D/NAME`), so they cannot lead it elsewhere. Where `cp` cannot write a held file (the BSDs, a `cp` other than GNU `cp`, no usable `/proc` or temporary directory), it gets the full path, and a directory on the way swapped in that moment leads it too.
- **Why:**
  - The BSDs show no `/dev/fd/N` past 2 unless fdescfs is mounted (fdescfs(5)), and FreeBSD's `cp -f` unlinks the destination first (freebsd-src `bin/cp/utils.c`). There is no BSD machine here to test a route on.
  - BusyBox's `cp` makes every destination anew with `O_EXCL` (BusyBox `libbb/copy_file.c`; checked in Alpine: the probe gives no route).
  - A `cp` that cannot see itself in `/proc` cannot open its own descriptor by name.
- **Revisit when:** hpcp gets a BSD test machine, or an operator reports it.
- **Approved:** 2026-11-09, the user picked "Known limitation (Recommended)" (the off-Linux entry). Narrowed 2026-11-10: the user chose "Fix at source for macOS", whose option said "The BSDs can't use it and stay a KL". The user did not ask for it explicitly; it remains of a deferral the 9.85 review found. Widened 2026-11-10 to the Linux cases where 9.87 gives `cp` the name, exactly as 9.86 did (a non-GNU `cp` such as BusyBox's or uutils'; no usable `/proc` or temporary directory; a non-root first copy into a default-ACL directory; a root first copy of another user's file into a default-ACL directory): the user chose "Add them to the KL (Recommended)". The group case (a root first copy of a file of another group, the same fallback): 2026-11-10, the user chose "Widen to groups (Recommended)". Narrowed 2026-12-25 (10.06): the default-ACL cases are gone; `cp` writes the file hpcp holds there too (docs/lessons-full.md, 2026-12-25 "A copy's permissions are its source's alone").

### macOS: a FIFO, a device node and a file of mode 0044 go by name
- **Kind:** known limitation.
- **What the operator sees:** on macOS, in a run into a tree another user can write, that user can lead these steps elsewhere by putting something else at a name at the right microsecond. Regular files, directories and links go through what hpcp holds; a socket is not copied (see "macOS: a socket the operator names is not copied").
  - A root run's copy of a FIFO or device node: a directory on the way swapped for a link has the node made where the link leads (a device node only if the source holds one). An identical node's BSD flags go by its path too.
  - An identical FIFO's or device node's owner, mode and times: never through a symbolic link at its name, but a hard link to another file of the runner's own put there (macOS has no `fs.protected_hardlinks`) gets them, the owner in a root run.
  - A non-root move of a file of mode 0044 (its owner can neither read nor write it): a hard link to another file of the runner's own put at its name is given owner read for the fsync, then 0044: readable by group and others.

  And in any tree, a rerun gives an identical FIFO or device node no changed xattrs and no ACL, and a directory hpcp reached by path (see "Where hpcp cannot hold a directory by descriptor it goes by path") its xattrs but no ACL.
- **Why:** macOS has no `O_PATH`, no xattr call that takes a `dir_fd`, and sets an ACL only through a descriptor. Opening a node is no way out: a device node's open acts on the device, and an open of a FIFO for reading, `O_EVTONLY` too, lets in a writer waiting on it, whose data is lost (ran on macOS 26.6.2, 2026-11-15). Making the nodes itself in place of `cp -a` would be new code for node files in root macOS runs into other users' trees.
- **Revisit when:** an operator runs root copies, or moves 0044 files, on macOS into trees others can write, or needs a node's xattrs or ACL there. Tried: `/.vol/DEV/INO/NAME` resolves below a renamed directory on APFS (not on NFS, SMB or exFAT); `/dev/fd/D/NAME` does not resolve; `O_EVTONLY` refuses a directory whose owner has neither read nor search (not tried on a 0044 file); `acl_set_link_np` goes by the full path.
- **Approved:** the node's copy 2026-11-10, the user chose "Approve as KL (Recommended)"; the 0044 file 2026-11-12, the user chose "Known limitation (Recommended)"; the node's xattrs, ACL, owner, mode and times 2026-11-15, chief's decision, "(a) Approve as a known limitation (recommended)" and "(a) approve the wider entry" (not the user's words; the user may reverse it). The user asked for none of them; the 9.88 plan and reviews of 9.90 found them. Joined from three entries on 2026-12-24.

### Linux without /proc: an identical node, a file of mode 0044 and a directory shut to its owner
- **Kind:** known limitation.
- **What the operator sees:** on Linux with /proc not mounted (a bare chroot), beside what `cp` is given there (every file's copy goes by its name: see "Where cp cannot write a file hpcp holds, a landing can be swapped for a link mid-run"), in a run into a tree another user can write:
  - an identical FIFO's, socket's or device node's xattrs go by the landing's path, and its mode by its name: in a root run a directory on the way swapped for a link, or a link put at the name, at the right microsecond leads them to the file there;
  - a non-root move gives a file of mode 0044 owner read for its fsync by a chmod that follows a link put at its name, to another file of the runner's own.

  And in any tree, a directory of the runner's own with neither owner read nor search (0207, 0007, 0047: what a non-root copy of such a source directory gives) is opened to its owner only from kernel 6.6 with glibc 2.39 on. Before (EL7 to EL9), the walk fails below it (Permission denied), and a new pair of names that fold alike in it is refused (213, `nothing can be made in DIR to ask it`).
- **Workaround:** mount /proc; for the shut directory, `chmod u+rx DIR`.
- **Why:** without /proc nothing names a held file or directory for the calls that take a path. The one chmod that does not follow a link (`fchmodat2`, kernel 6.6) answers for a link just as it does where the kernel has no such call, so trying it and falling back would follow the link after all; and every file's copy goes by name there already, so a guard here protects nothing an attacker would pick.
- **Not an issue** (2026-11-15): without /proc a `-co` rewrite opens a FIFO source's new temporary FIFO for reading. That lets in only a writer that opened hpcp's random temporary name, which loses only its own data.
- **Revisit when:** an operator runs hpcp as root, with /proc unmounted, into trees other users write. The route then, on kernel 6.6 and later: an `O_PATH` descriptor and the `AT_EMPTY_PATH` calls (never an open for reading of a FIFO); a device node's and a socket's xattrs have no descriptor there.
- **Approved:** the node's mode 2026-11-10, the user chose "Approve as KL (Recommended)"; the rest 2026-11-24, chief's decision C227, "(a) known limitation, folded into the no-/proc entries" (not the user's words; the user may reverse it). The user asked for none of them; the 9.88 plan and a review of 9.88 found them. Joined from two entries on 2026-12-24.

### `-siff`'s patch apply follows a link that is there before its check
- **Kind:** known limitation.
- **What the operator sees:** a root `-siff` apply follows a link that another user put on the way before the run, wherever it leads inside the target (with `-d /`: inside the system), on purpose: what the patch adds lands there, with the patch's content, owner and mode, and what it deletes goes there. A link put there once the check is done is not followed: that path is left, with an error (246). Another real folder that the user moves to such a name meanwhile is taken for the one that was checked: files are written and deleted in it, and it gets an owner and a mode only where it has ones that the patch knows for that name, or the path was applied by force. A hidden copy can stay in a folder that is moved during the run. Regular copies are not affected: they go through the directories hpcp holds (9.88).
- **Why:** the apply follows a link that resolves inside the target on purpose, and golden-image patches write where users cannot. The user set the race fixes' scope on 2026-10-12 (the 9.72 spec, "Decisions (made with the user)", item 2: "Race fix scope. Forced removals only. Ordinary writes keep the documented race.").
- **Revisit when:** an operator applies patches as root to trees with rows below directories other users write, and is hit by it.
- **Approved:** chief's decision C225, 2026-11-24 (the user made the chief session their desk on 2026-11-14 and let it decide where it judges they would pick the option nine times in ten; not the user's words, and the user may reverse it; the question as asked is in docs/progress.md's history): "(a) known limitation, as you picked on 2026-10-12". The user did not ask for it; the 9.88 plan reopened it as a deferral, and the 9.97 design check asked. Widened: chief's decision C1357, 2026-12-25 (not the user's words; the user may reverse it with "a patch must not remove anything outside its target"). Narrowed in 10.09, where the writes and deletions go by the directory that is held: chief's decisions C1618 and C1622, 2026-12-27 (not the user's words).

### A move's directory fsyncs go by path
- **Kind:** known limitation.
- **What the operator sees:** after a move, hpcp fsyncs each directory it wrote into by its path, in threads. In a root move into a tree another user can write, a directory on the way swapped for a link at that moment has the fsync land where the link leads, so the new names in the intended directory are not committed by it. A name is lost, its source gone, only where all of these meet: that swap during the pass (0.4 to 1.8 s for about 10,000 directories), the directory swapped back before the copy check, a power cut within seconds, and a filesystem where a file's own fsync does not already commit its name (on ext4 and XFS it does). A swap left in place is caught by the copy check (exit 213, every source kept: run in Docker on 9.96).
- **Why:** 9.90 as built opened each directory through the descriptors hpcp holds, one at a time in the main thread. With a round trip of 200 µs on each call (10,100 directories, 32 workers) the pass took 4.8 and 6.3 s against 0.4 and 1.3 s by path (medians of two reviews): a slower regular move on the network storage hpcp is for, to guard a rare race whose only cost is durability. The user's words: "just as fast as possible, trust the user, trust the system". An fsync at each directory's finish measured 1.4 to 3.1 s against 0.4 to 0.7 s, and one `syncfs` per destination the user declined on 2026-11-09.
- **Revisit when:** an operator runs root moves into trees others write on storage where a power cut is a real risk, or reports a lost name. The route then: the pass's opens as pool jobs, each worker through a look-only door, measured first against this pass on a tmpfs, an XFS and an injected round trip (a pool start under forkserver is not free).
- **Approved:** chief's decision C226, 2026-11-24 (the user made the chief session their desk on 2026-11-14 and let it decide where it judges they would pick the option nine times in ten; not the user's words, and the user may reverse it; the question as asked is in docs/progress.md's history): "(a) known limitation", by the user's goal of 2026-11-09: "just as fast as possible, trust the user, trust the system". The user did not ask for it; a review of 9.88 found it.

### macOS: a socket the operator names is not copied
- **Kind:** known limitation.
- **What the operator sees:** `hpcp sock file -d DIR/` on macOS: `Special file skipped: sock is a socket; macOS copies no socket (its cp skips one too), and a move leaves it in place`, exit 0. The other sources are copied; nothing is made at the socket's landing, and what is there stays. With `-rf` the socket stays in the source and the rest moves. A run whose sources are all sockets says `Nothing to copy: every source is a socket` and exits 0. That is what a socket met in a tree gets on every platform (`Special file skipped`, and a move's `Move left entries`), and what macOS's own `cp -a` does (exit 0); of macOS's own tools only `rsync -a` makes a socket node (`cp -a`, `ditto`, `pax`, `tar` and `cpio` make none; ran on macOS 26.6.2). 9.89 exited 213 there (`copied sock, but it is at none of its landings`), and its move kept every source (212). On Linux a named socket is copied as before, by `cp -a` (one `mknodat` at the name below the held directory). A delete (`-rm` with no destination) removes a named socket on macOS as before.
- **Why:** a copied socket is an inert name: nothing listens on it. macOS gives a user no call that makes one below a held directory (`mknod` and `mknodat` refuse a socket with EPERM, and there is no `bindat`), and no descriptor of a socket node to set its owner, mode and times through (an open of one fails with EOPNOTSUPP whatever the flags), so hpcp would have to make and finish it by name in a place nobody else can reach. 9.90's unreleased builds did that, and every review round found ways through that name (docs/lessons-full.md, 2026-11-13); none of the defences could be run against a second user on macOS.
- **Revisit when:** an operator needs socket nodes carried on macOS. A bind relative to a held directory works there without its path (`pthread_fchdir_np`, or a `/.vol/DEV/INO/name` path on APFS: both ran on macOS 26.6.2), but the node's owner, mode and times still go by name, in a directory that must be made private, its ACL too.
- **Approved:** 2026-11-13, the user chose "Skip with a note (Recommended)". The user did not ask for it; the 9.90 final review and its design check found it (the final review found security holes in the socket 9.90's builds made, and the design check found the part not needed).

### Where hpcp cannot hold a directory by descriptor it goes by path
- **Kind:** known limitation.
- **What the operator sees:** hpcp holds each directory on the way to a landing by a descriptor, so one swapped for a link mid-run leads nothing elsewhere (9.88). Where it cannot hold one it goes on by path from there, as 9.87 did everywhere: in a run into a tree another user can write, a directory swapped for a link at the right moment leads the writes below it elsewhere, and a directory's own owner, mode, xattrs, times and BSD flags with them. The copy is whole, and what is written is what 9.87 wrote. It goes by path:
  - **on Windows,** everywhere (each directory is looked at once a process in a run, and a destination named with `-d` is checked once a process);
  - **on macOS, and on Linux without /proc,** in a non-root run, from a directory the runner may search and not read (0311; another user's drop box). Linux with /proc needs only search. (One of the runner's own without owner search is opened to its owner instead: see "A directory hpcp opened to its owner keeps owner read, write and search where the run sets no mode on it".)
  - **past half the process's open-files limit,** which hpcp raises to the hard one. EL7's is 4,096, so 2,048 directories are held: a tree is never that deep with one `-d` (a path hpcp copies has at most 4,096 characters, 2,047 levels), but the levels held below several `-d` add up;
  - **in a process with no descriptor free.** No run is known to get there: the other half of the limit is kept for what a copy opens. A symbolic link into a directory the process holds is then not made (`Failed to create symbolic link: All destinations failed, skipping...`; a move keeps the source, and a rerun makes the link), and a source is read by its path.
- **Why:** Python has no calls relative to a directory's descriptor on Windows, and there is no Windows machine here to build another route on; a read descriptor, which macOS and Linux without /proc need, cannot be had on a directory the runner may not read, and there the runner can only be led to write where it may write anyway; and nothing can be held when no descriptor is free.
- **Revisit when:** someone runs hpcp on Windows, or unprivileged on macOS, into trees others can write, or an operator reports a run out of descriptors. The route for macOS: on a refused read open, hold the directory with `O_SEARCH` (tried there: `fsync`, `fchmod`, `futimens`, `fsetxattr` and the relative calls work through it, only listing fails); Linux without /proc stays as it is.
- **Approved:** Windows 2026-11-11, the user chose "Approve as KL (Recommended)"; the open-files limit and a process out of descriptors 2026-11-12, the user chose "Known limitation (Recommended)" for each and "Include it (Recommended)" for the link, and 2026-11-13 "Same limitation, wider text (Recommended)" for the directory's own metadata; the directory the runner may not read 2026-11-24, chief's decision C228, "(a) known limitation" (not the user's words; the user's undo: "build the macOS read route"). The user asked for none of them; the 9.88 fix round, reviews of 9.88's docs and the 9.89 final review found them. Widened to a source read by its path: chief's decision C1357, 2026-12-25 (not the user's words; the user may reverse it with "a run out of descriptors must not read a source by its path"). Joined from four entries on 2026-12-24.

### macOS: a pooled rerun of a tree of many small directories takes a little longer than in 9.87
- **Kind:** known limitation.
- **What the operator sees:** on macOS (APFS, Python 3.9.6), a rerun with nothing to copy of 10,000 directories of one file each takes 4 to 6 % longer in the default pool than 9.87's (medians 3.15 s against 2.98 s); 50 directories of 1,000 files about 2 % longer. With `-s` both are faster than 9.87's (by 2 to 4 %, and 12 %). Measured on 9.90 (macOS 26.6.2); not measured since, though 9.97 made the xattr and ACL reads leaner (about 3 % off the serial rerun).
- **Why:** each process opens and closes the directories it enters (about 20 µs each on APFS, against about 0.5 µs on Linux). That open is the guard (a directory swapped for a link is never followed), so it cannot go. A rerun also compares each file's and directory's xattrs and ACL since 9.90 (about 11 µs each).
- **Revisit when:** an operator reports it.
- **Approved:** 2026-11-11, the user chose "Approve as KL (Recommended)", and with a quiet Mac's numbers "Keep the approval (Recommended)"; asked again on 2026-11-12 with 9.90's numbers, "Keep it, re-approve the KL (Recommended)". In between, 9.89 dropped the walk's one-entry memo of its last answer (2026-11-12, the user's "Drop the memo"), which on Linux measures the same for 10,000 directories of one file and costs 0.4 to 2.7 points more CPU for 50 of 1,000 files; macOS was not measured by itself. The user did not ask for it explicitly; the 9.88 final review found it.

### A case-only rename by a move is refused where the directory folds case (macOS's default APFS, vfat, exFAT)
- **Kind:** known limitation.
- **What the operator sees:** `hpcp X -d x -rf` in a directory that takes `X` and `x` for one name exits 241: `-rm would move X onto itself (x is it or lies inside it); nothing is copied or removed`. Nothing is lost, and `mv X x` renames it. Where the two are two names the move runs. The same in 9.89.
- **Why:** the check that stops a move from removing its own source judges by what the directory answers, and there `X` and `x` are one file. Treating a case-only rename as a rename would be a route of its own for a rare ask.
- **Revisit when:** an operator needs a case-only rename by `hpcp -rf`.
- **Approved:** 2026-11-12, the user chose "Keep the refusal (Recommended)" (asked for macOS). The user did not ask for it explicitly; a macOS check of 9.90 found it.

### `-dd` copies each btrfs snapshot out in full
- **Kind:** known limitation.
- **What the operator sees:** a clone holds the subvolumes of the source, its read-only snapshots among them. On the source these share their data; on the clone each takes its whole size, so a disk with many snapshots (openSUSE keeps 2 to 10 by itself) may not fit: the run then fails, with an exit code that is not 0. `-e` leaves one out. Until 10.06 they were copied out in full as plain directories, or were missing without a word.
- **Why:** sharing the data needs `btrfs send | receive`: one stream for each subvolume, from snapshots made on the source, which `-dd` only reads. Leaving them out would make the copy of a disk of received backups nearly empty, with exit 0.
- **Revisit when:** somebody clones disks with many snapshots.
- **Approved:** chief's decision C1303, 2026-12-25; the user is told. The user did not ask for it.

### `-dd` does not mirror btrfs data and metadata profiles (`single`, `dup`, `raid*`)
- **Kind:** known limitation.
- **What the operator sees:** the copy gets `mkfs.btrfs`'s defaults for one device: data `single`, metadata `dup` (before btrfs-progs 5.15 `single` on an SSD). A source with `dup` data has one copy of its data on the clone; one with `single` metadata gets two, which takes the metadata's size once more.
- **Why:** the default is what upstream recommends, `raid*` needs more devices than `-dd` has, and `btrfs balance start -dconvert=... -mconvert=...` changes it on the mounted copy.
- **Revisit when:** somebody clones filesystems with `dup` data regularly.
- **Approved:** chief's decision C1301, 2026-12-25; the user is told. The user did not ask for it.

### A removal with no name on its command line reads its names from stdin
- **Kind:** known limitation.
- **What the operator sees:** `hpcp -rf $x` with an empty `x`, unquoted, has no source, so it takes its names from stdin where that is no terminal, as `find ... | hpcp -rf` does. Inside `while read ...; done < list` these are the lines the loop has not read yet, and they are removed. `rm -rf` without a name does nothing. Quoted (`hpcp -rf "$x"`), the empty name is not found and nothing is removed.
- **Why:** hpcp reads a list from stdin by itself wherever no source is given, a removal too, and scripts pipe `find` into it; from inside, an empty variable and a pipe without a name look alike. README says so ("Copying from a list").
- **Revisit when:** an operator loses files this way.
- **Approved:** chief's decision, 2026-12-25 (not the user's words; the user may reverse it with "a removal reads stdin only with -sfl -"). The user did not ask for it; a review of the whole tool found it.

### A source replaced during a run: what is still read by path
- **Kind:** known limitation.
- **What the operator sees:** where somebody else can write in a source tree while hpcp runs and puts a link in place of one of its directories, the names and sizes listed, a directory's owner, mode and xattrs, and a link's text can be those of where the link leads, as with `cp -a`; a file's contents, mode, owner, times and xattrs cannot (190). On macOS, on Linux without /proc, and with a `cp` other than GNU's they can too; and on macOS under `-co` a file replaced by a link is copied from where the link leads.
- **Workaround:** a snapshot, or copy while others cannot write the tree.
- **Why:** a file's contents are what a private directory protects, and they are checked where `cp` reads a file hpcp holds; holding every directory as well would cost calls and state on every run.
- **Revisit when:** an operator needs it there, or copies from network mounts without an attribute cache.
- **Approved:** chief's decision C1357, 2026-12-25 (not the user's words; the user may reverse it with "nothing may be read through a swapped directory, names and links included"). The user did not ask for it; a security review of 10.06 found it.

### A rerun onto a share whose server keeps it on a FAT reads more
- **Kind:** known limitation.
- **What the operator sees:** onto an SMB or NFS share that lies on a FAT or exFAT disk at the server, and on Windows onto a FAT, every rerun reads both sides of about half the files to their end, and a move does so once before it removes the sources; 10.05 read the last 64 KiB. What is copied is right.
- **Why:** a FAT keeps every other second, and such a share does not say what it is kept on. Elsewhere a time that is a second off mostly means that the file was written again, and 10.05 then missed the change.
- **Revisit when:** somebody mirrors to such a share.
- **Approved:** 2026-12-25, chief's decision C1421 (not the user's words). The user did not ask for it; a review of 10.06 found it.

### An exclude that names a place on a server that does not answer holds the run at its start
- **Kind:** known limitation.
- **What the operator sees:** with `-e /mnt/gone/x`, or such a line in an `-x` file, hpcp waits for that server before it copies or removes anything (still waiting after 90 seconds in a run); 10.05 did not look, and went on. `/mnt/gone` itself, with a slash behind it or without, and `/mnt/gone/*` are not looked at. Way out: take the line out.
- **Why:** where a path leads is asked of the system, so that an exclude keeps its place by every name, and a removal must not start before that is known.
- **Revisit when:** somebody meets it.
- **Approved:** 2026-12-25, chief's decision C1422 (not the user's words). The user did not ask for it; a review of 10.06 found it.

### On a FAT a file that is written again within two seconds is taken for the same
- **Kind:** known limitation.
- **What the operator sees:** `-cfl` and `-dfl`, beside another tree or a stored list, say nothing of a file above 64 KiB on a FAT that is mounted here, which was written again less than two seconds later with the same size and the same last 64 KiB, and a copy onto that FAT skips it; a move (`-rm`) then removes the source, with what was written. With `-fh` it is seen. `-diff` reads files on a FAT whole. 10.05 does the same.
- **Why:** a FAT keeps every other second, so about half of all files there have a time a second off, and each rerun would read those to their end.
- **Revisit when:** somebody loses a change so.
- **Approved:** 2026-12-27, chief's decision C1631 (not the user's words). The user did not ask for it. To undo: "read files on a FAT whole when their time is within two seconds".

### An exclude with a `*` that fits a folder above the source leaves everything out
- **Kind:** known limitation.
- **What the operator sees:** `hpcp /scratch/logs/job/ -d out/ -e 'log*'` copies nothing and exits 0, with a `Note` on stderr, and `hpcp -rf` there removes nothing: a `*` stands for slashes too, and the pattern is tried on the whole path, so `logs/job/...` fits it. Way out: write the pattern with the source's own folder, once for what lies in it and once for what lies below (`-e 'job/log*' -e 'job/*/log*'`). 10.05 does the same.
- **Why:** patterns are matched against the path that hpcp reads from. To match every pattern from the source's root on was designed for 10.07 and not built: a removal would take what it keeps today (`hpcp -rf keep/run -e '*/keep/*'`, a form that these notes advise).
- **Revisit when:** somebody loses a backup by it.
- **Approved:** 2026-12-26, chief's decision C1500 (not the user's words). The user did not ask for it. To undo: "match patterns from the source's own root on".

### An exclude with a `*` knows a place by one name only
- **Kind:** known limitation.
- **What the operator sees:** where `/scratch` is a link, `cd /scratch/job && hpcp -rf run -e "$PWD/run/*.ckpt"` keeps nothing: hpcp reads the source as `/data1/job/run`, and a pattern with a `*`, `?` or `[...]` is held against names as they are written. Write `-e 'run/*.ckpt'`, or name the source as the pattern does (`"$PWD/run"`). 10.05 does the same. A path without a `*` is its place by every name.
- **Why:** by its other names a pattern such as `/mnt/*`, which stands in many a general list, would take in the whole of a source or destination that a link leads into `/mnt`.
- **Revisit when:** somebody loses a backup by it.
- **Approved:** 2026-12-26, chief's decision C1500 (not the user's words). The user did not ask for it. To undo: "match patterns from the source's own root on".

### An exclude with a `..` behind a link and a `*`
- **Kind:** known limitation.
- **What the operator sees:** `-e "/x/l/../*.tmp"` (`l` a link) leaves files out by both readings of the `..`, so a copy can lack some. Write the path without `..`.
- **Why:** a source and a destination read such a `..` differently, and the pattern does not say which it means.
- **Revisit when:** somebody loses a copy by it.
- **Approved:** 2026-12-26, chief's decision C1556 (not the user's words). The user did not ask for it. To undo: "Q21 again".

### A mirror keeps an extra FIFO, socket or device node
- **Kind:** known limitation.
- **What the operator sees:** it stays, with its folder, a line names it, and the exit code is 0. `rm` it.
- **Why:** hpcp copies none that it meets in a tree, so it cannot tell an extra one without listing them on both sides.
- **Revisit when:** somebody needs it.
- **Approved:** 2026-12-26, chief's decision C1556 (not the user's words). The user did not ask for it. To undo: "Q22 again".

### `-si` beside other sources, with a pattern with a `*` that fits `/tmp`
- **Kind:** known limitation.
- **What the operator sees:** `hpcp /data -si IMG -d out -e 'tmp*'` (or `'/tmp/*'`) leaves all of the image out, with exit code 0, as it is mounted below `/tmp` for the run. Way out: copy the image in a run of its own, where a pattern is a path in it. 10.05 does the same, there too.
- **Why:** the run has one set of patterns for all of its sources, and one that is a path on this host for `/data` says something else in the image.
- **Revisit when:** somebody needs both in one run.
- **Approved:** 2026-12-27, chief's decision C1631 (not the user's words). The user did not ask for it. To undo: "keep patterns for each source".

### An exclude that is a path to a link keeps the link, not what it leads to
- **Kind:** known limitation.
- **What the operator sees:** `hpcp -rf app/releases -e app/current` removes the release that `current` leads to, with a slash at the end of the exclude too, as 10.05 does. Way out: `-e "$(realpath app/current)"` keeps the release.
- **Why:** an exclude and a removal take a link for the link (`hpcp -rf app/current/` removes the link). A second reading, for removals alone, was built for 10.06 and taken out again: each review found the next fault in it.
- **Revisit when:** somebody loses what a link in an exclude led to.
- **Approved:** 2026-12-25, chief's decision C1443 (not the user's words). The user did not ask for it. To undo: "a removal also keeps what an excluded link leads to".

### An `-x` file holds one pattern on each line
- **Kind:** known limitation.
- **What the operator sees:** a file with names between NULs (`find -print0`) is refused in a run that removes (exit code 212, nothing removed), and a copy goes on without those names and ends with 170. So a name with a line break cannot stand in the file. 10.05 took such a file for one long line, and kept nothing. Way out: one pattern on each line; `-e` for a name with a line break.
- **Why:** a file that holds NULs can be a list of names, UTF-16 text or what a crash left, and hpcp cannot tell which.
- **Revisit when:** somebody has names with line breaks to keep.
- **Approved:** 2026-12-25, chief's decision C1444 (not the user's words). The user did not ask for it. To undo: "an option of its own for NUL-separated names".

### An exclude that begins with `/` is a path on this host, not from the source's top
- **Kind:** known limitation.
- **What the operator sees:** `hpcp -rf proj -e /keep` keeps nothing of `proj/keep`, without a word, as in every version; in rsync it would. Way out: `-e proj/keep`, or `-e keep` for every depth.
- **Why:** hpcp's sources and destinations are paths, and so is what an exclude names.
- **Revisit when:** somebody loses files by it.
- **Approved:** 2026-12-25, chief's decision C1445 (not the user's words). The user did not ask for it. To undo: "a word on stderr where an exclude path names nothing".

### `-nb` with a list of directories
- **Kind:** known limitation.
- **What the operator sees:** with `-nb` each directory on a list starts a worker pool of its own, about 23 ms each, which projects to about 38 minutes for 100,000 directories. Library callers of `hpcp()` have the same cost, because their default is `batch=False`. From 10.07 files named one after another share a pool, but not under `-enes`.
- **Why:** the operator asked for no batching, and the default CLI batches and is fast.
- **Revisit when:** someone needs `-nb` on big lists of directories.
- **Approved:** 2026-11-05, the user chose "Known limitation (Recommended)" (as "`-nb` with a list", when each file of a list had a pool of its own too).

### A move with `-co` from a file server whose clock is behind can lose a source that is written again with the same size
- **Kind:** known limitation.
- **What the operator sees:** `hpcp -co -rf src/ -d out/` with `src` on a file server whose clock is more than 2 s behind this host's, while a program writes a file of `src` anew with content of the same size: the new content can be deleted with the source. Move what nobody writes, or copy first and remove later. 10.05 and 10.06 lose it with any clock.
- **Why:** with `-co` the copy has no times of its source's, so what was written since the copy began is told by the source's change time, held against this host's clock. To note each source's times before its copy would cost memory for each file of a large move.
- **Revisit when:** somebody loses a file so.
- **Approved:** 2026-12-26, chief's decision C1501 (not the user's words). The user did not ask for it. To undo: "note each source's times for a -co move".

### A patch stopped between a changed folder's owner and its mode is a conflict on the next run
- **Kind:** known limitation.
- **What the operator sees:** a `-siff` apply that changes a folder that stays (its owner first, then its mode and xattrs) and is stopped or killed in between, or cannot set one of them, leaves it between the two: the next run lists that folder as a conflict, and `-fa` applies the patch. 10.07 does the same.
- **Why:** the check takes a folder as the patch's old state or its new one, nothing between. To take what lies between for the run's own was built for 10.10 and taken out again: where others may write it needs a second rule, for a moment that few runs are stopped in (5 of 750, each stopped at a random change).
- **Revisit when:** somebody meets it.
- **Approved:** 2026-12-27, chief's decision C1637 (not the user's words). The user did not ask for it. To undo: "hpcp: the run notes what it is about to change".

### A link that has an image's name when a root run begins is followed
- **Kind:** known limitation.
- **What the operator sees:** in a folder that others can write in, a root run with `-di`, or `-siff` onto an image, writes what the image's name leads to when the run begins, through a link that another user put there. As in every version; a link or another file that comes there while the run attaches the image gets nothing from 10.10 on (221). Way out: keep images in a folder that only you can write in.
- **Why:** a link that you put there yourself looks the same, and `-d /dev/disk/by-id/...` is one.
- **Revisit when:** somebody needs images in such a folder.
- **Approved:** 2026-12-27, chief's decision C1632 (not the user's words). The user did not ask for it. To undo: "as root, refuse a link of another user's at an image's name".

### A patch onto a nearly full filesystem that is mounted twice
- **Kind:** known limitation.
- **What the operator sees:** where a filesystem is mounted twice at or below the target (btrfs subvolumes, say `/` and `/home`) and is nearly full, the patch can end with an error (246), what it would delete there is gone or stays, and each re-run ends the same: where only a file that it makes smaller frees the room for the rest, or where the new files of `/home` take the room that a file of `/` needs and only what it deletes in `/home` would give it back. 10.08 applied both. Way out: free some room by hand, and run it again.
- **Why:** what is new comes first on every filesystem of the patch, before anything is replaced, and the two mounts are two of them.
- **Revisit when:** somebody meets it.
- **Approved:** 2026-12-27, chief's decision C1597 (not the user's words); the second case by C1619, the same day. The user did not ask for it. To undo: "hpcp: 10.08's order on a filesystem mounted twice".

### A patch made on a machine without SELinux, applied to one that enforces it
- **Kind:** known limitation.
- **What the operator sees:** such a patch carries no labels, so what it brings lacks the ones that the policy names: a login by an `authorized_keys` that it brought can be refused, as in every version. A new folder has the type of the folder above it (`/root/.ssh`: `admin_home_t`), where 10.08 gave it its own (`ssh_home_t`), so a key that is written there later is refused too. A patch made on a machine with SELinux gives every file and folder the label of its source. Way out: `restorecon -R` on what the patch brought.
- **Why:** a new folder is made under a hidden name, with its owner and mode, and renamed when it is right, and the policy goes by the name at the making.
- **Revisit when:** somebody patches such machines from one without SELinux.
- **Approved:** 2026-12-27, chief's decision C1609 (not the user's words). The user did not ask for it. To undo: "give each new folder the label by its final name".

### A patch that is stopped or killed while there is too little room can leave a machine that does not start
- **Kind:** known limitation.
- **What the operator sees:** where what a patch brings does not fit beside the old, its files take their places one at a time, or, where a write finds no room, the deletions go first (a `Note` says so). If the run then is stopped or killed, loses power or cannot write a file, no program may start on that machine, for example where the patch brings another C library. Left alone it ended whole where each file fits beside its old one once the deletions have gone: running systems that got another C library with 5 MB free, and with 2 MB in all runs but one, which 10.08 fails too; other programs failed for some milliseconds meanwhile. A CentOS 7 whose patch also replaces two files of about 100 MB ended 246 with 5 MB free: it ran on, but in 10.09 `/boot` still had the old kernel, whose modules were gone, so it did not start again (10.10 writes what the patch has for `/boot` there; not where a new file finds no room). 10.08 ended so with 140 MB free, where 10.09 gets through, and could leave such a machine without any kill, and with room enough. Way out: after a 246 make room and run the patch again before you reboot; else start the machine from another system and run the patch again on its disk. To avoid it, make room before you apply.
- **Why:** a disk that cannot hold old and new at once has a moment with neither, and a refusal would turn away patches that 10.08 applies.
- **Revisit when:** somebody meets it.
- **Approved:** 2026-12-27, chief's decision C1616 (not the user's words); that a stop does it too by C1622, the same day. The user did not ask for it. To undo: "refuse a patch that brings another C library where there is too little room".

### A clean by a list that hpcp 10.11 or older made of `..` can remove good files
- **Kind:** known limitation.
- **What the operator sees:** `cd x/s && hpcp .. -fl LIST` with 10.11 or older, where `x` holds no other folder than `s`, and then `hpcp x/ -fl LIST -rme -rf`: files of `x` that are in the list can be removed, with exit code 0: where a name of the list is also a name as seen from `x` (`s/s/f` beside `s/f`; with a list of names alone, a file of one name in both `x` and `s`). With no such name nothing is removed (212). As in every version. Where a line shows how such a list was made, nothing is removed either: each one made of `x/s/..`, and one of `..` where `x` holds another folder, or a file and the list has hashes. Compared by the folder's own name, such a list shows files as added and as deleted that are there. Way out: compare with the words that made the list (`-cfl`), remove what is extra by its name, and write the list again; where `x` holds `s` alone and `s` holds a folder `s`, that comparison misreads the list too, so compare with `x/s/` there.
- **Why:** such a list names what `x/s` holds without its folder, and no line of it says so.
- **Revisit when:** somebody is hit by it.
- **Approved:** 2026-12-29, chief's decision C1813 (not the user's words). The user did not ask for it. To undo: "refuse every clean by a list older than 10.12".

### A clean by a stored list can keep an extra link
- **Kind:** known limitation.
- **What the operator sees:** `hpcp SRC -fl LIST -rme` leaves a link that the list does not hold, with exit code 0: one whose name and target together give a line of the list (`a:b -> c` added where the list holds `a -> b:c`; a link to `gone/../own:` where it holds a file `own` and was made with `-hs 0`). With a list that 10.10 or older wrote, a link added or renamed since beside a listed link with the same target, where that climbs, is one. A comparison with a list that 10.12 wrote (`-cfl`) names it. Way out: compare with such a list, or remove the link by its name.
- **Why:** a list that an older hpcp wrote can hold a link under a line that does not name it, so a clean that finds such a line keeps the link. Nothing in a list says for sure which hpcp wrote a line of it, so every list is asked.
- **Revisit when:** lists of 10.10 and older are no longer about.
- **Approved:** 2026-12-29, chief's decision C1791 (not the user's words). The user did not ask for it. To undo: "a deferral, without a plan for it".

### A link typed with a slash that is led elsewhere while the run goes
- **Kind:** known limitation.
- **What the operator sees:** `hpcp current/ -d backup/` while a deploy leads `current` to another release: hpcp names it and ends with 190 (212 for a mirror, nothing removed). Until a second run the copy can lack files; on a Mac it can hold files of both releases. Way out: run it again.
- **Why:** the source keeps the name that was typed in every step, so it is read through the link as the link stands then. To take the folder at the start gives excludes and messages another name than the typed one; to hold the folder open adds state to each worker.
- **Revisit when:** it hits somebody's nightly run.
- **Approved:** 2026-12-28, chief's decision C1726 (not the user's words). The user did not ask for it. To undo: "hpcp takes the real folder at the start" or "hpcp holds the source folder open".

### A move and an image take a link typed with a slash as the link
- **Kind:** known limitation.
- **What the operator sees:** `hpcp -rm current/ -d out/`, where `current` is a link to a folder, ends with 212 and removes nothing; `hpcp current/ -di x.img` puts the link into the image, not what the folder holds, and ends with 0. A move's error names the folder; so does a `Note` where the image gets no file at all. Way out: name that folder, `hpcp -rm "$(realpath current)/" -d out/`. As `mv` has it, and as 10.10 did, but for a move onto a link to a folder (10.10 replaced the link, exit 0).
- **Why:** a copy only reads through the link. A move would take away behind it what another source holds or an exclude names otherwise; in an image the folder and the link want one place. Three reviews found such states one after another. For a removal the same reading was built for 10.06 and taken out again.
- **Revisit when:** somebody needs it in a script that cannot name the folder.
- **Approved:** 2026-12-28, chief's decision C1762 (not the user's words; it rests on theirs of 2026-12-08). The user did not ask for it. To undo: "moves and images follow `current/` as well, with a guard for each state the reviews found".

### `-lt` brings what is missing once, and follows no link of the copy
- **Kind:** known limitation.
- **What the operator sees:** `-lt` makes the links of a copy lead somewhere; it keeps nothing up to date. The way out is the same for all that follows: name the folder that the links lead to as a source too (`hpcp srv/app srv/shared -d out/`), or copy it first; then it comes whole, and later runs bring what is new.
  - `conf -> current/new` and `current -> ../shared` in the source, and a `shared` at the destination without `new`: each run names `conf` and ends with 162 (212 where it is to move or to clean). With `-rds` a file can go to another destination than the link on its way: then each run ends so.
  - `a -> ../sw` and `b -> ../sw/lib64/f`, where `lib64` in `sw` is a link to `lib`: the first run ends with 162, a second goes through and leaves `lib64` a folder.
  - `etc/vi -> ../bin/vi`, with `bin -> usr/bin` at the destination and no `vi` there: a folder `bin` with `vi` alone takes that link's place, with a `Note`. Links that led through it (`etc/sh -> ../bin/sh`) are named, 162, and the next run brings what they need.
  - A link that goes through a folder and up again (`../tool/bin/../lib/so`, or `cur/../lib/so` where `cur` is a link) is named at each run, 162, where that folder is not at the destination; name all that lies on its way (`tool`, or `cur` and `sw`).
  - A folder that a link brings can hold a link that climbs above another link on the way to it (`releases/5/share/doc -> ../../../current/share`, with `current -> releases/5`, where `releases/5` is copied alone): the folder comes once, and the run that brings it names that link and ends with 162; a later run takes the folder as it is, with exit code 0, and the link in it stays dead. Copy both (`hpcp srv/app/releases srv/app/current -d out/`), or leave the link out (`-e doc`).
  - What is there is taken as it is, with exit code 0: a linked folder does not get the files that are new in it, nor those that a stopped run or a full disk left out, nor the rest of one of which an earlier run, or one beside it, brought a part (`b/x -> ../shared/x` copied first, then `a/all -> ../shared`), and with `tool -> ../rel/current/tool` a release with the same file names keeps the old `tool`. Where a folder that `-lt` made stands in the place of a link (`rel/current`), a copy that names `rel` ends with 162 until you move it aside.
  - `-rme` cleans after the links are looked at, so it can remove what one needs, with exit code 0 (a link of the destination's own on its way, `out/shared -> big`); and a move takes its source away after it, so a link that leads back there (`hpcp -rm srv/app/ -d srv/app2/`, with `app/l -> ../app/x`) leads nowhere then, as after `mv`. And with exit code 0 where two links want two different files in one place (`one/app/l` and `two/lib/l`, both `-> ../shared/x`), both read the one that is there: copy the two to destinations of their own. With `-rds` a linked folder can be spread over several destinations.
- **Why:** to follow each link through what the destination has was built five times, for 10.10 and 10.11. Each review found trees that came out worse, some with exit code 0. A look at the end, whether each link leads somewhere, needs none of that.
- **Revisit when:** somebody's nightly run needs it.
- **Approved:** 2026-12-28, chief's decision C1756 (not the user's words; it rests on theirs of 2026-12-08). The user did not ask for it. To undo: "another try at -lt in 10.12", or "a dead link left says 0 again".


### Links that lead back can make a run with `-lt` go on and on
- **Kind:** known limitation.
- **What the operator sees:** Two folders with links to each other that go through a link to the folder which holds them (`s/x -> .` or `s/x -> ../s`, `s/a/l -> ../x/b`, `s/b/m -> ../x/a`, `hpcp s/a -d out/ -lt`): each turn brings both again, one folder deeper, some 40 times, and the run ends with exit code 0, the last link dead. With a second way through such a link (`s/y -> .`, `s/b/n -> ../y/a`) the copies double at every other turn (215,000 files and folders after two minutes), and the run ends only when you stop it, on a full disk too. Stop it with Ctrl-C, delete what was made, and copy the folder that holds them all (`hpcp s -d out/ -lt`), or leave the links in them out by name (`-e l`), or copy without `-lt`. A chain of more than some 970 links, each found behind the one before, ends the run with 190 or 162 (on Python 3.6 `Aborted`); what came until then is there.
- **Why:** hpcp knows a folder by its name, which such a link makes longer at each turn (`s/x/x/a`). To make the link where it is met again was built for 10.15 and taken out: where a folder had its place already, or a link's text went through it twice, links were left dead and the next run ended with 0; and `x -> ../../s`, which fits only where it lies, still went on. Links back into the folder that holds the destination end since 10.15.
- **Revisit when:** somebody has such a tree.
- **Approved:** 2026-12-31, chief's decision C1943 (not the user's words; it rests on theirs of 2026-12-08: "I actually more lean toward kl unless the stop is easy to implement and unlikely to cause more trouble"). The user did not ask for it. To undo: "hpcp: another try at links that lead back".

### Another process's root (`/proc/PID/root`): copies and moves only
- **Kind:** known limitation.
- **What the operator sees:** `hpcp build/ -d /proc/PID/root/srv/app/ -rme`, where PID is a process with a root or mounts of its own (a container), ends with 241, and nothing is copied or removed; so do a clean by a list and a patch (`-siff`) there, and a source with `..` after a link (`.../app/current/../f`). The same by `/proc/PID/cwd`, and through a link of this host that leads there. Way out: run hpcp in the container, or name the folder by its path on this host (a volume's). Copies, moves, removals, lists and comparisons work there, but for four things: an exclude that goes through a link there may not hold (`-e /proc/PID/root/srv/app/current/logs`), for a move too, which takes those files along: name the folder itself (`.../releases/5/logs`); with `-lt` a link that climbs above `/proc/PID/cwd/`, where the source is named so, is named and left dead (162): name it by `/proc/PID/root/...`; a comparison can show the folder itself (`./`) as added or deleted; and a list named through a link of this host that leads there (`-fl way/LIST`, with `way -> /proc/PID/root/srv`) is written at that path of this host, over a file of that name: type `/proc/PID/root/srv/LIST`. In a working directory there (`cd /proc/PID/root/srv`) hpcp ends with 70, and a removal (`-rm f`) says `Removed 0 files` with exit code 0.
- **Why:** the kernel leads such a path into the other root, but the text of `/proc/PID/root` is `/`, so every real path that hpcp makes of it is one of this host, and hpcp sees none of the mounts there. Two forms that cleaned there were built for 10.13, the second with that process's mounts read too; good files went in both.
- **Revisit when:** somebody has to mirror into a container that has no hpcp.
- **Approved:** 2026-12-30, chief's decision C1839 (not the user's words). The user did not ask for it. To undo: "hpcp: mirrors, cleans and patches through /proc/PID/root, a third build". A working directory there: 2026-12-30, chief's decision C1856 (not the user's words; to undo: "hpcp: plan the two limits of Q45 for 10.14").

### A mirror by a stored list removes in the folder that a link leads to
- **Kind:** known limitation.
- **What the operator sees:** `hpcp current/ -fl LIST -rme` removes what LIST does not name from the folder that `current` leads to when the run begins, whoever made that link; so in every version. Way out: name the folder by its own name (`hpcp app/releases/5/ -fl LIST -rme`).
- **Why:** a list is checked against what the source holds, and a link with a slash behind it holds what its folder does. A refusal was built for 10.12 and taken out: it stopped cleans behind a link that a colleague or a deploy account had made.
- **Revisit when:** somebody is hit by it.
- **Approved:** 2026-12-29, chief's decision C1781 (not the user's words). The user did not ask for it. Undo: "the refusal as built, for root's runs alone".

### A rerun from Lustre to Lustre, or between servers with an xattr of their own, does not gain from 10.16
- **Kind:** deferred.
- **What the operator sees:** where each file of both sides has a name of its server's own with a value of its own (Lustre's `lustre.lov`), a rerun takes as long as in 10.15. It is right; it is only not faster. Copies from such a server to another kind of filesystem, or the other way, gain.
- **Why:** the full way gives a copy every name its source has, `lustre.*` too, so the quick look must ask the same. To leave the server's own names out of both changes what `copy_file` gives, and needs a Lustre to try it on.
- **Revisit when:** a Lustre to try it on is at hand (10.17).

### Under `-nds`, a link that another source's folder of links replaces
- **Kind:** deferred.
- **What the operator sees:** `hpcp a/ b/ -d out/ -nds`, where `a/d` is a link and `b/d/l` is a link in a folder of its own: `out/d` is made as the link and then as the folder that `l` needs, with a `Note:` and exit code 0, and `a/d` is nowhere. So in 10.15 too, and so where a volume takes two names for one (case folded: `src/D` a link, `src/d/l` a link in a folder). Where the source with the folder sorts first by name (`a/d/l`, `b/d`), hpcp tells it and ends with 162.
- **Why:** to tell it, the loop that makes links one by one has to know the places of all the links before it replaces one on a folder's way.
- **Revisit when:** 10.17.
