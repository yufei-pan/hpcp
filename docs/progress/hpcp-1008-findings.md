# hpcp 10.08 and 10.09: what was found, as the rows stood before the plan of 2026-12-26 (word for word)

The plan that takes them in: hpcp-1008-plan.md.

- **What a second reading of the whole code found** (2026-12-25; some of it run by its reader, each is run again first; what can lose files is in 10.06, what concerns `-dd` in 10.07). State: not started. From: the user, 2026-12-25, typed to chief: "for the reviews and unfinished works, I think we should still finish them."
  - First, a design: a patch makes all its removals before it writes anything, so on `-d /` a library that is replaced is missing for a while, and a stop there leaves a machine that nobody can log in to. Every removal that makes no room for something goes behind the writes.
  - A patch syncs only the target's own file system, not `/boot` or the EFI partition; a change of mode or owner alone makes the verify fail on every machine; a deleted directory that held a FIFO is a conflict on an exact clone.
  - On a file system with whole seconds a file that is written again one or two seconds after its copy counts as unchanged.
  - From the review of 10.07 (2026-12-26): `-si` of a btrfs image whose default subvolume is not the top copies that one alone and says nothing, as in 10.06 (print the warning that `-dd -diff` has); three places that still put a slash behind a path by hand, where one helper knows `/`.
  - From its last review (2026-12-26), what could go: about a dozen places that each write out whether a path lies in another (one helper); the constants for the size of a new image (the file is sparse, so one generous margin may do, for the inodes of an ext4 image too).
  - To weigh (chief, with Q17): one line on stderr where a pattern leaves nothing of a source, as a copy that copies nothing and exits 0 is a trap.
  - `-nds` with a move loses empty directories; a traceback with stdin closed; `hpcp src -d out -fl L` copies nothing and exits 0.
- **From the Mac, left by 10.07** (2026-12-26, 10.05 the same, not asked): an exclude typed with an `é` does not hold for a name that the disk keeps in the other Unicode form, so a removal takes that file (as with the Mac's own rsync; a sentence in README); a rerun writes links and quarantined files again each time, and gives the copy of a file that macOS has compressed (its own, in /etc) the flags anew (README's line on reruns and change times says more than holds for such files). State: not started.
- **From the test machines, left by 10.07** (2026-12-26, 10.05 the same, not asked): a mirror leaves an extra FIFO in the destination, with a note; a label that SELinux has on a link, set by hand, is not copied, where `cp -a` copies it. State: not started.
- **A root run's rerun onto an NFS export that maps root** (new with 10.06, 2026-12-25, not asked): it copies no data, but sets the modes and makes the links anew each time, as the owner cannot be kept and they never look finished. State: to be looked at again; the row of 10.07 that held it does not say whether it was built.
- **Small files against 10.05** (2026-12-26, not asked): 10.05 makes a first copy of 10,000 files of 1 KiB in about 0.88 of 10.07's time on a busy host. What is left is the thread that multiCMD 1.85 gives each command: an option of multiCMD 1.86 (a row there), then hpcp's pool workers use it. State: waits for multiCMD 1.86.

