# hpcp 10.08 and 10.09: the plan (2026-12-26)

Made on 10.07; every finding was run against it but where the table says otherwise. The rows it takes in: hpcp-1008-findings.md. Split by the main session: parts A and B are 10.08, the rest is 10.09 (part S when multiCMD has what it needs).

All runs were on v10.07's hpcp.py, or on my prototypes, in containers.

**In short**
- The order of a patch is worse than the row says. A patch that renames a library `cp` loads breaks a live machine even without a stop.
- A mirror onto `/` empties the system of empty folders without a question. This is a new finding, and old in the code.
- About 296 lines can go.

## 1. The patch's order

**What 10.07 does (run)**
- **Live `/`:** a patch that brings libacl under a new version name, applied to the container's own `/`. Every copy fails, because `cp` no longer starts. The link then leads to a file that was never written, and a second run fails the same way.
- **Full `/boot`:** `vmlinuz-old` is removed, the new one is not written, and grub.cfg still names the old one. The old kernel's modules are gone too.
- **Stops:** a small machine update, stopped before each of its 61 changes.
  - The library's link leads nowhere after 43 of the stops, `sh` after 36, `ld.so` after 35.
  - The second run is refused after 42 of them (the new folders are 0700, so `-fa` is needed).

**The design (`_apply_rows`, new `_removals_that_wait` and `_apply_sections`)**

| Step | What happens | A stop here leaves |
|---|---|---|
| 1 | What makes room goes: a folder that becomes a file, a file or link that becomes a folder, a name in another case | only those names missing |
| 2 | New folders, with their own owner and mode at once | no folder shut, but for the one just made |
| 3 | Files, each by rename (a file that becomes a link, or the reverse, too: nothing is removed first) | each name old or new |
| 4 | Links one by one. A folder that becomes a link goes right before its own link | that one name missing for a moment |
| 5 | Steps 1 to 4 on every other filesystem of the patch (`/boot`, the ESP) | old and new beside each other |
| 6 | Only now every removal that made no room, on every filesystem | all of the new, part of the old |

- **Which removals wait** is worked out from the rows alone, with names folded whatever the filesystem is. So a rename in case only stays as in 10.07.
- **Step 6 is a second section over the same root.** The repair and the verify across sections that exist already cover it, so there is no new state. The two callers now share one loop.
- **Gate:** where a write or its verify fails, step 6 waits for the next run and says so in one line.
- **Links after a failed file:** a link is not switched to a name that is not there while what it replaces is.
- **Full disk:** where the patch's files need more than is free, that filesystem's removals go first, as in 10.07, with a `Note`. Run on a 24 MiB tmpfs, also with a folder that becomes a link.

**What the prototype showed**
- Live `/`: exit clean, and `cp` runs.
- Full `/boot`: old kernel and modules both stay.
- 59 stops: only `ld.so` is missing, after 3 of them (its folder becomes a link). The second run is refused after 4 (between a new folder's mkdir and chmod).
- Calls for 500 written and 200 removed files: 35,042 against 34,340.
- test_diff_image and test_disk_patch with the order alone, on 3.14 and 3.11: 529 passed, 4 failed. Those 4 pin the old behaviour: 0700 until the end, removals after a failure, and a non-root run whose verify always fails.

**For the builder:** an absolute link target in the "is it there" check must be read below the target root. The prototype reads it on the host.

## 2. The findings, by what an operator loses
Lines are in/out from the prototypes. "Read" means not run.

| # | Finding | In 10.07? How known | What is lost | Verdict | Lines | Part |
|---|---|---|---|---|---|---|
| 1 | A patch removes before it writes | yes, run | a machine that cannot start programs or boot | build | +105/-52 | A |
| 2 | NEW: `-rme` with `/` as destination (`"$DEST/"` unset): the file pass looks below `//` (hpcp.py:13800, 13804) and judges nothing, then folders go unasked | yes, run; 10.05 and 10.06 too: 730 empty folders before, 0 after, exit 0, "No extra files found" | empty folders all over the system | build (Q1) | +3 | B |
| 3 | A patch syncs its target's filesystem only | yes, run (`/boot` a stand-in mount) | `/boot` half old after a power cut | build | in 1 | A |
| 4 | A mode or owner that changes while the patch is made. The row says "alone makes verify fail": true only in that window | yes, run; for a folder too | the patch fails verify on every node | build: making stops, as README says of content | +5/-4 | A |
| 5 | A deleted folder that held a FIFO | yes, run: conflict, nothing applied | an exact clone needs `-fa`, which forces all | build | +11/-3 | A |
| 6 | `-nds` in a move loses empty folders | yes, run; a copy leaves them out too | structure, exit 0 | build | +9 | C |
| 7 | An exclude typed with `é` on a Mac | read; the row's evidence | a removal takes what was to stay | build: both sides to NFC, macOS only | about +4 | M |
| 8 | NEW: `-rme` where only folders are extra removes them unasked, with no terminal too, exit 0 | yes, run; README:630 says otherwise | empty folders of a mirror | build (Q2) | +13/-3 | B |
| 9 | Whole-second times: `-dfl`, `-cfl`, `-diff` | yes, run: a first byte that differs, 1 s and 2 s apart, unseen. The copy itself has been right since 10.06 (run) | a change that no list or patch shows | build | +14/-2 | D |
| 10 | `-si` with `-e 'tmp*'` or `-e '/tmp/*'` | yes, run with a stand-in for the mount | copies nothing, exit 0 | build: read in the image, as `-dd` and `-diff` do | +9 | D |
| 11 | A mapped root in a 0555 folder | yes, run as uid 0 without capabilities: 193 | the copy fails | build: one `access()` for such folders only | +6 | C |
| 12 | `-si` of a btrfs says nothing of its subvolumes | read; run on a test machine for 10.07 | `/home` and `/var` missing, exit 0 | build: a warning from mountinfo's root field, which can also replace the `btrfs inspect-internal` call at 12822 | about +6/-5 | D |
| 13 | `-di` and `-siff` onto an image that is there go by its name | read; run by the review of 10.07 | needs another user in that folder | build: `_attach_disk` holds the file | +13/-4 | D |
| 14 | A pattern leaves nothing of the sources | yes, run | an empty backup, exit 0 | build: one line on stderr, only where the whole run copies nothing | +2 | C |
| 15 | `hpcp src -d out -fl L` copies nothing | yes, run | the same | build: one line on stderr | +2 | C |
| 16 | Every rerun removes and makes each link anew | yes, run on plain Linux too, so not only NFS and the Mac | the link is gone for a moment; calls; folder change times | build: an equal link stays. Ends the NFS row and half of the Mac's | +10/-6 | C |
| 17 | NFS rerun sets modes anew | no: files are not touched (run, as 11). 10.07 built it | nothing | close the row with 16 | 0 | |
| 18 | stdin closed: traceback, 70 | yes, run, four ways | nothing is removed | build: as `</dev/null` | +2 | C |
| 19 | `x/src/.` in a comparison | yes, run | a false list | build | +2 | C |
| 20 | `/x/src -e /x/src/` gives an empty list | yes, run; the copy does it too, so the entry is wrong there | little | say it with 14's line, for lists too | +1 | C |
| 21 | A pattern with `..` after a link and a `*` | yes, run | leaves out more | known limitation (Q3) | 0 | |
| 22 | A mirror leaves an extra FIFO, and its folder | yes, run | nothing; each is named | known limitation (Q4) | 0 | |
| 23 | SELinux label on a link | read; run on EL8 for 10.06 | a hand-set label | build: `_label_like` in `_settle_link` | +1 | C |
| 24 | Mac: quarantine marks, flags of compressed files | read; the Mac runs | nothing | README sentence; leaving `UF_COMPRESSED` out would be about 2 lines | 0 to 2 | M |
| 25 | Small files | the row's figure | a few % | waits for multiCMD 1.86, see below | about +8 | S |
| 26 | Three places with a slash by hand; about a dozen "lies in" | yes, read; two are finding 2 | | one helper | 0 | E |
| 27 | Constants for an image's size | read, measured | | see 4 | -8 | E |

**On 25: multiCMD 1.86's brief assumes that no signal handler of the caller runs in a worker. hpcp's workers have one.** `_on_worker_start` installs `_stop`, which raises KeyboardInterrupt in the worker's main thread, inside `run_commands`. Without the extra thread it can land in Popen again and leave a `cp` behind. What hpcp needs:
- a way to run one command on the calling thread;
- a `kill_all()` that a signal handler may call on that same thread while the call runs, with the call then returning at once.

hpcp would then only record the stop, call it, and raise after the call. If 1.86 cannot give this, leave the price as it is.

## 3. The parts, in order
Each part is a branch, each bullet a commit. A goes first, B before E, and C and D can be built side by side.

**A. Patch**
- The order. Tests: the stop at every change, `/boot` that cannot be written, a full tmpfs, a failed library, every kind of type change.
- Sync of each filesystem written (a test in test_imaging moves with it).
- FIFO.
- Making stops for metadata, in root runs only: a non-root copy never has the owner.
- Texts: README:577 to 583 (the 0700 paragraph goes), README:600, the docstring of `apply_patch_tree`, a lesson.
- Four tests of the order and about seven of the payload check change.

**B. `-rme`**
- `/` is refused, 241, nothing copied.
- One question for folders too, with `-do` as well.
- Texts: README:630, `--help`. Three tests expect exit 0 without a terminal.

**C. The copy**
- Links kept on a rerun; `-nds` folders; 0555 for a mapped root; the two notes; stdin; `x/src/.`; the label.
- Texts: help of `-nds`, README:52 and 642, limitations (the read-only folder entry goes, C1500's gets the note). test_1001 pins stdin as None.

**D. Images and comparisons**
- Whole seconds; `-si` patterns; the btrfs warning; the held image.
- Texts: four deferred entries go. The test stubs of `create_loop_device` and `_attach_disk` need `held`.

**E. What goes:** section 4.

**M. Mac:** NFC, the README sentence.

**S. Small files:** when multiCMD 1.86 is there.

**Needs a VM or the Mac**
- A: `-siff` onto a real disk and a live `/boot`, CentOS 7 on 3.11.
- D: loop devices, a btrfs image.
- C: an NFS export with `root_squash` (11, 16), EL8 with SELinux (23).
- E: images between 300 MiB and 1.3 GiB with mke2fs 1.47.
- M: the Mac.

## 4. What goes
A version that only removes was made and run: 18,757 lines become 18,461.
- **The second copy loop:** `copy_file_list_parallel` with `copy_files_bulk`, `copy_files_parallel`, `copy_files_serial` and `sync_directory_metadata_bulk`. The batch forms do the same. A patch's payload then also gets 10.06's check that a file is read from where it was listed.
- **`get_fs_type_from_path`:** only tests use it.
- **An unreachable branch** of `-dd` (the review of 10.07 found it).
- **48 lines of code in comments.**
- **`_XFS_OWN`:** an image becomes an xfs from 1.3 GiB on, not 300 MiB.
  - By `dumpe2fs` (mke2fs 1.42.9), an ext4 of the planned size has 41 to 58 MiB to spare for 100 MiB to 1.2 GiB of large files, and more for small ones.
  - "One generous margin" I would not take: images and patches are shipped, and scp sends the holes.
- **"Lies in":** 17 places use one helper. This saves no lines, but leaves one rule. The refusal in B must be in first: with the helper alone, `-d / -rme -rf` would really empty the system.

**Whole suite on all three diffs together** (3.14, not root, 8 parts): 4,364 passed, 594 skipped, 42 failed. all 42 were looked at: a name that is gone, a test stub's signature, or behaviour changed on purpose.
On 3.6 with the first two diffs (test_diff_image and test_1006_images): 370 passed, 10 failed, for the same reasons.

## 5. Questions

**Q1. `-rme` with `/` as the destination.**
- Sees: finding 2. README:630 says `/` "is mirrored like any other", which was never true for files.
- Way out today: `-d "${DEST:?}/"`.
- (a) Refuse it, 241, nothing copied, as `-rm /` and a move of `/` are (recommended).
- (b) Make README true: files too. With `-rf`, an unset variable then empties the machine.

**Q2. `-rme` without `-rf` where only empty folders are extra.**
- Sees: they go unasked, exit 0, also from cron.
- (a) Ask, and with no terminal remove nothing and end 147, as for files and as README says (recommended). A nightly run that ended 0 can then end 147.
- (b) Leave it and correct README.

**Q3. An exclude with a `..` after a link and a `*`** (`/x/l/../*.tmp`).
- Sees: files are left out by both readings, so a copy can lack some.
- Way out: write the path without `..`.
- Why: a source and a destination read such a `..` differently, and the pattern does not say which it means. Revisit when somebody loses a copy by it.
- (a) Known limitation (recommended). (b) Build a rule for each side.

**Q4. An extra FIFO, socket or node in a mirror.**
- Sees: it stays, with its folder, named in a line, exit 0.
- Way out: `rm` it.
- Why: hpcp copies none in a tree, so it cannot tell an extra one without listing them on both sides. Revisit when somebody needs it.
- (a) Known limitation (recommended). (b) Remove those the source lacks.

## 6. The rest

**Not checked**
- Real mounts, loop devices, btrfs, NFS, SELinux, the Mac, a real signal during an apply (raised in the process).
- The held image (13) ran only under test stubs. 7, 12, 23, 24 and 25 have no prototype.
- The third diff on 3.6 and 3.11; mke2fs 1.47.
- A payload that is sparse is counted by its size, so its patch falls back to removing first.

**Calls to confirm**
1. A patch with one failed row now leaves the removals that can wait. 10.07 made them.
2. A folder whose mode the patch changes, and that loses an entry in step 6, has the time of the run.
3. `-nds` copies, not only moves, now make empty folders.
4. With `-si`, `-e /home/x` now means the image's `/home/x`.
5. Images from 300 MiB to 1.3 GiB become ext4, which holds only a few KiB of xattrs a file (by memory).

