# hpcp: progress

Open work lives here and nowhere else (RULES, "Long work: the progress file"). Edit rows in place, in the commit that changes the work.

State at 2026-12-24: v10.05 is the latest release (2026-12-14), pinned by cas-toolbox 2026.52.1. 10.06 comes from the rows below.

## Goal
- 2026-11-09: "what I want to achieve is just as fast as possible, trust the user, trust the system. report the error if there is some hardware error instead of slowing down regular operations just for the 0.01% chance" (the user, on the 9.86 redesign; the short form "just as fast as possible, trust the user, trust the system" is quoted in docs/limitations.md, "A move's directory fsyncs go by path"). It decides what a guard may cost in a regular run.
- 2026-11-05: "please do not ask me about features you think should defer to next version anymore. instead, note them down and after getting the current version done, start the next version right away. only ask me to approve things that are going into limitations that we do not have plans to fix it any time soon." (the user; why 9.94 is the plan for every deferred entry)
- 2026-11-05, for every cas tool: "we improve the cas scripts iteratively. feel free to add scope / tasks if when doing some work, you noticed some other thing that can be improved with cas scripts." (the user; no goal for this repo alone is written in the repo)

## Open work

### hpcp 10.06 and 10.07 (after 10.05; 10.06 brings what the review of the whole tool finds, 10.07 the rest)
- **A second `-dd` onto the same disk or image fails for xfs and btrfs:** `mkfs.xfs` and `mkfs.btrfs` refuse a partition that holds a filesystem already, as `-dd` calls them without `-f`; the old filesystem is then mounted and copied over, its old files stay, and the run ends with exit code 187 (read in the code and in the tools' sources, not run yet). `-di` gives `mkfs.xfs` its `-f` already, and `-dd` has said by then that all data on the destination will be lost. State: built for 10.07 (feat/1007, be29190, 2026-12-25; the old filesystem is erased before the new one is made); its reviews wait for 10.06. From: the look at the btrfs row, 2026-12-24, not asked.
- **What `-dd` mirrors of a btrfs filesystem is turned down by older tools:** btrfs-progs 4.9 (CentOS 7) has no `--csum`, so nothing is mirrored there; 5.4 to 6.5.1 refuse the names of features they do not know, so the feature set is lost. State: built with it: only options that the local tool knows are passed. From: the same look, not asked.
- **btrfs subvolumes are not carried by `-dd`, and some may be left out without a word:** they arrive as plain directories, so a root filesystem that is started by `subvol=` does not boot; where the default subvolume is not the top one, the others are missing with exit code 0. README says nothing of it. openSUSE is so from its installation on, so `/home` and `/var` are missing on a clone of it. State: designed (2026-12-24): the source is mounted at its top, the subvolumes are made on the clone, the same one is the default, the read-only ones are read-only; built for 10.07 (each snapshot is copied out in full: question Q9, decided 2026-12-25); run on clones of openSUSE's and Fedora's layouts, no clone was booted. From: the same look, not asked.
- **`-dd` does not mirror btrfs data and metadata profiles (`single`, `dup`, `raid*`).** State: looked at from the top (2026-12-24): a known limitation (question Q7, decided 2026-12-25), written with 10.07. What a source has beside the default is mostly an old default of the tool (metadata `single` on an SSD before btrfs-progs 5.15), which upstream has replaced by `dup`; `btrfs balance` changes it on the mounted copy; and it can be read without a mount, against what the spec says. From: the non-goals of docs/superpowers/specs/2026-09-08-dd-fs-param-mirroring-design.md.
- **What a new reading of docs/limitations.md and a review of the whole tool bring.** State: the entries are read (2026-12-24): six of the 53 end with a small change (two of them can delete files that they should not: question Q8, decided 2026-12-25: all are built), eight more were no longer true in part, 24 can be told as 8; built for 10.07 (2026-12-25; 53 entries are 33). What the review of the whole tool brings is built as 10.06 (feat/1006m) and was reviewed in three parts (2026-12-25), each mend in; the whole suites passed on 3.14, 3.11 and 3.6; left: a question that is the user's (built as recommended), the runs as root, on CentOS 7 and EL8 and on the Mac, the embedded multiCMD 1.85, one more look, and the release. With it hpcp expands nothing in its arguments any more: a source or destination is the path that it names, patterns are the shell's (the user's pick, 2026-12-25, "Expand nothing (Recommended)"). From: chief's order of 2026-12-24.
- **Three small ones:** `Total files discovered:` always says 0 in the default mode; `hpcp . -fl S` stores no `./` line, so a comparison shows a false `Added ./`; README says that `-b` changes what `-rm` does, and it does not. State: built for 10.07. From: the reading of the entries, 2026-12-24, not asked.

- **What the reviews of 10.06 leave to 10.07** (2026-12-25, not asked; each has a deferred entry in docs/limitations.md from 10.06 on): asking which file a device holds before an image is made as root in a folder that others can write in (about 20 lines; chief's decision C1357: a deferral, no limitation); `-e 'tmp*'` with `-si` or `-dd` copies nothing; `hpcp / -di x.img -rme -rf` removes no extras; `-fl LIST -e ./src/s` still lists `src/s`; a `-co` move can lose a source that is written again with the same size. State: not started; before the reviews of feat/1007.

### hpcp 10.08 (after 10.07)
- **What a second reading of the whole code found** (2026-12-25; some of it run by its reader, each is run again first; what can lose files is in 10.06, what concerns `-dd` in 10.07). State: not started. From: the user, 2026-12-25, typed to chief: "for the reviews and unfinished works, I think we should still finish them."
  - First, a design: a patch makes all its removals before it writes anything, so on `-d /` a library that is replaced is missing for a while, and a stop there leaves a machine that nobody can log in to. Every removal that makes no room for something goes behind the writes.
  - A patch syncs only the target's own file system, not `/boot` or the EFI partition; a change of mode or owner alone makes the verify fail on every machine; a deleted directory that held a FIFO is a conflict on an exact clone.
  - On a file system with whole seconds a file that is written again one or two seconds after its copy counts as unchanged.
  - `-nds` with a move loses empty directories; a traceback with stdin closed; `hpcp src -d out -fl L` copies nothing and exits 0.

### Standing rows
- **Deferred work** is in `docs/limitations.md` (entries of kind "deferred"); each names when it is revisited. Now (2026-12-04): none (10.03 and 10.04 settled the three 10.02 left). The four that waited on Q1 to Q4 are known limitations since 2026-11-24 (chief's decisions C225 to C228). Five deferrals had slipped five or six times since the 9.88 plan; the 9.97 design check (2026-11-23) made one a build (released in 9.97) and four questions for you (Q1 to Q4): the macOS copy check on network mounts (no NFS or SMB mount on the Mac to measure), the `-siff` apply (a door that follows a link inside the target once), a move's directory fsyncs (measure the pool form first), the rest of Linux without /proc (no non-following chmod before kernel 6.6), and the read route. None is dropped without the user's word.
- **Known limitations** (kind "known limitation", each with its Approved line) are not open work.

## Standing decisions
The user's rulings on how the cas repos are worked, one line each; a line changes only on the user's word. The cas monorepo's CLAUDE.md holds the same list, with how to reach the test machines.
- Deferrals (2026-11-05): "please do not ask me about features you think should defer to next version anymore. instead, note them down and after getting the current version done, start the next version right away. only ask me to approve things that are going into limitations that we do not have plans to fix it any time soon."
- The release gate (2026-11-09): "releasing a new version gate is only if it does not make an existing issue worse. even if the fix does not completely resolve the problem, if it makes the result more tolerable, we shall not gate it for release because there are still issues."
- Review before upload (2026-10-18): "commit and push is fine but when packaging, please follow the rule that need a code review before uvpack / upload to pypi".
- A test that passed only on a rerun (2026-11-06, "Green with a warning (Recommended)"): CI stays green with a warning, and "Before any upload, every such test still needs a written cause either way."
- Release pushes (2026-11-10, "Release OK covers it (Recommended)"): an OK for a release covers its push of main, the version tag and the GitHub release.
- Tests (2026-11-12, "Core per release, full at roll-up (Recommended)"): CI's own command on Python 3.14 and 3.11 in Docker before each release; the full gate (every Python in CI, macOS, EL7 on Python 3.11) before a Monday roll-up pin moves.
- CentOS 7 (2026-11-04): "for centos 7, which is already EOL, we only target all the last packages released for it. this also includes EPEL which is also in archive right now."
- EL8 (2026-11-05): "yes rocky 8 it is. let's also only test on them when you think test on real kernel is needed."
- macOS (2026-11-11): tests run on the user's own always-on Mac, as a standard user made for them, never with sudo.
- Issue comments (2026-12-03, the user's pick in chief's dialog, "Yes, on these repos (Recommended)", whose text read "cas comments on and closes issues on your own cas repos: findings and fix versions only, no private detail. If auto mode refuses a comment, it still comes to you."): the main session comments on and closes issues here itself; a refused comment is not retried.

## Questions waiting for the user
- Decided and answered questions, and the Calls to confirm of older releases, are in docs/progress/questions-decided.md (moved there word for word on 2026-12-25).

## Closed
- Closed rows, one line each, newest first: docs/progress-closed.md.
