# How the public repository gets made

Nothing here has been done. Every step that puts something online needs the account owner's yes first.

## Rules
- **Never push the working repository.** Its history holds files that must stay private: the working log, the raw
  outside-review text, the rating study's answer key, local helper files, and files with competition identifiers
  (PetID, RescuerID, photo file names). Deleting them in a later commit does not remove them from history.
- The public repository starts from the `repo-preview` folder, with a brand-new history of one commit.
- No starter photo, no starter table and no competition identifier goes public. The checks in step 2 must say so.
- Commit name: the handle **QuietGradient** with a GitHub no-reply style address. The address below is a placeholder;
  the account owner decides the real one before publishing (GitHub shows each account's own no-reply address under
  Settings, Emails).

## Steps
1. Rebuild the preview from the current working files:

       python -I src/make_repo_preview.py

2. Scan it. Both commands must end with only the reviewed, harmless hits listed in the scan notes (standard browser
   install paths, the file name `kaggle.json`, credited photographers' names) and with **0 files** holding
   competition identifiers:

       python -I src/scan_secrets.py repo-preview --terms .private-terms.txt --ids data

   `.private-terms.txt` is the private word list (real name, user name, folder names); it is not in git or the preview.
3. Look through `repo-preview` by eye: README, LICENSE (Apache 2.0), NOTICE, CREDITS.md, LICENSES.md, AI-USE-LOG.md.
4. Copy `repo-preview` to a new folder **outside** the working repository, and make the one commit there:

       git init -b main
       git add -A
       git -c user.name="QuietGradient" -c user.email="ID+QuietGradient@users.noreply.github.com" commit -m "Shelter Twin: first public version"

   (`ID+QuietGradient@users.noreply.github.com` is the placeholder: replace it with the real no-reply address.)
5. With the owner's yes: create the empty public repository on GitHub (no README, no licence, so nothing collides),
   then add it as the remote of the new folder and push that one commit.
6. After pushing, open the repository in a private browser window and check: no `results/STATUS.md`, no `site-dev`,
   no `data`, no `models`, no photos; the licence shows as Apache 2.0; the history has one commit.
7. Later updates: repeat steps 1 to 3, copy the files over the public folder, commit there. Never add the working
   repository as a remote of the public one, or the other way round.

## What the public copy cannot do by itself
It holds no data and no model. `python -I src/rebuild_all.py` rebuilds the model files and the gallery on the user's
own machine from competition data they download themselves (they must have joined the competition and accepted its
rules). The demo site that judges open is hosted separately; its gallery shows a small, credited subset of starter
photos and is not part of the repository.
