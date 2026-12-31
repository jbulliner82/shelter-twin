# Browser, phone-size, connection, keyboard and screen-reader checks (2026-12-31)

Run by `src/browser_matrix.py` with Playwright 1.66.1 and its own browser builds: Chromium 161.0.8219.4,
Firefox 162.0.1 and WebKit 27.2 (the engine inside Safari; this is the Windows build, not Safari itself).
Accessibility rules: axe-core 4.14.1 (WCAG 2.0 and 2.1, levels A and AA, plus its best-practice rules).
Visitor photo: an Open Images dog photo (CC BY 2.0, credited in CREDITS.md); not-a-pet photo: an Open Images
photo of a control panel. Full results: `results/browser_matrix.json`.

## Result: 261 of 261 checks pass after the fixes below

| What was run | Chromium, laptop 1366 x 768 | Firefox, laptop | WebKit, laptop | Chromium as a Pixel 7 (emulated) | WebKit as an iPhone 15 (emulated) |
|---|---|---|---|---|---|
| Whole flow: photo through the real file field, 6 animals, your-photo tile, checkout, pretend payment, twin card drawn and saved, Share answers, ledger refund and reset, rescuer screen confirms and rejects, visitor page reflects it, pet check and "Use it anyway", non-picture refused, repeat visit, requests, script errors | 23 of 23 | 23 of 23 | 23 of 23 | 23 of 23 | 23 of 23 |
| Model download broken off part-way (once, then again and again) | 5 of 5 | 5 of 5 | 5 of 5 | not run | not run |
| Slow connection (250 KB a second per connection, 0.2 s delay per request) | 3 of 3 | 3 of 3 | 3 of 3 | not run | not run |
| Keyboard only (no mouse) | 14 of 14 | 14 of 14 | 14 of 14 | not run | not run |
| Screen-reader basics: axe-core on five screens, plus names, headings, language, live regions, target sizes | 16 of 16 | 16 of 16 | 16 of 16 | 16 of 16 | 16 of 16 |

- **Same answer in every engine.** The same six animals are shown in all five set-ups. Firefox and WebKit swap the
  second and third closest (their picture-shrinking differs slightly): the photo's embedding has cosine 0.995 with
  Chromium's in both.
- **Slow connection:** 93 seconds from choosing the photo to six animals in each engine; the bar counted every
  megabyte from 0 to 37 with the line "Getting the matching model ready".
- **Interrupted download:** the server cut the model file after 6.0 MB. The page asked for the rest from byte
  6,000,000 (WebKit from 5,850,000, what it had received) and finished without the visitor doing anything. When the
  connection kept dropping, the page stopped after four tries and said "Could not download the matching model.
  Check your connection and choose the photo again."; choosing the photo again then worked without a reload.
- **Repeat visit:** 0 bytes of model or runtime fetched again in all five set-ups (service worker).
- **Requests:** 44 to 53 per whole-flow session (it loads the page three times and the rescuer screen once), all GET,
  none with a body, none to another site.
- **Share button:** Firefox and WebKit builds say "This browser cannot share pictures directly. The link is copied;
  save the card and attach it." Headless Chromium refuses clipboard use and says "Not shared." A phone's real share
  sheet cannot be reached from here.
- **axe-core:** no violations on the start page, results, open checkout, twin card with ledger, or rescuer screen
  (34, 42, 21, 47 and 42 rules passed). Two items it could not decide by itself and left for a person: the contrast
  of the two small labels drawn over photos ("Your photo", "Closest look-alike"; dark text on a near-white pill).

## What the first run found (Chromium only, before any fix): 72 of 94

| Fault | Where | Fix |
|---|---|---|
| A dropped connection during the 22 MB model download left the page stuck with the raw text "network error" and a half-filled bar | all sizes | `site/app.js` `download()`: keeps what arrived, asks for the rest with a Range request, up to 3 more tries; then a plain message; the next photo choice starts fresh |
| The rescuer screen was wider than a phone screen (540 px of content on a 412 px screen); buttons could not be tapped | phones | `site/style.css`: under 560 px each care line is a block of its own |
| The old sideways-scroll check could not see that fault: on a phone the browser silently widens the page | the test itself | the check now compares against the device's own width |
| The ledger table then showed the same fault at phone size (117 to 136 px too wide) once the check could see it | phones | the hidden column heading that stuck out was replaced by a visible "Refund" heading; the table scrolls inside its own box |
| Keyboard: no focus ring on the photo box when the hidden file field had focus | all | `#file:focus + .drop` outline |
| Keyboard: focus was lost after "Pretend to pay" (the pressed button disappears), after "Make my twin card", and after a rescuer's Confirm (the table is redrawn) | all | focus moves to the next button, to "Save the card", and back to the same line |
| The ledger's refund column had an empty heading (axe-core "empty-table-header"); Refund buttons were all named just "Refund" | all | heading text; each button named "Refund <item> for <animal>" |
| Two links were under 24 px tall | all | padding |

Firefox and WebKit were first run after these fixes, so there is no "before" count for them. Their first runs
found one more thing each time the check was tightened (the ledger width on phones) and one timing fault in the
test, not the page (WebKit scrolls a focused control into view a moment later than the others).

## Keyboard path that is tested
Tab to the photo field (focus ring on the box) → Space opens the file chooser → six animals → Tab reaches the first
Sponsor button, stops in reading order, every stop ringed and scrolled into view → Enter opens the checkout with
focus inside → Escape closes it and focus returns to the same button → Enter, Tab to "Pretend to pay", Enter →
focus moves to "Make my twin card" → Enter → focus lands on "Save the card". Rescuer screen: Tab to the animal
number, type, Enter, Tab to Confirm, Enter; focus stays on that line.

## Not tested
- Real Safari on a Mac or iPhone, and real Chrome on an Android phone. The phones here are emulated: screen size,
  touch and user agent, on this PC's processor. **Speed and memory on a real phone are unmeasured**, and the 22 MB
  model plus 15 MB runtime is the part most likely to hurt there.
- A real screen reader (NVDA, VoiceOver, TalkBack). axe-core and the checks above find missing names and structure;
  they do not tell whether the page is pleasant to listen to.
- The phone's own share sheet; old browser versions; tablets; a host that compresses files (resuming a broken
  download against a compressing host is untested).
- The slow-connection and interrupted-download runs were done at laptop size only.

## To run again
    pip install -r requirements-browser-tests.txt
    python -m playwright install chromium firefox webkit
    npm pack axe-core && tar -xzf axe-core-*.tgz package/axe.min.js      (then set AXE_JS to that file)
    python -I src/browser_matrix.py PET.jpg NOT_A_PET.jpg --only chromium --skip slow --out a.json   (one engine per run keeps each under ten minutes)
    python -I src/browser_matrix.py x y --merge a.json b.json c.json d.json
