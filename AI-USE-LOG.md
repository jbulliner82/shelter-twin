# AI use log: PetFinder.my - AI Fur Good

How AI tools were used in this contest entry so far. Kept so the answer is ready and true when asked.
The host's FAQ allows AI coding assistants by name (Claude, Codex) and says assistants may process the starter data
(as recorded in RULES\petfinder-ai-fur-good.md).

## People
- The entrant: joined the contest and accepted its rules on Kaggle; said yes to using their Kaggle key to download the data and
  to downloading other needed files; has the last word on anything published, sent or spent. Nothing has been published.

## Claude (Anthropic), 2026-12-27 to 2026-12-28
Two Claude roles worked on this: a coordinator thread (plans, rules reading, decisions, prices) and a build thread on
the entrant's PC (all code and measurements). Claude wrote every line of code, every document and every number in this folder.

| Round | What Claude did |
|---|---|
| Setup | Made the folder, checked the Python tools, downloaded the 3.5 GB starter data with the Kaggle tool. |
| 1 | Data profile; found 2,100 Pawpularity photos that are copies of adoption photos; rescuer-grouped folds; LightGBM wait-time baseline. |
| 2 | Duplicate-aware folds; licence table; compared five small image models on a find-the-same-animal test; ONNX and 8-bit exports. |
| 3 | "Different background" subset; a linear head on frozen embeddings; wait-time model with photo features; first working site; headless browser parity test. |
| 4 | Visitor-style test with Oxford-IIIT Pet photos; found the same-animal head made look-alikes worse and removed it; pet check and species guess trained with Open Images photos; fine-tune script; notebook; screenshots. |
| 5 | Defined the look-alike score; attribute head (kept and shipped); fine-tune script rewritten for the look-alike goal with a keep rule; exposure ("fairness") check of the ranking. |
| 6 | Simulated sponsorship with a ledger, twin card, abuse checks, add-on mode, cost sheet, README and payment and safeguard documents. |
| 7 | Service worker and download progress; size table; distillation script; ChatGPT judge review run and answered; fixes from that review. |

- Claude saw the starter data: table rows, summary statistics and a small number of photos (in screenshots of the
  site and of the twin card).
- Claude looked at screenshots it took itself to check the page.
- The coordinator thread read the contest pages and the two price sources; the build thread did not.
- No model has been trained on a graphics card yet. Everything so far ran on the processor.

## ChatGPT (OpenAI), through Codex on the entrant's PC, signed in to the entrant's ChatGPT account, read-only, no API key
| Date | What it was given | What it did | Where |
|---|---|---|---|
| 2026-12-27 | (coordinator thread) contest ideas | Idea review, before this build thread started. Not seen by the build thread. | kept outside this repository |
| 2026-12-28 | The rules summary, README, PAYMENTS, SAFEGUARDS, COSTS, STATUS and a description of the site flow, as text (66 KB). No photos, no data files, no code. | Acted as five hostile judges: grades per rubric line (51.25 of 100 as the entry stood), three changes, data-leak hunt, weak testing, rules risks, video advice. One call, model gpt-6.3-astra, 37,271 tokens. It ran no commands and saw no files. | results\reviews\chatgpt-judge-2026-12-28.md (unedited), answered point by point in results\reviews\claude-answer-2026-12-28.md (both kept with the project's working files, not in the public repository) |
| 2026-12-29 | Site flow, rules summary, README, write-up draft, video script, PAYMENTS, SAFEGUARDS, COSTS, the latest part of STATUS, its first review's headings and the answer to it, as text (89 KB). No photos, no data files, no code. | Second review as five hostile judges: grades (58.75 of 100 as the entry stood), what is fixed, changes that need no outside people, new problems, weak sentences in the write-up, the video script second by second. One call, model gpt-6.3-astra, 46,475 tokens. It ran no commands and saw no files. | results\reviews\chatgpt-judge-2026-12-29.md (unedited), answered in results\reviews\claude-answer-2026-12-29.md |

- ChatGPT wrote no code and no text that is in the site, the documents or the notebook.
- Changes made because of its second review (all written by Claude): the write-up sentences it showed were unsupported; "highest chance of still waiting after 100 days" for "wait longest"; the video script cut from 424 to 345 words with no claim that an animal is waiting today; a sensitivity test of the rescuer-count feature; the funds range by item.
- Changes made because of its first review (all written by Claude): refund stays pending until confirmed; simulation notice
  on the twin card; alternating card order; end-to-end numbers for the shipped system; narrower privacy and pet-check
  claims; "estimated from the listing record" on each card; the corrected statement about the "locked" photos.

- 2026-12-31 (round 19): Claude wrote the browser test matrix, found and fixed the page faults it showed, ran the
  best-photo test, and looked up the published benchmarks (a second Claude helper read the web pages; the main
  figures were then re-read on the publishers' pages; figures read only by the helper are marked in docs/BENCHMARKS.md).
  No competition data, photo or code left this PC for that. Not reviewed by ChatGPT.

## Other AI models in the product (not assistants)
- DINOv2 ViT-S/14 (Meta AI Research, Apache 2.0) is the image model in the site.
- Four other pretrained models were compared in round 2 and dropped (see LICENSES.md).
| 2026-12-31 | Round 20: shareable rating study from Open Images test photos, page, importer, GitHub Pages | Claude wrote and tested all of it; photos checked by eye on contact sheets | not reviewed by ChatGPT |
| 2026-12-31 | Final write-up and video script: hostile review | ChatGPT (codex exec, read-only, text on stdin, API key removed) listed 12 points; Claude accepted 6 (stale 211/246 numbers in the script, no-voice wording, "guessed species", "not adopted within 100 days", breed caveat in the script, title no longer says animals are waiting now) and answered the rest in STATUS.md | reviews\petfinder-final\review.txt |
