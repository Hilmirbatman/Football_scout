# Historical project material

The active study is documented in [the main README](../README.md).

- **unpacked_bundles/** preserves unique older file versions from removed ZIPs; identical files remain in their normal project locations.
- **zip_removal_2026-12-01.json** maps removed ZIP contents to their preserved files.
- **cleanup_2026-12-01.json** records folder moves and removal of verified duplicate or generated files.
- **README_*.md** preserves earlier project descriptions and run instructions as written at the time.
- **experiments/**, **notebooks/**, **panna_notebook_makers/**, **report_unused/** and **review/** contain earlier investigations and drafts.
- **old_wyscout/** contains the original data workflow and its historical inputs.

Historical documents may refer to old paths. The current Transfermarkt kits live under ../data/downloads/.
The December 1 cleanup retained source data, notebooks, results and historical experiments. It removed an extracted
submission only after verifying every file against its ZIP, along with caches and generated PDF previews.
The ZIP bundles were subsequently removed at the user's request after preserving their contents outside the archives.
One raw archive remains: old_wyscout/data/wyscout/matches.zip. Its iCloud-only contents and some extracted files could
not be read for verification, so it was retained to avoid possible data loss. The removal record lists this exception.
