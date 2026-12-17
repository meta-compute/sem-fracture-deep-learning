# Proposed v1.0.0 release notes

This candidate brings together the whole-image, minority-class, regional and DINOv2 experiments. It includes the original split files, run-specific results, a paper concordance, validation histories and a prediction audit. Notebook execution uses a separate working copy. See [known limitations](audit.md).

## Before tagging

1. Confirm software authorship and licensing with contributors. The inherited CC BY 4.0 notice accompanies the data. Its original scope is not explicit. Consider MIT for original software if contributors agree. No new licence has been granted. Check redistribution terms for all pretrained weights, derived checkpoints and external artwork.
2. Recover missing artifacts where available, resolve run settings and freeze an environment. Verify LFS downloads and the contents of the actual release archive. If it contains pointers, arrange separate authorized weight hosting and record checksums.
3. Review the branch, approve the final commit and update the clone instructions for the tag. Confirm creators, title, version, date, licence and related dataset identifier in the citation metadata.
4. With authorization, link GitHub to Zenodo, grant organization access as needed and enable this repository before publishing the approved GitHub release. Follow [Zenodo's release guide](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/). Inspect the archived files, metadata and issued version DOI. Record the DOI in subsequent citation updates and distinguish it from the dataset DOI.

No release or Zenodo deposit was made.
