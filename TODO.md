# Publication

Local consolidation is complete. GitHub publication is blocked by missing HTTPS credentials (`could not read Username for 'https://github.com'`). No remote refs were changed.

After authentication:

```bash
git fetch --prune origin
git log --oneline master..origin/master
git push origin master --follow-tags
```

Review any newly fetched commits before pushing. Published history is now an ancestor of local `master`; a history rewrite is unnecessary.

The following remote branches were reviewed and incorporated locally. After publishing, remove them only while their tips still equal the reviewed hashes, using explicit deletion leases:

```bash
git push --atomic \
  --force-with-lease=refs/heads/experiment/alternating-prior-quantizer:ca976dd943c1ed7f4d38b7db8940687f04044c44 \
  --force-with-lease=refs/heads/experiment/history-storage-distortion:dee6cd66f3640a030891dc0486e042274a2d583e \
  --force-with-lease=refs/heads/experiment/sampled-s-sr:d4919767c912f96c916c549d89e224b7151084fb \
  --force-with-lease=refs/heads/wfx-docs:a9a60c5a45095c8f444d35b70b98fe6bfe4db845 \
  origin \
  :refs/heads/experiment/alternating-prior-quantizer \
  :refs/heads/experiment/history-storage-distortion \
  :refs/heads/experiment/sampled-s-sr \
  :refs/heads/wfx-docs
git fetch --prune origin
```
