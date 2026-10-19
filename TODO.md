# TODO

- [ ] Publish the repaired Git history and remove the three integrated experiment branches once GitHub authentication is available. This replaces published history; use the explicit leases below rather than a plain force push. Keep shared Git configuration unchanged and use temporary authentication only.

  Check that the working tree is clean and inspect the remote heads:

  ```bash
  git status --short
  git ls-remote --heads origin
  ```

  The leases record the remote heads reviewed during the repair. If any has changed, stop and review the new remote work before retrying.

  ```bash
  git push --atomic \
    --force-with-lease=refs/heads/master:16d804943409c560190e06f305a78915fdd69280 \
    --force-with-lease=refs/heads/experiment/alternating-prior-quantizer:ca976dd943c1ed7f4d38b7db8940687f04044c44 \
    --force-with-lease=refs/heads/experiment/history-storage-distortion:dee6cd66f3640a030891dc0486e042274a2d583e \
    --force-with-lease=refs/heads/experiment/sampled-s-sr:d4919767c912f96c916c549d89e224b7151084fb \
    origin master:refs/heads/master \
    :refs/heads/experiment/alternating-prior-quantizer \
    :refs/heads/experiment/history-storage-distortion \
    :refs/heads/experiment/sampled-s-sr
  git fetch --prune origin
  git status --short --branch
  git diff --exit-code master origin/master
  git ls-remote --heads origin
  ```

  Confirm `master` matches `origin/master`, the remote experiment branches are gone, and any temporary authentication has been cleared. The original history is preserved in the external recovery bundle created during the repair.
