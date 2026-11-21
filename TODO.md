# Publication

All publishable commit author/committer and archive tagger identities have been normalized to `HosseinOutward <hossenmsignin@gmail.com>`. Historical source links have been updated to the rewritten commit IDs. Original trees, messages, dates and mapped parent order were verified for all 1,223 original commits.

Publication is waiting for project-scoped GitHub authentication:

```bash
.venv/bin/python .git/publication/authenticate.py
```

Rewriting already published identities requires an explicit force-with-lease push, using the reviewed remote tips saved in `.git/publication/reviewed-remote-refs.txt`. Do not use an unconditional force push. Publish `master` and the four archive tags, and retire only the four reviewed, integrated remote branches. The verified recovery bundle is `.git/publication/before-identity-rewrite.bundle`.

Shared Git and SSH settings were not modified. The project-local Git identity now uses the owner's name/email, preventing accidental reuse of the shared machine identity.
