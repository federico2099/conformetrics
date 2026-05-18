# Publishing `conformetrics` on GitHub

This is a one-time walkthrough to get the project from your laptop onto
GitHub, set up so that **you** can commit and push changes from your
machine, and **others** can `pip install` it.

The whole thing takes about 10 minutes. You only need to do steps 1–6
once; from then on you just `git add`, `git commit`, `git push`.

---

## 0. Prerequisites

* `git` installed (`git --version` should print 2.x).
* A GitHub account.
* Either authenticate via **HTTPS + a Personal Access Token (PAT)** or
  **SSH key**. SSH is recommended for daily use; PAT is simpler the
  first time. Both are covered below.

---

## 1. Make sure the project is clean

Open a terminal and `cd` into the project folder (the one containing
`pyproject.toml`):

```bash
cd path/to/conformetrics
ls
# pyproject.toml  README.md  DOCUMENTATION.md  CHANGELOG.md  LICENSE
# CONTRIBUTING.md  conformetrics/  examples/  tests/  .gitignore
```

Run the tests one last time to confirm everything still works on your
machine:

```bash
pip install -e ".[dev]"
pytest -q
```

---

## 2. Initialise the local git repository

```bash
git init -b main
git add .
git status        # sanity-check — make sure no junk files are staged
git commit -m "Initial commit: conformetrics 0.1.0"
```

The `.gitignore` we ship already excludes `__pycache__/`, `*.egg-info/`,
the example output PNGs/HTML/CSV the pipeline regenerates, and CREST
scratch files, so `git status` should look tidy.

Tell git who you are *for this project* if you haven't set it globally:

```bash
git config user.name  "Fede Hernandez"
git config user.email "f.hernandez@qmul.ac.uk"
```

---

## 3. Create the empty GitHub repository

You can do this two ways. Pick **one**.

### Option A — GitHub website (no extra tools)

1. Go to <https://github.com/new>.
2. **Repository name**: `conformetrics`.
3. **Description**: *Compare RDKit and CREST conformer ensembles.*
4. **Public** (so others can `pip install` it) or **Private** if you'd
   rather restrict access.
5. **Do NOT** check "Add a README", "Add .gitignore" or "Choose a
   license" — we already have those locally.
6. Click **Create repository**.

GitHub will show you a *"…or push an existing repository from the
command line"* snippet. Use the commands from step 4 below (they're the
same).

### Option B — GitHub CLI (`gh`), one-liner

```bash
# install once, then:
gh auth login                   # browser-based, takes 30 s
gh repo create conformetrics --public --source . --remote origin --push
```

Skip to step 5 if you used this option.

---

## 4. Connect your local repo to GitHub and push

Replace `<your-username>` with your actual GitHub username.

```bash
git remote add origin https://github.com/<your-username>/conformetrics.git
git branch -M main
git push -u origin main
```

The first `git push` will ask for credentials.

* **HTTPS + PAT (easiest first time):** GitHub disabled password
  authentication in 2021. Generate a *Personal Access Token* at
  <https://github.com/settings/tokens?type=beta> (give it "Contents:
  read/write" on this single repo, expiry of your choice), then paste
  the token when git prompts for "password". On macOS the token is
  stored in the Keychain by default; on Linux install
  `git-credential-libsecret` (or use SSH).
* **SSH (recommended for daily use):** generate a key with
  `ssh-keygen -t ed25519 -C "your-email"`, add the *public* key
  (`~/.ssh/id_ed25519.pub`) to
  <https://github.com/settings/keys>, then change the remote URL:
  ```bash
  git remote set-url origin git@github.com:<your-username>/conformetrics.git
  git push -u origin main
  ```

After `git push` succeeds, refresh the GitHub repo page in your browser —
you should see all the files.

---

## 5. From now on: edit → commit → push

Everyday workflow:

```bash
# 1. make some edits
$EDITOR conformetrics/comparator.py

# 2. see what changed
git status
git diff

# 3. stage and commit
git add conformetrics/comparator.py
git commit -m "Comparator: handle ensembles with mixed n_atoms"

# 4. push to GitHub
git push
```

For larger features, branch off `main`:

```bash
git checkout -b feature/openbabel-generator
# edit, commit, push
git push -u origin feature/openbabel-generator
# then open a Pull Request on github.com to merge into main
```

To pull changes you made on a different machine:

```bash
git pull
```

### Tagging releases (matches the version in `pyproject.toml`)

```bash
git tag -a v0.1.0 -m "release 0.1.0"
git push --tags
```

Tags show up on the GitHub *Releases* page. If you tick "Create a
release from this tag" GitHub will build a downloadable .zip/.tar.gz.

---

## 6. How others install your project

Three install paths, easiest first.

### a) Directly from GitHub (no PyPI needed)

```bash
# always the latest commit on main
pip install "git+https://github.com/<your-username>/conformetrics.git"

# pin a specific release tag
pip install "git+https://github.com/<your-username>/conformetrics.git@v0.1.0"

# pin a specific commit
pip install "git+https://github.com/<your-username>/conformetrics.git@<commit-sha>"
```

After install, both the Python API and the CLI work:

```bash
python -c "import conformetrics; print(conformetrics.__version__)"
conformetrics --help
```

### b) Clone + editable install (for users who want to modify the code)

```bash
git clone https://github.com/<your-username>/conformetrics.git
cd conformetrics
pip install -e ".[dev]"
```

### c) PyPI (optional, public package index)

If you want `pip install conformetrics` (no GitHub URL) to work:

```bash
# in your project root
pip install build twine
python -m build              # creates dist/conformetrics-0.1.0.tar.gz and .whl
twine upload dist/*          # asks for your PyPI account credentials
```

You only need to do this for "release" versions; daily development can
happily live on GitHub alone.

---

## 7. Recommended one-time GitHub repo settings

On your repo page → **Settings** → **General**:

* **Default branch:** `main` ✓ (already set).
* **Features:** turn on *Issues* so people can report bugs.

On **Settings → Branches → Add branch protection rule** (only useful
once you have collaborators):

* Branch name pattern: `main`
* Require pull request reviews before merging
* Require status checks to pass before merging

Add a GitHub Actions CI to run tests on every push:

`.github/workflows/tests.yml` (create this once you want CI):

```yaml
name: tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -e ".[dev]"
      - run: pytest -q
```

(Not shipped by default to keep the repo small; add when you're ready.)

---

## 8. Things to update in the project after creating the repo

Once you have the GitHub URL, edit these two places so others land in
the right spot:

1. **`pyproject.toml`** — add a `[project.urls]` table:

   ```toml
   [project.urls]
   Homepage      = "https://github.com/<your-username>/conformetrics"
   Documentation = "https://github.com/<your-username>/conformetrics/blob/main/DOCUMENTATION.md"
   Issues        = "https://github.com/<your-username>/conformetrics/issues"
   ```

2. **`README.md`** — at the top, replace the install snippet with the
   public install command:

   ```bash
   pip install git+https://github.com/<your-username>/conformetrics.git
   ```

Then commit and push:

```bash
git add pyproject.toml README.md
git commit -m "Add GitHub URLs and public install instructions"
git push
```

That's it — you're live.
