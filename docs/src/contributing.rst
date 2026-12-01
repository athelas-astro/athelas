.. _Catch2: https://github.com/catchorg/Catch2
.. _singularity-eos: https://lanl.github.io/singularity-eos
.. _cc: https://www.conventionalcommits.org/en/v1.0.0/
.. _git-cliff: https://git-cliff.org/
.. _semver: https://semver.org/

Contributing
=============================

Thank you for your interest in contributing to ``Athelas``! 
This document provides current guidelines and information for contributors. 
As a general rule, these are not not set in stone but subject to possible 
change, dicussion, and revision.

Overview
--------

To contribute to ``athelas``, feel free to submit a pull
request or open an issue.

1. Create a new fork or branch off of ``main`` where your changes can be made.
2. When ready, create a pull request, describe what you've done
   and ensure the branch has no conflicts.
3. At least one Maintainer will review the PR.
4. Once comments/feedback is addressed, the PR will be merged into the
   main branch. User-facing changes are collected automatically from the
   commit history for the next release.
5. At present, Releases (with a git version tag) for the ``main`` branch
   of ``athelas`` will occur at a 6 to 12 month cadence or following
   implementation of a major enhancement or capability to the code base.

Branching Strategy
``````````````````
* Create feature branches from the main development branch.
* To keep things orderly, contributors are encouraged to create branches 
  starting with their username or initials followed by a "/" and ending 
  with a brief description, e.g., ``blb/implicit_transport``.
* Keep branches focused on a single feature or fix.

Please try to keep PRs small and targeted, as this makes the reviewing 
process simpler, faster, and helps avoid things slipping into the codebase 
that we otherwise might not want.

Even if your PR is not ready you may feel free to open a draft PR marked with 
"[WIP]" in the title. These are not merged until [WIP] is removed and can be 
convenient as GitHub's tests will launch even on the draft PR.

Commit Messages
````````````````

The commit that lands on ``main`` must use the `Conventional Commits <cc_>`_
format. In particular, use a Conventional Commit title for pull requests that
will be squash-merged:

.. code-block:: text

   type(optional-scope): short description

The changelog publishes the following user-facing types:

* ``feat``: new features
* ``fix``: bug fixes
* ``perf``: performance improvements
* ``docs``: documentation changes
* ``refactor``: code changes that neither add a feature nor fix a bug

The types ``test``, ``style``, ``chore``, ``build``, and ``ci`` are valid for
internal work but are omitted from release notes. Scopes are optional; for
example, ``fix(eos): handle the energy floor``. Mark a breaking change with
``!`` before the colon and explain it in a ``BREAKING CHANGE:`` footer:

.. code-block:: text

   feat(io)!: replace the checkpoint layout

   BREAKING CHANGE: Checkpoints written by earlier releases cannot be read.

Pull request protocol
----------------------

.. note::

   All code review will be conducted by humans and not by agentic AI.

When submitting a pull request, there is a default template that is automatically
populated. The pull request should sufficiently summarize all changes.
As necessary, tests should be added for new features of bugs fixed.

Before a pull request will be merged, the code should be formatted. We
use clang-format for this, pinned to version 20.1.0.
The script ``scripts/bash/format.sh`` will apply ``clang-format``
to C++ source files in the repository as well as ``ruff`` to python files, if available.
The script takes three CLI arguments
that may be useful, ``CFM``, which can be set to the path for your
clang-format binary, ``PFM`` which can point to ``ruff``, 
and ``VERBOSE``, which if set to ``1`` adds useful output. For example:

.. code-block:: bash

    CFM=clang-format VERBOSE=1 ./scripts/bash/format.sh

In order for a pull request to merge, we require:

- Provide a thorough summary of changes, especially if they are breaking changes
  or new features.
- Obey style guidleines (format with ``clang-format`` and pass the necessary test)
- Pass the existing test suite
- Have at least one approval from a Maintainer
- If applicable:

  - Write new tests for new features or bugs
  - Include or update documentation.

Versioning and Releases
-----------------------

Athelas uses `Semantic Versioning <semver_>`_.
Release notes are generated with `git-cliff <git-cliff_>`_. Contributors do
not edit ``CHANGELOG.md`` for individual pull requests.

.. note::

   The versioning and release workflow is manual. It is not expected to be 
   a large burden, but in the future the process may be partially automated.

Release preparation
```````````````````

This workflow prepares a stable release. It does not currently define release
candidate tags such as ``-rc.1``.

1. Start from an up-to-date ``main`` with no unrelated changes. Inspect the
   changes since the latest release, choose the new version, and create a
   dedicated release branch:

   .. code-block:: bash

      git switch main
      git pull --ff-only
      git status --short
      git log "$(git describe --tags --abbrev=0)"..HEAD --oneline
      release_version=0.11.0
      previous_version=0.10.0
      release_branch="blb/release-v${release_version}"
      git switch -c "${release_branch}"

   Replace the example versions and ``blb`` branch prefix as appropriate.

2. Update the synchronized version in the following locations:

   * ``CMakeLists.txt``
   * ``docs/conf.py``
   * ``scripts/python/athelas_tools/pyproject.toml``
   * ``scripts/python/athelas_tools/uv.lock``
   * ``scripts/python/athelas_tools/src/athelas_tools/__init__.py``

   Regenerate the lockfile rather than editing it by hand, then confirm the old
   version is gone and the new version appears in all version sources:

   .. code-block:: bash

      (cd scripts/python/athelas_tools && uv lock)
      rg "${previous_version}" CMakeLists.txt docs/conf.py scripts/python/athelas_tools
      rg "${release_version}" CMakeLists.txt docs/conf.py scripts/python/athelas_tools

   The first search should produce no project-version matches. Dependency
   versions in ``uv.lock`` are unrelated and may coincidentally match.

3. Preview the exact dated changelog entry without modifying any files. Review
   its categories, PR links, and breaking-change notices:

   .. code-block:: bash

      git cliff --unreleased --tag "v${release_version}"

4. Once the preview is correct, prepend the entry to ``CHANGELOG.md`` exactly
   once:

   .. code-block:: bash

      git cliff --unreleased --tag "v${release_version}" \
        --prepend CHANGELOG.md

5. Inspect the complete release diff, commit it, push the branch, and open a
   pull request. Do not create the release tag from the branch:

   .. code-block:: bash

      git diff
      git status --short
      git add CHANGELOG.md CMakeLists.txt docs/conf.py \
        scripts/python/athelas_tools/pyproject.toml \
        scripts/python/athelas_tools/uv.lock \
        scripts/python/athelas_tools/src/athelas_tools/__init__.py
      git commit -m "chore(release): prepare v${release_version}"
      git push -u origin "${release_branch}"

   The release PR must pass the normal review and CI requirements. Check that
   the PR contains only the version updates and generated changelog entry.

Publishing the release
``````````````````````

After the release PR is merged, a maintainer tags the resulting commit on
``main`` and pushes only that tag:

.. code-block:: bash

   release_version=0.11.0
   git switch main
   git pull --ff-only
   git tag -a "v${release_version}" \
     -m "Athelas v${release_version}"
   git show --no-patch "v${release_version}"
   git push origin "v${release_version}"

Create the corresponding GitHub release from the tag and use the matching
``CHANGELOG.md`` section as its release notes.

Test Suite
----------

Several sets of tests are triggered on a pull request: a static format
check, a docs build, build on multiple compilers, and a suite of unit and regression tests.
These are run through GitHub's CI infrastructure. These tests
help ensure that modifications to the code do not break existing capabilities
and ensure a consistent code style.

Adding Tests
````````````

There are two primary categories of tests written in ``athelas``:
unit tests and regression tests.

Unit
^^^^

Unit tests live in ``test/unit/``. They are implemented using the
`Catch2`_ unit testing framework. They are integrated with ``cmake``
and can be run, when enabled, with ``ctest``. ``Athelas`` must be built
with unit tests enabled (see :ref:`build-opts`.).

Regression
^^^^^^^^^^

Regression tests run complete simulations. They live in ``test/regression/``
and are written in Python with ``unittest``. They need a Python environment
with ``numpy``, ``h5py``, and the ``athelas_tools`` package
(``scripts/python/athelas_tools``). Run the whole suite, or one module, from
``test/regression/``:

.. code-block:: bash

   python run_regression_tests.py -e ../../build/athelas
   python run_regression_tests.py -t test_sod -e ../../build/athelas

``-e`` uses an existing executable. Without it, each test builds ``Athelas``
in its own build directory. The runner finds every ``test_*.py`` module
itself, and CI runs the whole suite, so a new module needs no CI change.

Each run uses ``OMP_NUM_THREADS`` from the environment, or one thread if it is
not set. All runs of one test use the same thread count.

``--jobs N`` (``-j N``) runs ``N`` test modules at the same time, each in its
own process. It requires ``-e``. The slowest modules start first, and the
output of a module is printed when it finishes. Set ``OMP_NUM_THREADS`` so that
``N`` times the thread count does not exceed the number of cores:

.. code-block:: bash

   OMP_NUM_THREADS=1 python run_regression_tests.py -e ../../build/athelas -j 4

There are two kinds of regression test.

*Gold-file tests* compare a run with saved output in ``goldfiles/``
(``test_sod``, ``test_sedov``, ``test_noh``, ``test_ejecta_csm``,
``test_nickel``, ``test_one_zone_ionization``, ``test_radshock``,
``test_radshock_m1``). An entry passes when

.. math::

   |\mathrm{val} - \mathrm{ref}| \le r_\mathrm{tol}\,
   (|\mathrm{ref}| + s) + 100\,\epsilon,

with :math:`s` the largest magnitude of that variable in the run and
:math:`\epsilon` the machine epsilon. The term :math:`s` gives entries near
zero a tolerance on the scale of their field.

*Accuracy tests* compare a run with an analytic solution, a reference table,
an invariant, or an observed order of convergence. They have no gold file.

To regenerate gold files after an intended change of behavior, add
``--upgold`` (``-u``). It works with or without ``-t``:

.. code-block:: bash

   python run_regression_tests.py -t test_sod -u -e ../../build/athelas

To add a gold-file test:

1. Copy an existing module, for example ``test_sod.py``.
2. Set the ``varlist`` of output datasets to compare. Optionally set
   ``compression_factor`` to keep every n-th entry and make the gold file
   smaller.
3. Run the module once with ``--upgold``.
4. Commit the module and the gold file.

An accuracy test needs no gold file. Prefer one when an analytic solution, a
reference solution, or a convergence order can be measured. A gold file only
detects a change; it does not show that the answer is right.

Expectations for code review
-----------------------------
.. note::
   Much of what follows is adapted from `singularity-eos`_.

From the perspective of the contributor
````````````````````````````````````````

Code review is an integral part of the development process
for ``athelas``. You can expect at least one, perhaps many,
core developers to read your code and offer suggestions.
You should treat this much like scientific or academic peer review.
You should listen to suggestions but also feel entitled to push back
if you believe the suggestions or comments are incorrect or
are requesting too much effort.

Reviewers may offer conflicting advice, if this is the case, it's an
opportunity to open a discussion and communally arrive at a good
approach. You should feel empowered to argue for which of the
solutions you prefer or to suggest a compromise. If you
don't feel strongly, that's fine too, but it's best to say so to keep
the lines of communication open.

Big contributions may be difficult to review in one piece and you may
be requested to split your pull request into two or more separate
contributions. You may also receive many "nitpicky" comments about
code style or structure. These comments help keep a broad codebase
with many contributors uniform in style and maintainable with
consistent expectations accross the code base. While there is no
formal style guide for now, the regular contributors have a sense for
the broad style of the project. You should take these stylistic and
"nitpicky" suggestions seriously, but you should also feel free to
push back.

As with any creative endeavor, we put a lot of ourselves into our
code. It can be painful to receive criticism on your contribution and
easy to take it personally. While you should resist the urge to take
offense, it is also partly code reviewer's responsiblity to create a
constructive environment, as discussed below.

Expectations of code reviewers
````````````````````````````````

A good code review is similar to a good review of an academic paper:
it builds a contribution up, rather than tearing it
down. Here are a few rules to keep code reviews constructive and
congenial:

* You should take the time needed to review a contribution and offer
  meaningful advice. Unless a contribution is very small, limit
  the times you simply click "approve" with a "looks good to me."

* You should keep your comments constructive. For example, rather than
  saying "this pattern is bad," try saying "at this point, you may
  want to try this other pattern."

* Avoid language that can be misconstrued, even if it's common
  notation in the commnunity. For example, avoid phrases like "code
  smell."

* Explain why you make a suggestion. In addition to saying "try X
  instead of Y" explain why you like pattern X more than pattern Y.

* A contributor may push back on your suggestion. Be open to the
  possibility that you're either asking too much or are incorrect in
  this instance. Code review is an opportunity for everyone to learn.

* Don't just highlight what you don't like. Also highlight the parts
  of the pull request you do like and thank the contributor for their
  effort.

General principle for everyone
```````````````````````````````

It's hard to convey tone in text correspondance. Try to read what
others write favorably and try to write in such a way that your tone
can't be mis-interpreted as malicious.
