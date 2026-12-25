Code for The Annotated Transformer blog post:

http://nlp.seas.harvard.edu/annotated-transformer/

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/harvardnlp/annotated-transformer/blob/master/AnnotatedTransformer.ipynb)

![image](https://user-images.githubusercontent.com/35882/166251887-9da909a9-660b-45a9-ae72-0aae89fb38d4.png)




# Package Dependencies

The existing Python 3.14 environment is the migration target. Dependency
declarations live in `pyproject.toml`; `uv.lock` records the resolved versions,
including the configured PyTorch CUDA 13.2 wheels. Install that environment:

```powershell
uv sync --locked
uv pip check
```

The pip entry point, `pip install -r requirements.txt`, now reads the same
project dependencies instead of installing the 2022 Torch/TorchText stack.
Use uv for the exact locked environment. Do not downgrade Torch or NumPy to
install TorchText: the notebook's small data interface is now provided by
`transformer_data.py`, using only the standard library.

For the translation example, install the spaCy 3.8 tokenizer models separately
(these commands also work in a uv environment without pip installed):

```powershell
uv pip install "https://github.com/explosion/spacy-models/releases/download/de_core_news_sm-3.8.0/de_core_news_sm-3.8.0-py3-none-any.whl" "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

These optional model packages are not in the base lock; a later exact
`uv sync --locked` removes them. Reinstall them, or use `uv sync --locked
--inexact` to retain optional installed packages. Tokenizers are loaded
explicitly; the script no longer invokes a different `python` installation
to download them. Multi30k is downloaded on first use to `.data/Multi30k`.
For offline use, put `train.de/en`, `val.de/en`, and
`test_2016_flickr.de/en` text files in that directory.

Run the offline compatibility checks from the repository root:

```powershell
uv run --no-sync python -m unittest discover -s tests -v
uv run --no-sync python -m flake8 the_annotated_transformer.py transformer_data.py tests
```

Checks cover reference outputs, loss, every parameter gradient, Adam updates,
the original accumulation/scheduler behavior, masks, vocabulary IDs, data
loading, checkpoint loading, and charts. CUDA checks run when a GPU is
available. See [migration notes](MIGRATION.md) for scope and limitations.

Run `uv run --no-sync python -X utf8 the_annotated_transformer.py` to execute the
original examples, including the full translation training when no checkpoint
exists. Translation training still requires CUDA; distributed training still
uses NCCL and requires a supported platform (the local Windows environment
supports the single-GPU path). Importing the module does not start training.


# Notebook Setup

The Annotated Transformer is created using [jupytext](https://github.com/mwouts/jupytext).

Regular notebooks pose problems for source control - cell outputs end up in the repo history and diffs between commits are difficult to examine. Using jupytext, there is a python script (`.py` file) that is automatically kept in sync with the notebook file by the jupytext plugin.

`the_annotated_transformer.py` contains all cell content and markdown comments.
The checked-in `AnnotatedTransformer.ipynb` has matching code cells. Both files
are updated together for this migration; old outputs in unchanged cells are
historical examples, not a new training run.

Prior to using this repo, make sure jupytext is installed by following the [installation instructions here](https://github.com/mwouts/jupytext/blob/main/docs/install.md).

To update the checked-in notebook from the Python source:

```powershell
uv run --no-sync jupytext --to ipynb --update --output AnnotatedTransformer.ipynb the_annotated_transformer.py
```

To open it locally, install optional notebook tools with `uv pip install
jupyterlab ipykernel`, then run `uv run --no-sync jupyter lab` from the
repository root. Select the project's Python environment as the kernel.
The remaining Makefile targets below are the original blog publishing tools.
To produce the html version of the notebook, run:

```
make html
```

`make html` is just a shortcut for for generating the notebook with `jupytext --to ipynb the_annotated_transformer.py` followed by using the jupyter nbconvert command to produce html using `jupyter nbconvert --to html the_annotated_transformer.ipynb`                             
 

# Formatting and Linting

To keep the code formatting clean, the annotated transformer git repo has a git action to check that the code conforms to [PEP8 coding standards](https://www.python.org/dev/peps/pep-0008/).

To make this easier, there are two `Makefile` build targets to run automatic code formatting with black and flake8.

Be sure to [install black](https://github.com/psf/black#installation) and [flake8](https://flake8.pycqa.org/en/latest/).

You can then run:

```
make black
```

(or alternatively manually call black `black --line-length 79 the_annotated_transformer.py`) to format code automatically using black and:

```
make flake
```

(or manually call flake8 `flake8 --show-source the_annotated_transformer.py) to check for PEP8 violations.

It's recommended to run these two commands and fix any flake8 errors that arise, when submitting a PR, otherwise the github actions CI will report an error.
