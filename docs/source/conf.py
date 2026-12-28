"""IMAINET documentation configuration."""

from imainet import __version__

project = "IMAINET"
author = "Thieu Nguyen"
release = __version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.doctest"]
html_theme = "sphinx_rtd_theme"
autodoc_member_order = "bysource"
