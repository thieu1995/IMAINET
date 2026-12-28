from pathlib import Path
from setuptools import setup, find_packages


VERSION = "1.0.0"
REPO = "https://github.com/thieu1995/IMAINET"


def readme():
    # Resolve relative links and figures on the PyPI description page.
    text = Path("README.md").read_text(encoding="utf-8")
    raw = f"https://raw.githubusercontent.com/thieu1995/IMAINET/v{VERSION}/"
    text = text.replace("](docs/source/sonia_map.png)", f"]({raw}docs/source/sonia_map.png)")
    for prefix in ("examples/", "docs/", "ChangeLog.md", "CITATION.cff", "LICENSE"):
        text = text.replace(f"]({prefix}", f"]({REPO}/blob/v{VERSION}/{prefix}")
    return text


setup(
    name="imainet",
    version=VERSION,
    author="Thieu",
    author_email="nguyenthieu2102@gmail.com",
    description="IMAINET: An Immune Algorithm-Inspired Neural Network Framework for Machine Learning",
    long_description=readme(),
    long_description_content_type="text/markdown",
    keywords=["SONIA", "SSNN", "immune algorithm", "machine learning", "metaheuristics", "mealpy"],
    url="https://github.com/thieu1995/IMAINET",
    project_urls={
        "Documentation": f"{REPO}/blob/v{VERSION}/docs/README.md",
        "Source Code": "https://github.com/thieu1995/IMAINET",
        "Bug Tracker": "https://github.com/thieu1995/IMAINET/issues",
        "Change Log": "https://github.com/thieu1995/IMAINET/blob/main/ChangeLog.md",
        "Forum": "https://t.me/+fRVCJGuGJg1mNDg1",
    },
    packages=find_packages(exclude=["tests*", "examples*"]),
    include_package_data=True,
    license="MIT",
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Information Technology",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Natural Language :: English",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "Topic :: Scientific/Engineering :: Visualization",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Software Development :: Build Tools",
        "Topic :: Software Development :: Libraries",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Topic :: Utilities",
    ],
    install_requires=Path("requirements.txt").read_text().splitlines(),
    extras_require={"dev": ["pytest>=7", "pytest-cov>=4", "flake8>=5", "build>=1"]},
    python_requires=">=3.8",
)
