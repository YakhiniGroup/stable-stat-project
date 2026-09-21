from setuptools import setup, find_packages

r"""
To create the wheel simply run:
cd <project_root>
.\build_and_install_wheel.cmd

---------------
OR, manually:

To create the wheel file, from:
    cd <project_root>/stable_statistics_lib
Run following command:
    python setup.py bdist_wheel --dist-dir build

To install the wheel file, from:
    cd <project_root>
Run following commands:
    pip uninstall stable-statistics
    pip install .\stable_statistics_lib\build\stable_statistics-0.3-py3-none-any.whl
"""

setup(
    name="stable_statistics",
    version="0.3",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.22",
        "scipy>=1.13.1",
        "pandas",
        "matplotlib",
        "scikit-learn",
        "seaborn",
    ]
)
