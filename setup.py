from __future__ import annotations

from setuptools import Extension, setup

from Cython.Build import cythonize


extensions = [
    Extension(
        "btc_mm._cy_orderbook",
        ["src/btc_mm/_cy_orderbook.pyx"],
    ),
]


setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "initializedcheck": False,
        },
    ),
)
