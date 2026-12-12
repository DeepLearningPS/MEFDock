from setuptools import find_namespace_packages, setup


setup(
    name="mefdock",
    version="1.0.0",
    description="Two-stage equivariant Cartesian flow matching for rigid-pocket docking",
    license="MIT",
    license_files=["LICENSE", "LICENSES/Apache-2.0.txt"],
    python_requires=">=3.10",
    packages=find_namespace_packages(
        include=["MEFDock", "MEFDock.*"],
        exclude=["*.__pycache__", "*.__pycache__.*"],
    ),
    zip_safe=False,
)
