from setuptools import setup, find_packages

setup(
    name='incliscope',
    version='0.1',
    author='Fenja Schweder',
    packages=find_packages('src'),
    package_dir={'': 'src'}
)
