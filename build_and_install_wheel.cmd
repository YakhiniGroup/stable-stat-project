:: MUST run from project root

:: cd to module folder
cd stable_statistics_lib
:: delete existing build folder
if exist ./build rmdir ./build /q /s
:: create wheel
python setup.py bdist_wheel --dist-dir build

:: back to project root
cd ../

:: Reinstall wheel
pip uninstall -y stable-statistics
pip install .\stable_statistics_lib\build\stable_statistics-0.3-py3-none-any.whl
