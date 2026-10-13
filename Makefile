PYTHON ?= python3
VENV_PYTHON = .venv/bin/python

.PHONY: setup model test benchmark
setup:
	$(PYTHON) -m venv .venv
	$(VENV_PYTHON) -m pip install -e '.[test,benchmark,conversion]'
	cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
	cmake --build cpp/build --parallel

model:
	$(VENV_PYTHON) -m bench.prepare

test:
	ctest --test-dir cpp/build --output-on-failure
	$(VENV_PYTHON) -m pytest -q
	$(VENV_PYTHON) -m bench.check_reference

benchmark:
	$(VENV_PYTHON) -m bench.compare
