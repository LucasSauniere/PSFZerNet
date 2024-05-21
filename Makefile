.PHONY: build test clean

pre-build:
	cp README.md docs/index.md
	cp env/README.md docs/env.md
	cp LICENSE.md docs/
	cp -r images docs/
	cp notebooks/*.ipynb docs/

build: clean pre-build
	mkdocs build

test: clean pre-build
	mkdocs build --strict --verbose

clean:
	rm -rf public/*

