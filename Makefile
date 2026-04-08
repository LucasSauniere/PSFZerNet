.PHONY: build test clean

build:
	mkdocs build

test:
	pytest

serve:
	mkdocs serve

clean:
	rm -rf public/*

