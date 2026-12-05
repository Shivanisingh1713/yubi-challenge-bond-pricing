.PHONY: run test bench ui docker-build docker-run

run:
	python -m unittest discover -s tests -v
	python -m src.cli

test:
	python -m unittest discover -s tests -v

bench:
	python -m src.cli

ui:
	python -m src.cli --serve --host 127.0.0.1 --port 8080

docker-build:
	docker build -t yubi-bond-pricing .

docker-run:
	docker build -t yubi-bond-pricing . && docker run --rm yubi-bond-pricing
